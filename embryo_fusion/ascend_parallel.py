"""Run one encoder per device, merge by sample ID and measure wall-clock throughput."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch_npu  # noqa: F401  Registers the Ascend backend in PyTorch.

from .merge import merge


def preflight(devices):
    if not torch.npu.is_available() or torch.npu.device_count() < devices:
        raise RuntimeError(
            f"Need {devices} visible Ascend devices. Check CANN and device visibility."
        )
    return [torch.npu.get_device_name(i) for i in range(devices)]


def run(args):
    n = args.devices
    if min(n, args.batch_size, args.frames) < 1:
        raise ValueError("devices, batch-size and frames must be positive")
    ids = pd.read_csv(args.manifest, dtype="string", usecols=["sample_id", "frame_dir"])
    if len(ids) < n or ids.isna().any().any() or ids.sample_id.duplicated().any():
        raise ValueError("Require unique samples, valid paths and at least one sample per worker")
    devices = [f"npu:{i}" for i in range(n)]
    names = preflight(n)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    parts = []
    workers = []
    start = time.perf_counter()
    try:
        for i, dev in enumerate(devices):
            part = out / f"shard_{i}.csv"
            parts.append(part)
            cmd = [
                sys.executable,
                "-m",
                "embryo_fusion.extract",
                "--manifest",
                args.manifest,
                "--frame-root",
                args.frame_root,
                "--model-dir",
                args.model_dir,
                "--out",
                str(part),
                "--device",
                dev,
                "--shard-id",
                str(i),
                "--shards",
                str(n),
                "--precision",
                args.precision,
                "--sampling",
                args.sampling,
                "--frames",
                str(args.frames),
                "--batch-size",
                str(args.batch_size),
            ]
            with (out / f"shard_{i}.log").open("w") as log:
                workers.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
        pending = set(range(n))
        while pending:
            for i in list(pending):
                code = workers[i].poll()
                if code is None:
                    continue
                if code:
                    raise RuntimeError(f"Worker {i} exited with {code}. Check shard_{i}.log")
                pending.remove(i)
            if pending:
                time.sleep(0.1)
    finally:
        for proc in workers:
            if proc.poll() is None:
                proc.terminate()
        for proc in workers:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    merged, metadata = merge(args.manifest, parts)
    path = out / "video_features.csv"
    merged.to_csv(path, index=False)
    Path(str(path) + ".meta.json").write_text(json.dumps(metadata, indent=2))
    elapsed = time.perf_counter() - start
    total_frames = int(merged.n_sampled_frames.sum())
    summary = {
        "stage": "feature extraction including worker startup, model loading, I/O and merge",
        "device_type": "npu",
        "workers": n,
        "device_names": names,
        "precision": args.precision,
        "sampling": args.sampling,
        "requested_frames": args.frames,
        "batch_size": args.batch_size,
        "samples": len(merged),
        "frames": total_frames,
        "wall_seconds": elapsed,
        "videos_per_second": len(merged) / elapsed,
        "frames_per_second": total_frames / elapsed,
    }
    text = json.dumps(summary, indent=2)
    (out / "benchmark.json").write_text(text)
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "frame-root", "model-dir", "out-dir"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--devices", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--sampling", choices=["uniform", "all"], default="uniform")
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    run(p.parse_args())


if __name__ == "__main__":
    main()
