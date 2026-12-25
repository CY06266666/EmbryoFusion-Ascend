"""Frozen FEMI extraction from precomputed ROI frame directories (no detector)."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch_npu  # noqa: F401  Registers the Ascend backend in PyTorch.
from PIL import Image

from .ascend_backend import precision_context, resolve_device, seed_everything
from .features import choose_frames, summarize


def load_femi(model_path, device):
    from transformers import AutoImageProcessor, AutoModelForPreTraining

    # Only local authorized weights. Never silently download or execute remote code.
    root = Path(model_path)
    if not root.is_dir():
        raise ValueError("Use an authorized local FEMI model directory")
    processor = AutoImageProcessor.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForPreTraining.from_pretrained(
        root, use_safetensors=True, local_files_only=True, trust_remote_code=False
    )
    if not hasattr(model, "vit"):
        raise ValueError("Expected ViT-MAE encoder at model.vit")
    if not hasattr(model.config, "mask_ratio"):
        raise ValueError("Expected MAE mask_ratio config")
    model.config.mask_ratio = 0.0
    model.requires_grad_(False)
    model.to(device).eval()
    return processor, model


def embed_batch(processor, model, paths, device, precision="fp32"):
    images = []
    for path in paths:
        with Image.open(path) as source:
            images.append(source.convert("RGB"))
    inputs = processor(images=images, return_tensors="pt")
    pixels = inputs["pixel_values"].to(device)
    # MAE may still permute all tokens at mask_ratio=0. Fixed noise creates
    # identity order and avoids random token order across device/shard runs.
    patch = model.config.patch_size
    num_patches = (pixels.shape[-2] // patch) * (pixels.shape[-1] // patch)
    noise = torch.arange(num_patches, dtype=torch.float32, device=device).expand(len(pixels), -1)
    with torch.inference_mode(), precision_context(precision):
        result = model.vit(pixel_values=pixels, noise=noise)
        hidden = result.last_hidden_state
        if hidden.shape[1] != num_patches + 1:
            raise RuntimeError("Unexpected MAE encoder token count")
        values = hidden[:, 1:, :].mean(dim=1).float().cpu().numpy()
    if not np.isfinite(values).all():
        raise RuntimeError("Nonfinite visual features")
    return values


def run(args):
    if args.shards < 1 or not 0 <= args.shard_id < args.shards:
        raise ValueError("Invalid shard index/count")
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    df = pd.read_csv(args.manifest, dtype={"sample_id": "string", "frame_dir": "string"})
    if not {"sample_id", "frame_dir"} <= set(df):
        raise ValueError("Manifest requires sample_id,frame_dir")
    if len(df) < args.shards or df.sample_id.isna().any() or df.sample_id.duplicated().any():
        raise ValueError("Require unique sample IDs and at least one sample per shard")
    if df.frame_dir.fillna("").str.strip().eq("").any() or df.sample_id.str.strip().eq("").any():
        raise ValueError("Missing frame directory")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() or Path(str(out) + ".meta.json").exists():
        raise ValueError("Refusing to overwrite feature file")
    device = resolve_device(args.device)
    seed_everything(args.seed)
    processor, model = load_femi(args.model_dir, device)
    # Index-based sharding is deterministic for a frozen, ordered manifest.
    rows = []
    frame_root = Path(args.frame_root).resolve()
    for position, row in enumerate(df.itertuples(index=False)):
        if position % args.shards != args.shard_id:
            continue
        root = (frame_root / row.frame_dir).resolve()
        if not root.is_relative_to(frame_root):
            raise ValueError("frame_dir must remain under frame-root")
        paths = choose_frames(root, args.frames, args.sampling)
        emb = np.concatenate(
            [
                embed_batch(
                    processor, model, paths[i : i + args.batch_size], device, args.precision
                )
                for i in range(0, len(paths), args.batch_size)
            ],
            axis=0,
        )
        rows.append({"sample_id": row.sample_id, "n_sampled_frames": len(paths), **summarize(emb)})
        print(f"encoded sample {position + 1}/{len(df)}", flush=True)
    if not rows:
        raise ValueError("Shard is empty; reduce shard count")
    torch.npu.synchronize(device)
    pd.DataFrame(rows).to_csv(out, index=False)
    weight_hashes = {}
    for f in sorted(Path(args.model_dir).glob("*")):
        if f.suffix not in {".json", ".safetensors", ".bin"}:
            continue
        digest = hashlib.sha256()
        with f.open("rb") as source:
            for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        weight_hashes[f.name] = digest.hexdigest()
    meta = {
        "device": str(device),
        "precision": args.precision,
        "seed": args.seed,
        "shard_id": args.shard_id,
        "shards": args.shards,
        "sampling": args.sampling,
        "requested_frames": args.frames,
        "batch_size": args.batch_size,
        "mask_ratio": 0.0,
        "pooling": "mean/std/first_quarter/last_quarter/delta; std ddof=0; patch token mean",
        "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        "model_file_sha256": weight_hashes,
        "versions": {
            pkg: importlib.metadata.version(pkg)
            for pkg in ["torch", "torch-npu", "transformers", "numpy", "pandas"]
        },
    }
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--frame-root", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="npu:0", help="Ascend device, e.g. npu:0")
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--sampling", choices=["uniform", "all"], default="uniform")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    run(p.parse_args())


if __name__ == "__main__":
    main()
