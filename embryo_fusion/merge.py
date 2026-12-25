"""Merge complete extraction shards in manifest order, failing on gaps/duplicates."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def merge(manifest, files):
    m = pd.read_csv(manifest, dtype={"sample_id": "string"})
    parts = [pd.read_csv(f, dtype={"sample_id": "string"}) for f in files]
    if not parts:
        raise ValueError("No shard files")
    if any(list(x.columns) != list(parts[0].columns) for x in parts):
        raise ValueError("Shard schema mismatch")
    meta_paths = [Path(str(f) + ".meta.json") for f in files]
    if not all(p.exists() for p in meta_paths):
        raise ValueError("Missing extraction metadata")
    metas = [json.loads(p.read_text()) for p in meta_paths]
    for k in [
        "seed",
        "precision",
        "sampling",
        "requested_frames",
        "batch_size",
        "mask_ratio",
        "pooling",
        "manifest_sha256",
        "model_file_sha256",
        "shards",
        "versions",
    ]:
        if any(x.get(k) != metas[0].get(k) for x in metas):
            raise ValueError(f"Shard metadata mismatch: {k}")
    if hashlib.sha256(Path(manifest).read_bytes()).hexdigest() != metas[0]["manifest_sha256"]:
        raise ValueError("Manifest changed after extraction")
    if sorted(x["shard_id"] for x in metas) != list(range(metas[0]["shards"])):
        raise ValueError("Incomplete or duplicate shard set")
    df = pd.concat(parts, ignore_index=True)
    if m.sample_id.duplicated().any() or df.sample_id.duplicated().any():
        raise ValueError("Duplicate sample id")
    if set(df.sample_id) != set(m.sample_id):
        raise ValueError("Missing or unexpected samples")
    for part, meta in zip(parts, metas):
        expected = m.sample_id.iloc[meta["shard_id"] :: len(parts)].tolist()
        if part.sample_id.tolist() != expected:
            raise ValueError("Sample assigned to wrong shard")
    metadata = {k: v for k, v in metas[0].items() if k not in {"device", "shard_id", "batch_size"}}
    metadata["workers"] = [
        {k: v[k] for k in ("shard_id", "device", "batch_size") if k in v}
        for v in sorted(metas, key=lambda row: row["shard_id"])
    ]
    return m[["sample_id"]].merge(df, on="sample_id", validate="one_to_one", how="left"), metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--parts", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    if out.exists() or Path(str(out) + ".meta.json").exists():
        raise ValueError("Refusing to overwrite merged features")
    df, meta = merge(a.manifest, a.parts)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
