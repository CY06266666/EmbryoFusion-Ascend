"""Natural frame order and five pooling statistics from the source extractor."""

import re
from pathlib import Path

import numpy as np


def frame_key(path):
    name = Path(path).name
    run = re.search(r"RUN(\d+)", name, re.I)
    if run:
        return (0, int(run.group(1)), name)
    pieces = tuple((1, int(x)) if x.isdigit() else (0, x.lower()) for x in re.split(r"(\d+)", name))
    return (1, pieces, name)


def choose_frames(root, count=16, sampling="uniform"):
    root = Path(root)
    if not root.is_dir():
        raise ValueError("Frame directory not found")
    files = sorted(
        [
            p
            for p in root.iterdir()
            if p.is_file() and not p.is_symlink() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ],
        key=frame_key,
    )
    if not files:
        raise ValueError("No supported ROI frames")
    if sampling == "all":
        return files
    if count < 1:
        raise ValueError("Frame count must be positive")
    if len(files) <= count:
        return files
    ix = np.linspace(0, len(files) - 1, count).round().astype(int)
    return [files[i] for i in ix]


def summarize(embeddings):
    e = np.asarray(embeddings, dtype=np.float32)
    if e.ndim != 2 or len(e) == 0 or not np.isfinite(e).all():
        raise ValueError("Invalid frame embeddings")
    k = max(1, len(e) // 4)
    early, late = e[:k].mean(axis=0), e[-k:].mean(axis=0)
    stats = {
        "mean": e.mean(axis=0),
        "std": e.std(axis=0),
        "early": early,
        "late": late,
        "delta": late - early,
    }
    return {f"femi_{stat}_{i:04d}": float(v) for stat, x in stats.items() for i, v in enumerate(x)}
