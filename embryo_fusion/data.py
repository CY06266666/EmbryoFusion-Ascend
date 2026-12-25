"""Explicit feature contracts and patient-safe cohort handling."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = ("clinical", "qc", "phase", "image")
META = {"sample_id", "patient_id", "age", "batch_date", "fh", "lb", "n_frames", "frame_dir"}
BLOCKED = (
    "label",
    "target",
    "outcome",
    "pregnancy",
    "heartbeat",
    "birth",
    "miscarriage",
    "followup",
    "patient",
    "胎心",
    "活产",
    "流产",
    "随访",
    "分娩",
    "新生儿",
    "胎囊",
    "生化",
    "妊娠",
)


def load_features(path):
    m = json.loads(Path(path).read_text())
    if set(m) != set(GROUPS):
        raise ValueError(f"Feature manifest must contain exactly {GROUPS}")
    flat = []
    for g in GROUPS:
        if not isinstance(m[g], list) or not all(isinstance(x, str) for x in m[g]):
            raise ValueError(f"{g} must be a list of column names")
        flat.extend(m[g])
    if len(flat) != len(set(flat)):
        raise ValueError("Features must be unique across groups")
    for c in flat:
        if (
            not c.strip()
            or c.strip().lower() in META
            or c.lower().startswith("image_pca_")
            or any(t in c.lower() for t in BLOCKED)
            or c.lower().endswith("_id")
        ):
            raise ValueError(f"Identifier or outcome-like feature is forbidden: {c}")
    if any(not c.startswith("femi_") for c in m["image"]) or any(
        c.startswith("femi_") for g in GROUPS[:-1] for c in m[g]
    ):
        raise ValueError("Only image columns may use the required femi_ prefix")
    if not m["clinical"] or not m["image"]:
        raise ValueError("Clinical and image groups cannot be empty")
    return m


def read_table(path, features, min_frames=650):
    df = pd.read_csv(path, dtype={"sample_id": "string", "patient_id": "string"})
    required = {"sample_id", "patient_id", "age", "fh", "lb", "n_frames"}
    required.update(c for cols in features.values() for c in cols)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if any(df[c].fillna("").str.strip().eq("").any() for c in ("sample_id", "patient_id")):
        raise ValueError("Sample and patient identifiers cannot be missing")
    if df["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample_id; resolve matching before training")
    df["age"] = pd.to_numeric(df["age"], errors="raise")
    if df["age"].isna().any() or not df["age"].between(0, 100).all():
        raise ValueError("Missing or invalid age; do not silently drop an age group")
    df["n_frames"] = pd.to_numeric(df["n_frames"], errors="raise")
    if (
        not np.isfinite(df["n_frames"]).all()
        or (df["n_frames"] < 0).any()
        or (df.n_frames % 1 != 0).any()
    ):
        raise ValueError("Invalid n_frames")
    for task in ("fh", "lb"):
        df[task] = pd.to_numeric(df[task], errors="raise")
        if not df[task].dropna().isin([0, 1]).all():
            raise ValueError(f"{task} labels must be 0, 1, or missing")
    for c in features["image"]:
        df[c] = pd.to_numeric(df[c], errors="raise")
        if np.isinf(df[c].dropna().to_numpy()).any():
            raise ValueError(f"Infinite image feature: {c}")
    df = df.loc[df["n_frames"] >= min_frames].copy().reset_index(drop=True)
    if df.empty:
        raise ValueError("No samples pass the frame-count criterion")
    return df


def age_groups(df):
    return [("age_lt35", df["age"] < 35), ("age_ge35", df["age"] >= 35)]


def assert_disjoint(train, test):
    overlap = set(train["patient_id"]) & set(test["patient_id"])
    if overlap:
        raise ValueError(f"Train/test patient overlap: {len(overlap)}; resolve before evaluation")


def time_split(df, cutoff):
    if "batch_date" not in df:
        raise ValueError("Holdout requires batch_date with a documented meaning")
    dates = pd.to_datetime(df["batch_date"], errors="raise")
    if dates.isna().any():
        raise ValueError("Missing batch_date")
    tr, te = (
        df.loc[dates < pd.Timestamp(cutoff)].copy(),
        df.loc[dates >= pd.Timestamp(cutoff)].copy(),
    )
    if tr.empty or te.empty:
        raise ValueError("Empty time training or holdout cohort")
    assert_disjoint(tr, te)
    return tr, te
