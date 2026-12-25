"""Patient-cluster bootstrap of fixed OOF/holdout scores; no model refitting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import metric_block


def bootstrap(df, score, reference, repeats, seed):
    required = {"sample_id", "patient_id", "label", score}
    if reference:
        required.add(reference)
    if required - set(df):
        raise ValueError("Missing evaluation fields")
    if df.sample_id.duplicated().any():
        raise ValueError("Filter to one task and one score per sample")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if df.patient_id.isna().any():
        raise ValueError("Missing patient group")
    point = metric_block(df.label, df[score])
    ref = metric_block(df.label, df[reference]) if reference else None
    rng = np.random.default_rng(seed)
    ids = df.patient_id.unique()
    clusters = [np.flatnonzero(df.patient_id.to_numpy() == k) for k in ids]
    rows = []
    skipped = 0
    for _ in range(repeats):
        ix = np.concatenate([clusters[j] for j in rng.integers(0, len(clusters), len(clusters))])
        y = df.label.to_numpy()[ix]
        if len(np.unique(y)) < 2:
            skipped += 1
            continue
        a = metric_block(y, df[score].to_numpy()[ix])
        r = {k: a[k] for k in ["auroc", "auprc"]}
        if reference:
            b = metric_block(y, df[reference].to_numpy()[ix])
            r.update({f"delta_{k}": a[k] - b[k] for k in ["auroc", "auprc"]})
        rows.append(r)
    if not rows:
        raise ValueError("No valid two-class bootstrap samples")
    res = {
        "point": point,
        "reference_point": ref,
        "unit": "patient",
        "repeats": repeats,
        "valid_repeats": len(rows),
        "skipped_single_class": skipped,
        "seed": seed,
        "interval_method": "percentile",
        "limitation": "conditional on fixed predictions; does not capture model retraining or selection uncertainty",
    }
    for k in rows[0]:
        res[k + "_ci95"] = np.quantile([r[k] for r in rows], [0.025, 0.975]).tolist()
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", required=True)
    p.add_argument("--task", choices=["fh", "lb"], required=True)
    p.add_argument("--score", default="fusion")
    p.add_argument("--reference", default="reference_no_femi")
    p.add_argument("--repeats", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    df = pd.read_csv(a.predictions, dtype={"patient_id": "string", "sample_id": "string"})
    df = df.loc[df.task == a.task].copy()
    result = bootstrap(df, a.score, a.reference or None, a.repeats, a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise ValueError("Refusing to overwrite result")
    out.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
