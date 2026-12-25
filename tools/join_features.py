"""Create a private modeling table and optionally build its image feature list."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def join(clinical, features):
    for frame in (clinical, features):
        if (
            frame.empty
            or frame.sample_id.fillna("").str.strip().eq("").any()
            or frame.sample_id.duplicated().any()
        ):
            raise ValueError("Expected nonempty, unique sample IDs")
    if set(clinical.sample_id) != set(features.sample_id):
        raise ValueError("Resolve missing/extra feature samples explicitly")
    cols = [c for c in features if c.startswith("femi_")]
    if not cols or not all(
        re.fullmatch(r"femi_(mean|early|late|delta|std)_\d{4,}", c) for c in cols
    ):
        raise ValueError("Expected FEMI feature columns from the extractor")
    if not np.isfinite(features[cols].to_numpy(dtype=float)).all():
        raise ValueError("Missing or invalid extracted features")
    if any(c.startswith("femi_") for c in clinical):
        raise ValueError("Clinical input already has FEMI columns")
    return clinical.merge(
        features[["sample_id"] + cols], on="sample_id", validate="one_to_one"
    ), cols


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clinical", required=True)
    p.add_argument("--features", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--template", type=Path, help="Explicit clinical, qc and phase columns")
    p.add_argument(
        "--manifest-out", type=Path, help="Write feature JSON including all extracted image columns"
    )
    a = p.parse_args()
    if bool(a.template) != bool(a.manifest_out):
        p.error("Pass --template and --manifest-out together")
    if a.out.exists() or (
        a.manifest_out and (a.manifest_out.exists() or a.out.resolve() == a.manifest_out.resolve())
    ):
        p.error("Use separate new output paths")
    x = pd.read_csv(a.clinical, dtype={"sample_id": "string", "patient_id": "string"})
    y = pd.read_csv(a.features, dtype={"sample_id": "string"})
    dataset, cols = join(x, y)
    if a.template:
        m = json.loads(a.template.read_text())
        for group in ["clinical", "qc", "phase"]:
            if not isinstance(m.get(group), list) or not set(m[group]) <= set(x):
                p.error(f"Check {group} columns in template and clinical table")
        m["image"] = cols
        a.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        a.manifest_out.write_text(json.dumps(m, ensure_ascii=False, indent=2))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
