"""Patient-grouped age-routed CV and chronological holdout.

Default CV selects iterations using inner patients, then refits on all outer
training records.
"""

import argparse
import hashlib
import importlib.metadata
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .data import age_groups, assert_disjoint, load_features, read_table, time_split
from .metrics import metric_block
from .modeling import (
    add_pca,
    ensemble_defs,
    feature_list,
    fit_fixed,
    select_iterations,
    specs,
)


def grouped_splits(df, task, folds, seed):
    if folds < 2 or df["patient_id"].nunique() < folds:
        raise ValueError("Insufficient patients for grouped folds")
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for tr, va in cv.split(df, df[task].astype(int), df["patient_id"]):
        a, b = df.iloc[tr].copy(), df.iloc[va].copy()
        assert_disjoint(a, b)
        if a[task].nunique() < 2 or b[task].nunique() < 2:
            raise ValueError("Single-class fold; increase sample size or revise prespecified folds")
        yield tr, va


def predict_fold(train, valid, manifest, dim, task, components, seed, config, mode, audit):
    threads = int(config.get("threads", 8))
    wait = int(config.get("early_stopping_wait", 70))
    outer_tr, outer_va, pca_cols = add_pca(train, valid, manifest["image"], dim)
    itr, idv = next(grouped_splits(train, task, int(config.get("inner_folds", 5)), seed))
    inner, dev = train.iloc[itr].copy(), train.iloc[idv].copy()
    a, b, inner_cols = add_pca(inner, dev, manifest["image"], dim)
    out = {}
    for spec in components:
        cols = feature_list(spec, manifest, pca_cols)
        inner_features = feature_list(spec, manifest, inner_cols)
        best = select_iterations(a, b, inner_features, task, spec, seed, threads, wait)
        out[spec.name] = fit_fixed(outer_tr, outer_va, cols, task, spec, seed, threads, best)
        audit.append(
            {
                "component": spec.name,
                "best_iterations": best,
                "pca_actual_dim": len(pca_cols),
                "train_n": len(train),
                "valid_n": len(valid),
                "selection_mode": mode,
            }
        )
    return out


def enrich(pred, component_scores, ensembles):
    for name, score in component_scores.items():
        pred["component__" + name] = score
    for name, parts in ensembles.items():
        if parts:
            pred[name] = np.mean([component_scores[p] for p in parts], axis=0)
    return pred


def run(args):
    config = json.loads(Path(args.config).read_text())
    manifest = load_features(args.features)
    df = read_table(args.data, manifest, int(config.get("min_frames", 650)))
    components = specs(config)
    if not components or len({s.name for s in components}) != len(components):
        raise ValueError("Choose at least one unique model configuration")
    if len(set(args.tasks)) != len(args.tasks):
        raise ValueError("Do not repeat a task")
    ensembles = {k: v for k, v in ensemble_defs(components).items() if v}
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory is nonempty; choose a fresh run directory")
    out.mkdir(parents=True, exist_ok=True)
    seeds = config.get("seeds", list(range(2026, 2036)))
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Seeds must be nonempty and unique")
    mode = config.get("selection_mode", "inner")
    if mode != "inner":
        raise ValueError("Use inner selection to keep evaluation labels out of early stopping")
    if args.command == "holdout":
        early, late = time_split(df, args.cutoff)
    parts, fold_audit, split_summary = [], [], []
    for task in args.tasks:
        task_df = df.loc[df[task].notna()].copy().reset_index(drop=True)
        if task_df.empty:
            raise ValueError(f"No labeled samples for {task}")
        if args.command == "holdout":
            early_task = early.loc[early[task].notna()].copy()
            late_task = late.loc[late[task].notna()].copy()
            if late_task.empty:
                raise ValueError(f"No labeled holdout samples for {task}")
            split_summary.append(
                {
                    "task": task,
                    "train_n": len(early_task),
                    "test_n": len(late_task),
                    "train_patients": early_task["patient_id"].nunique(),
                    "test_patients": late_task["patient_id"].nunique(),
                    "patient_overlap": 0,
                    "train_pos": int(early_task[task].sum()),
                    "test_pos": int(late_task[task].sum()),
                    "cutoff": args.cutoff,
                }
            )
        for group, _ in age_groups(task_df):
            dim = int(config.get("pca_dims", {"age_lt35": 32, "age_ge35": 96})[group])
            if dim < 1:
                raise ValueError("PCA dimension must be positive")
            if args.command == "cv":
                sub = (
                    task_df.loc[(task_df.age < 35) if group == "age_lt35" else (task_df.age >= 35)]
                    .copy()
                    .reset_index(drop=True)
                )
                if sub.empty:
                    raise ValueError(f"No samples for {task}/{group}")
            else:
                trbase = (
                    early_task.loc[
                        (early_task.age < 35) if group == "age_lt35" else (early_task.age >= 35)
                    ]
                    .copy()
                    .reset_index(drop=True)
                )
                sub = (
                    late_task.loc[
                        (late_task.age < 35) if group == "age_lt35" else (late_task.age >= 35)
                    ]
                    .copy()
                    .reset_index(drop=True)
                )
                if sub.empty:
                    continue
                if trbase.empty:
                    raise ValueError(f"No early patients for {task}/{group}")
            for seed in seeds:
                pred = sub[["sample_id", "patient_id"]].copy()
                pred["label"], pred["task"], pred["age_group"], pred["seed"] = (
                    sub[task].astype(int),
                    task,
                    group,
                    seed,
                )
                pred["fold"] = 0
                scores = {s.name: np.full(len(sub), np.nan) for s in components}
                if args.command == "cv":
                    global_folds = {}
                    for f, (_, indices) in enumerate(
                        grouped_splits(task_df, task, int(config.get("folds", 5)), seed), 1
                    ):
                        global_folds.update({sid: f for sid in task_df.iloc[indices].sample_id})
                    fold_ids = sub.sample_id.map(global_folds).to_numpy()
                    split_iter = [
                        (np.flatnonzero(fold_ids != f), np.flatnonzero(fold_ids == f))
                        for f in range(1, int(config.get("folds", 5)) + 1)
                    ]
                    for fold, (tr, va) in enumerate(split_iter, 1):
                        if len(va) == 0:
                            continue
                        audit = []
                        result = predict_fold(
                            sub.iloc[tr],
                            sub.iloc[va],
                            manifest,
                            dim,
                            task,
                            components,
                            seed + fold,
                            config,
                            mode,
                            audit,
                        )
                        for name, values in result.items():
                            scores[name][va] = values
                        pred.loc[va, "fold"] = fold
                        for item in audit:
                            fold_audit.append(
                                dict(task=task, age_group=group, seed=seed, fold=fold, **item)
                            )
                else:
                    audit = []
                    scores = predict_fold(
                        trbase, sub, manifest, dim, task, components, seed, config, "inner", audit
                    )
                    for item in audit:
                        fold_audit.append(
                            dict(task=task, age_group=group, seed=seed, fold=0, **item)
                        )
                if not all(np.isfinite(v).all() for v in scores.values()):
                    raise RuntimeError("OOF coverage is incomplete")
                parts.append(enrich(pred, scores, ensembles))
                print(f"{args.command} {task} {group} seed={seed} complete", flush=True)
    if not parts:
        raise ValueError("No predictions generated")
    per_seed = pd.concat(parts, ignore_index=True)
    per_seed.to_csv(out / "predictions_per_seed.csv", index=False)
    keys = ["sample_id", "patient_id", "label", "task", "age_group"]
    counts = per_seed.groupby(keys, dropna=False)["seed"].nunique()
    if not counts.eq(len(seeds)).all():
        raise RuntimeError("Inconsistent cross-seed sample coverage")
    mean = per_seed.groupby(keys, as_index=False, dropna=False)[list(ensembles)].mean()
    mean.to_csv(out / "predictions_seedmean.csv", index=False)
    metrics = []
    for task in args.tasks:
        t = mean.loc[mean.task == task]
        if t.empty:
            continue
        for name in ensembles:
            metrics.append(
                dict(task=task, model=name, scope="overall", **metric_block(t.label, t[name]))
            )
            for group, sub in t.groupby("age_group"):
                metrics.append(
                    dict(task=task, model=name, scope=group, **metric_block(sub.label, sub[name]))
                )
    pd.DataFrame(metrics).to_csv(out / "metrics_seedmean.csv", index=False)
    seed_metrics = []
    for (task, seed), sub in per_seed.groupby(["task", "seed"]):
        for name in ensembles:
            seed_metrics.append(
                dict(task=task, seed=int(seed), model=name, **metric_block(sub.label, sub[name]))
            )
    pd.DataFrame(seed_metrics).to_csv(out / "metrics_per_seed.csv", index=False)
    pd.DataFrame(fold_audit).to_csv(out / "fold_audit.csv", index=False)
    if split_summary:
        pd.DataFrame(split_summary).to_csv(out / "time_split_summary.csv", index=False)
    versions = {}
    for pkg in ["numpy", "pandas", "scikit-learn", "catboost"]:
        versions[pkg] = importlib.metadata.version(pkg)
    meta = {
        "command": args.command,
        "tasks": args.tasks,
        "cutoff": args.cutoff if args.command == "holdout" else None,
        "config": config,
        "features": manifest,
        "components": [asdict(s) for s in components],
        "ensembles": ensembles,
        "versions": versions,
        "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        "score_semantics": "mean of training-CDF rank scores; not calibrated probability",
    }
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["cv", "holdout"])
    p.add_argument("--data", required=True)
    p.add_argument("--features", required=True)
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--tasks", nargs="+", choices=["fh", "lb"], default=["fh", "lb"])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--cutoff", default="2024-10-01")
    run(p.parse_args())


if __name__ == "__main__":
    main()
