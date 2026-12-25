"""CPU CatBoost; image preprocessing is fitted on training records only."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import cdf_transform

FEATURE_SETS = {
    "clinical": ("clinical",),
    "clinical_qc": ("clinical", "qc"),
    "clinical_phase": ("clinical", "phase"),
    "fusion": ("clinical", "image"),
    "fusion_qc": ("clinical", "qc", "image"),
    "fusion_qc_phase": ("clinical", "qc", "phase", "image"),
}


@dataclass(frozen=True)
class Spec:
    name: str
    feature_set: str
    mode: str
    depth: int
    l2: float
    lr: float
    iterations: int
    random_strength: float
    bagging_temperature: float
    failure_weight: float = 4.0


def specs(config):
    defaults = [
        [2, 24.0, 0.035, 480, 1.5, 1.0],
        [3, 16.0, 0.030, 560, 1.2, 1.0],
        [3, 32.0, 0.025, 650, 1.8, 1.5],
    ]
    out = []
    for fs in config.get("feature_sets", list(FEATURE_SETS)):
        if fs not in FEATURE_SETS:
            raise ValueError(f"Unknown feature set {fs}")
        for i, values in enumerate(config.get("model_configs", defaults)):
            for mode in ("direct", "failure_inv"):
                out.append(Spec(f"{fs}_config{i}_{mode}", fs, mode, *values))
    return out


def ensemble_defs(components):
    return {
        "reference_no_femi": [s.name for s in components if not s.feature_set.startswith("fusion")],
        "fusion": [s.name for s in components if s.feature_set.startswith("fusion")],
        "direct": [s.name for s in components if s.mode == "direct"],
        "failure": [s.name for s in components if s.mode == "failure_inv"],
        "fusion_qc_phase": [s.name for s in components if s.feature_set == "fusion_qc_phase"],
    }


def add_pca(train, other, image_cols, dim):
    if len(train) < 2:
        raise ValueError("PCA requires at least two training records")
    # Constant zero imputation is used only for columns entirely missing in train.
    # keep_empty_features fixes the output schema across transforms.
    pipe = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        PCA(
            n_components=min(dim, len(image_cols), len(train) - 1),
            svd_solver="full",
            random_state=0,
        ),
    )
    tr = pipe.fit_transform(train[image_cols])
    va = pipe.transform(other[image_cols])
    cols = [f"image_pca_{i:03d}" for i in range(tr.shape[1])]
    a, b = train.copy(), other.copy()
    a[cols], b[cols] = tr.astype(np.float32), va.astype(np.float32)
    return a, b, cols


def feature_list(spec, manifest, pca_cols):
    cols = []
    for group in FEATURE_SETS[spec.feature_set]:
        cols.extend(pca_cols if group == "image" else manifest[group])
    if not cols:
        raise ValueError(f"No input features for {spec.name}")
    return cols


def sanitize(df, columns, categorical=None):
    x = df[columns].copy()
    if categorical is None:
        categorical = [
            c
            for c in x
            if pd.api.types.is_object_dtype(x[c])
            or isinstance(x[c].dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(x[c])
            or pd.api.types.is_string_dtype(x[c])
        ]
    for c in x:
        if c in categorical:
            x[c] = x[c].astype(object).where(x[c].notna(), "missing").astype(str)
        else:
            x[c] = pd.to_numeric(x[c], errors="raise").astype(float)
            if np.isinf(x[c].dropna().to_numpy()).any():
                raise ValueError(f"Infinite numeric feature: {c}")
    return x, categorical


def params(spec, seed, threads, early=True, wait=70, iterations=None):
    p = dict(
        loss_function="Logloss",
        eval_metric="AUC",
        iterations=iterations or spec.iterations,
        depth=spec.depth,
        learning_rate=spec.lr,
        l2_leaf_reg=spec.l2,
        random_seed=seed,
        auto_class_weights="Balanced",
        bootstrap_type="Bayesian",
        bagging_temperature=spec.bagging_temperature,
        random_strength=spec.random_strength,
        task_type="CPU",
        thread_count=threads,
        allow_writing_files=False,
        logging_level="Silent",
        use_best_model=early,
    )
    if early:
        p.update(od_type="Iter", od_wait=wait)
    return p


def targets_and_weight(y, spec):
    y = np.asarray(y, dtype=int)
    if spec.mode == "failure_inv":
        target = 1 - y
        return target, np.where(target == 1, spec.failure_weight, 1.0)
    return y, None


def pool(df, columns, target=None, weight=None, cats=None):
    x, cats = sanitize(df, columns, cats)
    return Pool(x, label=target, weight=weight, cat_features=cats), cats


def select_iterations(train, dev, columns, task, spec, seed, threads, wait=70):
    target, weight = targets_and_weight(train[task], spec)
    tr_pool, cats = pool(train, columns, target, weight)
    dy, _ = targets_and_weight(dev[task], spec)
    dv_pool, _ = pool(dev, columns, dy, cats=cats)
    model = CatBoostClassifier(**params(spec, seed, threads, early=True, wait=wait))
    model.fit(tr_pool, eval_set=dv_pool, verbose=False)
    return max(1, model.get_best_iteration() + 1)


def fit_fixed(train, test, columns, task, spec, seed, threads, iterations):
    target, weight = targets_and_weight(train[task], spec)
    tr_pool, cats = pool(train, columns, target, weight)
    te_pool, _ = pool(test, columns, cats=cats)
    model = CatBoostClassifier(**params(spec, seed, threads, early=False, iterations=iterations))
    model.fit(tr_pool, verbose=False)
    trp, tep = model.predict_proba(tr_pool)[:, 1], model.predict_proba(te_pool)[:, 1]
    if spec.mode == "failure_inv":
        trp, tep = 1 - trp, 1 - tep
    return cdf_transform(trp, tep)
