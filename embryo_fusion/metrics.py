"""CDF scores are ranks, not calibrated event probabilities."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def cdf_transform(train_prob, valid_prob):
    train_prob = np.asarray(train_prob, dtype=float)
    valid_prob = np.asarray(valid_prob, dtype=float)
    if (
        train_prob.size == 0
        or not np.isfinite(train_prob).all()
        or not np.isfinite(valid_prob).all()
    ):
        raise ValueError("CDF requires nonempty finite training scores and finite test scores")
    return np.searchsorted(np.sort(train_prob), valid_prob, side="right") / train_prob.size


def metric_block(y, score):
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    if len(y) == 0 or len(y) != len(score) or not np.isfinite(score).all():
        raise ValueError("Invalid predictions")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Nonbinary outcome")
    pred = score >= 0.5
    return {
        "n": len(y),
        "pos": int(y.sum()),
        "auroc": float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
        "auprc": float(average_precision_score(y, score)) if y.sum() > 0 else None,
        "precision_score_at_0_5": float(precision_score(y, pred, zero_division=0)),
        "recall_score_at_0_5": float(recall_score(y, pred, zero_division=0)),
        "accuracy_score_at_0_5": float(accuracy_score(y, pred)),
    }
