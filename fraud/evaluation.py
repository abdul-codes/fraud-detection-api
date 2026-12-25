"""Metrics and cost-based threshold selection."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

DEFAULT_REVIEW_COST = 5.0


def _as_arrays(
    y_true: Sequence[int], scores: Sequence[float], amounts: Sequence[float] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    if len(y) != len(s):
        raise ValueError("y_true and scores must have the same length")
    if amounts is None:
        a = np.zeros(len(y), dtype=float)
    else:
        a = np.asarray(amounts, dtype=float)
        if len(a) != len(y):
            raise ValueError("amounts must match y_true")
    return y, s, a


def ranking_metrics(y_true: Sequence[int], scores: Sequence[float]) -> dict[str, float]:
    """Threshold-free ranking metrics."""
    y, s, _ = _as_arrays(y_true, scores)
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError("y_true needs both classes")
    return {
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "brier": float(brier_score_loss(y, s)),
    }


def classification_metrics(
    y_true: Sequence[int], scores: Sequence[float], threshold: float
) -> dict[str, Any]:
    """Confusion counts and rates at a fixed threshold."""
    y, s, _ = _as_arrays(y_true, scores)
    predicted = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predicted, average="binary", zero_division=0
    )
    n = len(y)
    return {
        "threshold": float(threshold),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "flagged": int(predicted.sum()),
        "flag_rate": float(predicted.mean()) if n else 0.0,
    }


def cost_summary(
    y_true: Sequence[int],
    scores: Sequence[float],
    amounts: Sequence[float],
    threshold: float,
    review_cost: float,
) -> dict[str, float]:
    """Expected fraud loss plus review costs at a fixed threshold.

    Cost = amount lost to frauds scored below the threshold
           + review_cost * number of transactions scored at or above it.
    """
    y, s, a = _as_arrays(y_true, scores, amounts)
    flagged = s >= threshold
    missed_fraud = (y == 1) & (~flagged)
    cost = float(a[missed_fraud].sum() + review_cost * flagged.sum())
    total_fraud_amount = float(a[y == 1].sum())
    caught_amount = float(a[(y == 1) & flagged].sum())
    return {
        "cost": cost,
        "missed_fraud_amount": total_fraud_amount - caught_amount,
        "caught_fraud_amount": caught_amount,
        "total_fraud_amount": total_fraud_amount,
        "reviewed": float(flagged.sum()),
        "flagged": float(flagged.sum()),
        "flag_rate": float(flagged.mean()) if len(y) else 0.0,
        "review_cost": float(review_cost),
    }


def select_threshold(
    y_true: Sequence[int],
    scores: Sequence[float],
    amounts: Sequence[float],
    review_cost: float = DEFAULT_REVIEW_COST,
) -> tuple[float, dict[str, float]]:
    """Pick the threshold that minimises expected cost on a validation set.

    Every distinct score is evaluated with predictions score >= threshold.
    Ties are handled by evaluating only the end of each equal-score block.
    """
    y, s, a = _as_arrays(y_true, scores, amounts)
    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted, a_sorted = s[order], y[order], a[order]

    true_pos = np.cumsum(y_sorted)
    false_pos = np.cumsum(1 - y_sorted)
    caught_amount = np.cumsum(a_sorted * y_sorted)
    total_fraud_amount = float(a_sorted[y_sorted == 1].sum())
    missed_amount = total_fraud_amount - caught_amount
    cost = missed_amount + review_cost * (true_pos + false_pos)

    # Keep only the last index of each run of equal scores.
    last_of_block = np.r_[s_sorted[:-1] != s_sorted[1:], True]
    indices = np.flatnonzero(last_of_block)
    best_index = int(indices[np.argmin(cost[indices])])
    best_threshold = float(s_sorted[best_index])
    best = {
        "threshold": best_threshold,
        "cost": float(cost[best_index]),
        "false_positives": int(false_pos[best_index]),
        "true_positives": int(true_pos[best_index]),
        "missed_fraud_amount": float(missed_amount[best_index]),
        "review_cost": float(review_cost),
    }
    return best_threshold, best


def baselines(
    y_true: Sequence[int], amounts: Sequence[float], review_cost: float
) -> dict[str, float]:
    """Reference costs if nobody is reviewed or every transaction is reviewed."""
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(amounts, dtype=float)
    if len(y) != len(a):
        raise ValueError("amounts must match y_true")
    total_fraud_amount = float(a[y == 1].sum())
    return {
        "no_model_cost": total_fraud_amount,
        "review_all_cost": float(review_cost * len(y)),
        "total_fraud_amount": total_fraud_amount,
    }
