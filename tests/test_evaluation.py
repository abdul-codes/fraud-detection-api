from __future__ import annotations

import pytest

from fraud.evaluation import (
    baselines,
    classification_metrics,
    cost_summary,
    ranking_metrics,
    select_threshold,
)


def test_ranking_metrics_perfect_separation() -> None:
    metrics = ranking_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)


def test_ranking_metrics_rejects_single_class() -> None:
    with pytest.raises(ValueError):
        ranking_metrics([0, 0, 0], [0.2, 0.3, 0.4])


def test_classification_metrics_counts() -> None:
    metrics = classification_metrics([0, 0, 1, 1, 1], [0.1, 0.7, 0.8, 0.4, 0.9], 0.5)
    assert metrics["true_positives"] == 2
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["true_negatives"] == 1
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["flagged"] == 3


def test_select_threshold_minimises_cost() -> None:
    y = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]
    amounts = [10.0, 10.0, 100.0, 100.0]
    threshold, best = select_threshold(y, scores, amounts, review_cost=5.0)
    assert threshold == pytest.approx(0.8)
    assert best["cost"] == pytest.approx(10.0)
    assert best["true_positives"] == 2
    assert best["false_positives"] == 0


def test_select_threshold_handles_review_cost_zero() -> None:
    threshold, best = select_threshold([0, 1], [0.1, 0.9], [10.0, 100.0], review_cost=0.0)
    assert threshold == pytest.approx(0.9)
    assert best["cost"] == pytest.approx(0.0)


def test_select_threshold_handles_equal_scores() -> None:
    threshold, best = select_threshold(
        [0, 1, 0], [0.5, 0.5, 0.5], [10.0, 100.0, 10.0], review_cost=5.0
    )
    assert threshold == pytest.approx(0.5)
    assert best["true_positives"] == 1
    assert best["false_positives"] == 2


def test_cost_summary_and_baselines() -> None:
    y = [0, 0, 1, 1]
    scores = [0.1, 0.9, 0.8, 0.2]
    amounts = [10.0, 20.0, 100.0, 50.0]
    cost = cost_summary(y, scores, amounts, 0.5, 5.0)
    assert cost["caught_fraud_amount"] == pytest.approx(100.0)
    assert cost["missed_fraud_amount"] == pytest.approx(50.0)
    assert cost["flagged"] == 2
    assert cost["cost"] == pytest.approx(60.0)
    base = baselines(y, amounts, 5.0)
    assert base["no_model_cost"] == pytest.approx(150.0)
    assert base["review_all_cost"] == pytest.approx(20.0)
