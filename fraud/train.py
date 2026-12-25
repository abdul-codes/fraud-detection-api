"""Train candidate models, pick a review threshold on validation, report on test.

Run:
    uv run python -m fraud.train --data data/creditcard.csv --artifacts artifacts
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud.data import DEFAULT_DATA_PATH, load_raw, time_split
from fraud.evaluation import (
    DEFAULT_REVIEW_COST,
    baselines,
    classification_metrics,
    cost_summary,
    ranking_metrics,
    select_threshold,
)
from fraud.features import FEATURE_COLUMNS, feature_frame
from fraud.scoring import FraudScorer

MODEL_VERSION = "0.1.0"
RANDOM_STATE = 42
SENSITIVITY_REVIEW_COSTS = [1.0, 2.0, 5.0, 10.0, 20.0]


def _split_summary(part: pd.DataFrame) -> dict[str, Any]:
    return {
        "rows": int(len(part)),
        "frauds": int(part["Class"].sum()),
        "fraud_rate": round(float(part["Class"].mean()), 6),
        "time_start_seconds": float(part["Time"].min()),
        "time_end_seconds": float(part["Time"].max()),
    }


def _build_candidates() -> dict[str, Any]:
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000),
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=False,
            random_state=RANDOM_STATE,
        ),
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def make_examples(test: pd.DataFrame, scores: np.ndarray, threshold: float) -> list[dict[str, Any]]:
    """Pick held-out demo transactions covering caught, missed and cleared cases."""
    frame = test.loc[:, ["Time", "Amount", "Class", *FEATURE_COLUMNS[:28]]].copy()
    frame["score"] = scores
    fraud = frame[frame["Class"] == 1].sort_values("score", ascending=False)
    legit = frame[frame["Class"] == 0].sort_values("score", ascending=False)
    chosen: list[tuple[pd.Series, str, str]] = []

    if len(fraud):
        chosen.append((fraud.iloc[0], "Fraud, caught", "fraud"))
        median_fraud = fraud.iloc[len(fraud) // 2]
        chosen.append((median_fraud, "Fraud, caught", "fraud"))
        missed = fraud[fraud["score"] < threshold]
        if len(missed):
            chosen.append((missed.iloc[0], "Fraud, missed", "fraud"))
    if len(legit):
        flagged = legit[legit["score"] >= threshold]
        if len(flagged):
            chosen.append((flagged.iloc[0], "Legitimate, flagged for review", "legit"))
        chosen.append((legit.iloc[len(legit) // 2], "Legitimate, cleared", "legit"))

    examples: list[dict[str, Any]] = []
    for index, (row, tag, actual) in enumerate(chosen, start=1):
        examples.append(
            {
                "id": f"example-{index}",
                "tag": tag,
                "actual_label": actual,
                "time_seconds": round(float(row["Time"]), 2),
                "amount": round(float(row["Amount"]), 2),
                "v": [round(float(row[column]), 6) for column in FEATURE_COLUMNS[:28]],
            }
        )
    return examples


def train(
    data_path: Path = DEFAULT_DATA_PATH,
    artifacts_dir: Path = Path("artifacts"),
    review_cost: float = DEFAULT_REVIEW_COST,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
) -> dict[str, Any]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    df = load_raw(data_path)
    train_df, validation_df, test_df = time_split(df, train_fraction, validation_fraction)

    x_train, y_train = feature_frame(train_df), train_df["Class"].to_numpy()
    x_validation = feature_frame(validation_df)
    y_validation = validation_df["Class"].to_numpy()
    amounts_validation = validation_df["Amount"].to_numpy()
    x_test = feature_frame(test_df)
    y_test = test_df["Class"].to_numpy()
    amounts_test = test_df["Amount"].to_numpy()

    candidates = _build_candidates()
    fitted: dict[str, Any] = {}
    comparison: dict[str, Any] = {}
    validation_scores: dict[str, np.ndarray] = {}
    for name, model in candidates.items():
        model.fit(x_train, y_train)
        scores = model.predict_proba(x_validation)[:, 1]
        fitted[name] = model
        validation_scores[name] = scores
        comparison[name] = {
            "validation": ranking_metrics(y_validation, scores),
        }

    selected_name = max(comparison, key=lambda key: comparison[key]["validation"]["pr_auc"])
    selected_model = fitted[selected_name]
    selected_val_scores = validation_scores[selected_name]

    threshold, validation_best = select_threshold(
        y_validation.tolist(),
        selected_val_scores.tolist(),
        amounts_validation.tolist(),
        review_cost,
    )
    threshold = float(threshold)
    test_scores = selected_model.predict_proba(x_test)[:, 1]
    y_test_list = y_test.tolist()
    test_amounts_list = amounts_test.tolist()
    test_scores_list = test_scores.tolist()

    val_class = classification_metrics(
        y_validation.tolist(), selected_val_scores.tolist(), threshold
    )
    val_cost = cost_summary(
        y_validation.tolist(),
        selected_val_scores.tolist(),
        amounts_validation.tolist(),
        threshold,
        review_cost,
    )
    val_base = baselines(y_validation.tolist(), amounts_validation.tolist(), review_cost)

    test_ranking = ranking_metrics(y_test_list, test_scores_list)
    test_class = classification_metrics(y_test_list, test_scores_list, threshold)
    test_cost = cost_summary(
        y_test_list, test_scores_list, test_amounts_list, threshold, review_cost
    )
    test_base = baselines(y_test_list, test_amounts_list, review_cost)

    sensitivity: list[dict[str, Any]] = []
    for cost in SENSITIVITY_REVIEW_COSTS:
        alt_threshold, alt_best = select_threshold(
            y_validation.tolist(),
            selected_val_scores.tolist(),
            amounts_validation.tolist(),
            cost,
        )
        test_at_alt = cost_summary(
            y_test_list, test_scores_list, test_amounts_list, alt_threshold, cost
        )
        sensitivity.append(
            {
                "review_cost": cost,
                "threshold": round(float(alt_threshold), 6),
                "validation_false_positives": int(alt_best["false_positives"]),
                "validation_true_positives": int(alt_best["true_positives"]),
                "test_flagged": int(test_at_alt["flagged"]),
                "test_flag_rate": round(float(test_at_alt["flag_rate"]), 6),
                "test_cost": round(float(test_at_alt["cost"]), 2),
            }
        )

    generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    scorer = FraudScorer(
        model=selected_model,
        threshold=threshold,
        model_name=selected_name,
        feature_columns=list(FEATURE_COLUMNS),
        trained_at=generated_at,
    )
    artifact = {
        "model": scorer.model,
        "threshold": scorer.threshold,
        "model_name": scorer.model_name,
        "feature_columns": scorer.feature_columns,
        "trained_at": scorer.trained_at,
    }
    joblib.dump(artifact, artifacts_dir / "model.joblib", compress=3)

    metrics: dict[str, Any] = {
        "generated_at": generated_at,
        "model_version": MODEL_VERSION,
        "dataset": {
            "name": "ULB Credit Card Fraud Detection",
            "source": "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv",
            "rows": int(len(df)),
            "frauds": int(df["Class"].sum()),
            "fraud_rate": round(float(df["Class"].mean()), 6),
            "description": (
                "284,807 European card transactions over two days. "
                "Features V1 to V28 are anonymised PCA components."
            ),
        },
        "split": {
            "method": (
                "Chronological split. The model trains on the earliest 60%, the threshold "
                "is chosen on the next 20%, and final metrics are reported on the most "
                "recent 20%."
            ),
            "train": _split_summary(train_df),
            "validation": _split_summary(validation_df),
            "test": _split_summary(test_df),
        },
        "features": {
            "model_inputs": list(FEATURE_COLUMNS),
            "engineered": {
                "log_amount": "log1p(Amount), clipped at zero",
                "hour_sin_cos": (
                    "sin and cos of (Time modulo 86,400 seconds) to encode the within-day "
                    "cycle. Raw Time is not a model input."
                ),
            },
        },
        "model_comparison": comparison,
        "selected_model": selected_name,
        "review_cost": float(review_cost),
        "decision_threshold": threshold,
        "decision_rule": "Review when risk_score >= threshold, otherwise approve.",
        "validation_metrics": {
            "classification": val_class,
            "cost": val_cost,
            "baselines": val_base,
            "threshold_search": validation_best,
        },
        "test_metrics": {
            "ranking": test_ranking,
            "classification": test_class,
            "cost": test_cost,
            "baselines": test_base,
            "cost_saved_vs_no_model": round(test_base["no_model_cost"] - test_cost["cost"], 2),
        },
        "review_cost_sensitivity_on_validation": sensitivity,
        "limitations": [
            (
                "V1 to V28 are anonymised PCA features, so the model cannot produce "
                "human-readable reason codes from them."
            ),
            "The test period contains a small number of frauds, so metrics have wide uncertainty.",
            "Scores are model outputs ranked for review and are not calibrated probabilities.",
            (
                "Review cost is an assumption, not a real finance figure. Change it and "
                "rerun training to move the threshold."
            ),
            (
                "This is a benchmark dataset, not a production fraud system. It has no "
                "device, merchant, velocity or chargeback features."
            ),
        ],
    }
    metrics = cast(dict[str, Any], _json_safe(metrics))
    (artifacts_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    examples = make_examples(test_df, test_scores, threshold)
    (artifacts_dir / "examples.json").write_text(
        json.dumps(examples, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Selected model: {selected_name}")
    print(f"Threshold: {threshold:.6f} (review cost {review_cost:.2f})")
    print(f"Validation PR-AUC: {comparison[selected_name]['validation']['pr_auc']:.4f}")
    print(
        f"Test PR-AUC: {test_ranking['pr_auc']:.4f} | ROC-AUC: {test_ranking['roc_auc']:.4f} | "
        f"precision: {test_class['precision']:.3f} | recall: {test_class['recall']:.3f}"
    )
    print(
        f"Test flagged: {test_class['flagged']} of {len(test_df)} "
        f"({test_class['flag_rate']:.3%}) | "
        f"cost: {test_cost['cost']:.2f} vs no model: {test_base['no_model_cost']:.2f} | "
        f"saved: {metrics['test_metrics']['cost_saved_vs_no_model']:.2f}"
    )
    print(f"Artifacts written to {artifacts_dir}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the fraud scoring model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--review-cost", type=float, default=DEFAULT_REVIEW_COST)
    args = parser.parse_args()
    if args.review_cost < 0:
        raise SystemExit("--review-cost must be non-negative")
    train(data_path=args.data, artifacts_dir=args.artifacts, review_cost=args.review_cost)


if __name__ == "__main__":
    main()
