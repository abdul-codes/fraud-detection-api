"""Load the trained artifact and score transactions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import joblib
import numpy as np

from fraud.features import FEATURE_COLUMNS, frame_from_transactions

Decision = Literal["approve", "review"]
DECISION_REVIEW: Final[Decision] = "review"
DECISION_APPROVE: Final[Decision] = "approve"


@dataclass(frozen=True)
class FraudScorer:
    """A fitted model plus the review threshold and feature order."""

    model: Any
    threshold: float
    model_name: str
    feature_columns: list[str]
    trained_at: str

    def score_many(
        self, times: list[float], amounts: list[float], vectors: list[list[float]]
    ) -> list[float]:
        if not (len(times) == len(amounts) == len(vectors)):
            raise ValueError("times, amounts and vectors must have equal length")
        if not times:
            return []
        frame = frame_from_transactions(times, amounts, vectors)
        probabilities = self.model.predict_proba(frame[FEATURE_COLUMNS])[:, 1]
        return [float(value) for value in np.asarray(probabilities, dtype=float)]

    def decide(self, score: float) -> Decision:
        return DECISION_REVIEW if score >= self.threshold else DECISION_APPROVE


def load_scorer(path: Path) -> FraudScorer:
    """Read a joblib artifact written by fraud.train."""
    artifact: dict[str, Any] = joblib.load(path)
    required = {"model", "threshold", "model_name", "feature_columns", "trained_at"}
    missing = required - set(artifact)
    if missing:
        raise ValueError(f"Model artifact is missing keys: {sorted(missing)}")
    if list(artifact["feature_columns"]) != FEATURE_COLUMNS:
        raise ValueError("Model artifact feature order does not match the current code")
    return FraudScorer(
        model=artifact["model"],
        threshold=float(artifact["threshold"]),
        model_name=str(artifact["model_name"]),
        feature_columns=list(artifact["feature_columns"]),
        trained_at=str(artifact["trained_at"]),
    )
