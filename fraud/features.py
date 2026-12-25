"""Feature engineering shared by training, batch scoring and the API."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.data import V_COLUMNS

FEATURE_COLUMNS = [*V_COLUMNS, "log_amount", "hour_sin", "hour_cos"]
SECONDS_PER_DAY = 86_400.0


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic, leakage-free features derived from Time and Amount.

    Time is seconds since the first transaction in the dataset. Raw Time is
    dropped from the model because it would not exist in production; its
    within-day cycle is kept as sin/cos features instead.
    """
    out = df.copy()
    out["log_amount"] = np.log1p(out["Amount"].clip(lower=0))
    angle = 2.0 * np.pi * (out["Time"] % SECONDS_PER_DAY) / SECONDS_PER_DAY
    out["hour_sin"] = np.sin(angle)
    out["hour_cos"] = np.cos(angle)
    return out


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model input matrix in a fixed column order."""
    engineered = add_features(df)
    return engineered[FEATURE_COLUMNS].astype(float)


def frame_from_transactions(
    times: list[float], amounts: list[float], vectors: list[list[float]]
) -> pd.DataFrame:
    """Build a feature frame from API-level transaction fields."""
    data: dict[str, list[float]] = {
        "Time": [float(value) for value in times],
        "Amount": [float(value) for value in amounts],
    }
    matrix = np.asarray(vectors, dtype=float)
    for index, column in enumerate(V_COLUMNS):
        data[column] = matrix[:, index].tolist()
    return feature_frame(pd.DataFrame(data))
