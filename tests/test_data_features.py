from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fraud.data import REQUIRED_COLUMNS, time_split
from fraud.features import FEATURE_COLUMNS, add_features, feature_frame, frame_from_transactions


def make_frame(rows: int = 10) -> pd.DataFrame:
    data: dict[str, object] = {"Time": [float(i * 1000) for i in range(rows)]}
    for index in range(1, 29):
        data[f"V{index}"] = [float(index) + i / 100 for i in range(rows)]
    data["Amount"] = [float(i * 10) for i in range(rows)]
    data["Class"] = [1 if i == rows - 1 else 0 for i in range(rows)]
    return pd.DataFrame(data)


def test_raw_frame_has_required_columns() -> None:
    df = make_frame()
    assert [column for column in REQUIRED_COLUMNS if column not in df.columns] == []


def test_add_features_is_deterministic_and_handles_zero() -> None:
    df = make_frame(3)
    out = add_features(df)
    assert list(out["log_amount"]) == pytest.approx([0.0, math.log1p(10.0), math.log1p(20.0)])
    assert list(out["hour_sin"])[0] == pytest.approx(0.0)
    assert list(out["hour_cos"])[0] == pytest.approx(1.0)
    assert list(out["hour_sin"])[1] == pytest.approx(math.sin(2 * math.pi * 1000 / 86400))
    assert list(out["hour_cos"])[1] == pytest.approx(math.cos(2 * math.pi * 1000 / 86400))


def test_feature_frame_column_order_and_dtype() -> None:
    frame = feature_frame(make_frame(4))
    assert list(frame.columns) == FEATURE_COLUMNS
    assert frame.shape == (4, len(FEATURE_COLUMNS))
    assert all(dtype.kind == "f" for dtype in frame.dtypes)


def test_frame_from_transactions_builds_expected_features() -> None:
    vectors = [[float(i) for i in range(1, 29)], [2.0] * 28]
    frame = frame_from_transactions([0.0, 43200.0], [10.0, 0.0], vectors)
    assert frame.shape == (2, len(FEATURE_COLUMNS))
    assert frame.loc[1, "log_amount"] == pytest.approx(0.0)
    assert frame.loc[1, "hour_sin"] == pytest.approx(0.0, abs=1e-12)
    assert frame.loc[1, "hour_cos"] == pytest.approx(-1.0)
    assert frame.loc[0, "V1"] == pytest.approx(1.0)
    assert frame.loc[0, "V28"] == pytest.approx(28.0)


def test_time_split_keeps_chronological_order_and_boundaries() -> None:
    df = make_frame(10)
    train, validation, test = time_split(df, 0.6, 0.2)
    assert len(train) == 6
    assert len(validation) == 2
    assert len(test) == 2
    assert train["Time"].max() < validation["Time"].min()
    assert validation["Time"].max() < test["Time"].min()
    assert set(train.index) | set(validation.index) | set(test.index) == set(range(10))


def test_time_split_sorts_before_splitting() -> None:
    df = make_frame(10).sample(frac=1.0, random_state=3)
    train, validation, test = time_split(df, 0.6, 0.2)
    assert train["Time"].max() < validation["Time"].min()
    assert validation["Time"].max() < test["Time"].min()
    combined = np.concatenate(
        [train["Time"].to_numpy(), validation["Time"].to_numpy(), test["Time"].to_numpy()]
    )
    assert np.array_equal(combined, make_frame(10)["Time"].to_numpy())


def test_time_split_rejects_bad_fractions() -> None:
    df = make_frame(10)
    with pytest.raises(ValueError):
        time_split(df, 0.9, 0.2)
    with pytest.raises(ValueError):
        time_split(df, 0.0, 0.2)
