"""Load the public ULB credit-card fraud dataset and split it by time."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import pandas as pd

DATASET_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
)
DEFAULT_DATA_PATH = Path("data/creditcard.csv")

V_COLUMNS = [f"V{i}" for i in range(1, 29)]
REQUIRED_COLUMNS = ["Time", *V_COLUMNS, "Amount", "Class"]


def download_dataset(destination: Path = DEFAULT_DATA_PATH) -> Path:
    """Download the CSV if it is missing and return its path."""
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset to {destination} ...")
    urllib.request.urlretrieve(DATASET_URL, destination)
    return destination


def load_raw(path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Read and validate the raw dataset."""
    if not path.exists():
        download_dataset(path)
    df = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df["Class"].isin([0, 1]).all() is False:
        raise ValueError("Class must contain only 0 and 1")
    return df


def time_split(
    df: pd.DataFrame,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the time-ordered data into train, validation and test periods.

    No row is shuffled. The model is trained on the earliest period, the
    threshold is chosen on the next period and the final metrics are reported
    on the most recent period.
    """
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 < validation_fraction < 1 - train_fraction:
        raise ValueError("train_fraction + validation_fraction must be below 1")

    ordered = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_fraction)
    validation_end = int(n * (train_fraction + validation_fraction))
    train = ordered.iloc[:train_end].copy()
    validation = ordered.iloc[train_end:validation_end].copy()
    test = ordered.iloc[validation_end:].copy()
    return train, validation, test


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the fraud dataset.")
    parser.add_argument("--destination", type=Path, default=DEFAULT_DATA_PATH)
    args = parser.parse_args()
    path = download_dataset(args.destination)
    df = load_raw(path)
    print(f"Rows: {len(df):,}")
    print(f"Fraud: {int(df['Class'].sum()):,} ({df['Class'].mean():.4%})")
    print(f"Saved at: {path}")


if __name__ == "__main__":
    main()
