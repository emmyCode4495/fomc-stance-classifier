"""
data_prep.py

Loads the raw train/test xlsx files (data/raw/) and produces clean,
labeled CSVs (data/processed/) with a human-readable label column
alongside the numeric one.

Usage:
    python src/data_prep.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import (LABEL_NAMES, PROCESSED_TEST_PATH, PROCESSED_TRAIN_PATH,
                     RAW_TEST_PATH, RAW_TRAIN_PATH)


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    df = df.rename(columns={"label": "label_id"})
    df["label"] = df["label_id"].map(LABEL_NAMES)
    df["sentence"] = df["sentence"].str.strip()
    df = df.dropna(subset=["sentence", "label"])
    df = df[df["sentence"].str.len() > 0].reset_index(drop=True)
    return df[["index", "year", "sentence", "label_id", "label"]]


def main():
    Path("data/processed").mkdir(parents=True, exist_ok=True)

    train_df = load_and_clean(RAW_TRAIN_PATH)
    test_df = load_and_clean(RAW_TEST_PATH)

    train_df.to_csv(PROCESSED_TRAIN_PATH, index=False)
    test_df.to_csv(PROCESSED_TEST_PATH, index=False)

    print(f"Train: {len(train_df)} sentences -> {PROCESSED_TRAIN_PATH}")
    print(train_df["label"].value_counts())
    print(f"\nTest: {len(test_df)} sentences -> {PROCESSED_TEST_PATH}")
    print(test_df["label"].value_counts())


if __name__ == "__main__":
    main()
