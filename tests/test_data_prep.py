"""
tests for data_prep.py -- validated against a small synthetic sample
mirroring the real xlsx schema, so tests don't depend on the (larger)
raw data files being present.

Run with: pytest tests/
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import LABEL_NAMES  # noqa: E402
import data_prep  # noqa: E402


@pytest.fixture
def sample_xlsx(tmp_path):
    df = pd.DataFrame({
        "index": [1, 2, 3, 4],
        "sentence": [
            "  Inflation pressures remain elevated.  ",
            "The Committee decided to lower the target range.",
            "",  # should be dropped
            "Economic data were mixed this quarter.",
        ],
        "year": [2022, 2020, 2021, 2019],
        "label": [1, 0, 2, 2],
    })
    path = tmp_path / "sample.xlsx"
    df.to_excel(path, index=False)
    return str(path)


def test_load_and_clean_maps_labels_correctly(sample_xlsx):
    df = data_prep.load_and_clean(sample_xlsx)
    assert set(df["label"]) <= set(LABEL_NAMES.values())
    hawkish_row = df[df["label_id"] == 1].iloc[0]
    assert hawkish_row["label"] == "hawkish"


def test_load_and_clean_strips_whitespace(sample_xlsx):
    df = data_prep.load_and_clean(sample_xlsx)
    assert not df["sentence"].str.startswith(" ").any()
    assert not df["sentence"].str.endswith(" ").any()


def test_load_and_clean_drops_empty_sentences(sample_xlsx):
    df = data_prep.load_and_clean(sample_xlsx)
    assert (df["sentence"].str.len() > 0).all()
    assert len(df) == 3  # the empty-string row should be dropped
