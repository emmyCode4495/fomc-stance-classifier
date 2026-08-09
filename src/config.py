"""
config.py

Configuration for the FOMC Hawkish/Dovish/Neutral stance classifier.

Data source: Shah, Paturi & Chava (2023), "Trillion Dollar Words: A New
Financial Dataset, Task & Market Analysis", ACL 2023.
https://aclanthology.org/2023.acl-long.368
Dataset licensed CC BY-NC 4.0 (non-commercial) -- see THIRD_PARTY_DATA_LICENSE.md.

The "combine" split pools sentences from FOMC meeting minutes, press
conference transcripts, and speeches. We use the authors' seed-5768
train/test split, which is one of three seeds they released.
"""

LABEL_NAMES = {
    0: "dovish",
    1: "hawkish",
    2: "neutral",
}

RAW_TRAIN_PATH = "data/raw/train_raw.xlsx"
RAW_TEST_PATH = "data/raw/test_raw.xlsx"

PROCESSED_TRAIN_PATH = "data/processed/train.csv"
PROCESSED_TEST_PATH = "data/processed/test.csv"

RANDOM_SEED = 5768  # matches the original authors' released split
