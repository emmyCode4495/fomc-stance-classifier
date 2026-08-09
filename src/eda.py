"""
eda.py

Exploratory analysis of the FOMC stance dataset: label balance, sentence
length by class, coverage by year, and the words most distinctive of
each class (simple log-odds, not a model).

Usage:
    python src/eda.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer

from config import PROCESSED_TEST_PATH, PROCESSED_TRAIN_PATH

sns.set_theme(style="whitegrid")
FIGURES_DIR = Path("reports/figures")


def plot_label_distribution(train_df, test_df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, df, title in zip(axes, [train_df, test_df], ["Train", "Test"]):
        order = ["dovish", "neutral", "hawkish"]
        counts = df["label"].value_counts().reindex(order)
        ax.bar(order, counts.values, color=["#4C72B0", "#999999", "#C44E52"])
        ax.set_title(f"{title} label distribution (n={len(df)})")
        for i, v in enumerate(counts.values):
            ax.text(i, v + 5, str(v), ha="center")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "label_distribution.png", dpi=150)
    plt.close()


def plot_sentence_length(train_df):
    train_df = train_df.copy()
    train_df["n_words"] = train_df["sentence"].str.split().str.len()
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=train_df, x="label", y="n_words", order=["dovish", "neutral", "hawkish"])
    plt.title("Sentence length by class (training set)")
    plt.ylabel("Word count")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "sentence_length_by_class.png", dpi=150)
    plt.close()


def plot_year_coverage(train_df, test_df):
    combined = pd.concat([train_df.assign(split="train"), test_df.assign(split="test")])
    plt.figure(figsize=(11, 4))
    sns.histplot(data=combined, x="year", hue="split", multiple="stack", bins=30)
    plt.title("Sentence coverage by year")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "year_coverage.png", dpi=150)
    plt.close()


def most_distinctive_words(train_df, label: str, top_n: int = 15) -> pd.DataFrame:
    """Simple log-odds-ish ranking: word frequency in this class vs. all others,
    restricted to words appearing at least 5 times overall so rare noise doesn't dominate."""
    vec = CountVectorizer(stop_words="english", min_df=5)
    X = vec.fit_transform(train_df["sentence"])
    vocab = vec.get_feature_names_out()

    is_class = (train_df["label"] == label).values
    class_counts = X[is_class].sum(axis=0).A1
    other_counts = X[~is_class].sum(axis=0).A1

    class_freq = class_counts / max(is_class.sum(), 1)
    other_freq = other_counts / max((~is_class).sum(), 1)
    score = class_freq - other_freq

    top_idx = score.argsort()[::-1][:top_n]
    return pd.DataFrame({"word": vocab[top_idx], "score": score[top_idx]})


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(PROCESSED_TRAIN_PATH)
    test_df = pd.read_csv(PROCESSED_TEST_PATH)

    plot_label_distribution(train_df, test_df)
    plot_sentence_length(train_df)
    plot_year_coverage(train_df, test_df)

    print("Most distinctive words per class (training set):\n")
    for label in ["hawkish", "dovish", "neutral"]:
        words = most_distinctive_words(train_df, label)
        print(f"{label.upper()}: {', '.join(words['word'].tolist())}\n")

    print(f"Figures saved -> {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
