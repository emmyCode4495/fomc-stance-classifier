"""
baseline_model.py

Baseline hawkish/dovish/neutral classifier: TF-IDF features + multinomial
Logistic Regression. This is the benchmark the transformer fine-tune
(bert_finetune.py) needs to beat to justify the extra complexity --
exactly the honest baseline-vs-fancy-model comparison worth including
in any ML portfolio project.

Usage:
    python src/baseline_model.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                              f1_score)
from sklearn.pipeline import Pipeline

from config import (LABEL_NAMES, PROCESSED_TEST_PATH, PROCESSED_TRAIN_PATH,
                     RANDOM_SEED)

FIGURES_DIR = Path("reports/figures")
MODELS_DIR = Path("models")
LABEL_ORDER = ["dovish", "neutral", "hawkish"]


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            max_iter=2000, class_weight="balanced", C=1.0, random_state=RANDOM_SEED,
        )),
    ])


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_TRAIN_PATH)
    test_df = pd.read_csv(PROCESSED_TEST_PATH)

    pipeline = build_pipeline()
    pipeline.fit(train_df["sentence"], train_df["label"])

    y_pred = pipeline.predict(test_df["sentence"])
    y_true = test_df["label"]

    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"Macro F1: {macro_f1:.3f}\n")
    print(classification_report(y_true, y_pred, labels=LABEL_ORDER))

    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=LABEL_ORDER, cmap="Blues", normalize="true",
    )
    plt.title(f"Baseline (TF-IDF + LogReg) - Macro F1: {macro_f1:.3f}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "baseline_confusion_matrix.png", dpi=150)
    plt.close()

    # Most predictive features per class, for interpretability
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    feature_names = tfidf.get_feature_names_out()
    top_features = {}
    for i, label in enumerate(clf.classes_):
        top_idx = clf.coef_[i].argsort()[::-1][:12]
        top_features[label] = [feature_names[j] for j in top_idx]
    print("Top features per class:")
    for label, feats in top_features.items():
        print(f"  {label}: {', '.join(feats)}")

    joblib.dump(pipeline, MODELS_DIR / "baseline_tfidf_logreg.joblib")
    print(f"\nSaved -> {MODELS_DIR}/baseline_tfidf_logreg.joblib")

    pd.DataFrame({"model": ["baseline_tfidf_logreg"], "macro_f1": [macro_f1]}).to_csv(
        "reports/model_comparison.csv", index=False
    )


if __name__ == "__main__":
    main()
