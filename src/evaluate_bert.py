"""
evaluate_bert.py

Loads the already-fine-tuned model (models/bert_finetuned/, from
bert_finetune.py) and the baseline (models/baseline_tfidf_logreg.joblib),
runs both on the test set, and produces:
  - a confusion matrix for the transformer
  - a side-by-side per-class F1 comparison chart

Inference-only -- no retraining, so this is fast even on CPU.

Usage:
    python src/evaluate_bert.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import LABEL_NAMES, PROCESSED_TEST_PATH

FIGURES_DIR = Path("reports/figures")
BERT_PATH = "models/bert_finetuned"
BASELINE_PATH = "models/baseline_tfidf_logreg.joblib"
LABEL_ORDER = ["dovish", "neutral", "hawkish"]


def predict_bert_batch(test_df: pd.DataFrame) -> list[str]:
    tokenizer = AutoTokenizer.from_pretrained(BERT_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_PATH)
    model.eval()

    encodings = tokenizer(
        test_df["sentence"].tolist(), truncation=True, padding=True,
        max_length=128, return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**encodings).logits
    pred_ids = torch.argmax(logits, dim=1).tolist()
    return [model.config.id2label[i] for i in pred_ids]


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    test_df = pd.read_csv(PROCESSED_TEST_PATH)
    y_true = test_df["label"].tolist()

    bert_preds = predict_bert_batch(test_df)
    bert_macro_f1 = f1_score(y_true, bert_preds, average="macro")
    print(f"Transformer macro F1: {bert_macro_f1:.3f}")
    print(classification_report(y_true, bert_preds, labels=LABEL_ORDER))

    ConfusionMatrixDisplay.from_predictions(
        y_true, bert_preds, labels=LABEL_ORDER, cmap="Greens", normalize="true",
    )
    plt.title(f"Fine-tuned DistilBERT - Macro F1: {bert_macro_f1:.3f}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "bert_confusion_matrix.png", dpi=150)
    plt.close()

    baseline_pipeline = joblib.load(BASELINE_PATH)
    baseline_preds = baseline_pipeline.predict(test_df["sentence"])

    comparison_rows = []
    for label in LABEL_ORDER:
        y_true_bin = [1 if y == label else 0 for y in y_true]
        base_bin = [1 if y == label else 0 for y in baseline_preds]
        bert_bin = [1 if y == label else 0 for y in bert_preds]
        comparison_rows.append({
            "class": label,
            "baseline_f1": f1_score(y_true_bin, base_bin),
            "transformer_f1": f1_score(y_true_bin, bert_bin),
        })
    comp_df = pd.DataFrame(comparison_rows)
    print("\nPer-class F1 comparison:")
    print(comp_df.to_string(index=False))

    x = np.arange(len(LABEL_ORDER))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, comp_df["baseline_f1"], width, label="Baseline (TF-IDF+LogReg)",
           color="#4C72B0")
    ax.bar(x + width / 2, comp_df["transformer_f1"], width, label="Fine-tuned DistilBERT",
           color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels(LABEL_ORDER)
    ax.set_ylabel("F1 score")
    ax.set_title("Per-class F1: baseline vs. fine-tuned transformer")
    ax.legend()
    for i, row in comp_df.iterrows():
        ax.text(i - width / 2, row["baseline_f1"] + 0.01, f"{row['baseline_f1']:.2f}", ha="center")
        ax.text(i + width / 2, row["transformer_f1"] + 0.01, f"{row['transformer_f1']:.2f}", ha="center")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison_per_class.png", dpi=150)
    plt.close()

    comp_df.to_csv("reports/per_class_comparison.csv", index=False)
    print(f"\nSaved -> {FIGURES_DIR}/bert_confusion_matrix.png")
    print(f"Saved -> {FIGURES_DIR}/model_comparison_per_class.png")
    print("Saved -> reports/per_class_comparison.csv")


if __name__ == "__main__":
    main()
