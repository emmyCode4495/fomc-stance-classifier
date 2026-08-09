"""
disagreement_analysis.py

When the baseline and the fine-tuned transformer disagree, which one is
actually right more often? Eyeballing individual examples doesn't answer
this reliably -- this script checks every disagreement on the labeled
test set against ground truth, systematically.

Requires models/bert_finetuned/ to exist (run bert_finetune.py first).
Inference-only, so it's fast even on CPU.

Usage:
    python src/disagreement_analysis.py
"""

from __future__ import annotations

import joblib
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import PROCESSED_TEST_PATH

BASELINE_PATH = "models/baseline_tfidf_logreg.joblib"
BERT_PATH = "models/bert_finetuned"


def predict_bert_batch(sentences: list[str]) -> list[str]:
    tokenizer = AutoTokenizer.from_pretrained(BERT_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_PATH)
    model.eval()
    encodings = tokenizer(sentences, truncation=True, padding=True, max_length=128,
                           return_tensors="pt")
    with torch.no_grad():
        logits = model(**encodings).logits
    pred_ids = torch.argmax(logits, dim=1).tolist()
    return [model.config.id2label[i] for i in pred_ids]


def main():
    test_df = pd.read_csv(PROCESSED_TEST_PATH)

    baseline_pipeline = joblib.load(BASELINE_PATH)
    test_df["baseline_pred"] = baseline_pipeline.predict(test_df["sentence"])
    test_df["bert_pred"] = predict_bert_batch(test_df["sentence"].tolist())

    agree = test_df["baseline_pred"] == test_df["bert_pred"]
    disagreement = test_df[~agree].copy()

    print(f"Agreement: {agree.sum()}/{len(test_df)} ({agree.mean():.1%})")
    print(f"Disagreement: {len(disagreement)}/{len(test_df)} ({(~agree).mean():.1%})\n")

    disagreement["baseline_correct"] = disagreement["baseline_pred"] == disagreement["label"]
    disagreement["bert_correct"] = disagreement["bert_pred"] == disagreement["label"]
    disagreement["neither_correct"] = ~disagreement["baseline_correct"] & ~disagreement["bert_correct"]

    n = len(disagreement)
    print("When the two models disagree, who's actually right (vs. ground truth)?")
    print(f"  Baseline correct:    {disagreement['baseline_correct'].sum():3d} / {n} "
          f"({disagreement['baseline_correct'].mean():.1%})")
    print(f"  Transformer correct: {disagreement['bert_correct'].sum():3d} / {n} "
          f"({disagreement['bert_correct'].mean():.1%})")
    print(f"  Neither correct:     {disagreement['neither_correct'].sum():3d} / {n} "
          f"({disagreement['neither_correct'].mean():.1%})")

    # Break down disagreement outcomes by true class -- e.g. is the
    # transformer specifically more trustworthy on neutral disagreements?
    print("\nBy true label:")
    breakdown = disagreement.groupby("label")[["baseline_correct", "bert_correct"]].mean().round(3)
    print(breakdown.to_string())

    disagreement[["sentence", "label", "baseline_pred", "bert_pred",
                  "baseline_correct", "bert_correct"]].to_csv(
        "reports/disagreement_cases.csv", index=False
    )
    print("\nSaved full disagreement case list -> reports/disagreement_cases.csv")


if __name__ == "__main__":
    main()
