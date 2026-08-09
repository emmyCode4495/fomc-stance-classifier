"""
predict.py

Shared inference logic used by both the CLI and the dashboard. Loads
whichever trained model(s) are actually present on disk -- the baseline
is required, the fine-tuned transformer is optional (falls back
gracefully if you haven't run bert_finetune.py yet).

CLI usage:
    python src/predict.py "The Committee decided to raise the target range."
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib

from config import LABEL_NAMES

BASELINE_PATH = "models/baseline_tfidf_logreg.joblib"
BERT_PATH = "models/bert_finetuned"


def baseline_available() -> bool:
    return Path(BASELINE_PATH).exists()


def bert_available() -> bool:
    return Path(BERT_PATH).exists() and any(Path(BERT_PATH).iterdir())


def load_baseline():
    return joblib.load(BASELINE_PATH)


def predict_baseline(pipeline, sentence: str) -> dict:
    proba = pipeline.predict_proba([sentence])[0]
    classes = pipeline.classes_
    scores = dict(zip(classes, proba))
    label = max(scores, key=scores.get)
    return {"label": label, "scores": scores}


_bert_pipeline = None


def load_bert():
    """Lazy import -- transformers/torch are only required if you've
    actually fine-tuned the model (see requirements-nlp.txt)."""
    global _bert_pipeline
    if _bert_pipeline is None:
        from transformers import pipeline as hf_pipeline
        _bert_pipeline = hf_pipeline(
            "text-classification", model=BERT_PATH, tokenizer=BERT_PATH,
            top_k=None,
        )
    return _bert_pipeline


def predict_bert(sentence: str) -> dict:
    clf = load_bert()
    results = clf(sentence)[0]  # list of {"label": ..., "score": ...}
    scores = {r["label"]: r["score"] for r in results}
    label = max(scores, key=scores.get)
    return {"label": label, "scores": scores}


def main():
    if len(sys.argv) < 2:
        print('Usage: python src/predict.py "some FOMC-style sentence"')
        return
    sentence = " ".join(sys.argv[1:])

    if baseline_available():
        pipeline = load_baseline()
        result = predict_baseline(pipeline, sentence)
        print(f"\n[Baseline TF-IDF+LogReg] {result['label'].upper()}")
        for label, score in sorted(result["scores"].items(), key=lambda x: -x[1]):
            print(f"  {label:10s} {score:.3f}")
    else:
        print("Baseline model not found - run src/baseline_model.py first.")

    if bert_available():
        result = predict_bert(sentence)
        print(f"\n[Fine-tuned transformer] {result['label'].upper()}")
        for label, score in sorted(result["scores"].items(), key=lambda x: -x[1]):
            print(f"  {label:10s} {score:.3f}")
    else:
        print("\n(Fine-tuned transformer not found - run src/bert_finetune.py "
              "to enable this comparison.)")


if __name__ == "__main__":
    main()
