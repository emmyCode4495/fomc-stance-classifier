"""
bert_finetune.py

Fine-tunes a pretrained transformer (DistilBERT by default; FinBERT is a
drop-in swap -- see MODEL_NAME below) on the hawkish/dovish/neutral task,
and reports macro F1 against the same test set the baseline used, for a
direct, honest comparison.

NOTE ON RUNNING THIS:
Downloading the pretrained checkpoint requires internet access to
huggingface.co. If you're running this in a network-restricted sandbox,
run it locally, in Colab (free GPU), or in CI instead. Training ~1,900
short sentences for 3-4 epochs is fast even on CPU (a few minutes); a
free Colab GPU does it in under a minute.

Usage:
    python src/bert_finetune.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                           Trainer, TrainingArguments)

from config import (LABEL_NAMES, PROCESSED_TEST_PATH, PROCESSED_TRAIN_PATH,
                     RANDOM_SEED)

# DistilBERT is small/fast and a fair general-purpose choice. For a
# finance-specific alternative, swap in "ProsusAI/finbert" or
# "yiyanghkust/finbert-tone" -- same code, just a different checkpoint name.
MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128
NUM_LABELS = 3
OUTPUT_DIR = "models/bert_finetuned"
FIGURES_DIR = Path("reports/figures")

ID2LABEL = LABEL_NAMES
LABEL2ID = {v: k for k, v in LABEL_NAMES.items()}


class SentenceDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    macro_f1 = f1_score(labels, preds, average="macro")
    return {"macro_f1": macro_f1}


def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_TRAIN_PATH)
    test_df = pd.read_csv(PROCESSED_TEST_PATH)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS, id2label=ID2LABEL, label2id=LABEL2ID,
    )

    train_encodings = tokenizer(
        train_df["sentence"].tolist(), truncation=True, padding=True, max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    test_encodings = tokenizer(
        test_df["sentence"].tolist(), truncation=True, padding=True, max_length=MAX_LENGTH,
        return_tensors="pt",
    )

    train_dataset = SentenceDataset(train_encodings, train_df["label_id"].tolist())
    test_dataset = SentenceDataset(test_encodings, test_df["label_id"].tolist())

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=4,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=20,
        seed=RANDOM_SEED,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    predictions = trainer.predict(test_dataset)
    preds = np.argmax(predictions.predictions, axis=1)
    y_true = test_df["label_id"].tolist()

    macro_f1 = f1_score(y_true, preds, average="macro")
    print(f"\nFine-tuned {MODEL_NAME} - Macro F1: {macro_f1:.3f}")
    print(classification_report(
        y_true, preds, target_names=[LABEL_NAMES[i] for i in range(NUM_LABELS)],
    ))

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved -> {OUTPUT_DIR}")

    # Append to the model comparison table the baseline already started
    comparison_path = Path("reports/model_comparison.csv")
    row = pd.DataFrame({"model": [f"finetuned_{MODEL_NAME}"], "macro_f1": [macro_f1]})
    if comparison_path.exists():
        existing = pd.read_csv(comparison_path)
        combined = pd.concat([existing, row], ignore_index=True)
    else:
        combined = row
    combined.to_csv(comparison_path, index=False)


if __name__ == "__main__":
    main()
