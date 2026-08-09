# FOMC Hawkish/Dovish Stance Classification

An NLP project classifying Federal Reserve (FOMC) communications -- meeting
minutes, press conference transcripts, and speeches -- as **hawkish**,
**dovish**, or **neutral**, using a real, peer-reviewed annotated dataset.

This is a deliberate technical complement to a prior project (macroeconomic
vulnerability forecasting across Sub-Saharan Africa): that project was
tabular ML + network science; this one is NLP + transformer fine-tuning,
on the same broad theme of monetary policy and macro-financial systems.

## Data

Sentences from FOMC meeting minutes (1996-2022), press conferences
(2011-2022), and speeches, manually annotated hawkish/dovish/neutral by
finance-domain experts, from:

> Shah, A., Paturi, S., & Chava, S. (2023). *Trillion Dollar Words: A New
> Financial Dataset, Task & Market Analysis.* ACL 2023.
> https://aclanthology.org/2023.acl-long.368

Dataset released by the original authors under CC BY-NC 4.0 (non-commercial)
-- see `THIRD_PARTY_DATA_LICENSE.md`. We use their "combine" split (pooling
all three document types), seed 5768: **1,903 training sentences, 476 test
sentences**.

## Project status

- [x] Phase 1 -- Data prep, EDA, baseline model
- [ ] Phase 2 -- Transformer fine-tuning (DistilBERT/FinBERT)
- [ ] Phase 3 -- Dashboard + report

## Headline results so far

**Baseline (TF-IDF + Logistic Regression): 60% accuracy, 0.584 macro F1**
on the held-out test set (vs. a 33% random-guess floor for 3 balanced
classes). The model's most predictive features are exactly what monetary
economics would predict:

- **Hawkish:** inflation, tightening, pressures, rising, higher
- **Dovish:** accommodative, subdued, weaker, unemployment, lower
- **Neutral:** procedural language -- projections, outlook, data, changes

Most confusion is between neutral and the directional classes (sensible --
hedged language genuinely sits near that boundary), not between dovish and
hawkish directly, which would be the sign of a genuinely broken model.

This baseline is the number the transformer fine-tune (Phase 2) needs to
beat to justify its extra complexity.

## Running the pipeline

```bash
pip install -r requirements.txt

python src/data_prep.py       # clean CSVs -> data/processed/
python src/eda.py             # figures -> reports/figures/
python src/baseline_model.py  # TF-IDF + LogReg baseline
```

`tests/test_data_prep.py` validates the cleaning logic against a small
synthetic sample (no dependency on the full raw files):

```bash
pytest tests/ -v
```

### Fine-tuning the transformer (needs internet access)

```bash
python src/bert_finetune.py
```

This downloads a pretrained checkpoint from Hugging Face
(`distilbert-base-uncased` by default; swap in `ProsusAI/finbert` for a
finance-specific alternative -- same code, different `MODEL_NAME`). Run
this locally or in Google Colab (free GPU) if you're in a network-restricted
environment -- training ~1,900 short sentences for 4 epochs takes a few
minutes on CPU, under a minute on a free Colab GPU.

## Repository structure

```
fomc-stance-classifier/
├── data/
│   ├── raw/              Original labeled xlsx files (train/test)
│   └── processed/        Clean CSVs
├── src/
│   ├── config.py          Paths, label mapping
│   ├── data_prep.py       Raw xlsx -> clean CSV
│   ├── eda.py              Label balance, sentence length, distinctive words
│   ├── baseline_model.py   TF-IDF + Logistic Regression
│   └── bert_finetune.py    Transformer fine-tuning (Phase 2)
├── app/                    Dashboard (Phase 3)
├── models/                  Saved models
├── reports/                  Figures, model comparison table
├── tests/                    Unit tests (no network required)
├── THIRD_PARTY_DATA_LICENSE.md  Original dataset's CC BY-NC 4.0 license
└── requirements.txt
```

## Author

Enya Emmanuel Pius -- Applied/Computational Mathematics, University of Calabar.
