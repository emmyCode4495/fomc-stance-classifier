"""
dashboard.py

Streamlit dashboard for the FOMC Hawkish/Dovish/Neutral classifier.
Paste in a sentence (or pick an example), see the baseline model's
prediction, and the fine-tuned transformer's prediction alongside it
once you've run bert_finetune.py.

Run locally:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from predict import (baseline_available, bert_available, load_baseline,  # noqa: E402
                      predict_baseline, predict_bert)

st.set_page_config(page_title="FOMC Stance Classifier", layout="centered")

EXAMPLES = {
    "Hawkish example": (
        "The Committee decided to raise the target range for the federal "
        "funds rate, citing persistent inflationary pressures and a tight "
        "labor market."
    ),
    "Dovish example": (
        "The Committee agreed to lower the target range, citing softening "
        "labor market conditions, subdued price pressures, and downside "
        "risks to the outlook."
    ),
    "Neutral example": (
        "The Committee will continue to monitor incoming data and "
        "assess the implications for the economic outlook."
    ),
}


@st.cache_resource
def get_baseline():
    return load_baseline()


def show_scores(scores: dict, title: str):
    df = pd.DataFrame(
        sorted(scores.items(), key=lambda x: -x[1]), columns=["label", "score"]
    ).set_index("label")
    st.write(f"**{title}**")
    st.bar_chart(df)


def main():
    st.title("FOMC Hawkish / Dovish / Neutral Classifier")
    st.caption(
        "Classifies Federal Reserve communication as hawkish, dovish, or "
        "neutral. Baseline: TF-IDF + Logistic Regression, trained on "
        "1,903 hand-labeled sentences from FOMC minutes, press conferences, "
        "and speeches (Shah, Paturi & Chava, ACL 2023)."
    )

    if not baseline_available():
        st.error(
            "No baseline model found. Run `python src/baseline_model.py` first."
        )
        return

    example_choice = st.selectbox(
        "Try an example, or write your own below:", ["(write your own)"] + list(EXAMPLES.keys())
    )
    default_text = EXAMPLES.get(example_choice, "")

    with st.form(key="classify_form"):
        sentence = st.text_area("FOMC-style sentence:", value=default_text, height=100)
        submitted = st.form_submit_button("Analyze")

    if not submitted:
        st.info("Enter a sentence above and click **Analyze** (or press Enter "
                 "while the text box is focused) to classify it.")
        return

    if not sentence.strip():
        st.warning("Please enter a sentence before analyzing.")
        return

    with st.spinner("Analyzing sentence..."):
        pipeline = get_baseline()
        baseline_result = predict_baseline(pipeline, sentence)

        has_bert = bert_available()
        bert_result = predict_bert(sentence) if has_bert else None

    if has_bert:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader(f"Baseline: {baseline_result['label'].upper()}")
            show_scores(baseline_result["scores"], "TF-IDF + LogReg")
        with col2:
            st.subheader(f"Transformer: {bert_result['label'].upper()}")
            show_scores(bert_result["scores"], "Fine-tuned DistilBERT")

        if baseline_result["label"] != bert_result["label"]:
            st.warning(
                f"Models disagree: baseline says **{baseline_result['label']}**, "
                f"transformer says **{bert_result['label']}**. Worth a closer look "
                "at which one's reasoning holds up."
            )
    else:
        st.subheader(f"Prediction: {baseline_result['label'].upper()}")
        show_scores(baseline_result["scores"], "Baseline (TF-IDF + LogReg)")
        st.info(
            "Run `python src/bert_finetune.py` to enable a side-by-side "
            "comparison with the fine-tuned transformer."
        )

    comparison_path = Path("reports/model_comparison.csv")
    if comparison_path.exists():
        with st.expander("Model comparison (held-out test set)"):
            st.dataframe(pd.read_csv(comparison_path), use_container_width=True)


if __name__ == "__main__":
    main()
