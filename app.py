"""
STREAMLIT WEB APP — Extractive Text Summarizer
Run with:  streamlit run app.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "data"))

import streamlit as st
from summarizer  import ExtractiveSummarizer
from evaluator   import SummaryEvaluator
from sample_texts import SAMPLE_TEXTS

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Extractive Text Summarizer",
    page_icon="📄",
    layout="wide",
)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("📄 Extractive Text Summarizer")
st.markdown(
    "An NLP-powered system that identifies and extracts the most important sentences from any text."
)
st.markdown("---")

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    method = st.selectbox(
        "Ranking Algorithm",
        options=["weighted", "textrank"],
        help="**Weighted**: Linear combination of TF-IDF, word frequency, position, and title overlap.\n\n"
             "**TextRank**: Graph-based ranking inspired by PageRank.",
    )

    ratio = st.slider(
        "Summary Ratio",
        min_value=0.1,
        max_value=0.9,
        value=0.3,
        step=0.05,
        help="Fraction of sentences to include in the summary.",
    )

    title_input = st.text_input(
        "Document Title (optional)",
        placeholder="e.g. Climate Change",
        help="Boosts sentences that contain title keywords.",
    )

    st.markdown("---")
    st.subheader("📋 Load Sample")
    sample_key = st.selectbox("Choose a sample text", ["(none)"] + list(SAMPLE_TEXTS.keys()))

# ── Main Input ────────────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📝 Input Text")

    # Pre-fill from sample
    default_text = ""
    default_ref   = ""
    if sample_key != "(none)":
        sample = SAMPLE_TEXTS[sample_key]
        default_text  = sample["text"]
        default_ref   = sample["reference"]
        if not title_input:
            title_input = sample["title"]

    input_text = st.text_area(
        "Paste your text here:",
        value=default_text,
        height=350,
        placeholder="Enter or paste a long document to summarize...",
    )

    reference_text = st.text_area(
        "Reference Summary (for ROUGE evaluation — optional):",
        value=default_ref,
        height=100,
        placeholder="Paste a human-written reference summary to compute ROUGE scores...",
    )

    run = st.button("✨ Summarize", type="primary", use_container_width=True)

# ── Output ────────────────────────────────────────────────────────────────────
with col2:
    st.subheader("📊 Summary & Analysis")

    if run:
        if not input_text.strip():
            st.warning("Please enter some text to summarize.")
        else:
            with st.spinner("Analyzing text..."):
                summarizer = ExtractiveSummarizer(
                    method=method,
                    ratio=ratio,
                    title=title_input,
                )
                result = summarizer.summarize(input_text)

            # ── Summary ──
            st.success("Summary generated!")
            st.markdown("**📌 Extractive Summary:**")
            st.info(result["summary"])

            # ── Stats ──
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Sentences",   len(result["sentences"]))
            m2.metric("Selected Sentences", result["k"])
            m3.metric("Compression Ratio",  f"{result['compression_ratio']:.1%}")

            # ── Sentence scores ──
            st.markdown("**📈 Sentence Scores:**")
            import pandas as pd
            score_data = []
            for i, (sent, score) in enumerate(
                zip(result["sentences"], result["sentence_scores"])
            ):
                score_data.append({
                    "#": i,
                    "Selected": "✅" if i in result["selected_indices"] else "",
                    "Score": round(score, 4),
                    "Sentence": sent[:120] + ("..." if len(sent) > 120 else ""),
                })
            df = pd.DataFrame(score_data).set_index("#")
            st.dataframe(df, use_container_width=True)

            # ── ROUGE ──
            if reference_text.strip():
                st.markdown("**🎯 ROUGE Evaluation:**")
                evaluator = SummaryEvaluator()
                scores = evaluator.evaluate(result["summary"], reference_text.strip())

                rouge_data = [
                    {
                        "Metric": m.upper(),
                        "Precision": s["precision"],
                        "Recall":    s["recall"],
                        "F1 Score":  s["f1"],
                    }
                    for m, s in scores.items()
                ]
                st.dataframe(pd.DataFrame(rouge_data).set_index("Metric"), use_container_width=True)
    else:
        st.markdown(
            """
            #### How it works:
            1. **Preprocess** — Clean text, split into sentences, remove stopwords
            2. **Feature Extraction** — TF-IDF vectors, word frequency, position, title overlap
            3. **Sentence Ranking** — Score sentences using Weighted or TextRank algorithm
            4. **Summary Generation** — Select top-K sentences and preserve original order
            5. **Evaluation** — Compute ROUGE scores against a reference summary

            👈 Paste your text and click **Summarize** to get started.
            """
        )
