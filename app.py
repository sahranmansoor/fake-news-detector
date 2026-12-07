"""Streamlit UI — run with: uv run streamlit run app.py"""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from fake_news_detector.explain import explain

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "fake_news_pipeline.joblib"
META_PATH = ROOT / "models" / "metadata.json"

SAMPLE_FAKE = (
    "SHOCKING: Insiders reveal the government has been secretly replacing the "
    "currency overnight while the mainstream media stays silent. A whistleblower "
    "says every bank branch received confidential orders and ordinary citizens "
    "will lose everything by Monday. Share this before it is deleted!"
)
SAMPLE_REAL = (
    "The Senate voted on Thursday to approve a bipartisan infrastructure package "
    "after weeks of negotiations, sending the legislation to the House. Officials "
    "said the measure allocates funding for roads, bridges and broadband, and "
    "negotiators from both parties described the compromise as a framework for "
    "further talks on spending later this year."
)

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_meta() -> dict:
    return json.loads(META_PATH.read_text()) if META_PATH.exists() else {}


if not MODEL_PATH.exists():
    st.error("No trained model found. Run: `uv run python -m fake_news_detector.train`")
    st.stop()

pipe, meta = load_model(), load_meta()

with st.sidebar:
    st.header("📰 Fake News Detector")
    st.caption("TF-IDF + " + meta.get("best_model", "classifier"))
    if meta:
        m = meta["metrics"][meta["best_model"]]
        st.metric("Test accuracy", f"{m['accuracy']:.2%}")
        st.metric("Macro F1", f"{m['f1_macro']:.2%}")
        st.caption(f"{meta['n_train']:,} train / {meta['n_test']:,} test articles")
    st.divider()
    st.markdown("**How it works**\n1. NLTK cleaning\n2. TF-IDF (1–2 grams)\n"
                "3. Linear classifier → probability\n4. Word-level evidence")
    st.warning("Trained on a 2015–2018 Kaggle dataset. A demo, not a fact-checker.")

st.title("Is this article fake or real?")


def _set_sample(txt: str) -> None:
    st.session_state["article"] = txt


c1, c2, _ = st.columns([1, 1, 4])
c1.button("Load fake example", on_click=_set_sample, args=(SAMPLE_FAKE,))
c2.button("Load real example", on_click=_set_sample, args=(SAMPLE_REAL,))

text = st.text_area("Paste the article (title + body works best)", key="article", height=260)

if st.button("Classify", type="primary"):
    if len(text.split()) < 5:
        st.warning("Please paste at least a sentence or two.")
        st.stop()
    try:
        with st.spinner("Analyzing..."):
            res = explain(pipe, text, top_k=8)
    except ValueError as e:
        st.warning(str(e))
        st.stop()

    p_real, p_fake = res["probabilities"]
    if res["prediction"] == 1:
        st.error(f"### 🚨 Prediction: FAKE ({p_fake:.1%} confidence)")
    else:
        st.success(f"### ✅ Prediction: REAL ({p_real:.1%} confidence)")

    m1, m2 = st.columns(2)
    m1.metric("P(FAKE)", f"{p_fake:.1%}")
    m2.metric("P(REAL)", f"{p_real:.1%}")
    st.progress(p_fake, text="Fake probability")

    st.subheader("Why? Top word evidence")
    st.caption("Red bars push toward FAKE, green toward REAL (TF-IDF weight × coefficient).")
    rows = [{"term": t, "contribution": w, "pushes": "FAKE"} for t, w in res["fake_evidence"]]
    rows += [{"term": t, "contribution": w, "pushes": "REAL"} for t, w in res["real_evidence"]]
    chart = (
        alt.Chart(pd.DataFrame(rows)).mark_bar()
        .encode(
            x=alt.X("contribution:Q", title="← REAL | FAKE →"),
            y=alt.Y("term:N", sort=alt.SortField(field="contribution", order="descending"), title=None),
            color=alt.Color("pushes:N",
                            scale=alt.Scale(domain=["FAKE", "REAL"], range=["#e5484d", "#30a46c"]),
                            legend=None),
            tooltip=["term", alt.Tooltip("contribution:Q", format=".3f"), "pushes"],
        )
        .properties(height=430)
    )
    st.altair_chart(chart, use_container_width=True)

    with st.expander("Cleaned text fed to the model"):
        st.code(res["cleaned"][:4000] or "(empty)")
