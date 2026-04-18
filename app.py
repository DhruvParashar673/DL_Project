"""
app.py — Streamlit entry point for the Autonomous Code Review Agent.

Run with:
    streamlit run app.py
"""

import streamlit as st
from utils.analyzer import analyze_code

# ── Page configuration ──────────────────────────────────────────────────────
st.set_page_config(page_title="Autonomous Code Review Agent", layout="centered")

# ── Header ──────────────────────────────────────────────────────────────────
st.title("Autonomous Code Review Agent")
st.write(
    "Paste your Python code below and click **Analyze Code** to get "
    "instant feedback and an improved version."
)

# ── Code input ──────────────────────────────────────────────────────────────
code_input = st.text_area(
    label="Your Python code",
    height=250,
    placeholder="Paste your Python code here…",
)

# ── Analyze button ──────────────────────────────────────────────────────────
if st.button("Analyze Code"):
    if not code_input.strip():
        st.warning("Please paste some code before clicking Analyze.")
    else:
        # Show a spinner while the models are running.
        with st.spinner("Analyzing code…"):
            result = analyze_code(code_input)

        # ── Confidence score (dummy) ────────────────────────────────────
        confidence = 0.82
        st.markdown(f"**Confidence Score:** {int(confidence * 100)}%")
        st.progress(confidence)

        # ── Tabbed results ──────────────────────────────────────────────
        tab_issues, tab_code, tab_practices = st.tabs(
            ["Issues", "Improved Code", "Best Practices"]
        )

        with tab_issues:
            for issue in result["issues"]:
                st.markdown(f"- {issue}")

        with tab_code:
            st.code(result["fixed_code"], language="python")

        with tab_practices:
            for practice in result["context"]:
                st.info(practice)
