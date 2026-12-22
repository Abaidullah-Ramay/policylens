"""Streamlit entry point: ``uv run streamlit run src/policylens/ui/app.py``.

The UI is a client of the HTTP API (POLICYLENS_API_BASE_URL); it holds no pipeline state.
"""

from __future__ import annotations

import streamlit as st

from policylens.ui import ask, documents, evaluation

st.set_page_config(page_title="PolicyLens", page_icon=":material/policy:", layout="wide")

with st.sidebar:
    st.markdown("### PolicyLens")
    st.caption(
        "Version-aware, citation-checked answers over the fictional Corvella Systems policy "
        "corpus. Synthetic data only."
    )

page = st.navigation(
    [
        st.Page(ask.render, title="Ask", icon=":material/question_answer:", default=True),
        st.Page(
            documents.render, title="Documents", icon=":material/description:", url_path="documents"
        ),
        st.Page(
            evaluation.render,
            title="Evaluation",
            icon=":material/query_stats:",
            url_path="evaluation",
        ),
    ]
)
page.run()
