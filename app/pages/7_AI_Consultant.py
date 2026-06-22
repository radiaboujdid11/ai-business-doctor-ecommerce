import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from utils import callout, inject_css, page_header

from src.consultant.context import load_context
from src.consultant.qa import ask

st.set_page_config(page_title="AI Consultant", layout="wide")
inject_css()
page_header(
    "AI Business Consultant",
    "Rule-based answers grounded in the Phase 1-8 outputs — no LLM, no hallucination risk (Phase 9).",
)

callout(
    "Every number below traces back to a saved file in <code>data/processed/</code>. The "
    "consultant checks the actual data before answering rather than agreeing with a question's "
    "premise — ask it 'why are sales decreasing' and it will tell you they're not, if that's what "
    "the data shows."
)


@st.cache_resource(show_spinner="Loading business context...")
def _get_context():
    return load_context()


ctx = _get_context()

CANONICAL_QUESTIONS = [
    "Why are sales decreasing?",
    "Which customers should we target?",
    "What products should we promote?",
    "Which sellers perform best?",
]

cols = st.columns(len(CANONICAL_QUESTIONS))
clicked = None
for col, q in zip(cols, CANONICAL_QUESTIONS):
    with col:
        if st.button(q, use_container_width=True):
            clicked = q

question = st.text_input("Or ask your own question:", value=clicked or "")

if question:
    answer = ask(question, ctx)
    st.subheader(answer["headline"])
    for detail in answer["details"]:
        st.markdown(f"- {detail}")
    if answer["recommendation"]:
        callout(f"<b>Recommendation:</b> {answer['recommendation']}")
else:
    st.info("Click a question above, or type your own, to get a grounded answer.")
