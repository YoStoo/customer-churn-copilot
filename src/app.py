"""Streamlit web interface for the Customer Churn Copilot."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

# Allow `streamlit run src/app.py` from the repo root (Streamlit puts src/ on sys.path, not the project root).
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.llm_interface import CustomerChurnCopilot

st.set_page_config(
    page_title="Customer Churn Copilot",
    page_icon="📡",
    layout="wide",
)

st.markdown(
    """
    <style>
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] > div {
        font-size: 1.45rem !important;
        overflow: visible !important;
        text-overflow: clip !important;
        white-space: normal !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

EXAMPLE_QUERIES = {
    "High-risk customer": (
        "Customer has been with us 4 months on a month-to-month fiber optic plan paying $95/mo. "
        "No tech support, no online security, paperless billing, paying by electronic check. "
        "How likely are they to cancel?"
    ),
    "Low-risk loyal customer": (
        "Long-time customer of 54 months on a two-year DSL contract paying $55/mo with online security, "
        "tech support, and automatic credit card payments. Are they at risk of churning?"
    ),
    "Incomplete query (edge case)": "Will Sarah cancel her account next month?",
    "Out-of-scope query (edge case)": "What's the weather forecast in Indianapolis this weekend?",
}


@st.cache_resource
def load_copilot() -> CustomerChurnCopilot:
    return CustomerChurnCopilot()


def load_model_metadata() -> dict:
    meta_path = Path("models/model_metadata.json")
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {}


def main() -> None:
    st.title("📡 Customer Churn Copilot")
    st.caption(
        "Describe a telecom customer in plain English. An LLM parses the attributes, invokes the trained "
        "XGBoost churn model, and explains the risk drivers and caveats."
    )

    meta = load_model_metadata()

    with st.sidebar:
        st.header("Model Info")
        if meta:
            metrics = meta.get("metrics", {})
            st.markdown(f"**Selected Run:** `{meta.get('best_run_name', 'N/A')}`")
            st.markdown(f"**Algorithm:** `{meta.get('model_type', 'N/A')}`")
            st.markdown(
                f"**Test ROC-AUC:** {metrics.get('roc_auc', 0):.4f}  \n"
                f"**Test F1:** {metrics.get('f1', 0):.4f}  \n"
                f"**Test Recall:** {metrics.get('recall', 0):.4f}  \n"
                f"**Test Accuracy:** {metrics.get('accuracy', 0):.4f}"
            )
            st.divider()
            st.markdown("**Dataset:** IBM Telco Customer Churn (7,043 rows)")
        else:
            st.warning("Model metadata not found. Run `python -m src.train` first.")

        st.divider()
        st.subheader("Try an example")
        for label, prompt in EXAMPLE_QUERIES.items():
            if st.button(label, use_container_width=True):
                st.session_state["query_input"] = prompt

    if "query_input" not in st.session_state:
        st.session_state["query_input"] = ""

    query = st.text_area(
        "Describe a customer:",
        key="query_input",
        height=100,
        placeholder="e.g., 4 months on a month-to-month fiber plan paying $95/mo, no tech support, electronic check...",
    )

    analyze_clicked = st.button("Analyze Churn Risk", type="primary")

    if analyze_clicked:
        try:
            copilot = load_copilot()
        except Exception as exc:
            st.error(str(exc))
            return

        with st.spinner("Parsing customer details and running churn model..."):
            result = copilot.ask(query)

        if result.model_invoked and result.churn_probability is not None:
            col1, col2, col3 = st.columns(3)
            col1.metric("Churn Probability", f"{result.churn_probability * 100:.1f}%")
            col2.metric("Risk Tier", result.risk_tier or "N/A")
            col3.metric("Model Used", result.model_name or "best_model")

            st.subheader("Assessment & Retention Context")
            st.markdown(result.message)

            if result.key_drivers:
                with st.expander("Key Risk & Retention Drivers", expanded=True):
                    for driver in result.key_drivers:
                        st.markdown(f"- {driver}")

            with st.expander("Parsed Customer Features & Defaults"):
                st.markdown("**Extracted from your query:**")
                st.json(result.parsed_features)
                if result.defaulted_fields:
                    st.caption(
                        "Optional fields not mentioned (filled with training-set defaults): "
                        + ", ".join(result.defaulted_fields)
                    )
        else:
            if result.intent == "out_of_scope":
                st.info(result.message)
            else:
                st.warning(result.message)


if __name__ == "__main__":
    main()
