import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import plotly.express as px
import streamlit as st
from utils import ROOT_DIR, callout, get_parquet, inject_css, kpi_row, page_header

from src.models.churn_model import RISK_ACTIONS

st.set_page_config(page_title="Churn Prediction", layout="wide")
inject_css()
page_header(
    "Churn Prediction",
    "180-day return-likelihood model and risk tiers (Phase 6).",
)

churn = get_parquet("data/processed/churn_predictions.parquet")

callout(
    "Base rate reality check: only 1.15% of all customers return within 180 days — even among "
    "customers who already had 2+ orders, only 4.06% return. Olist is structurally a "
    "low-repeat-frequency marketplace, not a subscription-retention problem.",
    warning=True,
)

tier_counts = churn["risk_tier"].value_counts()
kpi_row(
    [
        ("Customers Scored", f"{len(churn):,}", None),
        ("High Priority", f"{tier_counts.get('High Priority', 0):,}", None),
        ("Medium Priority", f"{tier_counts.get('Medium Priority', 0):,}", None),
        ("Low Priority", f"{tier_counts.get('Low Priority', 0):,}", None),
    ]
)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Risk Tier Distribution")
    fig = px.pie(
        tier_counts.reset_index(), names="risk_tier", values="count", template="plotly_white",
        color="risk_tier",
        color_discrete_map={"High Priority": "#dc2626", "Medium Priority": "#f59e0b", "Low Priority": "#9ca3af"},
    )
    st.plotly_chart(fig, use_container_width=True)
with col2:
    st.subheader("Predicted Return Probability Distribution")
    fig2 = px.histogram(churn, x="predicted_return_probability", nbins=50, template="plotly_white")
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Model vs. a 2-Feature Manual Heuristic")
st.dataframe(
    {
        "Model": ["Manual heuristic (frequency + recency)", "XGBoost (50 trees, depth 2)"],
        "ROC-AUC": [0.611, 0.629],
        "Lift @1%": ["5.19x", "7.42x"],
        "Lift @5%": ["2.95x", "2.80x"],
    },
    hide_index=True, use_container_width=True,
)
st.caption(
    "The model wins overall and dramatically at the very top of the ranking (top 1% — the tier "
    "that matters most for a constrained retention budget)."
)

st.subheader("Recommended Action by Risk Tier")
selected_tier = st.selectbox("Choose a tier", ["High Priority", "Medium Priority", "Low Priority"])
callout(RISK_ACTIONS[selected_tier])

st.image(str(ROOT_DIR / "reports/figures/churn_shap_summary.png"), caption="SHAP feature importance for churn risk")
