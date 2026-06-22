import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import plotly.express as px
import streamlit as st
from utils import ROOT_DIR, callout, get_parquet, inject_css, kpi_row, page_header

st.set_page_config(page_title="CLV Prediction", layout="wide")
inject_css()
page_header(
    "Customer Lifetime Value",
    "365-day CLV from first-order signals (Phase 5) — evaluated honestly against a naive baseline.",
)

clv = get_parquet("data/processed/clv_predictions.parquet")

callout(
    "<b>Headline finding:</b> a naive baseline (predict CLV = first_order_value, i.e. assume no "
    "repeat purchase) <b>beat</b> the XGBoost model on every metric (MAE 6.75 vs 13.17 BRL, "
    "R² 0.939 vs 0.924). Acquisition-time signals carry no detectable information about "
    "repeat-purchase value — see Phase 5 docs for the full diagnostic (a model fit to predict "
    "only the repeat 'bonus' scored R² = -0.013, worse than guessing the mean).",
    warning=True,
)

repeat_rate = (clv["clv_365d"] > clv["first_order_value"] + 0.01).mean() * 100
kpi_row(
    [
        ("Customers Modeled", f"{len(clv):,}", None),
        ("Avg First Order Value", f"R$ {clv['first_order_value'].mean():,.2f}", None),
        ("Avg 365d CLV (actual)", f"R$ {clv['clv_365d'].mean():,.2f}", None),
        ("% With Any Repeat Revenue", f"{repeat_rate:.1f}%", None),
    ]
)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Actual CLV vs. First Order Value")
    sample = clv.sample(min(5000, len(clv)), random_state=42)
    fig = px.scatter(
        sample, x="first_order_value", y="clv_365d", opacity=0.4, template="plotly_white",
        labels={"first_order_value": "First Order Value (BRL)", "clv_365d": "365-day CLV (BRL)"},
    )
    max_val = sample[["first_order_value", "clv_365d"]].max().max()
    fig.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val, line=dict(dash="dash", color="gray"))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Points on the dashed line = no repeat purchase (95.4% of customers).")
with col2:
    st.subheader("Model vs. Naive Baseline (test set)")
    st.dataframe(
        {
            "": ["Naive baseline (= first_order_value)", "XGBoost (300 trees, depth 4)"],
            "MAE (BRL)": [6.75, 13.17],
            "RMSE (BRL)": [55.79, 62.24],
            "R²": [0.939, 0.924],
        },
        hide_index=True, use_container_width=True,
    )
    st.image(
        str(ROOT_DIR / "reports/figures/clv_shap_summary.png"),
        caption="SHAP feature importance — first_order_value dominates at 53.6%",
    )

st.subheader("Business Recommendation")
st.markdown(
    "Don't build a CLV-prediction model for acquisition-time targeting on this data — "
    "`first_order_value` itself is the best free estimate. CLV here is a basket-size problem, not "
    "a loyalty-prediction problem; the real lever is increasing the repeat rate via the Potential "
    "Loyalists segment (see Customer Segmentation page), not cherry-picking high-LTV customers early."
)
