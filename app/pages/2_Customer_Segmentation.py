import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import plotly.express as px
import streamlit as st
from utils import callout, get_parquet, inject_css, kpi_row, page_header

from src.features.rfm import SEGMENT_ACTIONS

st.set_page_config(page_title="Customer Segmentation", layout="wide")
inject_css()
page_header(
    "Customer Segmentation",
    "RFM-based segments and a KMeans clustering cross-check (Phase 4).",
)

segments = get_parquet("data/processed/dim_customer_segments.parquet")

callout(
    "Frequency is scored with fixed bins (1 / 2 / 3+ orders), not quintiles — 96.9% of customers "
    "have exactly 1 order, so there aren't 5 distinct values to split evenly. See Phase 4 docs."
)

summary = (
    segments.groupby("segment")
    .agg(customers=("customer_sk", "count"), revenue=("monetary", "sum"), avg_recency=("recency_days", "mean"))
    .sort_values("revenue", ascending=False)
)
summary["pct_customers"] = summary["customers"] / summary["customers"].sum() * 100

kpi_row(
    [
        ("Total Customers", f"{len(segments):,}", None),
        ("Repeat Buyers (2+ orders)", f"{(segments['frequency'] > 1).sum():,}", None),
        ("Champions", f"{(segments['segment'] == 'Champions').sum():,}", None),
        ("At Risk", f"{(segments['segment'] == 'At Risk').sum():,}", None),
    ]
)

col1, col2 = st.columns([2, 1])
with col1:
    st.subheader("Segment Sizes & Revenue")
    fig = px.bar(
        summary.reset_index(), x="segment", y="revenue", color="segment",
        template="plotly_white", title="Revenue by Segment",
    )
    st.plotly_chart(fig, use_container_width=True)
with col2:
    st.subheader("Customer Mix")
    fig2 = px.pie(summary.reset_index(), names="segment", values="customers", template="plotly_white")
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Recommended Actions by Segment")
selected_segment = st.selectbox("Choose a segment", summary.index.tolist())
st.markdown(f"**{selected_segment}** ({int(summary.loc[selected_segment, 'customers']):,} customers, "
            f"R$ {summary.loc[selected_segment, 'revenue']:,.0f} revenue)")
callout(SEGMENT_ACTIONS.get(selected_segment, "No specific action defined for this segment."))

st.subheader("Recency vs. Monetary by Segment (sampled)")
sample = segments.sample(min(8000, len(segments)), random_state=42)
fig3 = px.scatter(
    sample, x="recency_days", y="monetary", color="segment", log_y=True, opacity=0.5,
    template="plotly_white",
)
st.plotly_chart(fig3, use_container_width=True)

with st.expander("KMeans cluster cross-check (k=5)"):
    st.write(
        "Silhouette score peaks at k=2 (0.71) — it just rediscovers 'ordered once vs. twice', "
        "confirming Frequency is the dominant signal but too coarse to act on. k=5 (used for the "
        "`cluster` column below) separates one-time buyers by spend tier instead."
    )
    cluster_profile = (
        segments.groupby("cluster")
        .agg(customers=("customer_sk", "count"), avg_recency=("recency_days", "mean"),
             avg_frequency=("frequency", "mean"), avg_monetary=("monetary", "mean"))
        .sort_values("avg_monetary", ascending=False)
    )
    st.dataframe(cluster_profile, use_container_width=True)
