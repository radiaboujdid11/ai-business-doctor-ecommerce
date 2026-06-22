import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from utils import callout, get_processed, inject_css, kpi_row, page_header

st.set_page_config(page_title="AI Business Doctor", page_icon=None, layout="wide")
inject_css()

page_header(
    "AI Business Doctor for E-Commerce",
    "Diagnoses business health and prescribes actions, built on the Olist Brazilian E-Commerce dataset.",
)

fact = get_processed("fact_order_items")
dim_customer = get_processed("dim_customer")

total_revenue = fact["payment_value_share"].sum()
total_orders = fact["order_id"].nunique()
total_customers = dim_customer["customer_sk"].nunique()
repeat_rate = (dim_customer["total_orders"] > 1).mean() * 100

kpi_row(
    [
        ("Total Revenue", f"R$ {total_revenue:,.0f}", None),
        ("Total Orders", f"{total_orders:,}", None),
        ("Total Customers", f"{total_customers:,}", None),
        ("Repeat Purchase Rate", f"{repeat_rate:.1f}%", None),
    ]
)

st.write("")
callout(
    "This dataset is structurally a <b>low-repeat-frequency marketplace</b>: 96.9% of customers "
    "place exactly one order. Every page in this app is built around that reality rather than "
    "assuming subscription-style repeat behavior — see each page's notes for specifics."
)

st.subheader("Pages")
st.markdown(
    """
- **Executive Dashboard** — revenue/order/customer/product/seller trends at a glance
- **Customer Segmentation** — RFM segments and KMeans clusters, with recommended actions
- **CLV Prediction** — customer lifetime value model, evaluated honestly against a naive baseline
- **Churn Prediction** — return-likelihood model, risk tiers, and who to target for win-back
- **Product Opportunities** — category growth/share matrix (Stars, Cash Cows, Question Marks, Dogs)
- **Revenue Forecasting** — 7/30/90-day forecasts compared across 3 models
- **AI Consultant** — ask the 4 core business questions, answered from real project outputs
    """
)

st.caption(
    "Use the sidebar to navigate. Every chart and number here is computed by the `src/` modules "
    "documented phase-by-phase in `docs/` — the app contains no business logic of its own."
)
