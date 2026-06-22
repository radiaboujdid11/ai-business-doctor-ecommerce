import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from utils import callout, get_processed, get_raw_customers, get_raw_orders, inject_css, kpi_row, page_header

from src.analysis import eda
from src.viz import plots

st.set_page_config(page_title="Executive Dashboard", layout="wide")
inject_css()
page_header(
    "Executive Dashboard",
    "Revenue, orders, customers, products, sellers, and reviews at a glance (Phase 3 EDA).",
)

fact = get_processed("fact_order_items")
dim_product = get_processed("dim_product")
dim_customer = get_processed("dim_customer")
dim_seller = get_processed("dim_seller")
orders_raw = get_raw_orders()
customers_raw = get_raw_customers()

callout(
    "Data window caveat: 2016-09 to 2016-12 (pilot ramp) and the last few days of August 2018 "
    "(data-export truncation) are excluded from trend charts below — see Phase 3/8 docs.",
    warning=True,
)

total_revenue = fact["payment_value_share"].sum()
total_orders = fact["order_id"].nunique()
aov = total_revenue / total_orders
on_time_rate = dim_seller["on_time_rate"].mean() * 100

kpi_row(
    [
        ("Total Revenue", f"R$ {total_revenue:,.0f}", None),
        ("Total Orders", f"{total_orders:,}", None),
        ("Average Order Value", f"R$ {aov:,.2f}", None),
        ("Avg On-Time Delivery Rate", f"{on_time_rate:.1f}%", None),
    ]
)

st.subheader("Revenue & Order Trend")
revenue_trend = eda.revenue_trend(fact, freq="ME")
st.plotly_chart(plots.revenue_trend_chart(revenue_trend), use_container_width=True)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Order Status Breakdown")
    status_breakdown = eda.order_status_breakdown(orders_raw)
    st.plotly_chart(plots.order_status_chart(status_breakdown), use_container_width=True)
with col2:
    st.subheader("New vs Returning Customers")
    customer_trend = eda.customer_trend(orders_raw, customers_raw, freq="ME")
    st.plotly_chart(plots.customer_trend_chart(customer_trend), use_container_width=True)

col3, col4 = st.columns(2)
with col3:
    st.subheader("Top Product Categories")
    category_perf = eda.product_category_performance(fact, dim_product)
    st.plotly_chart(plots.category_revenue_chart(category_perf), use_container_width=True)
with col4:
    st.subheader("Revenue by State")
    state_rev = eda.revenue_by_state(fact, dim_customer)
    st.plotly_chart(plots.state_revenue_chart(state_rev), use_container_width=True)

col5, col6 = st.columns(2)
with col5:
    st.subheader("Review Score Distribution")
    review_dist = eda.review_score_distribution(fact)
    st.plotly_chart(plots.review_score_chart(review_dist), use_container_width=True)
with col6:
    st.subheader("Review Score vs Delivery")
    review_delivery = eda.review_vs_delivery(fact)
    st.plotly_chart(plots.review_vs_lateness_chart(review_delivery["avg_score_by_lateness"]), use_container_width=True)
    st.caption(
        f"Correlation between review score and delivery days: {review_delivery['correlation']:.3f} — "
        "late delivery is the strongest satisfaction driver found in this dataset."
    )
