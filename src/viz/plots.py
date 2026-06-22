"""Reusable Plotly chart builders, consumed by both notebooks/03_eda.py and
the Streamlit app (Phase 10) — chart logic lives here exactly once.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

TEMPLATE = "plotly_white"


def revenue_trend_chart(trend: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=trend["period"], y=trend["orders"], name="Orders", yaxis="y2", opacity=0.35)
    fig.add_scatter(x=trend["period"], y=trend["revenue"], name="Revenue (BRL)", mode="lines+markers")
    fig.update_layout(
        template=TEMPLATE,
        title="Revenue & Order Volume Over Time",
        yaxis=dict(title="Revenue (BRL)"),
        yaxis2=dict(title="Orders", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", y=1.1),
    )
    return fig


def aov_trend_chart(trend: pd.DataFrame) -> go.Figure:
    fig = px.line(trend, x="period", y="aov", markers=True, template=TEMPLATE, title="Average Order Value Over Time")
    fig.update_yaxes(title="AOV (BRL)")
    return fig


def order_status_chart(breakdown: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        breakdown.sort_values("orders", ascending=True),
        x="orders", y="order_status", orientation="h",
        text="pct", template=TEMPLATE, title="Order Status Breakdown",
    )
    fig.update_traces(texttemplate="%{text:.1f}%")
    return fig


def customer_trend_chart(trend: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=trend["period"], y=trend["new_customers"], name="New customers")
    fig.add_bar(x=trend["period"], y=trend["returning_customers"], name="Returning customers")
    fig.update_layout(barmode="stack", template=TEMPLATE, title="New vs. Returning Customers Over Time")
    return fig


def category_revenue_chart(perf: pd.DataFrame, top_n: int = 15) -> go.Figure:
    top = perf.head(top_n).sort_values("revenue")
    fig = px.bar(
        top, x="revenue", y="category", orientation="h",
        template=TEMPLATE, title=f"Top {top_n} Product Categories by Revenue",
    )
    fig.update_xaxes(title="Revenue (BRL)")
    return fig


def state_revenue_chart(state_rev: pd.DataFrame, top_n: int = 15) -> go.Figure:
    top = state_rev.head(top_n).sort_values("revenue")
    fig = px.bar(
        top, x="revenue", y="customer_state", orientation="h",
        template=TEMPLATE, title=f"Top {top_n} States by Revenue",
    )
    fig.update_xaxes(title="Revenue (BRL)")
    return fig


def seller_revenue_chart(leaderboard: pd.DataFrame) -> go.Figure:
    top = leaderboard.sort_values("total_revenue")
    fig = px.bar(
        top, x="total_revenue", y="seller_id", orientation="h",
        template=TEMPLATE, title="Top 10 Sellers by Revenue",
    )
    fig.update_xaxes(title="Revenue (BRL)")
    fig.update_yaxes(title="Seller (anonymized id)")
    return fig


def review_score_chart(distribution: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        distribution, x="review_score", y="orders", text="pct",
        template=TEMPLATE, title="Review Score Distribution",
    )
    fig.update_traces(texttemplate="%{text:.1f}%")
    return fig


def growth_share_quadrant_chart(growth_df: pd.DataFrame) -> go.Figure:
    plot_df = growth_df[growth_df["eligible_for_classification"]].copy()
    overall_growth = plot_df["overall_portfolio_growth_pct"].iloc[0]
    median_share = plot_df["revenue_share_compare"].median()

    fig = px.scatter(
        plot_df,
        x="yoy_growth_pct", y="revenue_share_compare", size="revenue_compare",
        color="quadrant", hover_name="category", template=TEMPLATE,
        title="Category Growth/Share Matrix (Jan-Aug 2018 vs Jan-Aug 2017)",
        labels={"yoy_growth_pct": "YoY Revenue Growth (%)", "revenue_share_compare": "Revenue Share (%, 2018)"},
    )
    fig.add_vline(x=overall_growth, line_dash="dash", line_color="gray")
    fig.add_hline(y=median_share, line_dash="dash", line_color="gray")
    return fig


def review_vs_lateness_chart(by_lateness: pd.Series) -> go.Figure:
    df = by_lateness.reset_index()
    df.columns = ["is_late", "avg_review_score"]
    df["label"] = df["is_late"].map({True: "Late delivery", False: "On-time delivery"})
    fig = px.bar(
        df, x="label", y="avg_review_score", template=TEMPLATE,
        title="Average Review Score: On-Time vs. Late Delivery",
    )
    fig.update_yaxes(range=[1, 5])
    return fig
