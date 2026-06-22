"""Phase 9 — assembles a grounded business context from every prior phase's
saved outputs. No LLM, no free-text generation here — just real numbers,
pulled straight from data/processed/*.parquet, that src/consultant/qa.py's
templates report back to the user. This is what keeps the "AI consultant"
from ever inventing a statistic.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.data.loaders import load_processed

# Same tail-truncation finding as Phase 8: revenue decays to zero between
# 2018-08-20 and 2018-08-30 (data-export artifact), so any trend/summary
# statistic must stop before that, not at the raw max date in the table.
CLEAN_WINDOW_START = "2017-01-01"
CLEAN_WINDOW_END = "2018-08-20"


@dataclass
class BusinessContext:
    fact: pd.DataFrame
    dim_seller: pd.DataFrame
    dim_product: pd.DataFrame
    segments: pd.DataFrame
    churn: pd.DataFrame
    opportunities: pd.DataFrame
    forecast: pd.DataFrame
    monthly_revenue: pd.Series = field(repr=False)


def _monthly_revenue(fact: pd.DataFrame) -> pd.Series:
    """Monthly revenue over the clean window, with any trailing partial
    month dropped so it never looks like a fake decline."""
    in_window = fact[
        (fact["order_purchase_timestamp"] >= CLEAN_WINDOW_START)
        & (fact["order_purchase_timestamp"] < CLEAN_WINDOW_END)
    ]
    order_rev = in_window.groupby(["order_id", "order_purchase_timestamp"])["payment_value_share"].sum()
    daily = order_rev.reset_index().set_index("order_purchase_timestamp")["payment_value_share"]
    monthly = daily.resample("ME").sum()

    last_period_end = monthly.index[-1]
    days_in_last_month = (
        pd.Timestamp(CLEAN_WINDOW_END) - (last_period_end - pd.offsets.MonthBegin(1))
    ).days
    if days_in_last_month < 25:
        monthly = monthly.iloc[:-1]
    return monthly


def load_context() -> BusinessContext:
    fact = load_processed("fact_order_items")
    return BusinessContext(
        fact=fact,
        dim_seller=load_processed("dim_seller"),
        dim_product=load_processed("dim_product"),
        segments=pd.read_parquet("data/processed/dim_customer_segments.parquet"),
        churn=pd.read_parquet("data/processed/churn_predictions.parquet"),
        opportunities=pd.read_parquet("data/processed/category_opportunities.parquet"),
        forecast=pd.read_parquet("data/processed/revenue_forecast_90d.parquet"),
        monthly_revenue=_monthly_revenue(fact),
    )


def revenue_trend_summary(monthly_revenue: pd.Series, n_months: int = 3) -> dict:
    """Compares the last `n_months` complete months to the `n_months` before
    that, and classifies the direction with a +/-5% deadband for "plateaued"
    rather than forcing every comparison into growing/declining."""
    recent = monthly_revenue.iloc[-n_months:]
    prior = monthly_revenue.iloc[-2 * n_months : -n_months]
    recent_total, prior_total = recent.sum(), prior.sum()
    pct_change = (recent_total - prior_total) / prior_total * 100

    if pct_change > 5:
        direction = "growing"
    elif pct_change < -5:
        direction = "declining"
    else:
        direction = "plateaued"

    return {
        "direction": direction,
        "pct_change": pct_change,
        "recent_months": list(recent.index.strftime("%Y-%m")),
        "recent_total": recent_total,
        "prior_months": list(prior.index.strftime("%Y-%m")),
        "prior_total": prior_total,
    }
