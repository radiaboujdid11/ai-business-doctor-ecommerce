"""Phase 6 — snapshot-based churn dataset construction.

Churn definition: pick a single cutoff date (reference_date - window_days).
For every customer who had already placed an order on or before that cutoff,
compute their RFM-style features using ONLY orders up to the cutoff (this is
what makes it leakage-safe — unlike a naive "use all-time stats" approach,
which would let post-cutoff orders bleed into the features). The label is
whether they place at least one more order in the following `window_days`.

`dim_customer.total_orders`/`total_revenue` are LIFETIME aggregates and must
NOT be used here — they'd leak orders placed after the cutoff into the
"as of cutoff" features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_churn_dataset(
    dim_customer: pd.DataFrame,
    fact: pd.DataFrame,
    window_days: int = 180,
    reference_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    if reference_date is None:
        reference_date = fact["order_purchase_timestamp"].max()
    cutoff = reference_date - pd.Timedelta(days=window_days)

    population = dim_customer[dim_customer["first_order_date"] <= cutoff][
        ["customer_sk", "first_order_date", "customer_state"]
    ].copy()

    orders_upto = fact[fact["order_purchase_timestamp"] <= cutoff]
    orders_after = fact[
        (fact["order_purchase_timestamp"] > cutoff)
        & (fact["order_purchase_timestamp"] <= cutoff + pd.Timedelta(days=window_days))
    ]

    order_level_upto = orders_upto.groupby(["customer_sk", "order_id"]).agg(
        order_purchase_timestamp=("order_purchase_timestamp", "first"),
        order_value=("payment_value_share", "sum"),
        review_score=("review_score", "first"),
        delivery_days=("delivery_days", "first"),
        is_late=("is_late", "first"),
    ).reset_index()

    per_customer = order_level_upto.groupby("customer_sk").agg(
        frequency_at_cutoff=("order_id", "nunique"),
        monetary_at_cutoff=("order_value", "sum"),
        last_order_at_cutoff=("order_purchase_timestamp", "max"),
        avg_review_score_at_cutoff=("review_score", "mean"),
        avg_delivery_days_at_cutoff=("delivery_days", "mean"),
        pct_late_at_cutoff=("is_late", "mean"),
    )

    n_categories = (
        orders_upto.merge(
            fact[["order_id", "product_id"]].drop_duplicates(), on=["order_id", "product_id"], how="left"
        )
        .groupby("customer_sk")["product_id"]
        .nunique()
        .rename("n_distinct_products_at_cutoff")
    )

    df = population.set_index("customer_sk").join(per_customer).join(n_categories)
    df["tenure_days"] = (cutoff - df["first_order_date"]).dt.days

    # A customer can be in `population` (first_order_date <= cutoff) yet have
    # zero rows in orders_upto if their only order(s) so far never had any
    # fulfilled items (the same canceled-before-fulfillment quirk flagged in
    # Phase 2/4). Treat them as having no purchase history: 0 frequency/spend,
    # and "as stale as their whole tenure" for recency rather than NaN.
    df["frequency_at_cutoff"] = df["frequency_at_cutoff"].fillna(0)
    df["monetary_at_cutoff"] = df["monetary_at_cutoff"].fillna(0.0)
    df["n_distinct_products_at_cutoff"] = df["n_distinct_products_at_cutoff"].fillna(0)
    df["recency_at_cutoff"] = (cutoff - df["last_order_at_cutoff"]).dt.days
    df["recency_at_cutoff"] = df["recency_at_cutoff"].fillna(df["tenure_days"])
    df["avg_order_value_at_cutoff"] = np.where(
        df["frequency_at_cutoff"] > 0, df["monetary_at_cutoff"] / df["frequency_at_cutoff"], 0.0
    )

    will_return = df.index.isin(orders_after["customer_sk"].unique())
    df["will_return"] = will_return.astype(int)
    df["churn_probability_label"] = 1 - df["will_return"]

    return df.reset_index().drop(columns=["last_order_at_cutoff", "first_order_date"])


NUMERIC_FEATURES = [
    "frequency_at_cutoff",
    "monetary_at_cutoff",
    "avg_order_value_at_cutoff",
    "recency_at_cutoff",
    "tenure_days",
    "avg_review_score_at_cutoff",
    "avg_delivery_days_at_cutoff",
    "pct_late_at_cutoff",
    "n_distinct_products_at_cutoff",
]
CATEGORICAL_FEATURES = ["customer_state"]
