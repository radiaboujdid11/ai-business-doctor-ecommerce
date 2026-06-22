"""Phase 5 — leakage-safe CLV dataset construction.

Target: total revenue across all of a customer's orders in the 365 days
following their FIRST order. Features come only from that first order, so
the model only ever sees information available at the moment of acquisition.

Critical constraint: only customers whose first order happened far enough
before the data's max date to have a *complete* 365-day window are eligible
— otherwise the target would be silently right-censored (a customer who
"didn't repeat" might just not have had time to yet).
"""
from __future__ import annotations

import pandas as pd


def build_clv_dataset(
    dim_customer: pd.DataFrame,
    fact: pd.DataFrame,
    order_payments: pd.DataFrame,
    dim_product: pd.DataFrame,
    horizon_days: int = 365,
) -> pd.DataFrame:
    reference_date = fact["order_purchase_timestamp"].max()
    cutoff = reference_date - pd.Timedelta(days=horizon_days)

    # Exclude the zero-revenue customers (Phase 4 finding: their only order
    # was canceled/unavailable before any item shipped — not a real first purchase).
    eligible = dim_customer[
        (dim_customer["first_order_date"] <= cutoff) & (dim_customer["total_revenue"] > 0)
    ]
    eligible_ids = set(eligible["customer_sk"])

    fact_e = fact[fact["customer_sk"].isin(eligible_ids)].copy()

    order_level = fact_e.groupby(["customer_sk", "order_id"]).agg(
        order_purchase_timestamp=("order_purchase_timestamp", "first"),
        order_value=("payment_value_share", "sum"),
        item_price_total=("price", "sum"),
        freight_total=("freight_value", "sum"),
        n_items=("order_item_id", "count"),
        review_score=("review_score", "first"),
        delivery_days=("delivery_days", "first"),
        is_late=("is_late", "first"),
    ).reset_index()

    first_orders = (
        order_level.sort_values("order_purchase_timestamp")
        .drop_duplicates("customer_sk", keep="first")
        .set_index("customer_sk")
    )

    # Target: sum of order_value for every order within [first_date, first_date + horizon).
    merged = order_level.merge(
        first_orders["order_purchase_timestamp"].rename("first_date"), on="customer_sk"
    )
    in_window = merged[
        (merged["order_purchase_timestamp"] >= merged["first_date"])
        & (merged["order_purchase_timestamp"] < merged["first_date"] + pd.Timedelta(days=horizon_days))
    ]
    target = in_window.groupby("customer_sk")["order_value"].sum().rename("clv_365d")

    # Primary category of the first order = its highest-priced item (proxy for
    # "what kind of purchase was this", since orders can contain multiple categories).
    first_order_ids = first_orders["order_id"]
    first_items = fact_e[fact_e["order_id"].isin(first_order_ids)].sort_values("price", ascending=False)
    primary_category = (
        first_items.drop_duplicates("order_id", keep="first")
        .merge(dim_product[["product_id", "product_category_name_english"]], on="product_id", how="left")
        .set_index("order_id")["product_category_name_english"]
    )

    pay = order_payments[order_payments["order_id"].isin(first_order_ids)]
    pay_agg = pay.groupby("order_id").agg(
        payment_type=("payment_type", "first"),
        payment_installments=("payment_installments", "max"),
    )

    features = first_orders.copy()
    features["freight_ratio"] = features["freight_total"] / (
        features["item_price_total"] + features["freight_total"]
    )
    features["acquisition_month"] = features["order_purchase_timestamp"].dt.month
    features["category"] = features["order_id"].map(primary_category).fillna("unknown")
    features = features.join(pay_agg, on="order_id")
    features["payment_type"] = features["payment_type"].fillna("unknown")

    customer_state = dim_customer.set_index("customer_sk")["customer_state"]
    features["customer_state"] = customer_state.reindex(features.index).fillna("unknown")

    features["clv_365d"] = target.reindex(features.index).fillna(0.0)
    features = features.rename(columns={"order_value": "first_order_value"})

    return features.reset_index()


NUMERIC_FEATURES = [
    "first_order_value",
    "item_price_total",
    "freight_total",
    "freight_ratio",
    "n_items",
    "review_score",
    "delivery_days",
    "payment_installments",
    "acquisition_month",
]
CATEGORICAL_FEATURES = ["category", "payment_type", "customer_state", "is_late"]
