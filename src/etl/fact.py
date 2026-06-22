"""Builds fact_order_items — the item-grain fact table everything else rolls up from.

See docs/phase1_data_understanding/business_data_model.md for the grain and
payment-apportionment rationale.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_fact_order_items(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    order_payments: pd.DataFrame,
    order_reviews: pd.DataFrame,
    customers: pd.DataFrame,
) -> pd.DataFrame:
    orders_cols = [
        "order_id",
        "customer_id",
        "order_status",
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
        "has_timestamp_anomaly",
    ]
    fact = order_items.merge(orders[orders_cols], on="order_id", how="left")
    fact = fact.merge(
        customers[["customer_id", "customer_unique_id"]], on="customer_id", how="left"
    )

    # Apportion each order's total cash collected (payments) down to item grain
    # using each item's share of the order's item-price total. This keeps
    # order-level cash truth (payments can differ slightly from price+freight
    # due to vouchers/rounding) while staying at item grain for product analysis.
    order_price_total = order_items.groupby("order_id")["price"].sum().rename("order_price_total")
    order_payment_total = (
        order_payments.groupby("order_id")["payment_value"].sum().rename("order_payment_total")
    )
    fact = fact.merge(order_price_total, on="order_id", how="left")
    fact = fact.merge(order_payment_total, on="order_id", how="left")
    fact["order_payment_total"] = fact["order_payment_total"].fillna(0.0)
    fact["payment_value_share"] = np.where(
        fact["order_price_total"] > 0,
        fact["price"] / fact["order_price_total"] * fact["order_payment_total"],
        0.0,
    )

    fact = fact.merge(order_reviews[["order_id", "review_score"]], on="order_id", how="left")

    # Delivery metrics are only meaningful for delivered orders with consistent
    # timestamps; chronologically-anomalous orders (see clean_orders) get nulled
    # out here rather than producing nonsense negative delivery times.
    valid_delivery = fact["order_delivered_customer_date"].notna() & ~fact["has_timestamp_anomaly"]
    fact["delivery_days"] = (
        fact["order_delivered_customer_date"] - fact["order_purchase_timestamp"]
    ).dt.days
    fact.loc[~valid_delivery, "delivery_days"] = np.nan

    is_late = (
        (fact["order_delivered_customer_date"] > fact["order_estimated_delivery_date"])
        .astype("boolean")
    )
    is_late[~valid_delivery] = pd.NA
    fact["is_late"] = is_late

    fact = fact.rename(columns={"customer_unique_id": "customer_sk"})
    output_cols = [
        "order_id",
        "order_item_id",
        "customer_sk",
        "product_id",
        "seller_id",
        "order_purchase_timestamp",
        "order_status",
        "price",
        "freight_value",
        "payment_value_share",
        "review_score",
        "delivery_days",
        "is_late",
    ]
    return fact[output_cols].reset_index(drop=True)
