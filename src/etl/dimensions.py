"""Builds the dimension tables that sit around fact_order_items."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_dim_customer(
    customers: pd.DataFrame, orders: pd.DataFrame, fact: pd.DataFrame
) -> pd.DataFrame:
    """Grain: one row per customer_unique_id (the real person, not the per-order id)."""
    cust_orders = orders.merge(
        customers[
            ["customer_id", "customer_unique_id", "customer_state", "customer_city", "customer_zip_code_prefix"]
        ],
        on="customer_id",
        how="left",
    ).sort_values("order_purchase_timestamp")

    # Most recent order's location wins — customers can move between orders.
    latest_location = cust_orders.drop_duplicates("customer_unique_id", keep="last")[
        ["customer_unique_id", "customer_state", "customer_city", "customer_zip_code_prefix"]
    ]

    order_stats = cust_orders.groupby("customer_unique_id").agg(
        total_orders=("order_id", "nunique"),
        first_order_date=("order_purchase_timestamp", "min"),
        last_order_date=("order_purchase_timestamp", "max"),
    )

    revenue = fact.groupby("customer_sk")["payment_value_share"].sum().rename("total_revenue")

    dim = (
        latest_location.set_index("customer_unique_id")
        .join(order_stats)
        .join(revenue)
        .reset_index()
        .rename(columns={"customer_unique_id": "customer_sk"})
    )
    dim["total_revenue"] = dim["total_revenue"].fillna(0.0)
    return dim


def build_dim_product(products: pd.DataFrame, fact: pd.DataFrame) -> pd.DataFrame:
    """Grain: one row per product_id, enriched with sales rollups."""
    rollup = fact.groupby("product_id").agg(
        total_units_sold=("order_item_id", "count"),
        total_revenue=("payment_value_share", "sum"),
        avg_review_score=("review_score", "mean"),
    )
    dim = products.merge(rollup, on="product_id", how="left")
    dim["total_units_sold"] = dim["total_units_sold"].fillna(0).astype(int)
    dim["total_revenue"] = dim["total_revenue"].fillna(0.0)
    return dim


def build_dim_seller(sellers: pd.DataFrame, fact: pd.DataFrame) -> pd.DataFrame:
    """Grain: one row per seller_id, enriched with performance rollups."""
    rollup = fact.groupby("seller_id").agg(
        total_orders_fulfilled=("order_id", "nunique"),
        total_revenue=("payment_value_share", "sum"),
        avg_review_score=("review_score", "mean"),
        avg_delivery_days=("delivery_days", "mean"),
    )
    # is_late mean (ignoring NA) is the late-rate among orders with a known
    # delivery outcome; invert for an on-time rate.
    on_time_rate = (
        fact.groupby("seller_id")["is_late"].apply(lambda s: 1 - s.mean()).rename("on_time_rate")
    )
    dim = sellers.merge(rollup, on="seller_id", how="left").merge(
        on_time_rate, on="seller_id", how="left"
    )
    dim["total_orders_fulfilled"] = dim["total_orders_fulfilled"].fillna(0).astype(int)
    dim["total_revenue"] = dim["total_revenue"].fillna(0.0)
    return dim


def build_dim_geography(geolocation: pd.DataFrame) -> pd.DataFrame:
    """Pass-through of the already-collapsed (1 row per zip prefix) geolocation table."""
    return geolocation.rename(
        columns={
            "geolocation_zip_code_prefix": "zip_code_prefix",
            "geolocation_lat": "lat",
            "geolocation_lng": "lng",
            "geolocation_city": "city",
            "geolocation_state": "state",
        }
    )


def build_dim_date(orders: pd.DataFrame) -> pd.DataFrame:
    """Calendar spine covering the full order history, for time-series joins/rollups."""
    start = orders["order_purchase_timestamp"].min().normalize()
    end = orders["order_purchase_timestamp"].max().normalize()
    dates = pd.date_range(start, end, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "year": dates.year,
            "quarter": dates.quarter,
            "month": dates.month,
            "month_name": dates.strftime("%B"),
            "week": dates.isocalendar().week.values,
            "day": dates.day,
            "day_of_week": dates.dayofweek,
            "day_name": dates.strftime("%A"),
            "is_weekend": dates.dayofweek.isin([5, 6]),
        }
    )
