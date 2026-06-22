"""Per-table cleaning: dedup, dtype fixes, and explicit anomaly handling.

Every function takes a raw-loaded DataFrame and returns a cleaned one. Anomalies
are flagged with a boolean column where dropping the row would lose information
that's still useful for some KPI (e.g. revenue is fine, delivery time is not),
and dropped outright only when keeping them would corrupt every downstream KPI.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import BRAZIL_LAT_RANGE, BRAZIL_LNG_RANGE


def clean_customers(customers: pd.DataFrame) -> pd.DataFrame:
    return customers.drop_duplicates(subset=["customer_id"]).reset_index(drop=True)


def clean_orders(orders: pd.DataFrame) -> pd.DataFrame:
    df = orders.drop_duplicates(subset=["order_id"]).copy()

    # Known Olist data quirk: a small number of orders have out-of-order timestamps
    # (e.g. carrier handoff logged before approval). Flag rather than drop so revenue
    # and status counts stay intact; delivery-time KPIs should exclude flagged rows.
    df["has_timestamp_anomaly"] = (
        (df["order_delivered_carrier_date"] < df["order_approved_at"])
        | (df["order_delivered_customer_date"] < df["order_delivered_carrier_date"])
    )
    return df.reset_index(drop=True)


def clean_order_items(order_items: pd.DataFrame) -> pd.DataFrame:
    df = order_items.drop_duplicates(subset=["order_id", "order_item_id"]).copy()
    assert (df["price"] > 0).all(), "found non-positive item price"
    assert (df["freight_value"] >= 0).all(), "found negative freight"
    return df.reset_index(drop=True)


def clean_order_payments(order_payments: pd.DataFrame) -> pd.DataFrame:
    df = order_payments.drop_duplicates(subset=["order_id", "payment_sequential"]).copy()
    assert (df["payment_value"] >= 0).all(), "found negative payment_value"
    return df.reset_index(drop=True)


def clean_order_reviews(order_reviews: pd.DataFrame) -> pd.DataFrame:
    """Collapse to one row per order_id.

    547 orders have more than one review row (some with genuinely different
    scores), so we keep the most recently submitted review per order rather
    than an arbitrary first/last-by-index row.
    """
    df = order_reviews.sort_values(
        ["order_id", "review_answer_timestamp", "review_creation_date"]
    )
    return df.drop_duplicates(subset=["order_id"], keep="last").reset_index(drop=True)


def clean_products(products: pd.DataFrame, category_translation: pd.DataFrame) -> pd.DataFrame:
    df = products.drop_duplicates(subset=["product_id"]).copy()

    df["product_category_name"] = df["product_category_name"].fillna("unknown")
    df = df.merge(category_translation, on="product_category_name", how="left")
    df["product_category_name_english"] = np.where(
        df["product_category_name_english"].notna(),
        df["product_category_name_english"],
        np.where(df["product_category_name"] == "unknown", "unknown", "unmapped"),
    )

    dimension_cols = [
        "product_name_lenght",
        "product_description_lenght",
        "product_photos_qty",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ]
    for col in dimension_cols:
        df[col] = df[col].fillna(df[col].median())

    return df.reset_index(drop=True)


def clean_sellers(sellers: pd.DataFrame) -> pd.DataFrame:
    return sellers.drop_duplicates(subset=["seller_id"]).reset_index(drop=True)


def clean_geolocation(geolocation: pd.DataFrame) -> pd.DataFrame:
    """Collapse the raw zip-prefix lookup to one row per prefix.

    Raw table is 1M rows for ~19K distinct prefixes, with exact-duplicate rows
    and a handful of geocoding errors far outside Brazil. Drop out-of-bounds
    points first, then average lat/lng and take the most common city/state
    per prefix.
    """
    lat_min, lat_max = BRAZIL_LAT_RANGE
    lng_min, lng_max = BRAZIL_LNG_RANGE
    df = geolocation.drop_duplicates()
    df = df[
        df["geolocation_lat"].between(lat_min, lat_max)
        & df["geolocation_lng"].between(lng_min, lng_max)
    ]

    def _mode_or_first(s: pd.Series):
        m = s.mode()
        return m.iloc[0] if not m.empty else s.iloc[0]

    agg = df.groupby("geolocation_zip_code_prefix").agg(
        geolocation_lat=("geolocation_lat", "mean"),
        geolocation_lng=("geolocation_lng", "mean"),
        geolocation_city=("geolocation_city", _mode_or_first),
        geolocation_state=("geolocation_state", _mode_or_first),
    )
    return agg.reset_index()


def clean_marketing_leads(marketing_leads: pd.DataFrame) -> pd.DataFrame:
    df = marketing_leads.drop_duplicates(subset=["mql_id"]).copy()
    df["origin"] = df["origin"].fillna("unknown")
    return df.reset_index(drop=True)


def clean_closed_deals(closed_deals: pd.DataFrame) -> pd.DataFrame:
    return closed_deals.drop_duplicates(subset=["mql_id"]).reset_index(drop=True)
