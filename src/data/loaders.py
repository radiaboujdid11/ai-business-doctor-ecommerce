"""Raw CSV loaders for the 11 Olist tables.

Centralizing dtypes/parse_dates here means every downstream module gets
consistent types without re-parsing dates or guessing column types.
"""
from __future__ import annotations

import pandas as pd

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    ORDER_DATETIME_COLUMNS,
    RAW_FILES,
    REVIEW_DATETIME_COLUMNS,
)

PROCESSED_TABLES = [
    "fact_order_items",
    "dim_customer",
    "dim_product",
    "dim_seller",
    "dim_geography",
    "dim_date",
]


def _read(filename: str, parse_dates: list[str] | None = None) -> pd.DataFrame:
    return pd.read_csv(DATA_RAW_DIR / filename, parse_dates=parse_dates)


def load_customers() -> pd.DataFrame:
    return _read(RAW_FILES["customers"])


def load_orders() -> pd.DataFrame:
    return _read(RAW_FILES["orders"], parse_dates=ORDER_DATETIME_COLUMNS)


def load_order_items() -> pd.DataFrame:
    return _read(RAW_FILES["order_items"], parse_dates=["shipping_limit_date"])


def load_order_payments() -> pd.DataFrame:
    return _read(RAW_FILES["order_payments"])


def load_order_reviews() -> pd.DataFrame:
    return _read(RAW_FILES["order_reviews"], parse_dates=REVIEW_DATETIME_COLUMNS)


def load_products() -> pd.DataFrame:
    return _read(RAW_FILES["products"])


def load_sellers() -> pd.DataFrame:
    return _read(RAW_FILES["sellers"])


def load_geolocation() -> pd.DataFrame:
    return _read(RAW_FILES["geolocation"])


def load_category_translation() -> pd.DataFrame:
    return _read(RAW_FILES["category_translation"])


def load_marketing_leads() -> pd.DataFrame:
    return _read(RAW_FILES["marketing_leads"], parse_dates=["first_contact_date"])


def load_closed_deals() -> pd.DataFrame:
    return _read(RAW_FILES["closed_deals"], parse_dates=["won_date"])


def load_processed(name: str) -> pd.DataFrame:
    """Load one materialized star-schema table written by `src.etl.pipeline`."""
    return pd.read_parquet(DATA_PROCESSED_DIR / f"{name}.parquet")


def load_all_processed() -> dict[str, pd.DataFrame]:
    return {name: load_processed(name) for name in PROCESSED_TABLES}


def load_all_raw() -> dict[str, pd.DataFrame]:
    """Load every raw table, keyed the same way as `src.config.RAW_FILES`."""
    return {
        "customers": load_customers(),
        "orders": load_orders(),
        "order_items": load_order_items(),
        "order_payments": load_order_payments(),
        "order_reviews": load_order_reviews(),
        "products": load_products(),
        "sellers": load_sellers(),
        "geolocation": load_geolocation(),
        "category_translation": load_category_translation(),
        "marketing_leads": load_marketing_leads(),
        "closed_deals": load_closed_deals(),
    }
