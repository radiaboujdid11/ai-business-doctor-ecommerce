"""Phase 2 ETL orchestrator: raw CSVs -> cleaned interim tables -> processed star schema.

Run as: `python -m src.etl.pipeline`
"""
from __future__ import annotations

import pandas as pd

from src.config import DATA_INTERIM_DIR, DATA_PROCESSED_DIR
from src.data import loaders
from src.etl import clean
from src.etl.dimensions import (
    build_dim_customer,
    build_dim_date,
    build_dim_geography,
    build_dim_product,
    build_dim_seller,
)
from src.etl.fact import build_fact_order_items


def run_pipeline() -> dict[str, pd.DataFrame]:
    raw = loaders.load_all_raw()

    interim = {
        "customers": clean.clean_customers(raw["customers"]),
        "orders": clean.clean_orders(raw["orders"]),
        "order_items": clean.clean_order_items(raw["order_items"]),
        "order_payments": clean.clean_order_payments(raw["order_payments"]),
        "order_reviews": clean.clean_order_reviews(raw["order_reviews"]),
        "products": clean.clean_products(raw["products"], raw["category_translation"]),
        "sellers": clean.clean_sellers(raw["sellers"]),
        "geolocation": clean.clean_geolocation(raw["geolocation"]),
        "marketing_leads": clean.clean_marketing_leads(raw["marketing_leads"]),
        "closed_deals": clean.clean_closed_deals(raw["closed_deals"]),
    }

    DATA_INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in interim.items():
        df.to_parquet(DATA_INTERIM_DIR / f"{name}.parquet", index=False)

    fact_order_items = build_fact_order_items(
        orders=interim["orders"],
        order_items=interim["order_items"],
        order_payments=interim["order_payments"],
        order_reviews=interim["order_reviews"],
        customers=interim["customers"],
    )

    processed = {
        "fact_order_items": fact_order_items,
        "dim_customer": build_dim_customer(
            interim["customers"], interim["orders"], fact_order_items
        ),
        "dim_product": build_dim_product(interim["products"], fact_order_items),
        "dim_seller": build_dim_seller(interim["sellers"], fact_order_items),
        "dim_geography": build_dim_geography(interim["geolocation"]),
        "dim_date": build_dim_date(interim["orders"]),
    }

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in processed.items():
        df.to_parquet(DATA_PROCESSED_DIR / f"{name}.parquet", index=False)

    return {**interim, **processed}


def _print_summary(tables: dict[str, pd.DataFrame]) -> None:
    print(f"{'table':<20}{'rows':>10}{'cols':>8}")
    for name, df in tables.items():
        print(f"{name:<20}{len(df):>10,}{df.shape[1]:>8}")


if __name__ == "__main__":
    tables = run_pipeline()
    _print_summary(tables)
