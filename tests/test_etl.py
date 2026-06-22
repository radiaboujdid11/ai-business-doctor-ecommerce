"""Validation checks for the Phase 2 ETL pipeline.

These run against the real Olist data in data/raw/ (skipped if absent), since
the goal is to validate the actual analytical tables the rest of the project
reads from, not a synthetic fixture.
"""
import pytest

from src.config import DATA_RAW_DIR
from src.etl.pipeline import run_pipeline

pytestmark = pytest.mark.skipif(
    not (DATA_RAW_DIR / "olist_orders_dataset.csv").exists(),
    reason="raw Olist CSVs not present in data/raw/",
)


@pytest.fixture(scope="module")
def tables():
    return run_pipeline()


def test_fact_has_no_orphan_keys(tables):
    fact = tables["fact_order_items"]
    assert (~fact["product_id"].isin(tables["dim_product"]["product_id"])).sum() == 0
    assert (~fact["seller_id"].isin(tables["dim_seller"]["seller_id"])).sum() == 0
    assert (~fact["customer_sk"].isin(tables["dim_customer"]["customer_sk"])).sum() == 0


def test_fact_row_count_matches_order_items(tables):
    assert len(tables["fact_order_items"]) == len(tables["order_items"])


def test_dimension_keys_are_unique(tables):
    assert tables["dim_customer"]["customer_sk"].duplicated().sum() == 0
    assert tables["dim_product"]["product_id"].duplicated().sum() == 0
    assert tables["dim_seller"]["seller_id"].duplicated().sum() == 0
    assert tables["dim_geography"]["zip_code_prefix"].duplicated().sum() == 0


def test_no_negative_money_or_delivery_values(tables):
    fact = tables["fact_order_items"]
    assert (fact["price"] > 0).all()
    assert (fact["freight_value"] >= 0).all()
    assert (fact["payment_value_share"] >= 0).all()
    assert (fact["delivery_days"].dropna() >= 0).all()


def test_revenue_rollups_match_fact_total(tables):
    fact_total = tables["fact_order_items"]["payment_value_share"].sum()
    for dim_name in ("dim_customer", "dim_product", "dim_seller"):
        assert tables[dim_name]["total_revenue"].sum() == pytest.approx(fact_total, rel=1e-6)


def test_revenue_reconciles_with_raw_payments_within_known_gap(tables):
    """The only expected gap is payments tied to orders with zero items
    (orders canceled/unavailable before fulfillment) — apportionment can't
    assign cash to an item that doesn't exist."""
    fact_total = tables["fact_order_items"]["payment_value_share"].sum()
    raw_payment_total = tables["order_payments"]["payment_value"].sum()
    orders_without_items = set(tables["orders"]["order_id"]) - set(
        tables["order_items"]["order_id"]
    )
    unallocated = tables["order_payments"][
        tables["order_payments"]["order_id"].isin(orders_without_items)
    ]["payment_value"].sum()

    assert fact_total == pytest.approx(raw_payment_total - unallocated, rel=1e-6)


def test_geolocation_collapsed_to_one_row_per_zip_prefix(tables):
    assert tables["dim_geography"]["zip_code_prefix"].is_unique


def test_dim_geography_within_brazil_bounds(tables):
    from src.config import BRAZIL_LAT_RANGE, BRAZIL_LNG_RANGE

    geo = tables["dim_geography"]
    assert geo["lat"].between(*BRAZIL_LAT_RANGE).all()
    assert geo["lng"].between(*BRAZIL_LNG_RANGE).all()


def test_order_reviews_collapsed_to_one_per_order(tables):
    assert tables["order_reviews"]["order_id"].duplicated().sum() == 0
