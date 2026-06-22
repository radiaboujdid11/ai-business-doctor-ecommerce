"""Validation checks for Phase 5 CLV dataset construction — focused on the
two things most likely to silently break: censoring and feature leakage.
"""
import pandas as pd
import pytest

from src.features.clv import build_clv_dataset


@pytest.fixture
def toy_inputs():
    dim_customer = pd.DataFrame(
        {
            "customer_sk": ["a", "b", "c", "d"],
            "first_order_date": pd.to_datetime(
                ["2017-01-01", "2017-01-01", "2018-08-01", "2017-02-01"]
            ),
            "total_revenue": [100.0, 250.0, 50.0, 0.0],
            "customer_state": ["SP", "RJ", "SP", "MG"],
        }
    )
    fact = pd.DataFrame(
        {
            "order_id": ["o1", "o1", "o2", "o5", "o3", "o4"],
            "order_item_id": [1, 2, 1, 1, 1, 1],
            "customer_sk": ["a", "a", "b", "b", "c", "d"],
            "product_id": ["p1", "p2", "p1", "p1", "p1", "p1"],
            "order_purchase_timestamp": pd.to_datetime(
                ["2017-01-01", "2017-01-01", "2017-01-01", "2017-06-01", "2018-08-01", "2017-02-01"]
            ),
            "price": [60.0, 40.0, 250.0, 80.0, 50.0, 0.0],
            "freight_value": [5.0, 5.0, 10.0, 5.0, 5.0, 0.0],
            "payment_value_share": [60.0, 40.0, 250.0, 80.0, 50.0, 0.0],
            "review_score": [5, 5, 4, 4, 3, None],
            "delivery_days": [10, 10, 5, 7, 12, None],
            "is_late": [False, False, False, False, True, None],
        }
    )
    order_payments = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o5", "o3", "o4"],
            "payment_type": ["credit_card", "boleto", "boleto", "voucher", "credit_card"],
            "payment_installments": [3, 1, 1, 1, 1],
        }
    )
    dim_product = pd.DataFrame(
        {"product_id": ["p1", "p2"], "product_category_name_english": ["toys", "electronics"]}
    )
    return dim_customer, fact, order_payments, dim_product


def test_censored_customers_are_excluded(toy_inputs):
    """Customer 'c' first ordered 2018-08-01 — within 365 days of the dataset's
    max order date (2018-08-01 itself) — so they must not appear in the output."""
    dim_customer, fact, order_payments, dim_product = toy_inputs
    out = build_clv_dataset(dim_customer, fact, order_payments, dim_product, horizon_days=365)
    assert "c" not in set(out["customer_sk"])


def test_zero_revenue_customers_are_excluded(toy_inputs):
    """Customer 'd' has total_revenue == 0 (order never fulfilled, per Phase 4) —
    must be excluded even though they'd otherwise have a complete observation window."""
    dim_customer, fact, order_payments, dim_product = toy_inputs
    out = build_clv_dataset(dim_customer, fact, order_payments, dim_product, horizon_days=365)
    assert "d" not in set(out["customer_sk"])


def test_target_includes_repeat_purchase_within_window(toy_inputs):
    """Customer 'b' has a 2nd order (o2, 80 BRL incl. freight share) ~5 months
    after their first (o1, 250 BRL) — both fall inside the 365-day window, so
    clv_365d should sum to both, not just the first order."""
    dim_customer, fact, order_payments, dim_product = toy_inputs
    out = build_clv_dataset(dim_customer, fact, order_payments, dim_product, horizon_days=365)
    row = out.set_index("customer_sk").loc["b"]
    assert row["first_order_value"] == pytest.approx(250.0)
    assert row["clv_365d"] == pytest.approx(330.0)


def test_features_only_reflect_first_order(toy_inputs):
    """Customer 'a' has two items in their first order (o1) — features should
    reflect that order only, never order o2/o3/o4 from other customers."""
    dim_customer, fact, order_payments, dim_product = toy_inputs
    out = build_clv_dataset(dim_customer, fact, order_payments, dim_product, horizon_days=365)
    row = out.set_index("customer_sk").loc["a"]
    assert row["n_items"] == 2
    assert row["first_order_value"] == pytest.approx(100.0)
    assert row["payment_type"] == "credit_card"
