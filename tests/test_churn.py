"""Validation checks for Phase 6 churn dataset construction — leakage-safety
and the zero-fulfilled-item fallback are the two things most likely to
silently break."""
import pandas as pd
import pytest

from src.features.churn import build_churn_dataset


@pytest.fixture
def toy_inputs():
    # Customer 'd' has a first_order_date in dim_customer but NO rows in fact
    # at all — the real-world pattern for an order that was canceled before
    # any item shipped (Phase 2/4's zero-revenue customers).
    dim_customer = pd.DataFrame(
        {
            "customer_sk": ["a", "b", "c", "d"],
            "first_order_date": pd.to_datetime(
                ["2017-01-01", "2017-01-01", "2018-08-01", "2017-01-01"]
            ),
            "customer_state": ["SP", "RJ", "SP", "MG"],
        }
    )
    fact = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o2_repeat", "o3"],
            "order_item_id": [1, 1, 1, 1],
            "customer_sk": ["a", "b", "b", "c"],
            "product_id": ["p1", "p1", "p2", "p1"],
            "order_purchase_timestamp": pd.to_datetime(
                ["2017-01-01", "2017-01-01", "2017-04-01", "2018-08-01"]
            ),
            "price": [60.0, 100.0, 90.0, 50.0],
            "freight_value": [5.0, 5.0, 5.0, 5.0],
            "payment_value_share": [60.0, 100.0, 90.0, 50.0],
            "review_score": [5, 4, 4, 3],
            "delivery_days": [10, 5, 6, 12],
            "is_late": [False, False, False, True],
        }
    )
    return dim_customer, fact


def test_censored_customer_excluded(toy_inputs):
    """Customer 'c' first ordered 2018-08-01, the same day as the dataset's
    max order date — no 180-day window has elapsed, so they're censored."""
    dim_customer, fact = toy_inputs
    out = build_churn_dataset(dim_customer, fact, window_days=180)
    assert "c" not in set(out["customer_sk"])


def test_label_reflects_orders_strictly_after_cutoff(toy_inputs):
    """With an explicit reference date placed between customer b's two orders,
    the 2nd order must count as 'returned' and must NOT count toward
    frequency_at_cutoff (it happened after the cutoff, not before)."""
    dim_customer, fact = toy_inputs
    out = build_churn_dataset(
        dim_customer, fact, window_days=180, reference_date=pd.Timestamp("2017-07-01")
    ).set_index("customer_sk")
    assert out.loc["b", "frequency_at_cutoff"] == 1
    assert out.loc["b", "will_return"] == 1


def test_customer_with_no_fulfilled_items_gets_fallback_not_nan(toy_inputs):
    """Customer 'd' has a first_order_date but zero rows in fact (their order
    was canceled before any item shipped) — frequency/monetary should fall
    back to 0, not NaN, and recency should fall back to their tenure."""
    dim_customer, fact = toy_inputs
    out = build_churn_dataset(dim_customer, fact, window_days=180).set_index("customer_sk")
    row = out.loc["d"]
    assert row["frequency_at_cutoff"] == 0
    assert row["monetary_at_cutoff"] == 0.0
    assert pd.notna(row["recency_at_cutoff"])
    assert row["will_return"] == 0


def test_features_never_use_orders_after_cutoff(toy_inputs):
    """Customer 'a' placed only one order and nothing after — frequency_at_cutoff
    must be exactly 1 and will_return must be 0."""
    dim_customer, fact = toy_inputs
    out = build_churn_dataset(dim_customer, fact, window_days=180).set_index("customer_sk")
    assert out.loc["a", "frequency_at_cutoff"] == 1
    assert out.loc["a", "will_return"] == 0
