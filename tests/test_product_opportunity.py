"""Validation checks for Phase 7 category growth/share analysis."""
import pandas as pd
import pytest

from src.analysis.product_opportunity import category_yoy_growth, classify_quadrant


@pytest.fixture
def toy_inputs():
    dim_product = pd.DataFrame(
        {"product_id": ["p1", "p2", "p3"], "product_category_name_english": ["cat_a", "cat_b", "cat_c"]}
    )
    fact = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o4", "o5"],
            "order_item_id": [1, 1, 1, 1, 1],
            "product_id": ["p1", "p1", "p2", "p2", "p3"],
            "order_purchase_timestamp": pd.to_datetime(
                ["2017-03-01", "2018-03-01", "2017-03-01", "2018-03-01", "2018-03-01"]
            ),
            "payment_value_share": [1000.0, 2000.0, 500.0, 100.0, 50.0],
            "review_score": [4, 4, 5, 3, 5],
        }
    )
    return fact, dim_product


def test_growth_pct_computed_correctly(toy_inputs):
    fact, dim_product = toy_inputs
    g = category_yoy_growth(
        fact, dim_product,
        base_start="2017-01-01", base_end="2017-09-01",
        compare_start="2018-01-01", compare_end="2018-09-01",
        min_base_revenue=0,
    ).set_index("category")
    assert g.loc["cat_a", "yoy_growth_pct"] == pytest.approx(100.0)
    assert g.loc["cat_b", "yoy_growth_pct"] == pytest.approx(-80.0)


def test_category_absent_from_base_marked_new(toy_inputs):
    """cat_c only has a 2018 order, no 2017 order — must be flagged as new,
    not produce a divide-by-zero growth rate."""
    fact, dim_product = toy_inputs
    g = category_yoy_growth(
        fact, dim_product,
        base_start="2017-01-01", base_end="2017-09-01",
        compare_start="2018-01-01", compare_end="2018-09-01",
        min_base_revenue=0,
    ).set_index("category")
    assert g.loc["cat_c", "status"] == "new_in_compare_period"
    assert pd.isna(g.loc["cat_c", "yoy_growth_pct"])


def test_tiny_base_categories_excluded_from_classification(toy_inputs):
    fact, dim_product = toy_inputs
    g = category_yoy_growth(
        fact, dim_product,
        base_start="2017-01-01", base_end="2017-09-01",
        compare_start="2018-01-01", compare_end="2018-09-01",
        min_base_revenue=600.0,  # excludes cat_b (base=500)
    )
    row = g.set_index("category").loc["cat_b"]
    assert row["eligible_for_classification"] == False


def test_every_eligible_category_gets_one_of_four_quadrants(toy_inputs):
    fact, dim_product = toy_inputs
    g = category_yoy_growth(
        fact, dim_product,
        base_start="2017-01-01", base_end="2017-09-01",
        compare_start="2018-01-01", compare_end="2018-09-01",
        min_base_revenue=0,
    )
    classified = classify_quadrant(g)
    eligible = classified[classified["eligible_for_classification"]]
    assert eligible["quadrant"].isin(["Star", "Cash Cow", "Question Mark (High Potential)", "Dog"]).all()
