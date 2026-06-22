"""Validation checks for Phase 9: the revenue-trend classifier and the
question router are the two places a wrong answer would be most damaging
(misdiagnosing growth as decline, or routing a question to the wrong handler).
"""
import pandas as pd
import pytest

from src.consultant.context import BusinessContext, revenue_trend_summary
from src.consultant.qa import (
    answer_customer_targeting,
    answer_general,
    answer_product_promotion,
    answer_sales_trend,
    answer_seller_performance,
    ask,
)


def _monthly_series(values: list[float]) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2018-01-31", periods=len(values), freq="ME"))


@pytest.mark.parametrize(
    "values,expected_direction",
    [
        ([100, 100, 100, 200, 200, 200], "growing"),
        ([200, 200, 200, 100, 100, 100], "declining"),
        ([100, 100, 100, 102, 98, 101], "plateaued"),
    ],
)
def test_revenue_trend_classification(values, expected_direction):
    summary = revenue_trend_summary(_monthly_series(values))
    assert summary["direction"] == expected_direction


@pytest.fixture
def toy_context() -> BusinessContext:
    segments = pd.DataFrame(
        {
            "customer_sk": ["a", "b", "c", "d"],
            "segment": ["Potential Loyalists", "Potential Loyalists", "At Risk", "Lost Customers"],
            "monetary": [100.0, 150.0, 300.0, 50.0],
        }
    )
    churn = pd.DataFrame(
        {
            "customer_sk": ["a", "b", "c"],
            "risk_tier": ["High Priority", "Medium Priority", "Low Priority"],
        }
    )
    opportunities = pd.DataFrame(
        {
            "category": ["cat_star", "cat_qm", "cat_dog"],
            "quadrant": ["Star", "Question Mark (High Potential)", "Dog"],
            "yoy_growth_pct": [200.0, 500.0, -50.0],
            "revenue_compare": [10000.0, 2000.0, 500.0],
            "status": ["comparable", "comparable", "comparable"],
        }
    )
    dim_seller = pd.DataFrame(
        {
            "seller_id": [f"s{i}" for i in range(10)],
            "total_orders_fulfilled": [10] * 10,
            "total_revenue": [1000.0 * (i + 1) for i in range(10)],
            "avg_review_score": [3.0 + 0.2 * i for i in range(10)],
        }
    )
    return BusinessContext(
        fact=pd.DataFrame(),
        dim_seller=dim_seller,
        dim_product=pd.DataFrame(),
        segments=segments,
        churn=churn,
        opportunities=opportunities,
        forecast=pd.DataFrame(),
        monthly_revenue=_monthly_series([100, 100, 100, 102, 98, 101]),
    )


def test_sales_trend_handler_reports_actual_direction_not_question_premise(toy_context):
    """The toy context is flat/plateaued (~+1%), even though we're about to
    ask 'why are sales decreasing' — the answer must reflect reality, not
    agree with the question's premise."""
    answer = answer_sales_trend(toy_context)
    assert "stalled" in answer["headline"] or "plateaued" in answer["headline"].lower()
    assert answer["headline"].lower().startswith("sales aren't declining")


def test_customer_targeting_cites_potential_loyalists_and_high_priority(toy_context):
    answer = answer_customer_targeting(toy_context)
    assert "Potential Loyalists" in str(answer)
    assert "2" in answer["headline"] or "1" in answer["headline"]  # counts present


def test_product_promotion_excludes_dogs(toy_context):
    answer = answer_product_promotion(toy_context)
    assert "cat_star" in answer["headline"]
    assert "cat_dog" not in answer["headline"]


def test_seller_performance_flags_revenue_review_mismatch(toy_context):
    answer = answer_seller_performance(toy_context)
    assert "review" in answer["details"][0].lower()


@pytest.mark.parametrize(
    "question,expected_handler",
    [
        ("Why are sales decreasing?", answer_sales_trend),
        ("Is revenue dropping?", answer_sales_trend),
        ("Which customers should we target?", answer_customer_targeting),
        ("What products should we promote?", answer_product_promotion),
        ("Which sellers perform best?", answer_seller_performance),
        ("What's the weather like today?", answer_general),
    ],
)
def test_router_matches_expected_handler(toy_context, question, expected_handler):
    assert ask(question, toy_context) == expected_handler(toy_context)
