"""Phase 7 — category-level growth/share analysis (BCG-style quadrant).

Why category, not product: 80.7% of products sell <=3 units across the
*entire* ~2-year dataset — nowhere near enough volume to detect a per-product
trend without it being pure noise. Categories aggregate enough volume for a
YoY comparison to mean something.

Why year-over-year, not period-over-period: Nov 2017 has a Black Friday spike
that would distort any naive "last N months vs. prior N months" comparison.
Comparing the same calendar months a year apart (Jan-Aug 2018 vs Jan-Aug
2017) cancels seasonality out by construction.
"""
from __future__ import annotations

import pandas as pd


def category_yoy_growth(
    fact: pd.DataFrame,
    dim_product: pd.DataFrame,
    base_start: str = "2017-01-01",
    base_end: str = "2017-09-01",
    compare_start: str = "2018-01-01",
    compare_end: str = "2018-09-01",
    min_base_revenue: float = 2000.0,
) -> pd.DataFrame:
    fact_cat = fact.merge(
        dim_product[["product_id", "product_category_name_english"]], on="product_id", how="left"
    ).rename(columns={"product_category_name_english": "category"})

    base = fact_cat[
        (fact_cat["order_purchase_timestamp"] >= base_start) & (fact_cat["order_purchase_timestamp"] < base_end)
    ]
    compare = fact_cat[
        (fact_cat["order_purchase_timestamp"] >= compare_start) & (fact_cat["order_purchase_timestamp"] < compare_end)
    ]

    base_agg = base.groupby("category").agg(revenue_base=("payment_value_share", "sum"), units_base=("order_item_id", "count"))
    compare_agg = compare.groupby("category").agg(
        revenue_compare=("payment_value_share", "sum"),
        units_compare=("order_item_id", "count"),
        avg_review_score=("review_score", "mean"),
    )

    df = base_agg.join(compare_agg, how="outer")

    status = pd.Series("comparable", index=df.index)
    status[df["revenue_base"].isna()] = "new_in_compare_period"
    status[df["revenue_compare"].isna()] = "absent_in_compare_period"
    df["status"] = status
    df[["revenue_base", "revenue_compare", "units_base", "units_compare"]] = df[
        ["revenue_base", "revenue_compare", "units_base", "units_compare"]
    ].fillna(0.0)

    df["yoy_growth_pct"] = (df["revenue_compare"] - df["revenue_base"]) / df["revenue_base"].replace(0, pd.NA) * 100
    df["revenue_share_compare"] = df["revenue_compare"] / df["revenue_compare"].sum() * 100

    eligible = df[(df["status"] == "comparable") & (df["revenue_base"] >= min_base_revenue)]
    overall_growth_pct = (
        (eligible["revenue_compare"].sum() - eligible["revenue_base"].sum()) / eligible["revenue_base"].sum() * 100
    )
    df["overall_portfolio_growth_pct"] = overall_growth_pct
    df["eligible_for_classification"] = df.index.isin(eligible.index)

    return df.reset_index().rename(columns={"index": "category"}).sort_values("revenue_compare", ascending=False)


def classify_quadrant(growth_df: pd.DataFrame) -> pd.DataFrame:
    """BCG-style growth/share matrix: a category is 'high growth' if it's
    outgrowing the overall portfolio (not just growing in absolute terms —
    a category at +50% YoY while the platform grew 139% is actually losing
    relative ground), and 'high share' if it's above the median revenue
    share among eligible categories."""
    df = growth_df.copy()
    eligible = df[df["eligible_for_classification"]]
    median_share = eligible["revenue_share_compare"].median()
    overall_growth = df["overall_portfolio_growth_pct"].iloc[0]

    def _label(row) -> str:
        if not row["eligible_for_classification"]:
            return "Too small to classify"
        high_growth = row["yoy_growth_pct"] > overall_growth
        high_share = row["revenue_share_compare"] > median_share
        if high_growth and high_share:
            return "Star"
        if high_growth and not high_share:
            return "Question Mark (High Potential)"
        if not high_growth and high_share:
            return "Cash Cow"
        return "Dog"

    df["quadrant"] = df.apply(_label, axis=1)
    return df


QUADRANT_ACTIONS = {
    "Star": (
        "High growth AND already a meaningful revenue share. Protect and feature prominently — "
        "this is where marketing spend has the best proven payoff right now."
    ),
    "Question Mark (High Potential)": (
        "Growing faster than the overall platform, but still a small revenue share. The highest-"
        "leverage test-and-learn segment: increase promotion/inventory and re-check next quarter "
        "before committing to a Star-level investment."
    ),
    "Cash Cow": (
        "Large, established revenue share but growing slower than the platform average. Don't "
        "over-invest in growth here; maintain service quality and harvest margin instead."
    ),
    "Dog": (
        "Small share AND growing slower than the platform. Candidate to deprioritize (less catalog "
        "space, less promotion) unless review scores or strategic reasons argue otherwise."
    ),
    "Too small to classify": (
        "Revenue base too small for a reliable YoY growth rate (a few hundred BRL swinging the "
        "percentage wildly). Track for another period before acting."
    ),
}
