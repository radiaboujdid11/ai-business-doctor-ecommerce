"""Phase 4 — RFM computation, scoring, and rule-based segmentation.

See docs/phase4_segmentation/segmentation.md for the full rationale. The one
decision that matters most: Frequency is NOT quintile-scored like Recency and
Monetary, because 96.9% of customers have exactly 1 order — there aren't 5
distinct frequency values to cut into quintiles, and forcing it would be
meaningless. Frequency uses a fixed business rule (1 / 2 / 3+ orders) instead.
"""
from __future__ import annotations

import pandas as pd


def compute_rfm(dim_customer: pd.DataFrame, reference_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Recency (days since last order), Frequency (total orders), Monetary
    (total revenue), per the reference-date convention from Phase 1:
    `max(order_purchase_timestamp)` in the data, not `today()`, so results
    are reproducible regardless of when the pipeline runs.
    """
    if reference_date is None:
        reference_date = dim_customer["last_order_date"].max()

    rfm = dim_customer[["customer_sk", "last_order_date", "total_orders", "total_revenue"]].copy()
    rfm["recency_days"] = (reference_date - rfm["last_order_date"]).dt.days
    rfm = rfm.rename(columns={"total_orders": "frequency", "total_revenue": "monetary"})
    return rfm[["customer_sk", "recency_days", "frequency", "monetary"]]


def _quintile_score(series: pd.Series, ascending: bool) -> pd.Series:
    """1-5 score via rank-based quintiles (handles ties pd.qcut can't).
    ascending=True means a higher raw value -> higher score (Monetary);
    ascending=False means a higher raw value -> lower score (Recency days,
    where *fewer* days since last order is better)."""
    ranks = series.rank(method="first", ascending=ascending)
    return pd.qcut(ranks, 5, labels=[1, 2, 3, 4, 5]).astype(int)


def _frequency_score(frequency: pd.Series) -> pd.Series:
    """Fixed business bins, not quintiles — see module docstring."""
    return pd.cut(
        frequency, bins=[0, 1, 2, float("inf")], labels=[1, 3, 5]
    ).astype(int)


def score_rfm(rfm: pd.DataFrame) -> pd.DataFrame:
    df = rfm.copy()
    df["r_score"] = _quintile_score(df["recency_days"], ascending=False)
    df["f_score"] = _frequency_score(df["frequency"])
    df["m_score"] = _quintile_score(df["monetary"], ascending=True)
    df["rfm_score"] = df["r_score"] + df["f_score"] + df["m_score"]
    return df


def assign_segment(scored_rfm: pd.DataFrame) -> pd.DataFrame:
    """Maps R/F scores to the 5 segments the project asks for. F is treated
    as the primary repeat-purchase signal (since it barely varies), R as the
    primary "still engaged" signal, and M only breaks ties within a segment."""
    df = scored_rfm.copy()

    def _label(row) -> str:
        r, f = row["r_score"], row["f_score"]
        if f >= 5 and r >= 4:
            return "Champions"
        if f >= 3 and r >= 3:
            return "Loyal Customers"
        if f == 1 and r >= 4:
            return "Potential Loyalists"
        if r <= 2 and f >= 3:
            return "At Risk"
        if r <= 2 and f == 1:
            return "Lost Customers"
        return "Needs Attention"

    df["segment"] = df.apply(_label, axis=1)
    return df


SEGMENT_ACTIONS = {
    "Champions": (
        "Repeat buyers who purchased recently. Reward with early access / loyalty perks; "
        "ask for reviews and referrals — they're the cheapest source of word-of-mouth growth."
    ),
    "Loyal Customers": (
        "Bought more than once, reasonably recently. Upsell/cross-sell campaigns; "
        "nudge toward a 3rd+ purchase with category recommendations."
    ),
    "Potential Loyalists": (
        "Bought once, but very recently and/or with high order value. Highest-leverage segment "
        "given how rare repeat purchase is — target with a time-boxed second-purchase incentive "
        "shortly after delivery, while satisfaction is fresh."
    ),
    "At Risk": (
        "Used to buy more than once but haven't ordered in a while. Win-back email/discount "
        "before they fully churn; investigate if a bad delivery/review experience caused the drop-off."
    ),
    "Lost Customers": (
        "One order, long ago, no repeat. Lowest-cost-effective segment to chase individually; "
        "address only via low-cost, broad reactivation campaigns, not 1:1 outreach."
    ),
    "Needs Attention": (
        "Doesn't cleanly fit the above (e.g. mid-recency, single order, mid-to-high spend). "
        "Monitor; candidate for a generic re-engagement email rather than a dedicated play."
    ),
}
