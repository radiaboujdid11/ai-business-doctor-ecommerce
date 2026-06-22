"""Phase 9 — rule-based answer templates over the BusinessContext.

Each handler returns a dict with `headline`, `details` (list of grounded
facts), and `recommendation` — every number traces back to a Phase 1-8
output, nothing is generated freeform. `ask()` routes free-text questions to
a handler by keyword match; this is intentionally simple (4 known question
types, not open-ended NLU) per the project's Phase 9 spec.
"""
from __future__ import annotations

from src.consultant.context import BusinessContext, revenue_trend_summary

MIN_SELLER_ORDERS = 5


def answer_sales_trend(ctx: BusinessContext) -> dict:
    trend = revenue_trend_summary(ctx.monthly_revenue)
    recent_str = f"{trend['recent_months'][0]} to {trend['recent_months'][-1]}"
    prior_str = f"{trend['prior_months'][0]} to {trend['prior_months'][-1]}"

    if trend["direction"] == "declining":
        headline = (
            f"Sales ARE declining: {recent_str} revenue ({trend['recent_total']:,.0f} BRL) is "
            f"{trend['pct_change']:.1f}% below {prior_str} ({trend['prior_total']:,.0f} BRL)."
        )
    elif trend["direction"] == "growing":
        headline = (
            f"Sales are NOT declining — they're growing: {recent_str} revenue "
            f"({trend['recent_total']:,.0f} BRL) is {trend['pct_change']:+.1f}% vs {prior_str}."
        )
    else:
        headline = (
            f"Sales aren't declining, but growth has stalled: {recent_str} revenue "
            f"({trend['recent_total']:,.0f} BRL) is only {trend['pct_change']:+.1f}% vs {prior_str} "
            f"({trend['prior_total']:,.0f} BRL) — essentially flat."
        )

    declining_categories = ctx.opportunities[
        (ctx.opportunities["status"] == "comparable") & (ctx.opportunities["yoy_growth_pct"] < -10)
    ].sort_values("yoy_growth_pct")

    details = [
        f"Revenue plateaued because order volume stopped growing and AOV has stayed flat "
        f"throughout 2018 (see Phase 3) — past growth came entirely from more orders, not "
        f"bigger ones, and that driver ran out.",
        f"96.9% of customers have ever placed exactly one order (Phase 4) — there's no large "
        f"repeat-purchase base to fall back on when new-customer growth slows.",
    ]
    if len(declining_categories) > 0:
        cat_list = ", ".join(
            f"{row.category} ({row.yoy_growth_pct:.0f}%)" for row in declining_categories.head(3).itertuples()
        )
        details.append(f"Specific categories in genuine decline (not just slower growth): {cat_list}.")

    recommendation = (
        "Growth has to come from conversion, not retention, given how rare repeat purchase is here: "
        "focus on (1) converting more first-time buyers via the Potential Loyalists segment "
        "(see 'which customers to target'), and (2) promoting the Star/Question-Mark categories "
        "(see 'what products to promote') rather than expecting existing customers to spend more."
    )
    return {"headline": headline, "details": details, "recommendation": recommendation}


def answer_customer_targeting(ctx: BusinessContext) -> dict:
    seg_summary = ctx.segments.groupby("segment").agg(customers=("customer_sk", "count"), revenue=("monetary", "sum"))
    potential = seg_summary.loc["Potential Loyalists"]
    at_risk = seg_summary.loc["At Risk"] if "At Risk" in seg_summary.index else None

    high_priority = ctx.churn[ctx.churn["risk_tier"] == "High Priority"]

    headline = (
        f"Target two groups: {int(potential['customers']):,} 'Potential Loyalists' "
        f"(one order, recent — {potential['revenue']:,.0f} BRL in historical revenue) for "
        f"second-purchase campaigns, and {len(high_priority):,} 'High Priority' churn-risk customers "
        f"for win-back outreach."
    )
    details = [
        "Potential Loyalists are 38.6% of all customers and the same share of revenue (Phase 4) — "
        "the single largest pool of customers still likely to respond to a nudge.",
        f"High Priority churn-risk customers are ranked by an XGBoost model's predicted return "
        f"probability (Phase 6) — contacting this top 5% gives ~7.4x the base return rate vs. a "
        f"random contact list.",
    ]
    if at_risk is not None:
        details.append(
            f"{int(at_risk['customers']):,} 'At Risk' customers (repeat buyers who've gone quiet, "
            f"{at_risk['revenue']:,.0f} BRL historical revenue) are a smaller but higher-value win-back target."
        )

    recommendation = (
        "Don't try to predict high-value customers at signup — Phase 5 showed acquisition-time "
        "signals carry no information about repeat behavior. Instead, act on behavior observed "
        "after the first purchase (recency/frequency), which is exactly what these two lists do."
    )
    return {"headline": headline, "details": details, "recommendation": recommendation}


def answer_product_promotion(ctx: BusinessContext) -> dict:
    stars = ctx.opportunities[ctx.opportunities["quadrant"] == "Star"].sort_values("revenue_compare", ascending=False)
    question_marks = ctx.opportunities[ctx.opportunities["quadrant"] == "Question Mark (High Potential)"].sort_values(
        "yoy_growth_pct", ascending=False
    )

    top_stars = ", ".join(f"{row.category} (+{row.yoy_growth_pct:.0f}% YoY)" for row in stars.head(3).itertuples())
    top_qm = ", ".join(f"{row.category} (+{row.yoy_growth_pct:.0f}% YoY)" for row in question_marks.head(3).itertuples())

    headline = f"Feature the Star categories now ({top_stars}), and test-promote the high-potential ones ({top_qm})."
    details = [
        f"{len(stars)} categories are 'Stars' — already a meaningful revenue share AND growing "
        f"faster than the platform's 134.5% YoY benchmark (Phase 7). These have the best proven payoff.",
        f"{len(question_marks)} categories are 'Question Marks' — growing even faster but still small. "
        f"Worth increased promotion/inventory as a test, not a full commitment yet.",
        "Avoid the 'Dog' categories with genuine negative YoY growth (fashion and physical media, "
        "Phase 7) for promotion spend — that demand is shrinking, not just slow.",
    ]
    recommendation = (
        "Allocate the next marketing push toward the Star list first (proven), and earmark a smaller "
        "test budget for the top Question Marks, re-measuring growth next quarter before scaling further."
    )
    return {"headline": headline, "details": details, "recommendation": recommendation}


def answer_seller_performance(ctx: BusinessContext) -> dict:
    qualified = ctx.dim_seller[ctx.dim_seller["total_orders_fulfilled"] >= MIN_SELLER_ORDERS]
    revenue_threshold = qualified["total_revenue"].quantile(0.75)
    review_threshold = qualified["avg_review_score"].quantile(0.75)

    true_best = qualified[
        (qualified["total_revenue"] >= revenue_threshold) & (qualified["avg_review_score"] >= review_threshold)
    ].sort_values("total_revenue", ascending=False)

    top_revenue_seller = qualified.sort_values("total_revenue", ascending=False).iloc[0]
    caution_sellers = qualified[
        (qualified["total_revenue"] >= revenue_threshold) & (qualified["avg_review_score"] < qualified["avg_review_score"].median())
    ]

    headline = (
        f"{len(true_best)} sellers are top-quartile on BOTH revenue and review score — those are the "
        f"true best performers, not just the highest-revenue ones."
    )
    details = [
        f"Top seller by revenue alone ({top_revenue_seller['seller_id'][:12]}..., "
        f"{top_revenue_seller['total_revenue']:,.0f} BRL) has only a "
        f"{top_revenue_seller['avg_review_score']:.2f}/5 avg review — revenue rank is not a safe "
        f"proxy for quality (Phase 3 finding).",
        f"{len(caution_sellers)} sellers combine high revenue with below-median review scores — "
        f"worth a quality intervention before scaling their volume further.",
    ]
    recommendation = (
        "Use the revenue+review intersection list for any 'featured seller' or co-marketing program. "
        "For the high-revenue/low-review group, address service issues (Phase 3 found delivery "
        "lateness nearly halves review scores) before promoting them further."
    )
    return {"headline": headline, "details": details, "recommendation": recommendation}


def answer_general(ctx: BusinessContext) -> dict:
    trend = revenue_trend_summary(ctx.monthly_revenue)
    headline = (
        f"Business health snapshot: revenue is {trend['direction']} ({trend['pct_change']:+.1f}% over "
        f"the last 3 complete months), {len(ctx.opportunities[ctx.opportunities['quadrant']=='Star'])} "
        f"Star categories, {(ctx.churn['risk_tier']=='High Priority').sum():,} customers flagged as "
        f"high-priority win-back targets."
    )
    details = [
        "Ask one of: 'why are sales decreasing', 'which customers should we target', "
        "'what products should we promote', or 'which sellers perform best' for a focused answer.",
    ]
    return {"headline": headline, "details": details, "recommendation": ""}


_ROUTES = [
    (("declin", "decreas", "drop", "down", "why are sales"), answer_sales_trend),
    (("target", "customer", "retain", "retention"), answer_customer_targeting),
    (("product", "promote", "categor", "stock", "inventory"), answer_product_promotion),
    (("seller", "vendor", "supplier"), answer_seller_performance),
]


def ask(question: str, ctx: BusinessContext) -> dict:
    q = question.lower()
    for keywords, handler in _ROUTES:
        if any(k in q for k in keywords):
            return handler(ctx)
    return answer_general(ctx)
