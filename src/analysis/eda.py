"""Phase 3 — reusable business aggregations over the Phase 2 star schema.

Pure pandas in, pandas out: these functions hold no plotting logic so the
Streamlit app (Phase 10) can call the exact same aggregations the EDA notebook
uses, instead of re-deriving them.
"""
from __future__ import annotations

import pandas as pd


def order_level(fact: pd.DataFrame) -> pd.DataFrame:
    """Collapse the item-grain fact table to one row per order.

    `fact_order_items` duplicates order-level attributes (review_score,
    delivery_days, order_status) across every item in the order — aggregating
    revenue/order counts straight off the item-grain table would double count
    multi-item orders. Use this whenever the question is about orders, not items.
    """
    return fact.groupby("order_id").agg(
        customer_sk=("customer_sk", "first"),
        order_purchase_timestamp=("order_purchase_timestamp", "first"),
        order_status=("order_status", "first"),
        revenue=("payment_value_share", "sum"),
        item_price_total=("price", "sum"),
        freight_total=("freight_value", "sum"),
        review_score=("review_score", "first"),
        delivery_days=("delivery_days", "first"),
        is_late=("is_late", "first"),
        n_items=("order_item_id", "count"),
    ).reset_index()


def revenue_trend(fact: pd.DataFrame, freq: str = "ME") -> pd.DataFrame:
    """Revenue, order volume, and AOV per period."""
    orders = order_level(fact).set_index("order_purchase_timestamp")
    trend = orders.resample(freq).agg(revenue=("revenue", "sum"), orders=("order_id", "nunique"))
    trend["aov"] = trend["revenue"] / trend["orders"]
    return trend.reset_index().rename(columns={"order_purchase_timestamp": "period"})


def order_status_breakdown(orders_raw: pd.DataFrame) -> pd.DataFrame:
    """Status mix across ALL orders (including the 775 with zero items),
    so cancellation/unavailability rates aren't underestimated."""
    counts = orders_raw["order_status"].value_counts().rename("orders")
    pct = (counts / counts.sum() * 100).rename("pct")
    return pd.concat([counts, pct], axis=1).reset_index(names="order_status")


def customer_trend(orders_raw: pd.DataFrame, customers: pd.DataFrame, freq: str = "ME") -> pd.DataFrame:
    """New vs. returning customers per period, keyed on the person-level id."""
    df = orders_raw.merge(
        customers[["customer_id", "customer_unique_id"]], on="customer_id", how="left"
    )
    active = (
        df.set_index("order_purchase_timestamp")
        .resample(freq)["customer_unique_id"]
        .nunique()
        .rename("active_customers")
    )
    active.index.name = "period"

    first_order_date = df.groupby("customer_unique_id")["order_purchase_timestamp"].min()
    new_customers = (
        first_order_date.rename("first_order_date")
        .reset_index()
        .set_index("first_order_date")
        .resample(freq)
        .size()
        .rename("new_customers")
    )
    new_customers.index.name = "period"

    trend = pd.concat([active, new_customers], axis=1).fillna(0)
    trend["returning_customers"] = (trend["active_customers"] - trend["new_customers"]).clip(lower=0)
    return trend.reset_index()


def product_category_performance(fact: pd.DataFrame, dim_product: pd.DataFrame) -> pd.DataFrame:
    """Revenue, units sold, and average review score per product category."""
    df = fact.merge(
        dim_product[["product_id", "product_category_name_english"]], on="product_id", how="left"
    )
    return (
        df.groupby("product_category_name_english")
        .agg(
            revenue=("payment_value_share", "sum"),
            units_sold=("order_item_id", "count"),
            avg_review_score=("review_score", "mean"),
        )
        .sort_values("revenue", ascending=False)
        .reset_index()
        .rename(columns={"product_category_name_english": "category"})
    )


def revenue_by_state(fact: pd.DataFrame, dim_customer: pd.DataFrame) -> pd.DataFrame:
    """Revenue, order count, and distinct customers per customer state."""
    df = fact.merge(
        dim_customer[["customer_sk", "customer_state"]], on="customer_sk", how="left"
    )
    return (
        df.groupby("customer_state")
        .agg(
            revenue=("payment_value_share", "sum"),
            orders=("order_id", "nunique"),
            customers=("customer_sk", "nunique"),
        )
        .sort_values("revenue", ascending=False)
        .reset_index()
    )


def freight_ratio_by_state(fact: pd.DataFrame, dim_customer: pd.DataFrame) -> pd.DataFrame:
    """Average freight cost as a share of (price + freight), per state —
    a proxy for how logistics cost erodes margin by region."""
    df = fact.merge(
        dim_customer[["customer_sk", "customer_state"]], on="customer_sk", how="left"
    )
    df["freight_ratio"] = df["freight_value"] / (df["price"] + df["freight_value"])
    return (
        df.groupby("customer_state")["freight_ratio"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )


def seller_leaderboard(dim_seller: pd.DataFrame, min_orders: int = 5) -> dict[str, pd.DataFrame]:
    """Top sellers by revenue, and best/worst by review score among sellers
    with at least `min_orders` fulfilled (avoids noisy scores from 1-order sellers)."""
    qualified = dim_seller[dim_seller["total_orders_fulfilled"] >= min_orders]
    return {
        "top_by_revenue": dim_seller.sort_values("total_revenue", ascending=False).head(10),
        "top_by_review_score": qualified.sort_values("avg_review_score", ascending=False).head(10),
        "bottom_by_review_score": qualified.sort_values("avg_review_score", ascending=True).head(10),
    }


def review_score_distribution(fact: pd.DataFrame) -> pd.DataFrame:
    orders = order_level(fact)
    counts = orders["review_score"].value_counts().sort_index().rename("orders")
    pct = (counts / counts.sum() * 100).rename("pct")
    return pd.concat([counts, pct], axis=1).reset_index(names="review_score")


def review_vs_delivery(fact: pd.DataFrame) -> dict:
    """Relationship between delivery experience and review score, for
    delivered orders with a known (non-anomalous) delivery time."""
    orders = order_level(fact).dropna(subset=["review_score", "delivery_days"])
    corr = orders["review_score"].corr(orders["delivery_days"])
    by_lateness = orders.groupby("is_late")["review_score"].mean()
    return {"correlation": corr, "avg_score_by_lateness": by_lateness, "orders": orders}
