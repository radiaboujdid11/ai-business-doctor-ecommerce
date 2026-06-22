"""Phase 3 — runs the business EDA over the Phase 2 star schema, saves charts
to reports/figures/, and prints the numeric summary used to write
docs/phase3_eda/insights.md. Exploration script — logic lives in src/analysis
and src/viz so the Streamlit app can reuse it.
"""
import pandas as pd

from src.config import FIGURES_DIR
from src.data.loaders import load_all_processed, load_orders, load_customers
from src.analysis import eda
from src.viz import plots

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)


def main() -> None:
    tables = load_all_processed()
    fact = tables["fact_order_items"]
    dim_customer = tables["dim_customer"]
    dim_product = tables["dim_product"]
    dim_seller = tables["dim_seller"]

    orders_raw = load_orders()
    customers_raw = load_customers()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80, "\nREVENUE & ORDER TRENDS (monthly)")
    revenue_trend = eda.revenue_trend(fact, freq="ME")
    print(revenue_trend.to_string(index=False))
    plots.revenue_trend_chart(revenue_trend).write_html(FIGURES_DIR / "revenue_trend.html")
    plots.aov_trend_chart(revenue_trend).write_html(FIGURES_DIR / "aov_trend.html")

    print("\n" + "=" * 80, "\nORDER STATUS BREAKDOWN")
    status_breakdown = eda.order_status_breakdown(orders_raw)
    print(status_breakdown.to_string(index=False))
    plots.order_status_chart(status_breakdown).write_html(FIGURES_DIR / "order_status.html")

    print("\n" + "=" * 80, "\nCUSTOMER TREND (monthly, new vs returning)")
    customer_trend = eda.customer_trend(orders_raw, customers_raw, freq="ME")
    print(customer_trend.tail(12).to_string(index=False))
    plots.customer_trend_chart(customer_trend).write_html(FIGURES_DIR / "customer_trend.html")

    print("\n" + "=" * 80, "\nTOP 15 PRODUCT CATEGORIES BY REVENUE")
    category_perf = eda.product_category_performance(fact, dim_product)
    print(category_perf.head(15).to_string(index=False))
    plots.category_revenue_chart(category_perf).write_html(FIGURES_DIR / "category_revenue.html")

    print("\n" + "=" * 80, "\nREVENUE BY STATE")
    state_rev = eda.revenue_by_state(fact, dim_customer)
    print(state_rev.to_string(index=False))
    plots.state_revenue_chart(state_rev).write_html(FIGURES_DIR / "state_revenue.html")

    print("\n" + "=" * 80, "\nFREIGHT RATIO BY STATE (top 10 highest)")
    freight_ratio = eda.freight_ratio_by_state(fact, dim_customer)
    print(freight_ratio.head(10).to_string(index=False))

    print("\n" + "=" * 80, "\nSELLER LEADERBOARD")
    leaderboard = eda.seller_leaderboard(dim_seller, min_orders=5)
    print("\n-- Top 10 by revenue --")
    print(leaderboard["top_by_revenue"][["seller_id", "seller_state", "total_revenue", "total_orders_fulfilled", "avg_review_score"]].to_string(index=False))
    print("\n-- Top 10 by review score (>=5 orders) --")
    print(leaderboard["top_by_review_score"][["seller_id", "avg_review_score", "total_orders_fulfilled"]].to_string(index=False))
    print("\n-- Bottom 10 by review score (>=5 orders) --")
    print(leaderboard["bottom_by_review_score"][["seller_id", "avg_review_score", "total_orders_fulfilled"]].to_string(index=False))
    plots.seller_revenue_chart(leaderboard["top_by_revenue"]).write_html(FIGURES_DIR / "seller_revenue.html")

    print("\n" + "=" * 80, "\nREVIEW SCORE DISTRIBUTION")
    review_dist = eda.review_score_distribution(fact)
    print(review_dist.to_string(index=False))
    plots.review_score_chart(review_dist).write_html(FIGURES_DIR / "review_distribution.html")

    print("\n" + "=" * 80, "\nREVIEW SCORE vs DELIVERY EXPERIENCE")
    review_delivery = eda.review_vs_delivery(fact)
    print(f"correlation(review_score, delivery_days) = {review_delivery['correlation']:.4f}")
    print(review_delivery["avg_score_by_lateness"])
    plots.review_vs_lateness_chart(review_delivery["avg_score_by_lateness"]).write_html(
        FIGURES_DIR / "review_vs_lateness.html"
    )

    print(f"\nFigures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
