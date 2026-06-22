"""Phase 7 — category growth/share analysis and quadrant classification."""
import pandas as pd

from src.config import DATA_PROCESSED_DIR, FIGURES_DIR
from src.data.loaders import load_processed
from src.analysis.product_opportunity import (
    QUADRANT_ACTIONS,
    category_yoy_growth,
    classify_quadrant,
)
from src.viz.plots import growth_share_quadrant_chart

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)


def main() -> None:
    fact = load_processed("fact_order_items")
    dim_product = load_processed("dim_product")

    growth = category_yoy_growth(fact, dim_product)
    classified = classify_quadrant(growth)

    overall_growth = classified["overall_portfolio_growth_pct"].iloc[0]
    print(f"Overall portfolio YoY growth (Jan-Aug 2018 vs Jan-Aug 2017): {overall_growth:.1f}%")
    print(f"Categories excluded as too-small-to-classify: "
          f"{(~classified['eligible_for_classification']).sum()} / {len(classified)}")

    print("\n" + "=" * 80, "\nQUADRANT SIZES")
    print(classified["quadrant"].value_counts())

    for quadrant in ["Star", "Question Mark (High Potential)", "Cash Cow", "Dog"]:
        sub = classified[classified["quadrant"] == quadrant].sort_values("revenue_compare", ascending=False)
        print(f"\n--- {quadrant} ({len(sub)} categories) ---")
        print(sub[["category", "revenue_compare", "yoy_growth_pct", "revenue_share_compare", "avg_review_score"]].head(10).to_string(index=False))

    print("\n" + "=" * 80, "\nNEW / DISCONTINUED CATEGORIES")
    print(classified[classified["status"] != "comparable"][["category", "status", "revenue_base", "revenue_compare"]].to_string(index=False))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    growth_share_quadrant_chart(classified).write_html(FIGURES_DIR / "category_growth_share_quadrant.html")

    out_path = DATA_PROCESSED_DIR / "category_opportunities.parquet"
    classified.to_parquet(out_path, index=False)
    print(f"\nWrote {out_path} ({len(classified):,} rows)")
    print("\nRecommended actions per quadrant:")
    for q, action in QUADRANT_ACTIONS.items():
        print(f"- {q}: {action}")


if __name__ == "__main__":
    main()
