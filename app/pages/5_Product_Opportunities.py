import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from utils import callout, get_parquet, inject_css, kpi_row, page_header

from src.analysis.product_opportunity import QUADRANT_ACTIONS
from src.viz.plots import growth_share_quadrant_chart

st.set_page_config(page_title="Product Opportunities", layout="wide")
inject_css()
page_header(
    "Product Opportunity Detection",
    "Category growth/share matrix, Jan-Aug 2018 vs. Jan-Aug 2017 (Phase 7).",
)

opportunities = get_parquet("data/processed/category_opportunities.parquet")
eligible = opportunities[opportunities["eligible_for_classification"]]
overall_growth = eligible["overall_portfolio_growth_pct"].iloc[0]

callout(
    f"Overall platform grew {overall_growth:.1f}% YoY over this period. Every category below is "
    f"judged against that bar, not against zero — a category at +50% YoY is still losing relative "
    f"ground. Categories under 2,000 BRL base revenue are excluded as too noisy to classify."
)

quadrant_counts = eligible["quadrant"].value_counts()
kpi_row(
    [
        ("Stars", f"{quadrant_counts.get('Star', 0)}", None),
        ("Question Marks", f"{quadrant_counts.get('Question Mark (High Potential)', 0)}", None),
        ("Cash Cows", f"{quadrant_counts.get('Cash Cow', 0)}", None),
        ("Dogs", f"{quadrant_counts.get('Dog', 0)}", None),
    ]
)

st.subheader("Growth/Share Matrix")
st.plotly_chart(growth_share_quadrant_chart(opportunities), use_container_width=True)

st.subheader("Explore by Quadrant")
selected_quadrant = st.selectbox("Choose a quadrant", list(QUADRANT_ACTIONS.keys()))
callout(QUADRANT_ACTIONS[selected_quadrant])

quadrant_table = opportunities[opportunities["quadrant"] == selected_quadrant].sort_values(
    "revenue_compare", ascending=False
)
st.dataframe(
    quadrant_table[["category", "revenue_compare", "yoy_growth_pct", "revenue_share_compare", "avg_review_score"]],
    hide_index=True, use_container_width=True,
    column_config={
        "revenue_compare": st.column_config.NumberColumn("2018 Revenue (BRL)", format="%.0f"),
        "yoy_growth_pct": st.column_config.NumberColumn("YoY Growth %", format="%.1f%%"),
        "revenue_share_compare": st.column_config.NumberColumn("Revenue Share %", format="%.2f%%"),
        "avg_review_score": st.column_config.NumberColumn("Avg Review", format="%.2f"),
    },
)
