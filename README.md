# AI Business Doctor for E-Commerce

An end-to-end analytics + ML product built on the Olist Brazilian E-Commerce dataset. It diagnoses business health (revenue, customers, products, sellers) and prescribes actions: who to retain, what to promote, what to forecast.

## Project Structure

```
ai-business-doctor-ecommerce/
├── data/
│   ├── raw/          # Original Olist CSVs (untouched, gitignored)
│   ├── interim/       # Cleaned but not yet aggregated tables
│   └── processed/     # Final analytical tables (dim_customer, dim_product, fact_revenue, ...)
├── docs/
│   ├── phase1_data_understanding/
│   │   ├── data_dictionary.md          # Every table: columns, types, PK/FK, meaning
│   │   ├── entity_relationship_diagram.md
│   │   ├── business_data_model.md      # Star schema for analytics
│   │   └── kpi_definitions.md
│   ├── phase3_eda/
│   │   └── insights.md                 # Business findings from Phase 3, with caveats
│   ├── phase4_segmentation/
│   │   └── segmentation.md             # RFM segment definitions, sizes, business actions
│   ├── phase5_clv/
│   │   └── clv.md                      # CLV modeling result: baseline beats XGBoost, and why
│   ├── phase6_churn/
│   │   └── churn.md                    # Churn definition, model vs heuristic, risk tiers/actions
│   ├── phase7_product_opportunity/
│   │   └── opportunities.md            # Category growth/share quadrant, recommended actions
│   ├── phase8_forecasting/
│   │   └── forecasting.md              # Model comparison, tail-cutoff refinement, forward forecast
│   └── phase9_ai_consultant/
│       └── consultant.md               # Rule-based design rationale + example Q&A
├── notebooks/         # Exploration scripts/notebooks, numbered by phase
├── src/
│   ├── config.py      # Central paths and constants
│   ├── data/
│   │   └── loaders.py  # Typed raw-CSV + processed-Parquet readers
│   ├── etl/
│   │   ├── clean.py        # Per-table dedup/dtype/anomaly handling
│   │   ├── dimensions.py    # dim_customer/product/seller/geography/date builders
│   │   ├── fact.py          # fact_order_items builder
│   │   └── pipeline.py      # Orchestrates load -> clean -> build -> write parquet
│   ├── analysis/
│   │   ├── eda.py       # Business aggregations (revenue/customer/product/seller trends)
│   │   └── product_opportunity.py # Category YoY growth + BCG-style quadrant classification
│   ├── features/
│   │   ├── rfm.py        # Recency/Frequency/Monetary + rule-based segment assignment
│   │   ├── clv.py        # Leakage-safe CLV dataset construction (365-day horizon)
│   │   └── churn.py      # Leakage-safe snapshot churn dataset construction (180-day window)
│   ├── models/
│   │   ├── segmentation.py # KMeans clustering, complementary to the rule-based segments
│   │   ├── clv_model.py    # XGBoost CLV regressor, evaluated against a naive baseline
│   │   ├── churn_model.py  # XGBoost churn classifier, risk tiers, lift-at-k evaluation
│   │   └── forecasting.py  # Seasonal-naive / Prophet / XGBoost daily revenue forecasting
│   ├── consultant/
│   │   ├── context.py    # Grounded BusinessContext loader (reads all Phase 1-8 outputs)
│   │   └── qa.py          # Rule-based answer templates + keyword router
│   └── viz/
│       └── plots.py      # Reusable Plotly chart builders, shared with the Phase 10 app
├── app/                # Streamlit application (Phase 10) — no business logic, calls src/ only
│   ├── Home.py           # Entry point + landing overview
│   ├── utils.py           # Cached data loaders, KPI cards, shared CSS (presentation only)
│   └── pages/
│       ├── 1_Executive_Dashboard.py
│       ├── 2_Customer_Segmentation.py
│       ├── 3_CLV_Prediction.py
│       ├── 4_Churn_Prediction.py
│       ├── 5_Product_Opportunities.py
│       ├── 6_Revenue_Forecasting.py
│       └── 7_AI_Consultant.py
├── tests/
│   ├── test_etl.py     # Referential integrity + revenue reconciliation checks
│   ├── test_rfm.py     # RFM scoring + segmentation checks
│   ├── test_clv.py     # CLV censoring + leakage checks
│   ├── test_churn.py   # Churn censoring + leakage + zero-item fallback checks
│   ├── test_product_opportunity.py # Growth-rate + quadrant classification checks
│   ├── test_forecasting.py # Outlier capping + seasonal-naive baseline checks
│   └── test_consultant.py # Revenue-trend classification + question router checks
└── reports/figures/      # Exported charts (HTML/PNG, from notebooks/03-08)
```

**Design principle:** `notebooks/` is for exploration only. Anything reused more than once graduates into `src/` as a tested function. The Streamlit app in `app/` never contains business logic directly — it only calls `src/`.

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Data

This repo does NOT ship the dataset. Download from Kaggle:
- "Brazilian E-Commerce Public Dataset by Olist" (olist_*.csv files)
- "Marketing Funnel by Olist" (olist_marketing_qualified_leads_dataset.csv, olist_closed_deals_dataset.csv)

Place all CSVs directly in `data/raw/`. See [data/raw/README.md](data/raw/README.md) for the exact expected filenames.

Build the analytical tables once the raw CSVs are in place:

```bash
python -m src.etl.pipeline
```

This writes cleaned per-table data to `data/interim/` and the star-schema tables
(`fact_order_items`, `dim_customer`, `dim_product`, `dim_seller`, `dim_geography`, `dim_date`)
to `data/processed/` as Parquet. Run `pytest tests/test_etl.py` to validate referential integrity
and revenue reconciliation against the output.

Then run the business EDA:

```bash
python notebooks/03_eda.py
```

This prints revenue/customer/product/geographic/seller/review findings and writes interactive
charts to `reports/figures/`. See [docs/phase3_eda/insights.md](docs/phase3_eda/insights.md) for
the written-up findings (including the data-window caveat that the first 4 and last 2 months are
a pilot ramp / truncated tail, not real trend signal).

Then run customer segmentation:

```bash
python notebooks/04_segmentation.py
```

This writes `data/processed/dim_customer_segments.parquet` (RFM scores, rule-based segment, and
a KMeans cluster id per customer) and two comparison scatter charts to `reports/figures/`. See
[docs/phase4_segmentation/segmentation.md](docs/phase4_segmentation/segmentation.md) — including
why Frequency uses fixed bins instead of quintiles (96.9% of customers have exactly 1 order).

Then run CLV modeling:

```bash
python notebooks/05_clv.py
```

This trains an XGBoost CLV regressor and evaluates it against a naive "no repeat purchase"
baseline — see [docs/phase5_clv/clv.md](docs/phase5_clv/clv.md) for why **the baseline wins**,
which is itself the actionable finding (acquisition-time signals don't predict repeat behavior;
don't ship a model that looks sophisticated but adds error).

Then run churn prediction:

```bash
python notebooks/06_churn.py
```

This builds a 180-day snapshot churn dataset, trains an XGBoost classifier, and writes
`data/processed/churn_predictions.parquet` (predicted return probability, churn probability, and a
High/Medium/Low risk tier per customer). See
[docs/phase6_churn/churn.md](docs/phase6_churn/churn.md) — including the base-rate reality check
(only 1.15% of customers return within 180 days, even among repeat buyers it's just 4.06%) and how
the model compares to a 2-feature manual heuristic.

Then run product opportunity detection:

```bash
python notebooks/07_product_opportunity.py
```

This classifies each product category into a Star / Cash Cow / Question Mark (High Potential) /
Dog quadrant by year-over-year growth vs. revenue share, and writes
`data/processed/category_opportunities.parquet` plus an interactive quadrant chart to
`reports/figures/`. See
[docs/phase7_product_opportunity/opportunities.md](docs/phase7_product_opportunity/opportunities.md)
for why this is done at category (not product) granularity, and why growth is measured
year-over-year against the platform's own 134.5% baseline rather than against zero.

Then run revenue forecasting:

```bash
python notebooks/08_forecasting.py
```

This compares a seasonal-naive baseline, Prophet, and XGBoost at 7/30/90-day horizons, then
refits on the full series and writes a genuine 90-day forward forecast to
`data/processed/revenue_forecast_90d.parquet` plus a chart to `reports/figures/`. See
[docs/phase8_forecasting/forecasting.md](docs/phase8_forecasting/forecasting.md) — including a
tighter tail cutoff than Phase 3 used (daily forecasting is far more sensitive to the last few
days of truncated data than monthly trend-reading was) and why XGBoost wins at every horizon.

Then run the AI business consultant:

```bash
python notebooks/09_consultant.py
```

This answers the 4 question types from the project spec (why are sales decreasing, who to target,
what to promote, which sellers perform best) using **rule-based templates grounded in the Phase
1-8 outputs** — no LLM, no hallucination risk, every number traceable to a saved parquet file. See
[docs/phase9_ai_consultant/consultant.md](docs/phase9_ai_consultant/consultant.md) for the design
rationale and why the "sales decreasing" handler corrects the question's premise (revenue actually
plateaued, not declined) instead of agreeing with it.

Finally, launch the Streamlit application:

```bash
streamlit run app/Home.py
```

This serves all 7 pages (Executive Dashboard, Customer Segmentation, CLV Prediction, Churn
Prediction, Product Opportunities, Revenue Forecasting, AI Consultant) over the outputs written by
the steps above — run the notebooks at least once first so `data/processed/*.parquet` exists. The
app contains no business logic of its own; every page only calls `src/` and reads saved outputs.

## Status

- [x] Phase 1 — Data Understanding
- [x] Phase 2 — Data Engineering
- [x] Phase 3 — Exploratory Data Analysis
- [x] Phase 4 — Customer Segmentation (RFM + clustering)
- [x] Phase 5 — Customer Lifetime Value
- [x] Phase 6 — Churn Prediction
- [x] Phase 7 — Product Opportunity Detection
- [x] Phase 8 — Revenue Forecasting
- [x] Phase 9 — AI Business Consultant
- [x] Phase 10 — Streamlit Application
- [ ] Phase 11 — Deployment
- [ ] Phase 12 — Portfolio & LinkedIn materials
