# Phase 1 — Business Data Model (Star Schema)

The 9 raw transactional tables are normalized (3NF) and fine for storage, but every downstream
phase (EDA, RFM, CLV, churn, forecasting) needs fast aggregation by customer/product/time. Phase 2
will materialize this into a star schema. This document defines the target shape; Phase 2 builds it.

## Grain decision

The atomic fact grain is **one row per order item** (`order_id` + `order_item_id`), because:
- it's the finest grain available that ties price, product, seller, and order together
- revenue, AOV, product performance, and seller performance all roll up cleanly from it
- order-level facts (payment, review, delivery) join in at `order_id` without fan-out, since we
  aggregate payments to one total per order before joining

## Fact table

### `fact_order_items` (grain: 1 row per order item)

| Column | Source | Notes |
|---|---|---|
| `order_item_sk` | generated | surrogate key (`order_id` + `order_item_id`) |
| `order_id` | order_items | FK to order-level attributes |
| `order_item_id` | order_items | line number |
| `customer_sk` | customers.customer_unique_id | **use the person-level id, not the per-order `customer_id`** |
| `product_id` | order_items | FK → dim_product |
| `seller_id` | order_items | FK → dim_seller |
| `order_purchase_date` | orders | FK → dim_date; truncated to date for join, full timestamp kept as a measure |
| `order_status` | orders | filter dimension — revenue should default to `delivered` unless explicitly analyzing cancellations |
| `price` | order_items | revenue measure, excl. freight |
| `freight_value` | order_items | shipping cost measure |
| `payment_value_share` | derived | this item's price as a % of the order's `sum(price)`, multiplied by the order's total `payment_value` — apportions payment (which includes any discount/voucher delta) down to item grain |
| `review_score` | order_reviews | order-level review score, joined down to every item in the order (acceptable duplication for a star schema fact) |
| `delivery_days` | derived | `order_delivered_customer_date - order_purchase_timestamp`, null if not delivered |
| `is_late` | derived | `order_delivered_customer_date > order_estimated_delivery_date`, null if not delivered |

**Why apportion payment instead of just using `price`:** `sum(payment_value)` per order and
`sum(price + freight_value)` per order are not guaranteed to match exactly (vouchers, rounding).
For true revenue reporting, payments are the cash actually collected — apportioning keeps
order-level cash truth while staying at item grain for product analysis. Document the
reconciliation check in Phase 2's ETL validation step.

## Dimension tables

### `dim_customer` (grain: 1 row per `customer_unique_id`)
Built by aggregating `customers` + `orders` + `fact_order_items` in Phase 2 — this is the table RFM,
CLV, and churn all key off of.

| Column | Description |
|---|---|
| `customer_sk` (= `customer_unique_id`) | PK |
| `first_order_date`, `last_order_date` | min/max purchase timestamp across all their orders |
| `total_orders` | count of distinct `order_id` |
| `total_revenue` | sum of apportioned payment value |
| `customer_state`, `customer_city` | most recent known location |
| `customer_zip_code_prefix` | FK → dim_geography |

### `dim_product` (grain: 1 row per `product_id`)

| Column | Description |
|---|---|
| `product_id` | PK |
| `product_category_name_english` | joined via `category_translation`; `'unmapped'` for the 2 categories with no translation row, `'unknown'` for null category |
| `product_weight_g`, dimensions | physical attributes, useful for freight/logistics analysis |
| `total_units_sold`, `total_revenue`, `avg_review_score` | rolled up from `fact_order_items` in Phase 2 |

### `dim_seller` (grain: 1 row per `seller_id`)

| Column | Description |
|---|---|
| `seller_id` | PK |
| `seller_state`, `seller_city` | |
| `total_orders_fulfilled`, `total_revenue`, `avg_review_score`, `avg_delivery_days` | rolled up in Phase 2 — basis for seller performance scoring |

### `dim_geography` (grain: 1 row per `zip_code_prefix`)
Built by collapsing the raw `geolocation` table (mean lat/lng, modal city/state per prefix) —
required because the raw table is many-to-many and full of duplicates (see ERD notes).

### `dim_date` (grain: 1 row per calendar date)
Standard date dimension spanning 2016-09-04 → 2018-10-17+, with year/month/week/day-of-week/holiday
flags (Brazilian national holidays — relevant since order volume likely dips around them).

## Secondary star: marketing funnel (kept separate, per the join-risk note in the ERD)

### `fact_closed_deals` (grain: 1 row per closed deal)
Source = `closed_deals`, enriched with `marketing_leads.origin` and `first_contact_date` via
`mql_id`. Measures: `days_to_close` (`won_date - first_contact_date`), `declared_monthly_revenue`.

### `dim_lead_source`
`origin`, `landing_page_id` from `marketing_leads` — funnel conversion analysis (lead → deal rate
by channel) lives here, independent of the transactional star.

## Why this shape

This is the standard Kimball pattern for an analytics layer that has to serve very different
consumers cheaply: BI dashboards (Phase 3 EDA), feature stores for ML (Phases 4–7), and an LLM
"consultant" (Phase 9) that needs pre-aggregated, named, business-readable tables rather than raw
normalized joins it would have to reconstruct each time.
