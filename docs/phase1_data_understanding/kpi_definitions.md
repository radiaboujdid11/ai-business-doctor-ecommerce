# Phase 1 — KPI Definitions

Every KPI below states its formula, the source table(s)/grain it's computed from, and which later
phase consumes it, so Phase 2's ETL knows exactly what to materialize and Phase 3+ can cite a single
source of truth instead of re-deriving definitions.

## Revenue & Orders

| KPI | Formula | Source | Used by |
|---|---|---|---|
| **Gross Revenue** | `sum(payment_value)` for `order_status = 'delivered'` | fact_order_items / order_payments | Phase 3, 8 |
| **Net Item Revenue** | `sum(price)` (excl. freight) | fact_order_items | Phase 3, 7 |
| **Average Order Value (AOV)** | `Gross Revenue / count(distinct order_id)` | fact_order_items | Phase 3 |
| **Order Volume** | `count(distinct order_id)` per period | orders | Phase 3, 8 |
| **Order Cancellation Rate** | `count(order_status='canceled') / count(all orders)` | orders | Phase 3 |
| **Items per Order** | `count(order_item_id) / count(distinct order_id)` | order_items | Phase 3 |

## Delivery & Fulfillment

| KPI | Formula | Source | Used by |
|---|---|---|---|
| **Avg Delivery Time (days)** | `mean(order_delivered_customer_date - order_purchase_timestamp)`, delivered orders only | orders | Phase 3 |
| **On-Time Delivery Rate** | `count(delivered_customer_date <= estimated_delivery_date) / count(delivered orders)` | orders | Phase 3, seller scoring |

## Customer

| KPI | Formula | Source | Used by |
|---|---|---|---|
| **Active Customers** | `count(distinct customer_unique_id)` with ≥1 order in period | dim_customer | Phase 3 |
| **Repeat Purchase Rate** | `count(customer_unique_id with total_orders > 1) / count(distinct customer_unique_id)` | dim_customer | Phase 3, 4 |
| **Recency (R)** | `reference_date - last_order_date`, per customer | dim_customer | Phase 4 (RFM) |
| **Frequency (F)** | `total_orders`, per customer | dim_customer | Phase 4 (RFM) |
| **Monetary (M)** | `total_revenue`, per customer | dim_customer | Phase 4 (RFM) |
| **Customer Lifetime Value (CLV)** | predicted cumulative future `payment_value` per customer (model output, not a raw aggregate) | model | Phase 5 |
| **Churn Rate** | `count(customers with no order in last N days) / count(active customers as of N days ago)` — exact `N` to be defined in Phase 6 from the observed inter-purchase-time distribution | dim_customer | Phase 6 |

## Product

| KPI | Formula | Source | Used by |
|---|---|---|---|
| **Units Sold** | `count(order_item_id)` per product/category, delivered orders | fact_order_items | Phase 3, 7 |
| **Product Revenue** | `sum(price)` per product/category | fact_order_items | Phase 3, 7 |
| **Category Growth Rate** | `(revenue_current_period - revenue_prior_period) / revenue_prior_period`, by category | fact_order_items + dim_date | Phase 7 |
| **Avg Review Score (product)** | `mean(review_score)` for orders containing the product | fact_order_items + order_reviews | Phase 3, 7 |

## Seller

| KPI | Formula | Source | Used by |
|---|---|---|---|
| **Seller Revenue** | `sum(price)` per seller | fact_order_items | Phase 3 |
| **Seller Avg Review Score** | `mean(review_score)` across the seller's orders | fact_order_items + order_reviews | Phase 3 |
| **Seller On-Time Rate** | same as On-Time Delivery Rate, filtered to seller's order items | fact_order_items + orders | Phase 3 |

## Geographic

| KPI | Formula | Source | Used by |
|---|---|---|---|
| **Revenue by State** | `sum(price)` grouped by `customer_state` | fact_order_items + dim_customer | Phase 3 |
| **Avg Freight % of Order** | `mean(freight_value / (price + freight_value))`, by state | fact_order_items | Phase 3 |

## Marketing Funnel (separate from the transactional KPIs above)

| KPI | Formula | Source | Used by |
|---|---|---|---|
| **Lead-to-Deal Conversion Rate** | `count(distinct mql_id in closed_deals) / count(distinct mql_id in marketing_leads)` — measured at **10.5%** (842/8,000) on current data | marketing_leads + closed_deals | Phase 3 |
| **Avg Days to Close** | `mean(won_date - first_contact_date)` | closed_deals + marketing_leads | Phase 3 |
| **Conversion Rate by Channel** | conversion rate above, grouped by `origin` | marketing_leads + closed_deals | Phase 3, 9 |

## Reference date convention

RFM/CLV/churn all need a fixed "as of" reference date. Since the dataset is historical
(last order 2018-10-17), use **`max(order_purchase_timestamp)` from the loaded data** as the
reference date rather than `today()` — this is decided now so Phase 4–6 don't each pick a different
convention.
