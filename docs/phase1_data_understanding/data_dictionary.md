# Phase 1 — Data Dictionary

Source: Olist Brazilian E-Commerce dataset (9 tables) + Olist Marketing Funnel dataset (2 tables).
All profiling numbers below were measured directly from `data/raw/*.csv` via
[`notebooks/00_phase1_profile.py`](../../notebooks/00_phase1_profile.py) — re-run it any time the data changes.

Dataset window: orders span **2016-09-04 → 2018-10-17**. Marketing funnel leads span
**2017-06-14 → 2018-05-31** (first contact), deals won through 2018-11-14. The two datasets are
**only loosely linked** — see the join-risk note at the bottom.

---

## 1. `customers` — olist_customers_dataset.csv

One row per **order placement event**, not one row per person. 99,441 rows, no nulls, no duplicate rows.

| Column | Type | Description |
|---|---|---|
| `customer_id` | string, **PK** | Surrogate key for this order's customer record. Unique per row (99,441/99,441). |
| `customer_unique_id` | string | The actual person/account. Only 96,096 unique values exist → ~3,300 customers placed more than one order. **Use this column, not `customer_id`, for any repeat-purchase, RFM, CLV, or churn analysis.** |
| `customer_zip_code_prefix` | int | First 5 digits of Brazilian CEP. FK → `geolocation.geolocation_zip_code_prefix` (many-to-many, see geolocation notes). |
| `customer_city` | string | Self-reported city name (free text, not standardized). |
| `customer_state` | string | 2-letter Brazilian state code. |

## 2. `orders` — olist_orders_dataset.csv

The fact table's anchor. 99,441 rows, `order_id` unique. No duplicate rows.

| Column | Type | Description |
|---|---|---|
| `order_id` | string, **PK** | Unique order identifier. |
| `customer_id` | string, **FK** → `customers.customer_id` | 1:1 with this table (every `customer_id` row in `customers` maps to exactly one order). |
| `order_status` | string | `delivered` (96,478 / 97.0%), `shipped` (1,107), `canceled` (625), `unavailable` (609), `invoiced` (314), `processing` (301), `created` (5), `approved` (2). **Only `delivered` orders have reliable delivery timestamps; use this status to filter revenue/CLV calculations.** |
| `order_purchase_timestamp` | datetime | When the order was placed. The canonical "order date" for trend analysis. |
| `order_approved_at` | datetime | Payment approval time. 0.16% null (orders that never got approved, e.g. canceled before payment). |
| `order_delivered_carrier_date` | datetime | Handed to logistics partner. 1.79% null. |
| `order_delivered_customer_date` | datetime | Customer received it. 2.98% null (includes all non-delivered orders). |
| `order_estimated_delivery_date` | datetime | Promised delivery date — compare against actual to compute on-time-delivery rate. |

## 3. `order_items` — olist_order_items_dataset.csv

Line-item grain (one row per product per order). 112,650 rows. **Composite PK** `(order_id, order_item_id)`.

| Column | Type | Description |
|---|---|---|
| `order_id` | string, **FK** → `orders.order_id` | 98,666 distinct orders have at least one item — **775 orders in `orders` have zero items** (mostly `canceled`/`unavailable` status; confirm before treating as a data bug). |
| `order_item_id` | int | Sequence number of the item within the order (1, 2, 3...). Part of composite PK. |
| `product_id` | string, **FK** → `products.product_id` | All values resolve (0 orphans). |
| `seller_id` | string, **FK** → `sellers.seller_id` | All values resolve (0 orphans). |
| `shipping_limit_date` | datetime | Seller's deadline to ship this item to the carrier. |
| `price` | float | Item price in BRL, **excludes freight**. This is the revenue line for product-level analysis. |
| `freight_value` | float | Shipping cost charged for this item. |

## 4. `order_payments` — olist_order_payments_dataset.csv

103,886 rows. **Composite PK** `(order_id, payment_sequential)` — an order can be split across multiple payment installments/methods.

| Column | Type | Description |
|---|---|---|
| `order_id` | string, **FK** → `orders.order_id` | All values resolve. |
| `payment_sequential` | int | Index when a single order used multiple payment methods (rare). |
| `payment_type` | string | `credit_card`, `boleto`, `voucher`, `debit_card`, `not_defined`. |
| `payment_installments` | int | Number of installments chosen (Brazilian credit norm — can be 1–24). |
| `payment_value` | float | Amount paid in this installment record. **Sum per `order_id` to get total order value** — this should reconcile closely with `sum(order_items.price + freight_value)` but is not guaranteed identical (vouchers/discounts cause divergence); reconcile in Phase 2 ETL. |

## 5. `order_reviews` — olist_order_reviews_dataset.csv

99,224 rows. `review_id` is **not** a clean PK — 1,603 rows share a `review_id` with another row (same review duplicated across orders, a known Olist data quirk, e.g. multi-shipment orders). Treat `(review_id, order_id)` as the de-duplication key, or just dedupe on `review_id` keeping first.

| Column | Type | Description |
|---|---|---|
| `review_id` | string | Mostly-unique review identifier (98,410 distinct / 99,224 rows). |
| `order_id` | string, **FK** → `orders.order_id` | 98,673 distinct orders reviewed — note some orders received more than one review row. |
| `review_score` | int (1–5) | Core CSAT metric. |
| `review_comment_title` | string | 88.3% null — most customers don't title their review. |
| `review_comment_message` | string | 58.7% null — free text, candidate for NLP/sentiment work later but out of scope for Phase 1–11 core path. |
| `review_creation_date` | datetime | When the review survey was sent. |
| `review_answer_timestamp` | datetime | When the customer submitted it. |

## 6. `products` — olist_products_dataset.csv

32,951 rows, `product_id` unique, no duplicate rows.

| Column | Type | Description |
|---|---|---|
| `product_id` | string, **PK** | |
| `product_category_name` | string | Portuguese category name. 1.85% null. **FK → `category_translation.product_category_name`, with 2 categories (`pc_gamer`, `portateis_cozinha_e_preparadores_de_alimentos`) that exist in `products` but have no row in the translation table** — handle as "Other/Unmapped" in ETL, don't silently drop. |
| `product_name_lenght` | float | Character count of product title (sic — original dataset typo "lenght", kept as-is to match raw column name). 1.85% null. |
| `product_description_lenght` | float | Character count of description. 1.85% null. |
| `product_photos_qty` | float | Number of photos listed. 1.85% null. |
| `product_weight_g` | float | Grams. 0.01% null (2 rows). |
| `product_length_cm` / `height_cm` / `width_cm` | float | Package dimensions. 0.01% null. |

## 7. `sellers` — olist_sellers_dataset.csv

3,095 rows, `seller_id` unique, no nulls, no duplicates.

| Column | Type | Description |
|---|---|---|
| `seller_id` | string, **PK** | |
| `seller_zip_code_prefix` | int | FK → `geolocation.geolocation_zip_code_prefix` (many-to-many). |
| `seller_city` | string | Free text. |
| `seller_state` | string | 2-letter state code. |

## 8. `geolocation` — olist_geolocation_dataset.csv

**Not an entity table** — it's a zip-prefix → lat/lng lookup with heavy redundancy: 1,000,163 rows but only 19,015 distinct zip prefixes, and 261,831 fully-duplicate rows. Multiple lat/lng pairs exist per prefix (different exact addresses sharing the same 5-digit prefix).

| Column | Type | Description |
|---|---|---|
| `geolocation_zip_code_prefix` | int | **Not unique** — many-to-many with both `customers` and `sellers`. |
| `geolocation_lat` / `lng` | float | Coordinates. |
| `geolocation_city` / `geolocation_state` | string | Free text / state code. |

**ETL requirement:** collapse to one row per `zip_code_prefix` (e.g. mean lat/lng, mode city/state) before joining to customers/sellers — joining the raw table explodes row counts.

## 9. `product_category_name_translation` — product_category_name_translation.csv

71 rows, clean lookup table, `product_category_name` unique.

| Column | Type | Description |
|---|---|---|
| `product_category_name` | string, **PK** | Portuguese name, FK target from `products`. |
| `product_category_name_english` | string | English translation — use this for all charts/labels. |

## 10. `marketing_qualified_leads` — olist_marketing_qualified_leads_dataset.csv

8,000 rows, `mql_id` unique, no duplicate rows. Top of the **seller acquisition funnel** (separate from the customer-facing e-commerce data).

| Column | Type | Description |
|---|---|---|
| `mql_id` | string, **PK** | |
| `first_contact_date` | date | When the lead first engaged. Range 2017-06-14 → 2018-05-31. |
| `landing_page_id` | string | Marketing landing page identifier (anonymized). |
| `origin` | string | Acquisition channel (organic_search, paid_search, social, direct_traffic, email, referral, ...). 0.75% null. |

## 11. `closed_deals` — olist_closed_deals_dataset.csv

842 rows — the leads that **converted into onboarded sellers**. `mql_id` and `seller_id` are both unique per row (1:1:1 between lead, deal, and seller in this table).

| Column | Type | Description |
|---|---|---|
| `mql_id` | string, **FK** → `marketing_leads.mql_id` | All 842 resolve (0 orphans). |
| `seller_id` | string | Anonymized seller id assigned at deal closure. **Only 380/842 (45%) match a `seller_id` in the main `sellers` table** — see join-risk note below. |
| `sdr_id` / `sr_id` | string | Internal sales rep identifiers (sales development rep / sales rep). |
| `won_date` | datetime | When the deal closed. Range 2017-12-05 → 2018-11-14. |
| `business_segment`, `lead_type`, `lead_behaviour_profile`, `business_type` | string | Lead qualification attributes from the sales CRM. 0–21% null. |
| `has_company`, `has_gtin`, `average_stock`, `declared_product_catalog_size` | mixed | Self-declared by the lead during the sales process. **>90% null** — treat as optional enrichment, not core features. |
| `declared_monthly_revenue` | float | Self-declared revenue, 0% null but likely contains many legitimate zeros (unverified declared values) — sanity-check distribution in Phase 2 before using as a feature. |

---

## Join-risk note: e-commerce data vs. marketing funnel data

Only **380 of 842** (45%) `closed_deals.seller_id` values exist in the operational `sellers` table.
This means the marketing funnel dataset is **largely a separate universe** from the transactional
dataset — most converted leads either haven't sold yet, sell under a different id, or fall outside
this transactional snapshot's time window. **Implication for later phases:** analyze the funnel
(lead → deal conversion rate, channel performance, sales rep performance) on its own; do not assume
every closed deal will have order history, and report the match rate whenever the two are joined.
