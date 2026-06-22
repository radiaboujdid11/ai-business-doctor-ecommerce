# Phase 1 — Entity Relationship Diagram

Two loosely-coupled subsystems, joined only at the data-model/business level (not by reliable shared
keys — see [data_dictionary.md](data_dictionary.md#join-risk-note-e-commerce-data-vs-marketing-funnel-data)).

## A. Transactional core (Olist E-Commerce dataset)

```mermaid
erDiagram
    CUSTOMERS {
        string customer_id PK
        string customer_unique_id "person-level id"
        int customer_zip_code_prefix FK
        string customer_city
        string customer_state
    }

    ORDERS {
        string order_id PK
        string customer_id FK
        string order_status
        datetime order_purchase_timestamp
        datetime order_approved_at
        datetime order_delivered_carrier_date
        datetime order_delivered_customer_date
        datetime order_estimated_delivery_date
    }

    ORDER_ITEMS {
        string order_id FK
        int order_item_id PK_part
        string product_id FK
        string seller_id FK
        datetime shipping_limit_date
        float price
        float freight_value
    }

    ORDER_PAYMENTS {
        string order_id FK
        int payment_sequential PK_part
        string payment_type
        int payment_installments
        float payment_value
    }

    ORDER_REVIEWS {
        string review_id
        string order_id FK
        int review_score
        string review_comment_title
        string review_comment_message
        datetime review_creation_date
        datetime review_answer_timestamp
    }

    PRODUCTS {
        string product_id PK
        string product_category_name FK
        float product_name_lenght
        float product_description_lenght
        float product_photos_qty
        float product_weight_g
        float product_length_cm
        float product_height_cm
        float product_width_cm
    }

    CATEGORY_TRANSLATION {
        string product_category_name PK
        string product_category_name_english
    }

    SELLERS {
        string seller_id PK
        int seller_zip_code_prefix FK
        string seller_city
        string seller_state
    }

    GEOLOCATION {
        int geolocation_zip_code_prefix "not unique"
        float geolocation_lat
        float geolocation_lng
        string geolocation_city
        string geolocation_state
    }

    CUSTOMERS ||--|| ORDERS : "places (1:1, customer_id is per-order)"
    ORDERS ||--o{ ORDER_ITEMS : "contains (0 items if canceled before fulfillment)"
    ORDERS ||--o{ ORDER_PAYMENTS : "paid via"
    ORDERS ||--o{ ORDER_REVIEWS : "reviewed by"
    ORDER_ITEMS }o--|| PRODUCTS : "is a"
    ORDER_ITEMS }o--|| SELLERS : "sold by"
    PRODUCTS }o--|| CATEGORY_TRANSLATION : "categorized as (2 categories unmapped)"
    CUSTOMERS }o--o{ GEOLOCATION : "located near (zip prefix, many:many)"
    SELLERS }o--o{ GEOLOCATION : "located near (zip prefix, many:many)"
```

**Key cardinality notes (measured, not assumed):**
- `CUSTOMERS.customer_id → ORDERS`: 1:1 in this dataset (each `customer_id` row was generated for exactly one order). Real repeat-customer behavior lives in `customer_unique_id`, which is many orders → one person.
- `ORDERS → ORDER_ITEMS`: 1:many, but **775 orders have zero items** — mostly orders that never reached fulfillment (`canceled`/`unavailable`).
- `ORDERS → ORDER_REVIEWS`: nominally 1:1 but the raw table has 99,224 rows for 98,673 distinct order_ids — a small number of orders have duplicate review rows.
- `GEOLOCATION` is many-to-many with both `CUSTOMERS` and `SELLERS` through the zip prefix, and contains 261,831 exact duplicate rows — always pre-aggregate to one row per prefix before joining.

## B. Marketing/seller-acquisition funnel (Olist Marketing Funnel dataset)

```mermaid
erDiagram
    MARKETING_LEADS {
        string mql_id PK
        date first_contact_date
        string landing_page_id
        string origin
    }

    CLOSED_DEALS {
        string mql_id FK
        string seller_id "only 45% match SELLERS.seller_id"
        string sdr_id
        string sr_id
        datetime won_date
        string business_segment
        string lead_type
        string lead_behaviour_profile
        string business_type
        float declared_monthly_revenue
    }

    MARKETING_LEADS ||--o| CLOSED_DEALS : "converts to (842 / 8000 = 10.5% win rate)"
```

`CLOSED_DEALS.seller_id` is a **soft/unreliable link** to `SELLERS.seller_id` in subsystem A (only
380/842 resolve). Treat the funnel as analyzed independently (lead source → win rate → rep
performance) rather than chained into the revenue fact table.
