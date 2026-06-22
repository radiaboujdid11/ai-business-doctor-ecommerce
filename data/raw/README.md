# Expected raw files

Place these CSVs directly in this folder (not gitignored from the repo's perspective, but the
folder's contents are — see root `.gitignore`). Filenames must match exactly; `src/config.py`
references them by name.

From "Brazilian E-Commerce Public Dataset by Olist":
- `olist_customers_dataset.csv`
- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_order_payments_dataset.csv`
- `olist_order_reviews_dataset.csv`
- `olist_products_dataset.csv`
- `olist_sellers_dataset.csv`
- `olist_geolocation_dataset.csv`
- `product_category_name_translation.csv`

From "Marketing Funnel by Olist":
- `olist_marketing_qualified_leads_dataset.csv`
- `olist_closed_deals_dataset.csv`

See [docs/phase1_data_understanding/data_dictionary.md](../../docs/phase1_data_understanding/data_dictionary.md)
for what's inside each file.
