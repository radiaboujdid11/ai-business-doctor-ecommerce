"""Quick profiling script for Phase 1 data understanding.
Run once to print schema, row counts, null %, and key cardinality for every raw table.
Not part of the production pipeline - exploration only.
"""
import pandas as pd

from src.config import DATA_RAW_DIR, RAW_FILES

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)


def profile(name: str, path: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_RAW_DIR / path)
    print(f"\n{'=' * 80}\n{name}  ({path})\nrows={len(df):,}  cols={df.shape[1]}")
    print(df.dtypes)
    print("\nnull %:")
    print((df.isna().mean() * 100).round(2))
    print("\nduplicate rows (full):", df.duplicated().sum())
    return df


if __name__ == "__main__":
    dfs = {}
    for name, fname in RAW_FILES.items():
        dfs[name] = profile(name, fname)

    print(f"\n{'=' * 80}\nKEY CARDINALITY CHECKS")
    print("customers: unique customer_id =", dfs["customers"]["customer_id"].nunique(), "/ rows", len(dfs["customers"]))
    print("customers: unique customer_unique_id =", dfs["customers"]["customer_unique_id"].nunique())
    print("orders: unique order_id =", dfs["orders"]["order_id"].nunique(), "/ rows", len(dfs["orders"]))
    print("orders: unique customer_id =", dfs["orders"]["customer_id"].nunique())
    print("order_items: unique (order_id,order_item_id) =",
          dfs["order_items"].drop_duplicates(["order_id", "order_item_id"]).shape[0], "/ rows", len(dfs["order_items"]))
    print("order_items: unique order_id =", dfs["order_items"]["order_id"].nunique())
    print("order_payments: unique (order_id,payment_sequential) =",
          dfs["order_payments"].drop_duplicates(["order_id", "payment_sequential"]).shape[0], "/ rows", len(dfs["order_payments"]))
    print("order_reviews: unique review_id =", dfs["order_reviews"]["review_id"].nunique(), "/ rows", len(dfs["order_reviews"]))
    print("order_reviews: unique order_id =", dfs["order_reviews"]["order_id"].nunique())
    print("products: unique product_id =", dfs["products"]["product_id"].nunique(), "/ rows", len(dfs["products"]))
    print("sellers: unique seller_id =", dfs["sellers"]["seller_id"].nunique(), "/ rows", len(dfs["sellers"]))
    print("geolocation: unique zip_code_prefix =", dfs["geolocation"]["geolocation_zip_code_prefix"].nunique(), "/ rows", len(dfs["geolocation"]))
    print("marketing_leads: unique mql_id =", dfs["marketing_leads"]["mql_id"].nunique(), "/ rows", len(dfs["marketing_leads"]))
    print("closed_deals: unique mql_id =", dfs["closed_deals"]["mql_id"].nunique(), "/ rows", len(dfs["closed_deals"]))
    print("closed_deals: unique seller_id =", dfs["closed_deals"]["seller_id"].nunique())

    print(f"\n{'=' * 80}\nORDER STATUS VALUES")
    print(dfs["orders"]["order_status"].value_counts())

    print(f"\n{'=' * 80}\nDATE RANGE")
    ts = pd.to_datetime(dfs["orders"]["order_purchase_timestamp"])
    print("orders span:", ts.min(), "->", ts.max())

    print(f"\n{'=' * 80}\nREFERENTIAL INTEGRITY CHECKS")
    print("order_items.order_id not in orders:",
          (~dfs["order_items"]["order_id"].isin(dfs["orders"]["order_id"])).sum())
    print("order_items.product_id not in products:",
          (~dfs["order_items"]["product_id"].isin(dfs["products"]["product_id"])).sum())
    print("order_items.seller_id not in sellers:",
          (~dfs["order_items"]["seller_id"].isin(dfs["sellers"]["seller_id"])).sum())
    print("orders.customer_id not in customers:",
          (~dfs["orders"]["customer_id"].isin(dfs["customers"]["customer_id"])).sum())
    print("order_payments.order_id not in orders:",
          (~dfs["order_payments"]["order_id"].isin(dfs["orders"]["order_id"])).sum())
    print("order_reviews.order_id not in orders:",
          (~dfs["order_reviews"]["order_id"].isin(dfs["orders"]["order_id"])).sum())
    print("closed_deals.mql_id not in marketing_leads:",
          (~dfs["closed_deals"]["mql_id"].isin(dfs["marketing_leads"]["mql_id"])).sum())
    print("products.category not translated:",
          (~dfs["products"]["product_category_name"].isin(dfs["category_translation"]["product_category_name"]) & dfs["products"]["product_category_name"].notna()).sum())
