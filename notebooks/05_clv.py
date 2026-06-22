"""Phase 5 — builds the CLV dataset, trains an XGBoost regressor, evaluates it
against the naive no-repeat baseline, and explains predictions with SHAP.
"""
import numpy as np
import pandas as pd
import shap

from src.config import DATA_INTERIM_DIR, DATA_PROCESSED_DIR, FIGURES_DIR
from src.data.loaders import load_processed
from src.features.clv import build_clv_dataset
from src.models import clv_model

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)


def main() -> None:
    dim_customer = load_processed("dim_customer")
    dim_product = load_processed("dim_product")
    fact = load_processed("fact_order_items")
    order_payments = pd.read_parquet(DATA_INTERIM_DIR / "order_payments.parquet")

    clv_df = build_clv_dataset(dim_customer, fact, order_payments, dim_product, horizon_days=365)
    print(f"Eligible customers for CLV modeling: {len(clv_df):,} / {len(dim_customer):,}")
    print(f"Customers with any revenue beyond their first order: "
          f"{(clv_df['clv_365d'] > clv_df['first_order_value'] + 0.01).mean() * 100:.1f}%")

    X, y_log, baseline = clv_model.prepare_model_matrix(clv_df)
    X_train, X_test, y_train, y_test, baseline_train, baseline_test = clv_model.split(X, y_log, baseline)

    model = clv_model.train(X_train, y_train)

    print("\n" + "=" * 80, "\nMODEL vs NAIVE BASELINE (test set, original BRL scale)")
    metrics = clv_model.evaluate(model, X_test, y_test, baseline_test)
    print(metrics.to_string())

    print("\n" + "=" * 80, "\nSHAP FEATURE IMPORTANCE")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)
    mean_abs_shap = pd.Series(
        np.abs(shap_values.values).mean(axis=0), index=X_test.columns
    ).sort_values(ascending=False)
    print(mean_abs_shap.head(15).to_string())

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shap.summary_plot(shap_values, X_test, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "clv_shap_summary.png", dpi=150)
    plt.close()
    print(f"\nSHAP summary plot saved to {FIGURES_DIR / 'clv_shap_summary.png'}")

    out_path = DATA_PROCESSED_DIR / "clv_predictions.parquet"
    clv_df_out = clv_df[["customer_sk", "first_order_value", "clv_365d"]].copy()
    full_pred = np.expm1(model.predict(X))
    clv_df_out["predicted_clv_365d"] = full_pred
    clv_df_out.to_parquet(out_path, index=False)
    print(f"Wrote {out_path} ({len(clv_df_out):,} rows)")


if __name__ == "__main__":
    main()
