"""Phase 6 — builds the snapshot churn dataset, trains an XGBoost classifier,
evaluates it against a frequency-only ranking baseline, and explains
predictions with SHAP. Writes per-customer churn risk + recommended action.
"""
import numpy as np
import pandas as pd
import shap

from src.config import DATA_PROCESSED_DIR, FIGURES_DIR
from src.data.loaders import load_processed
from src.features.churn import build_churn_dataset
from src.models import churn_model

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

WINDOW_DAYS = 180


def main() -> None:
    dim_customer = load_processed("dim_customer")
    fact = load_processed("fact_order_items")

    churn_df = build_churn_dataset(dim_customer, fact, window_days=WINDOW_DAYS)
    print(f"Population (active as of cutoff): {len(churn_df):,} / {len(dim_customer):,} customers")
    print(f"Base rate (placed another order within {WINDOW_DAYS}d): {churn_df['will_return'].mean()*100:.2f}%")

    repeat_pop = churn_df[churn_df["frequency_at_cutoff"] >= 2]
    print(f"Among customers with >=2 orders already as of cutoff ({len(repeat_pop):,}): "
          f"return rate = {repeat_pop['will_return'].mean()*100:.2f}%")

    X, y = churn_model.prepare_model_matrix(churn_df)
    X_train, X_test, y_train, y_test = churn_model.split(X, y)

    model = churn_model.train(X_train, y_train)
    model_scores = model.predict_proba(X_test)[:, 1]

    baseline_scores = churn_model.frequency_baseline_score(churn_df.loc[X_test.index])

    print("\n" + "=" * 80, "\nMODEL vs FREQUENCY-ONLY BASELINE (test set)")
    print("XGBoost:  ", churn_model.evaluate(y_test, model_scores))
    print("Baseline: ", churn_model.evaluate(y_test, baseline_scores))

    print("\n" + "=" * 80, "\nLIFT AT K (XGBoost)")
    print(churn_model.lift_at_k(y_test, model_scores).to_string(index=False))
    print("\nLIFT AT K (frequency-only baseline)")
    print(churn_model.lift_at_k(y_test, baseline_scores).to_string(index=False))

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
    plt.savefig(FIGURES_DIR / "churn_shap_summary.png", dpi=150)
    plt.close()
    print(f"\nSHAP summary plot saved to {FIGURES_DIR / 'churn_shap_summary.png'}")

    # Score every customer in the population (not just the test split) for the
    # output table the Streamlit app will read.
    full_scores = model.predict_proba(X)[:, 1]
    out = churn_df[["customer_sk", "frequency_at_cutoff", "recency_at_cutoff", "will_return"]].copy()
    out["predicted_return_probability"] = full_scores
    out["churn_probability"] = 1 - full_scores
    out["risk_tier"] = churn_model.assign_risk_tier(full_scores)
    print("\n" + "=" * 80, "\nRISK TIER SIZES")
    print(out["risk_tier"].value_counts())

    out_path = DATA_PROCESSED_DIR / "churn_predictions.parquet"
    out.to_parquet(out_path, index=False)
    print(f"\nWrote {out_path} ({len(out):,} rows)")


if __name__ == "__main__":
    main()
