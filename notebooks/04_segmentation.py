"""Phase 4 — RFM segmentation + KMeans clustering over dim_customer.

Writes data/processed/dim_customer_segments.parquet (RFM scores, rule-based
segment, and cluster id) and saves comparison charts to reports/figures/.
"""
import pandas as pd
import plotly.express as px

from src.config import DATA_PROCESSED_DIR, FIGURES_DIR
from src.data.loaders import load_processed
from src.features import rfm as rfm_mod
from src.models import segmentation

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)


def main() -> None:
    dim_customer = load_processed("dim_customer")

    rfm = rfm_mod.compute_rfm(dim_customer)
    reference_date = dim_customer["last_order_date"].max()
    print(f"Reference date (max last_order_date): {reference_date}")

    scored = rfm_mod.score_rfm(rfm)
    segmented = rfm_mod.assign_segment(scored)

    print("\n" + "=" * 80, "\nSEGMENT SIZES & AVERAGE RFM METRICS")
    summary = (
        segmented.groupby("segment")
        .agg(
            customers=("customer_sk", "count"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            total_monetary=("monetary", "sum"),
        )
        .sort_values("total_monetary", ascending=False)
    )
    summary["pct_customers"] = summary["customers"] / summary["customers"].sum() * 100
    summary["pct_revenue"] = summary["total_monetary"] / summary["total_monetary"].sum() * 100
    print(summary.to_string())

    print("\n" + "=" * 80, "\nKMEANS: CHOOSING K (k=2..7)")
    X, scaler = segmentation.prepare_features(scored)
    k_eval = segmentation.evaluate_k_range(X, range(2, 8))
    print(k_eval.to_string(index=False))

    silhouette_best_k = int(k_eval.loc[k_eval["silhouette"].idxmax(), "k"])
    print(f"\nSilhouette-optimal k = {silhouette_best_k} (just rediscovers 1-order vs 2+-order "
          "customers - statistically clean but operationally too coarse, see docs/phase4_segmentation).")

    # Use k=5 instead of the silhouette-optimal k=2: it resolves spend-tier
    # differences within one-time buyers that k=2 collapses, and matches the
    # business segment count for a like-for-like comparison.
    best_k = 5
    print(f"Using k={best_k} for the saved cluster assignment instead.")
    km = segmentation.fit_kmeans(X, best_k)
    profile = segmentation.cluster_profile(scored, km.labels_)
    print("\nCluster profile:")
    print(profile.to_string())

    segmented["cluster"] = km.labels_

    print("\n" + "=" * 80, "\nSEGMENT x CLUSTER CROSSTAB")
    print(pd.crosstab(segmented["segment"], segmented["cluster"]))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig = px.scatter(
        segmented.sample(min(10_000, len(segmented)), random_state=42),
        x="recency_days", y="monetary", color="segment",
        log_y=True, opacity=0.5, template="plotly_white",
        title="Customers by Recency & Monetary, colored by RFM segment (sampled)",
    )
    fig.write_html(FIGURES_DIR / "rfm_segments_scatter.html")

    fig2 = px.scatter(
        segmented.sample(min(10_000, len(segmented)), random_state=42),
        x="recency_days", y="monetary", color="cluster",
        log_y=True, opacity=0.5, template="plotly_white",
        title=f"Customers by Recency & Monetary, colored by KMeans cluster (k={best_k}, sampled)",
    )
    fig2.write_html(FIGURES_DIR / "kmeans_clusters_scatter.html")

    out_path = DATA_PROCESSED_DIR / "dim_customer_segments.parquet"
    segmented.to_parquet(out_path, index=False)
    print(f"\nWrote {out_path} ({len(segmented):,} rows)")


if __name__ == "__main__":
    main()
