"""Phase 4 — KMeans clustering as a data-driven complement to the rule-based
RFM segments in src/features/rfm.py. Useful to check whether the rules miss
a natural grouping the rules didn't anticipate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = ["recency_days", "frequency", "monetary"]


def prepare_features(rfm: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """Log-transform frequency/monetary (both heavily right-skewed) before
    scaling, so a handful of high-spend outliers don't dominate the distance
    metric KMeans relies on."""
    X = rfm[FEATURE_COLUMNS].copy()
    X["frequency"] = np.log1p(X["frequency"])
    X["monetary"] = np.log1p(X["monetary"])
    scaler = StandardScaler()
    return scaler.fit_transform(X), scaler


def evaluate_k_range(X: np.ndarray, k_range: range, sample_size: int = 10_000, random_state: int = 42) -> pd.DataFrame:
    """Inertia (elbow) and silhouette score (sampled — silhouette is O(n^2)
    and this dataset has ~96K customers) for each candidate k."""
    rng = np.random.default_rng(random_state)
    sample_idx = rng.choice(len(X), size=min(sample_size, len(X)), replace=False)

    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10).fit(X)
        score = silhouette_score(X[sample_idx], km.labels_[sample_idx])
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": score})
    return pd.DataFrame(rows)


def fit_kmeans(X: np.ndarray, k: int, random_state: int = 42) -> KMeans:
    return KMeans(n_clusters=k, random_state=random_state, n_init=10).fit(X)


def cluster_profile(rfm: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    df = rfm.copy()
    df["cluster"] = labels
    return (
        df.groupby("cluster")
        .agg(
            customers=("customer_sk", "count"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
        )
        .sort_values("avg_monetary", ascending=False)
    )
