"""Phase 6 — XGBoost churn/return classifier.

The label is extremely imbalanced (~1-3% of customers place another order
within the window), so accuracy is meaningless (predicting "won't return"
for everyone scores ~98-99%). Evaluation instead uses ROC-AUC, PR-AUC
(average precision), and lift-at-k — "if retention budget can only reach
the top k% of customers by predicted return-probability, how much better
is that than contacting a random k%?" — which is the question the business
actually needs answered.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.features.churn import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def prepare_model_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    cat = df[CATEGORICAL_FEATURES].astype(str).fillna("unknown")
    X = pd.concat([df[NUMERIC_FEATURES], pd.get_dummies(cat, drop_first=False)], axis=1)
    y = df["will_return"]
    return X, y


def split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def train(X_train: pd.DataFrame, y_train: pd.Series) -> XGBClassifier:
    """Deliberately shallow/few trees: with ~1-4% positive rate and only a few
    hundred positive examples total, a deeper model (tried: 200 trees, depth
    4) overfits and loses to a 2-feature manual heuristic on held-out ROC-AUC.
    This config was chosen empirically as the simplest one that matches or
    beats that heuristic — see docs/phase6_churn/churn.md for the comparison."""
    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    model = XGBClassifier(
        n_estimators=50,
        max_depth=2,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def lift_at_k(y_true: pd.Series, scores: np.ndarray, k_fractions=(0.01, 0.05, 0.1, 0.2)) -> pd.DataFrame:
    base_rate = y_true.mean()
    order = np.argsort(-scores)
    y_sorted = y_true.values[order]
    rows = []
    for k in k_fractions:
        n = max(int(len(y_true) * k), 1)
        precision_at_k = y_sorted[:n].mean()
        rows.append(
            {
                "top_k_pct": k * 100,
                "n_customers": n,
                "precision_at_k": precision_at_k,
                "base_rate": base_rate,
                "lift": precision_at_k / base_rate if base_rate > 0 else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def evaluate(y_true: pd.Series, scores: np.ndarray) -> dict:
    return {
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
    }


def frequency_baseline_score(df_subset: pd.DataFrame) -> np.ndarray:
    """Rank-only baseline: more past orders, and more recent activity, scores higher.
    No model fitting — just the two features Phase 4/6 EDA showed matter most."""
    return (
        df_subset["frequency_at_cutoff"].values * 1000 - df_subset["recency_at_cutoff"].values
    )


RISK_ACTIONS = {
    "High Priority": (
        "Top 5% by predicted return likelihood among customers who haven't ordered again yet. "
        "Highest expected ROI for a 1:1 win-back discount/email — spend retention budget here first."
    ),
    "Medium Priority": (
        "Next 15% — some re-engagement signal but weaker. Include in automated/broad win-back "
        "campaigns rather than individualized outreach."
    ),
    "Low Priority": (
        "Remaining 80% — model predicts very low return likelihood, consistent with being a "
        "one-time buyer who was never a repeat customer (see Phase 4's Lost Customers segment). "
        "Not a cost-effective 1:1 retention target."
    ),
}


def assign_risk_tier(scores: np.ndarray) -> pd.Series:
    """Tiers by percentile rank of predicted return-probability, not absolute
    probability — absolute scores cluster near zero for ~98% of customers
    (correctly, given the true base rate), so ranking is what's actionable."""
    pct_rank = pd.Series(scores).rank(pct=True)
    return pd.cut(
        pct_rank, bins=[0, 0.80, 0.95, 1.0], labels=["Low Priority", "Medium Priority", "High Priority"]
    )
