"""Phase 5 — XGBoost CLV regression, evaluated against the naive
"assume no repeat purchase" baseline (predict = first_order_value).

Comparing against that specific baseline matters: only ~4.6% of eligible
customers generate any revenue beyond their first order within the 365-day
window, so a model can post a deceptively high R² just by learning to
echo `first_order_value` back. The baseline comparison is what tells you
whether the model adds real signal about *repeat* behavior, vs. just
restating a feature that's already most of the answer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from src.features.clv import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def prepare_model_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Returns (X, y_log1p, first_order_value) — y is log1p-transformed because
    the target is heavily right-skewed (a few high-spend customers dominate
    raw-scale loss); predictions are inverse-transformed before evaluation."""
    cat = df[CATEGORICAL_FEATURES].astype(str).fillna("unknown")
    X = pd.concat([df[NUMERIC_FEATURES], pd.get_dummies(cat, drop_first=False)], axis=1)
    y_log = np.log1p(df["clv_365d"])
    return X, y_log, df["first_order_value"]


def split(X: pd.DataFrame, y_log: pd.Series, baseline: pd.Series, test_size: float = 0.2, random_state: int = 42):
    return train_test_split(X, y_log, baseline, test_size=test_size, random_state=random_state)


def train(X_train: pd.DataFrame, y_train_log: pd.Series) -> XGBRegressor:
    model = XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(X_train, y_train_log)
    return model


def evaluate(model: XGBRegressor, X_test: pd.DataFrame, y_test_log: pd.Series, baseline_test: pd.Series) -> pd.DataFrame:
    y_true = np.expm1(y_test_log)
    y_pred_model = np.expm1(model.predict(X_test))

    def _metrics(y_pred: np.ndarray) -> dict:
        return {
            "MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
            "R2": r2_score(y_true, y_pred),
        }

    return pd.DataFrame(
        {
            "naive_baseline (predict = first_order_value)": _metrics(baseline_test.values),
            "xgboost_model": _metrics(y_pred_model),
        }
    ).T
