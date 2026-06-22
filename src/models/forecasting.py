"""Phase 8 — daily revenue forecasting: seasonal-naive baseline, Prophet, XGBoost.

All three models train on the same capped daily revenue series and are
compared at 7/30/90-day horizons against the same held-out actuals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


def build_daily_revenue(fact: pd.DataFrame, start: str, end: str) -> pd.Series:
    """One row per calendar day, summed order revenue (payment_value_share),
    over the Phase 3-validated clean window (excludes the pilot ramp and the
    truncated tail)."""
    in_range = fact[
        (fact["order_purchase_timestamp"] >= start) & (fact["order_purchase_timestamp"] < end)
    ]
    order_rev = in_range.groupby(["order_id", "order_purchase_timestamp"])["payment_value_share"].sum()
    daily = order_rev.reset_index().set_index("order_purchase_timestamp").resample("D")["payment_value_share"].sum()
    return daily.rename("revenue")


def cap_outliers(series: pd.Series, n_iqr: float = 3.0) -> tuple[pd.Series, list]:
    """Caps days beyond the Tukey fence (q3 + n_iqr*IQR) to the fence value.
    This dataset has exactly one such day (2017-11-24, Black Friday) — there's
    only one occurrence in ~2 years, nowhere near enough to fit a reliable
    recurring holiday effect, so it's capped rather than modeled."""
    q1, q3 = series.quantile([0.25, 0.75])
    fence = q3 + n_iqr * (q3 - q1)
    capped_dates = series[series > fence].index.tolist()
    capped = series.clip(upper=fence)
    return capped, capped_dates


def seasonal_naive_forecast(train: pd.Series, horizon: int, season_length: int = 7) -> np.ndarray:
    """Baseline: repeat the last observed week's pattern forward — predicted
    revenue for day t = the actual revenue exactly `season_length` days before
    (cycling through the last full season once the horizon exceeds it)."""
    last_season = train.iloc[-season_length:].values
    return np.array([last_season[i % season_length] for i in range(horizon)])


def fit_prophet(train: pd.Series):
    from prophet import Prophet

    df = train.reset_index()
    df.columns = ["ds", "y"]
    model = Prophet(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False)
    model.fit(df)
    return model


def prophet_forecast(model, last_train_date: pd.Timestamp, horizon: int) -> np.ndarray:
    future = pd.DataFrame({"ds": pd.date_range(last_train_date + pd.Timedelta(days=1), periods=horizon)})
    return model.predict(future)["yhat"].values


LAGS = [1, 7, 14, 21]


def _make_calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "day_of_week": dates.dayofweek,
            "day_of_month": dates.day,
            "month": dates.month,
        },
        index=dates,
    )


def _make_lag_features(series: pd.Series, lags: list[int]) -> pd.DataFrame:
    return pd.DataFrame({f"lag_{lag}": series.shift(lag) for lag in lags}, index=series.index)


def fit_xgb_forecast(train: pd.Series, lags: list[int] = LAGS) -> XGBRegressor:
    cal = _make_calendar_features(train.index)
    lag_feats = _make_lag_features(train, lags)
    X = pd.concat([cal, lag_feats], axis=1).dropna()
    y = train.loc[X.index]
    model = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42)
    model.fit(X, y)
    return model


def xgb_recursive_forecast(model: XGBRegressor, history: pd.Series, horizon: int, lags: list[int] = LAGS) -> np.ndarray:
    """Multi-step forecast by predicting one day at a time and feeding each
    prediction back in as history for the next day's lag features — the
    standard recursive strategy for applying a tabular model to time series."""
    extended = history.copy()
    preds = []
    for i in range(horizon):
        next_date = extended.index[-1] + pd.Timedelta(days=1)
        cal = _make_calendar_features(pd.DatetimeIndex([next_date]))
        lag_values = {f"lag_{lag}": extended.iloc[-lag] for lag in lags}
        X_next = pd.concat([cal.reset_index(drop=True), pd.DataFrame([lag_values])], axis=1)
        pred = model.predict(X_next)[0]
        preds.append(pred)
        extended.loc[next_date] = pred
    return np.array(preds)


def evaluate(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}
