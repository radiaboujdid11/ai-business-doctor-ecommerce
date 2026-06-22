"""Validation checks for Phase 8 forecasting building blocks — outlier
capping and the seasonal-naive baseline are the two simplest pieces and the
easiest to silently get wrong."""
import numpy as np
import pandas as pd
import pytest

from src.models import forecasting as fc


def test_cap_outliers_caps_exactly_the_extreme_day():
    dates = pd.date_range("2024-01-01", periods=20)
    values = [100.0] * 19 + [10000.0]  # one wild outlier
    series = pd.Series(values, index=dates)

    capped, capped_dates = fc.cap_outliers(series)

    assert dates[-1] in capped_dates
    assert capped.iloc[-1] < 10000.0
    assert (capped.iloc[:-1] == 100.0).all()  # untouched normal days


def test_cap_outliers_leaves_series_unchanged_when_no_outliers():
    dates = pd.date_range("2024-01-01", periods=10)
    series = pd.Series(np.linspace(100, 110, 10), index=dates)
    capped, capped_dates = fc.cap_outliers(series)
    assert capped_dates == []
    pd.testing.assert_series_equal(capped, series)


def test_seasonal_naive_repeats_last_week():
    dates = pd.date_range("2024-01-01", periods=14)
    values = list(range(14))
    series = pd.Series(values, index=dates)

    forecast = fc.seasonal_naive_forecast(series, horizon=7, season_length=7)

    # last 7 observed values are 7..13 -> forecast for the next 7 days should repeat them
    assert list(forecast) == [7, 8, 9, 10, 11, 12, 13]


def test_seasonal_naive_cycles_for_longer_horizons():
    dates = pd.date_range("2024-01-01", periods=7)
    series = pd.Series(range(7), index=dates)
    forecast = fc.seasonal_naive_forecast(series, horizon=10, season_length=7)
    assert list(forecast[:7]) == [0, 1, 2, 3, 4, 5, 6]
    assert list(forecast[7:]) == [0, 1, 2]  # cycles back to the start of the season


def test_evaluate_metrics_are_zero_for_perfect_forecast():
    actual = np.array([100.0, 200.0, 300.0])
    metrics = fc.evaluate(actual, actual)
    assert metrics["MAE"] == pytest.approx(0.0)
    assert metrics["RMSE"] == pytest.approx(0.0)
    assert metrics["MAPE"] == pytest.approx(0.0)
