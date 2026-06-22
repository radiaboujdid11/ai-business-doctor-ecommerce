"""Phase 8 — fits baseline/Prophet/XGBoost on daily revenue, evaluates each
at 7/30/90-day horizons against held-out actuals, and forecasts forward.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import DATA_PROCESSED_DIR, FIGURES_DIR
from src.data.loaders import load_processed
from src.models import forecasting as fc

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

TEST_DAYS = 90
HORIZONS = [7, 30, 90]


def main() -> None:
    fact = load_processed("fact_order_items")
    # End date trimmed to 2018-08-20 (exclusive), not the end of August: revenue
    # decays smoothly to zero between 2018-08-20 and 2018-08-30 (a data-export
    # cutoff artifact, not real demand collapse) - see docs/phase8_forecasting.
    daily = fc.build_daily_revenue(fact, start="2017-01-01", end="2018-08-20")
    print(f"Daily revenue series: {len(daily)} days, {daily.index.min().date()} to {daily.index.max().date()}")

    train, test = daily.iloc[:-TEST_DAYS], daily.iloc[-TEST_DAYS:]
    train_capped, capped_dates = fc.cap_outliers(train)
    print(f"Capped {len(capped_dates)} outlier day(s) in training data: {[d.date() for d in capped_dates]}")
    print(f"Train: {len(train_capped)} days ({train_capped.index.min().date()} to {train_capped.index.max().date()})")
    print(f"Test:  {len(test)} days ({test.index.min().date()} to {test.index.max().date()})")

    forecasts = {}

    forecasts["seasonal_naive"] = fc.seasonal_naive_forecast(train_capped, TEST_DAYS)

    print("\nFitting Prophet...")
    prophet_model = fc.fit_prophet(train_capped)
    forecasts["prophet"] = fc.prophet_forecast(prophet_model, train_capped.index[-1], TEST_DAYS)

    print("Fitting XGBoost...")
    xgb_model = fc.fit_xgb_forecast(train_capped)
    forecasts["xgboost"] = fc.xgb_recursive_forecast(xgb_model, train_capped, TEST_DAYS)

    print("\n" + "=" * 80, "\nEVALUATION AT EACH HORIZON (MAE / RMSE / MAPE on held-out actuals)")
    rows = []
    for horizon in HORIZONS:
        actual_h = test.values[:horizon]
        for name, pred in forecasts.items():
            metrics = fc.evaluate(actual_h, pred[:horizon])
            rows.append({"horizon_days": horizon, "model": name, **metrics})
    results = pd.DataFrame(rows)
    print(results.to_string(index=False))

    print("\n" + "=" * 80, "\nBEST MODEL PER HORIZON (lowest MAE)")
    best = results.loc[results.groupby("horizon_days")["MAE"].idxmin()]
    print(best.to_string(index=False))

    # Refit on the FULL clean series (train+test) to produce a genuine future forecast.
    full_capped, full_capped_dates = fc.cap_outliers(daily)
    print(f"\nRefitting on full series ({len(full_capped)} days) for a genuine future forecast...")
    future_xgb_model = fc.fit_xgb_forecast(full_capped)
    future_forecast = fc.xgb_recursive_forecast(future_xgb_model, full_capped, 90)
    future_dates = pd.date_range(full_capped.index[-1] + pd.Timedelta(days=1), periods=90)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig = go.Figure()
    fig.add_scatter(x=daily.index, y=daily.values, name="Actual", mode="lines")
    fig.add_scatter(x=future_dates, y=future_forecast, name="XGBoost forecast (next 90d)", mode="lines")
    fig.update_layout(template="plotly_white", title="Daily Revenue: Actual + 90-Day Forward Forecast")
    fig.write_html(FIGURES_DIR / "revenue_forecast.html")

    out = pd.DataFrame({"date": future_dates, "forecast_revenue": future_forecast})
    out_path = DATA_PROCESSED_DIR / "revenue_forecast_90d.parquet"
    out.to_parquet(out_path, index=False)
    print(f"Wrote {out_path} ({len(out)} rows)")
    print(f"\n7d / 30d / 90d forward forecast totals: "
          f"{future_forecast[:7].sum():,.0f} / {future_forecast[:30].sum():,.0f} / {future_forecast.sum():,.0f} BRL")


if __name__ == "__main__":
    main()
