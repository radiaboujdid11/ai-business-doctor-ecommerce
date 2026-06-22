import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import plotly.graph_objects as go
import streamlit as st
from utils import callout, get_processed, inject_css, kpi_row, page_header

from src.models import forecasting as fc

st.set_page_config(page_title="Revenue Forecasting", layout="wide")
inject_css()
page_header(
    "Revenue Forecasting",
    "Seasonal-naive, Prophet, and XGBoost compared at 7/30/90-day horizons (Phase 8).",
)

fact = get_processed("fact_order_items")


@st.cache_data(show_spinner=False)
def _load_forecast():
    import pandas as pd
    from utils import ROOT_DIR

    return pd.read_parquet(ROOT_DIR / "data/processed/revenue_forecast_90d.parquet")


@st.cache_data(show_spinner=False)
def _load_daily():
    return fc.build_daily_revenue(fact, start="2017-01-01", end="2018-08-20")


forecast = _load_forecast()
daily = _load_daily()

callout(
    "The clean window ends 2018-08-19, two weeks earlier than Phase 3's monthly cutoff — daily "
    "revenue decays smoothly to zero between Aug 20-30 (a data-export artifact), and daily "
    "forecasting is far more sensitive to that than monthly trend-reading was."
)

horizon = st.radio("Forecast horizon", [7, 30, 90], index=1, horizontal=True)
horizon_total = forecast["forecast_revenue"].iloc[:horizon].sum()
horizon_daily_avg = forecast["forecast_revenue"].iloc[:horizon].mean()

kpi_row(
    [
        (f"Forecast Total ({horizon}d)", f"R$ {horizon_total:,.0f}", None),
        (f"Forecast Daily Avg ({horizon}d)", f"R$ {horizon_daily_avg:,.0f}", None),
        ("Model Used", "XGBoost", None),
        ("Approx. MAPE", "27-32%", None),
    ]
)

st.subheader("Actual Revenue + Forward Forecast")
fig = go.Figure()
fig.add_scatter(x=daily.index, y=daily.values, name="Actual", mode="lines")
fig.add_scatter(
    x=forecast["date"].iloc[:horizon], y=forecast["forecast_revenue"].iloc[:horizon],
    name=f"Forecast (next {horizon}d)", mode="lines",
)
fig.update_layout(template="plotly_white", title="Daily Revenue")
st.plotly_chart(fig, use_container_width=True)

st.subheader("Model Comparison (held-out 90-day test, by horizon)")
st.dataframe(
    {
        "Horizon": ["7d", "7d", "7d", "30d", "30d", "30d", "90d", "90d", "90d"],
        "Model": ["Seasonal-naive", "Prophet", "XGBoost"] * 3,
        "MAE (BRL)": [16333, 20696, 14176, 12887, 12764, 7829, 11336, 11427, 7579],
        "MAPE": ["80.4%", "104.7%", "72.8%", "46.4%", "50.6%", "31.6%", "36.9%", "43.4%", "26.8%"],
    },
    hide_index=True, use_container_width=True,
)
callout(
    "<b>XGBoost wins at every horizon</b>, with the margin growing at longer horizons. This "
    "forecast cannot anticipate planned promotions (it has no way to know about a future Black "
    "Friday) — overlay those manually, and re-fit on a rolling basis.",
    warning=True,
)
