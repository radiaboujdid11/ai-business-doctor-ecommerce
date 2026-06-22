"""Presentation-layer helpers only — no business logic. Every number shown
in the app is computed by src/, never recomputed or guessed here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.loaders import load_customers, load_orders, load_processed  # noqa: E402


@st.cache_data(show_spinner=False)
def get_processed(name: str) -> pd.DataFrame:
    return load_processed(name)


@st.cache_data(show_spinner=False)
def get_raw_orders() -> pd.DataFrame:
    return load_orders()


@st.cache_data(show_spinner=False)
def get_raw_customers() -> pd.DataFrame:
    return load_customers()


@st.cache_data(show_spinner=False)
def get_parquet(relative_path: str) -> pd.DataFrame:
    return pd.read_parquet(ROOT_DIR / relative_path)


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e6e6e6;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        }
        .kpi-label { font-size: 0.85rem; color: #6b7280; margin-bottom: 0.2rem; }
        .kpi-value { font-size: 1.6rem; font-weight: 600; color: #111827; }
        .kpi-delta { font-size: 0.85rem; }
        .callout {
            background: #f0f4ff;
            border-left: 4px solid #4f46e5;
            border-radius: 6px;
            padding: 0.8rem 1rem;
            margin: 0.6rem 0;
        }
        .callout-warning {
            background: #fff7ed;
            border-left: 4px solid #ea580c;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def kpi_row(items: list[tuple[str, str, str | None]]) -> None:
    """items: list of (label, value, optional delta string)"""
    cols = st.columns(len(items))
    for col, (label, value, delta) in zip(cols, items):
        with col:
            st.metric(label, value, delta=delta)


def callout(text: str, warning: bool = False) -> None:
    css_class = "callout callout-warning" if warning else "callout"
    st.markdown(f'<div class="{css_class}">{text}</div>', unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    st.divider()
