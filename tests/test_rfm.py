"""Validation checks for Phase 4 RFM scoring and segmentation."""
import numpy as np
import pandas as pd
import pytest

from src.features import rfm as rfm_mod


@pytest.fixture
def sample_dim_customer() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_sk": [f"c{i}" for i in range(20)],
            "last_order_date": pd.to_datetime(
                ["2018-01-01"] * 10 + ["2018-09-01"] * 10
            ),
            "total_orders": [1] * 18 + [2, 4],
            "total_revenue": np.linspace(10, 500, 20),
        }
    )


def test_compute_rfm_recency_uses_max_last_order_date_as_reference(sample_dim_customer):
    rfm = rfm_mod.compute_rfm(sample_dim_customer)
    assert rfm["recency_days"].min() == 0
    assert (rfm["recency_days"] >= 0).all()


def test_frequency_score_uses_fixed_bins_not_quintiles(sample_dim_customer):
    rfm = rfm_mod.compute_rfm(sample_dim_customer)
    scored = rfm_mod.score_rfm(rfm)
    assert scored.loc[scored["frequency"] == 1, "f_score"].eq(1).all()
    assert scored.loc[scored["frequency"] == 2, "f_score"].eq(3).all()
    assert scored.loc[scored["frequency"] == 4, "f_score"].eq(5).all()


def test_r_and_m_scores_are_in_1_to_5_range(sample_dim_customer):
    rfm = rfm_mod.compute_rfm(sample_dim_customer)
    scored = rfm_mod.score_rfm(rfm)
    assert scored["r_score"].between(1, 5).all()
    assert scored["m_score"].between(1, 5).all()


def test_every_customer_gets_exactly_one_segment(sample_dim_customer):
    rfm = rfm_mod.compute_rfm(sample_dim_customer)
    scored = rfm_mod.score_rfm(rfm)
    segmented = rfm_mod.assign_segment(scored)
    assert segmented["segment"].notna().all()
    assert set(segmented["segment"]).issubset(set(rfm_mod.SEGMENT_ACTIONS.keys()))


def test_real_dim_customer_frequency_is_too_skewed_for_quintiles():
    """Regression check for the core Phase 4 finding: if this ever stops being
    true (e.g. the dataset changes), the fixed-bin frequency scoring should be
    revisited rather than silently producing a stale assumption."""
    pytest.importorskip("pyarrow")
    from pathlib import Path

    from src.config import DATA_PROCESSED_DIR

    path = DATA_PROCESSED_DIR / "dim_customer.parquet"
    if not Path(path).exists():
        pytest.skip("processed dim_customer not built yet")
    dim_customer = pd.read_parquet(path)
    single_order_share = (dim_customer["total_orders"] == 1).mean()
    assert single_order_share > 0.9
