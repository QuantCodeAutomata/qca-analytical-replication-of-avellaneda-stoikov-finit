"""Tests for the metrics aggregation utilities."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ASParams
from src.metrics import build_summary_table, summarize
from src.simulator import simulate_paired, simulate_paths


def _small_params() -> ASParams:
    return ASParams(
        S0=100.0, T=1.0, dt=0.005, sigma=2.0, A=140.0, k=1.5,
        q0=0, X0=0.0, n_paths=80, gammas=(0.1,), seed=11,
    )


def test_summarize_has_all_keys_and_finite_values():
    params = _small_params()
    res = simulate_paths(0.1, "inventory_primary", params)
    s = summarize(res)
    for key in ("spread", "mean_pnl", "std_pnl", "mean_inventory", "std_inventory"):
        assert key in s
        assert np.isfinite(s[key])
    # std values must be non-negative.
    assert s["std_pnl"] >= 0.0
    assert s["std_inventory"] >= 0.0


def test_build_summary_table_shape_and_columns():
    params = _small_params()
    paired = simulate_paired(0.1, "inventory_primary", "symmetric_primary", params)
    df = build_summary_table({0.1: paired})
    assert isinstance(df, pd.DataFrame)
    assert set(df.columns) >= {
        "gamma", "strategy", "spread", "mean_pnl", "std_pnl",
        "mean_inventory", "std_inventory",
    }
    assert len(df) == 2
    # Mean inventory of paired simulation should be small (centered near zero).
    assert df["mean_inventory"].abs().max() < 5.0
