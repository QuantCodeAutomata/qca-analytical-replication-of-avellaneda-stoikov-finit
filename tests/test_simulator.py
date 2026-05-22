"""Tests for the Monte Carlo simulator (exp_2 & exp_3)."""
from __future__ import annotations

import numpy as np

from src.config import ASParams
from src.simulator import simulate_paired, simulate_paths


def _small_params(**overrides) -> ASParams:
    defaults = dict(
        S0=100.0, T=1.0, dt=0.005, sigma=2.0, A=140.0, k=1.5,
        q0=0, X0=0.0, n_paths=50, gammas=(0.1,), seed=42,
    )
    defaults.update(overrides)
    return ASParams(**defaults)


def test_simulate_paths_shapes_and_types():
    params = _small_params()
    res = simulate_paths(0.1, "inventory_primary", params)
    assert res.terminal_wealth.shape == (params.n_paths,)
    assert res.terminal_inventory.shape == (params.n_paths,)
    # Inventory should be integer-valued (allowing for float storage).
    inv = res.terminal_inventory
    assert np.all(np.isclose(inv, np.round(inv)))


def test_inventory_strategy_reduces_inventory_dispersion():
    """For moderate gamma the inventory strategy should yield lower std(q_T)
    than the symmetric benchmark under common random numbers."""
    params = _small_params(n_paths=400, gammas=(0.1,), seed=123)
    out = simulate_paired(0.1, "inventory_primary", "symmetric_primary", params)
    std_inv = np.std(out["inventory_primary"].terminal_inventory, ddof=1)
    std_sym = np.std(out["symmetric_primary"].terminal_inventory, ddof=1)
    assert std_inv < std_sym, (std_inv, std_sym)


def test_inventory_strategy_reduces_pnl_dispersion_high_gamma():
    """At high gamma, the inventory strategy should reduce std(Pi_T)."""
    params = _small_params(n_paths=400, gammas=(0.5,), seed=321)
    out = simulate_paired(0.5, "inventory_primary", "symmetric_primary", params)
    std_inv = np.std(out["inventory_primary"].terminal_wealth, ddof=1)
    std_sym = np.std(out["symmetric_primary"].terminal_wealth, ddof=1)
    assert std_inv < std_sym, (std_inv, std_sym)


def test_low_gamma_strategies_become_similar():
    """At very small gamma the inventory & symmetric strategies should be
    statistically close (their summary stats nearly coincide)."""
    params = _small_params(n_paths=400, gammas=(0.01,), seed=7)
    out = simulate_paired(0.01, "inventory_primary", "symmetric_primary", params)
    m_inv = np.mean(out["inventory_primary"].terminal_wealth)
    m_sym = np.mean(out["symmetric_primary"].terminal_wealth)
    # At gamma=0.01 the gap should be a small fraction of std.
    pooled_std = np.std(out["symmetric_primary"].terminal_wealth, ddof=1)
    assert abs(m_inv - m_sym) < 0.3 * pooled_std


def test_common_random_numbers_reproducible():
    params = _small_params(n_paths=100, seed=999)
    r1 = simulate_paths(0.1, "inventory_primary", params)
    r2 = simulate_paths(0.1, "inventory_primary", params)
    assert np.allclose(r1.terminal_wealth, r2.terminal_wealth)
    assert np.allclose(r1.terminal_inventory, r2.terminal_inventory)


def test_audit_strategies_runnable():
    params = _small_params(n_paths=100, seed=5)
    res_inv = simulate_paths(0.1, "inventory_audit", params)
    res_sym = simulate_paths(0.1, "symmetric_audit", params)
    assert res_inv.terminal_wealth.shape == (100,)
    # Average target spread of the symmetric_audit strategy must equal 2h.
    from src.analytics import constant_half_spread
    h = constant_half_spread(0.1, 1.5)
    assert abs(res_sym.avg_target_spread - 2 * h) < 1e-10
