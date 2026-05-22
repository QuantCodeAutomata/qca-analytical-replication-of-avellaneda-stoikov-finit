"""Tests for quote-construction strategies (exp_2 & exp_3)."""
from __future__ import annotations

import numpy as np

from src.analytics import constant_half_spread, total_spread_approx
from src.strategies import (
    quotes_inventory_audit,
    quotes_inventory_primary,
    quotes_symmetric_audit,
    quotes_symmetric_primary,
)


def test_primary_total_spread_matches_formula():
    """delta_a + delta_b for the inventory_primary strategy must match the
    paper's total-spread formula at every q."""
    gamma, sigma, k, T = 0.1, 2.0, 1.5, 1.0
    s = np.full(5, 100.0)
    q = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    for t in [0.0, 0.25, 0.5, 1.0]:
        da, db = quotes_inventory_primary(s, q, t, T, gamma, sigma, k)
        expected = total_spread_approx(t, T, gamma, sigma, k)
        assert np.allclose(da + db, expected, atol=1e-12)


def test_symmetric_primary_equal_sides():
    """Symmetric strategy must satisfy delta_a == delta_b == half_spread."""
    gamma, sigma, k, T = 0.1, 2.0, 1.5, 1.0
    s = np.full(3, 100.0)
    q = np.array([-1.0, 0.0, 2.0])
    da, db = quotes_symmetric_primary(s, q, 0.3, T, gamma, sigma, k)
    assert np.allclose(da, db)
    assert np.allclose(da + db, total_spread_approx(0.3, T, gamma, sigma, k))


def test_inventory_audit_uses_constant_half_spread_sum():
    """delta_a + delta_b in audit mode must equal 2*h (constant)."""
    gamma, sigma, k, T = 0.1, 2.0, 1.5, 1.0
    h = constant_half_spread(gamma, k)
    q = np.array([-3.0, 0.0, 4.0])
    s = np.full_like(q, 100.0)
    for t in [0.0, 0.4, 1.0]:
        da, db = quotes_inventory_audit(s, q, t, T, gamma, sigma, k)
        assert np.allclose(da + db, 2 * h)


def test_audit_inventory_centering():
    """Audit inventory strategy must center quotes on r_t with half-spread h."""
    gamma, sigma, k, T = 0.1, 2.0, 1.5, 1.0
    h = constant_half_spread(gamma, k)
    q = np.array([2.0])
    s = np.array([100.0])
    t = 0.0
    da, db = quotes_inventory_audit(s, q, t, T, gamma, sigma, k)
    # midpoint of (s + da) and (s - db) should equal r_t = s - q*gamma*sigma^2*(T-t).
    mid_quote = (s + da + s - db) / 2
    r_t = s - q * gamma * sigma ** 2 * (T - t)
    assert np.allclose(mid_quote, r_t)
    assert np.allclose(da - (-q * gamma * sigma ** 2 * (T - t) + h), 0.0)


def test_symmetric_audit_constant():
    gamma, sigma, k, T = 0.5, 2.0, 1.5, 1.0
    h = constant_half_spread(gamma, k)
    q = np.array([-5.0, 0.0, 5.0])
    s = np.full_like(q, 100.0)
    da, db = quotes_symmetric_audit(s, q, 0.7, T, gamma, sigma, k)
    assert np.allclose(da, h) and np.allclose(db, h)
