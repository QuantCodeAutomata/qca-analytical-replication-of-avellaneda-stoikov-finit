"""Unit tests for exp_1 analytical formulas."""
from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from src.analytics import (
    constant_half_spread,
    frozen_inventory_value,
    optimal_delta_exp_ask,
    optimal_delta_exp_bid,
    reservation_ask,
    reservation_bid,
    reservation_price,
    symbolic_derivation,
    total_spread_approx,
)


GAMMAS = [0.1, 0.01, 0.5]


def test_symbolic_derivation_runs():
    """The full symbolic derivation must complete without assertion errors."""
    formulas = symbolic_derivation()
    assert {
        "v", "r_ask", "r_bid", "r_mid", "delta_ask", "delta_bid",
        "spread", "theta1", "theta2",
    } <= set(formulas)


def test_reservation_mid_is_average_of_bid_and_ask():
    """Identity r = (r^a + r^b)/2 must hold exactly."""
    for gamma in GAMMAS:
        for q in [-3.0, 0.0, 2.5]:
            ra = reservation_ask(100.0, q, 0.0, 1.0, gamma, 2.0)
            rb = reservation_bid(100.0, q, 0.0, 1.0, gamma, 2.0)
            rm = reservation_price(100.0, q, 0.0, 1.0, gamma, 2.0)
            assert abs((ra + rb) / 2 - rm) < 1e-12


def test_reservation_price_terminal_limit():
    """As t -> T, the reservation price must equal s for any q, gamma."""
    for gamma in GAMMAS:
        for q in [-5.0, 0.0, 7.0]:
            r = reservation_price(100.0, q, 1.0, 1.0, gamma, 2.0)
            assert abs(r - 100.0) < 1e-12


def test_reservation_price_gamma_zero_limit():
    """gamma -> 0 should drive r -> s."""
    r = reservation_price(100.0, 5.0, 0.0, 1.0, 1e-8, 2.0)
    assert abs(r - 100.0) < 1e-6


def test_reservation_price_inventory_sign():
    """Positive q lowers r, negative q raises it."""
    s = 100.0
    for gamma in GAMMAS:
        r_pos = reservation_price(s, 5.0, 0.0, 1.0, gamma, 2.0)
        r_neg = reservation_price(s, -5.0, 0.0, 1.0, gamma, 2.0)
        assert r_pos < s < r_neg


def test_total_spread_equals_delta_sum():
    """delta^a + delta^b must equal the total-spread formula."""
    for gamma in GAMMAS:
        for q in [-2.0, 0.0, 3.0]:
            da = optimal_delta_exp_ask(100.0, q, 0.0, 1.0, gamma, 2.0, 1.5)
            db = optimal_delta_exp_bid(100.0, q, 0.0, 1.0, gamma, 2.0, 1.5)
            spread = total_spread_approx(0.0, 1.0, gamma, 2.0, 1.5)
            assert abs((da + db) - spread) < 1e-12


def test_frozen_inventory_value_matches_mgf():
    """v(x,s,q,t) should equal the closed form derived via the Gaussian MGF."""
    x, s, q, t, T, gamma, sigma = 0.0, 100.0, 2.0, 0.0, 1.0, 0.1, 2.0
    v = frozen_inventory_value(x, s, q, t, T, gamma, sigma)
    expected = -np.exp(-gamma * x) * np.exp(-gamma * q * s) * np.exp(
        gamma ** 2 * q ** 2 * sigma ** 2 * (T - t) / 2
    )
    assert abs(v - expected) < 1e-12


def test_constant_half_spread_positive():
    for gamma in GAMMAS:
        h = constant_half_spread(gamma, 1.5)
        assert h > 0


def test_symbolic_reservation_identity():
    """Symbolically verify (r_ask + r_bid)/2 == r_mid."""
    formulas = symbolic_derivation()
    diff = sp.simplify((formulas["r_ask"] + formulas["r_bid"]) / 2 - formulas["r_mid"])
    assert diff == 0


def test_invalid_horizon_raises():
    with pytest.raises(ValueError):
        frozen_inventory_value(0.0, 100.0, 0.0, 1.5, 1.0, 0.1, 2.0)
