"""Quote-construction strategies for the Avellaneda-Stoikov simulator.

Four canonical strategy modes:

* ``inventory_primary`` — paper's published time-dependent inventory strategy
  (exp_2).  delta^a/b include the (1 ∓ 2q) gamma*sigma^2*(T-t)/2 term.
* ``symmetric_primary`` — symmetric benchmark using the same total spread
  centered on the mid-price (exp_2).
* ``inventory_audit`` — audit interpretation: quotes centered on the reservation
  price r_t = s - q*gamma*sigma^2*(T-t) with **constant** half-spread
  h = (1/gamma) * ln(1 + gamma/k) (exp_3).
* ``symmetric_audit`` — symmetric benchmark with the same constant half-spread
  centered on the mid-price (exp_3).

Each function returns ``(delta_ask, delta_bid)`` as numpy arrays so it can be
applied element-wise over Monte Carlo paths.

# Custom — Context7 confirms no library implements Avellaneda-Stoikov quoting.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from .analytics import constant_half_spread


def _half_log(gamma: float, k: float) -> float:
    return (1.0 / gamma) * np.log1p(gamma / k)


# ---------------------------------------------------------------------------
# Primary (paper's published time-dependent) strategies — exp_2
# ---------------------------------------------------------------------------
def quotes_inventory_primary(
    s: np.ndarray,
    q: np.ndarray,
    t: float,
    T: float,
    gamma: float,
    sigma: float,
    k: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Paper's inventory-based approximate quotes.

    delta^a = ((1 - 2q) * gamma * sigma^2 * (T - t)) / 2 + (1/gamma) ln(1 + gamma/k)
    delta^b = ((1 + 2q) * gamma * sigma^2 * (T - t)) / 2 + (1/gamma) ln(1 + gamma/k)
    """
    hl = _half_log(gamma, k)
    horizon = max(T - t, 0.0)
    delta_a = ((1.0 - 2.0 * q) * gamma * sigma ** 2 * horizon) / 2.0 + hl
    delta_b = ((1.0 + 2.0 * q) * gamma * sigma ** 2 * horizon) / 2.0 + hl
    return delta_a, delta_b


def quotes_symmetric_primary(
    s: np.ndarray,
    q: np.ndarray,
    t: float,
    T: float,
    gamma: float,
    sigma: float,
    k: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric benchmark with the same TOTAL spread centered on the mid.

    delta^{sym} = 0.5 * [gamma * sigma^2 * (T - t) + (2/gamma) ln(1 + gamma/k)]
    Same value for ask and bid; broadcast to the shape of q for convenience.
    """
    horizon = max(T - t, 0.0)
    half_spread = 0.5 * (gamma * sigma ** 2 * horizon) + _half_log(gamma, k)
    delta_a = np.full_like(q, half_spread, dtype=float)
    delta_b = np.full_like(q, half_spread, dtype=float)
    return delta_a, delta_b


# ---------------------------------------------------------------------------
# Audit (constant-spread) strategies — exp_3
# ---------------------------------------------------------------------------
def quotes_inventory_audit(
    s: np.ndarray,
    q: np.ndarray,
    t: float,
    T: float,
    gamma: float,
    sigma: float,
    k: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Audit: reservation-centered quotes with CONSTANT half-spread.

    r_t   = s - q * gamma * sigma^2 * (T - t)
    p^a   = r_t + h, p^b = r_t - h, with h = (1/gamma) ln(1 + gamma/k)
    delta^a = p^a - s = -q*gamma*sigma^2*(T-t) + h
    delta^b = s - p^b = +q*gamma*sigma^2*(T-t) + h
    """
    h = constant_half_spread(gamma, k)
    horizon = max(T - t, 0.0)
    delta_a = -q * gamma * sigma ** 2 * horizon + h
    delta_b = q * gamma * sigma ** 2 * horizon + h
    return delta_a, delta_b


def quotes_symmetric_audit(
    s: np.ndarray,
    q: np.ndarray,
    t: float,
    T: float,
    gamma: float,
    sigma: float,
    k: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric audit benchmark with constant half-spread h on each side."""
    h = constant_half_spread(gamma, k)
    delta_a = np.full_like(q, h, dtype=float)
    delta_b = np.full_like(q, h, dtype=float)
    return delta_a, delta_b


STRATEGY_FUNCTIONS = {
    "inventory_primary": quotes_inventory_primary,
    "symmetric_primary": quotes_symmetric_primary,
    "inventory_audit": quotes_inventory_audit,
    "symmetric_audit": quotes_symmetric_audit,
}
