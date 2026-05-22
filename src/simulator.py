"""Monte Carlo simulator for finite-horizon Avellaneda-Stoikov market-making.

Implements the paper's discrete approximation:

    S_{t+dt} = S_t +/- sigma * sqrt(dt)  with probability 0.5 each,
    lambda(delta) = A * exp(-k * delta),
    fill probability over [t, t+dt] = lambda(delta) * dt,
    ask fill:  X <- X + p^a,  q <- q - 1
    bid fill:  X <- X - p^b,  q <- q + 1
    terminal wealth: Pi_T = X_T + q_T * S_T.

Common random numbers (CRN) are used across strategies for a fixed seed to
minimise Monte Carlo noise when comparing strategies.

# Custom — Context7 finds no library equivalent for the paper's specific
# binomial-Brownian + Bernoulli-fill market-making engine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .config import ASParams
from .strategies import STRATEGY_FUNCTIONS


@dataclass
class SimulationResult:
    """Outputs of a Monte Carlo simulation run."""

    terminal_wealth: np.ndarray            # shape (n_paths,)
    terminal_inventory: np.ndarray         # shape (n_paths,)
    avg_target_spread: float               # mean over t of (delta_a + delta_b)
    sample_path: Dict[str, np.ndarray]     # first path diagnostics for plots


def _draw_common_random_numbers(
    n_steps: int, n_paths: int, seed: int
) -> Dict[str, np.ndarray]:
    """Pre-draw all randomness so all strategies can share the same draws.

    Returns
    -------
    dict with keys
        price_up : (n_steps, n_paths) bool — mid-price up move indicator
        u_ask    : (n_steps, n_paths) float in [0, 1) — ask fill uniform
        u_bid    : (n_steps, n_paths) float in [0, 1) — bid fill uniform
    """
    rng = np.random.default_rng(seed)
    return {
        "price_up": rng.random((n_steps, n_paths)) < 0.5,
        "u_ask": rng.random((n_steps, n_paths)),
        "u_bid": rng.random((n_steps, n_paths)),
    }


def simulate_paths(
    gamma: float,
    strategy: str,
    params: ASParams,
    rng_pack: Optional[Dict[str, np.ndarray]] = None,
) -> SimulationResult:
    """Run ``params.n_paths`` MC paths for a given gamma + strategy.

    Parameters
    ----------
    gamma : float
        Risk-aversion coefficient.
    strategy : {'inventory_primary', 'symmetric_primary',
                'inventory_audit',   'symmetric_audit'}
    params : ASParams
        Simulation configuration.
    rng_pack : dict or None
        Optional pre-drawn common random numbers; if None, drawn from
        ``params.seed`` (so paired strategies should explicitly share rng).
    """
    if strategy not in STRATEGY_FUNCTIONS:
        raise ValueError(f"Unknown strategy {strategy!r}")
    quote_fn = STRATEGY_FUNCTIONS[strategy]

    n_steps = params.n_steps
    n_paths = params.n_paths
    dt = params.dt
    sigma = params.sigma
    A = params.A
    k = params.k
    T = params.T

    if rng_pack is None:
        rng_pack = _draw_common_random_numbers(n_steps, n_paths, params.seed)
    price_up = rng_pack["price_up"]
    u_ask = rng_pack["u_ask"]
    u_bid = rng_pack["u_bid"]
    assert price_up.shape == (n_steps, n_paths)

    move = sigma * np.sqrt(dt)

    s = np.full(n_paths, params.S0, dtype=float)
    q = np.full(n_paths, float(params.q0))
    x = np.full(n_paths, float(params.X0))

    # Diagnostics for plotting (first path only).
    diag_s = np.empty(n_steps + 1)
    diag_r = np.empty(n_steps + 1)
    diag_pa = np.empty(n_steps + 1)
    diag_pb = np.empty(n_steps + 1)
    diag_q = np.empty(n_steps + 1)

    diag_s[0] = s[0]
    diag_q[0] = q[0]

    spread_accumulator = 0.0
    spread_count = 0

    for i in range(n_steps):
        t = i * dt
        delta_a, delta_b = quote_fn(s, q, t, T, gamma, sigma, k)

        # Track average target spread (delta_a + delta_b), averaged across paths and time.
        spread_accumulator += float(np.mean(delta_a + delta_b))
        spread_count += 1

        # Fill probabilities (clip to [0, 1] to handle any extreme negative deltas).
        p_a = np.clip(A * np.exp(-k * delta_a) * dt, 0.0, 1.0)
        p_b = np.clip(A * np.exp(-k * delta_b) * dt, 0.0, 1.0)

        fill_a = u_ask[i] < p_a
        fill_b = u_bid[i] < p_b

        # Quotes (price levels) used in cash updates.
        p_ask_price = s + delta_a
        p_bid_price = s - delta_b

        # Cash and inventory updates.
        x = x + np.where(fill_a, p_ask_price, 0.0) - np.where(fill_b, p_bid_price, 0.0)
        q = q + np.where(fill_b, 1.0, 0.0) - np.where(fill_a, 1.0, 0.0)

        # Diagnostics for first path.
        diag_pa[i] = p_ask_price[0]
        diag_pb[i] = p_bid_price[0]
        diag_r[i] = s[0] - q[0] * gamma * sigma ** 2 * (T - t)

        # Mid-price update via binomial Brownian proxy.
        s = s + np.where(price_up[i], move, -move)

        diag_s[i + 1] = s[0]
        diag_q[i + 1] = q[0]

    # Last-step diagnostics (use horizon=0).
    delta_a, delta_b = quote_fn(s, q, T, T, gamma, sigma, k)
    diag_pa[-1] = s[0] + delta_a[0]
    diag_pb[-1] = s[0] - delta_b[0]
    diag_r[-1] = s[0]

    terminal_wealth = x + q * s
    avg_target_spread = spread_accumulator / max(spread_count, 1)

    return SimulationResult(
        terminal_wealth=terminal_wealth,
        terminal_inventory=q.copy(),
        avg_target_spread=avg_target_spread,
        sample_path={
            "time": np.arange(n_steps + 1) * dt,
            "mid": diag_s,
            "reservation": diag_r,
            "ask": diag_pa,
            "bid": diag_pb,
            "inventory": diag_q,
        },
    )


def simulate_paired(
    gamma: float, strategy_a: str, strategy_b: str, params: ASParams
) -> Dict[str, SimulationResult]:
    """Run two strategies under common random numbers (paired comparison)."""
    rng_pack = _draw_common_random_numbers(
        params.n_steps, params.n_paths, params.seed
    )
    return {
        strategy_a: simulate_paths(gamma, strategy_a, params, rng_pack),
        strategy_b: simulate_paths(gamma, strategy_b, params, rng_pack),
    }
