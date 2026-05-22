"""exp_1: Analytical replication of Avellaneda-Stoikov finite-horizon formulas.

Runs the symbolic sympy derivation, performs numerical spot-checks, and saves:
    * results/exp1_symbolic_derivation.txt — pretty-printed key formulas
    * results/exp1_numerical_spot_checks.csv — numerical values for gamma in
      {0.1, 0.01, 0.5} at t=0, q=0, S0=100
    * results/figures/exp1_analytical_curves.png — total spread + r-shift plots
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import sympy as sp

from src.analytics import (
    numerical_spot_check,
    reservation_ask,
    reservation_bid,
    reservation_price,
    symbolic_derivation,
)
from src.config import DEFAULT_PARAMS
from src.plots import plot_analytical_curves


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FIG_DIR = RESULTS_DIR / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def run() -> pd.DataFrame:
    print("[exp_1] Running symbolic derivation ...")
    formulas = symbolic_derivation()

    # Pretty-print and persist formulas.
    out_lines = ["Avellaneda-Stoikov finite-horizon formulas (sympy-verified)\n",
                 "=" * 64 + "\n"]
    for name, expr in formulas.items():
        pretty = sp.pretty(sp.simplify(expr), use_unicode=False)
        out_lines.append(f"\n{name} =\n{pretty}\n")
    (RESULTS_DIR / "exp1_symbolic_derivation.txt").write_text("".join(out_lines))

    # Identity: r = (r_ask + r_bid)/2 — verify both symbolically and numerically.
    s, q, t, T, gamma, sigma = sp.symbols("s q t T gamma sigma", real=True)
    avg = sp.simplify((formulas["r_ask"] + formulas["r_bid"]) / 2 - formulas["r_mid"])
    assert avg == 0, f"Identity r = (r_ask + r_bid)/2 failed, got {avg}"
    print("[exp_1] Symbolic identity r = (r_ask + r_bid)/2 verified.")

    # Numerical spot checks.
    print("[exp_1] Numerical spot checks for gamma in {0.1, 0.01, 0.5} ...")
    spot = numerical_spot_check(
        gammas=DEFAULT_PARAMS.gammas,
        S0=DEFAULT_PARAMS.S0,
        T=DEFAULT_PARAMS.T,
        sigma=DEFAULT_PARAMS.sigma,
        k=DEFAULT_PARAMS.k,
        A=DEFAULT_PARAMS.A,
    )
    df = pd.DataFrame(spot).T.reset_index().rename(columns={"index": "gamma"})
    df.to_csv(RESULTS_DIR / "exp1_numerical_spot_checks.csv", index=False)
    print(df.to_string(index=False))

    # Limit checks.
    s0, T0, sigma0 = DEFAULT_PARAMS.S0, DEFAULT_PARAMS.T, DEFAULT_PARAMS.sigma
    for g in DEFAULT_PARAMS.gammas:
        r_terminal = reservation_price(s0, 5.0, T0, T0, g, sigma0)
        assert abs(r_terminal - s0) < 1e-12, "r(s,q,T) should equal s"
    print("[exp_1] Limit check r(s,q,T) -> s verified for all gamma.")

    # Comparative statics: r decreases in q, increases for negative q.
    for g in DEFAULT_PARAMS.gammas:
        r_pos = reservation_price(s0, 5.0, 0.0, T0, g, sigma0)
        r_neg = reservation_price(s0, -5.0, 0.0, T0, g, sigma0)
        assert r_pos < s0 < r_neg, f"Comparative statics broken for gamma={g}"
    print("[exp_1] Comparative statics on q sign verified.")

    # gamma -> 0 limit (use a small gamma).
    r_small_g = reservation_price(s0, 5.0, 0.0, T0, 1e-6, sigma0)
    assert abs(r_small_g - s0) < 1e-3, "Reservation price should approach s as gamma -> 0"
    print("[exp_1] gamma -> 0 limit check passed.")

    # Plot analytical curves.
    plot_analytical_curves(
        DEFAULT_PARAMS.gammas,
        T=DEFAULT_PARAMS.T,
        sigma=DEFAULT_PARAMS.sigma,
        k=DEFAULT_PARAMS.k,
        out_path=FIG_DIR / "exp1_analytical_curves.png",
    )
    print("[exp_1] Saved analytical curves plot.")
    return df


if __name__ == "__main__":
    run()
