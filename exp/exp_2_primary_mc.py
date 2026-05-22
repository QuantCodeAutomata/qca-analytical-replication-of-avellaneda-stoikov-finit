"""exp_2: Primary Monte Carlo replication of finite-horizon Avellaneda-Stoikov.

Compares the paper's inventory-based strategy against the symmetric benchmark
for gamma in {0.1, 0.01, 0.5}.  Saves summary tables, histograms and sample
paths to ``results/``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_PARAMS
from src.metrics import build_summary_table
from src.plots import (
    plot_inventory_histogram,
    plot_pnl_histogram,
    plot_sample_path,
    render_summary_table_csv,
)
from src.simulator import simulate_paired

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FIG_DIR = RESULTS_DIR / "figures"
RAW_DIR = RESULTS_DIR / "raw"
for d in (RESULTS_DIR, FIG_DIR, RAW_DIR):
    d.mkdir(parents=True, exist_ok=True)


def run() -> pd.DataFrame:
    params = DEFAULT_PARAMS
    per_gamma_results = {}

    for gamma in params.gammas:
        print(f"[exp_2] Simulating gamma = {gamma} ...")
        # Use common random numbers for the paired strategies.
        paired = simulate_paired(
            gamma=gamma,
            strategy_a="inventory_primary",
            strategy_b="symmetric_primary",
            params=params,
        )
        per_gamma_results[gamma] = paired

        # Save raw outputs for reproducibility.
        np.savez(
            RAW_DIR / f"exp2_gamma_{gamma}.npz",
            inv_terminal_wealth=paired["inventory_primary"].terminal_wealth,
            inv_terminal_inventory=paired["inventory_primary"].terminal_inventory,
            sym_terminal_wealth=paired["symmetric_primary"].terminal_wealth,
            sym_terminal_inventory=paired["symmetric_primary"].terminal_inventory,
        )

        # Sample path (first MC path) for inventory strategy.
        plot_sample_path(
            paired["inventory_primary"],
            title=(f"Inventory strategy sample path "
                   f"(gamma={gamma}) — exp_2 primary"),
            out_path=FIG_DIR / f"exp2_sample_path_gamma_{gamma}.png",
        )

        # Histograms (P&L and inventory) for each gamma.
        plot_pnl_histogram(
            {"Inventory (primary)": paired["inventory_primary"],
             "Symmetric (primary)": paired["symmetric_primary"]},
            gamma=gamma,
            out_path=FIG_DIR / f"exp2_pnl_hist_gamma_{gamma}.png",
        )
        plot_inventory_histogram(
            {"Inventory (primary)": paired["inventory_primary"],
             "Symmetric (primary)": paired["symmetric_primary"]},
            gamma=gamma,
            out_path=FIG_DIR / f"exp2_inv_hist_gamma_{gamma}.png",
        )

    summary = build_summary_table(per_gamma_results)
    render_summary_table_csv(summary, RESULTS_DIR / "exp2_summary.csv")
    print("[exp_2] Summary table:")
    print(summary.round(4).to_string(index=False))
    return summary


if __name__ == "__main__":
    run()
