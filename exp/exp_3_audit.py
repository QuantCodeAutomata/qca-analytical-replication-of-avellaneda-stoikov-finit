"""exp_3: Audit replication using the constant-spread interpretation.

Reuses the same simulator but switches to ``inventory_audit`` /
``symmetric_audit`` quote rules (constant half-spread h = (1/gamma)*ln(1+gamma/k)).

Produces:
    * results/exp3_summary.csv — audit metrics per (gamma, strategy)
    * results/exp3_comparison.csv — side-by-side primary vs audit metrics
    * results/figures/exp3_*.png — sample paths and histograms
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_PARAMS
from src.metrics import build_summary_table, summarize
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
    per_gamma_audit = {}
    per_gamma_primary = {}

    for gamma in params.gammas:
        print(f"[exp_3] Audit simulation gamma = {gamma} ...")
        audit_paired = simulate_paired(
            gamma=gamma,
            strategy_a="inventory_audit",
            strategy_b="symmetric_audit",
            params=params,
        )
        per_gamma_audit[gamma] = audit_paired

        # Also run the primary pair under the same CRN-driving seed so we can
        # compare like-for-like.
        primary_paired = simulate_paired(
            gamma=gamma,
            strategy_a="inventory_primary",
            strategy_b="symmetric_primary",
            params=params,
        )
        per_gamma_primary[gamma] = primary_paired

        # Save raw outputs.
        np.savez(
            RAW_DIR / f"exp3_gamma_{gamma}.npz",
            inv_audit_w=audit_paired["inventory_audit"].terminal_wealth,
            inv_audit_q=audit_paired["inventory_audit"].terminal_inventory,
            sym_audit_w=audit_paired["symmetric_audit"].terminal_wealth,
            sym_audit_q=audit_paired["symmetric_audit"].terminal_inventory,
        )

        plot_sample_path(
            audit_paired["inventory_audit"],
            title=(f"Inventory audit (constant spread) sample path "
                   f"(gamma={gamma})"),
            out_path=FIG_DIR / f"exp3_sample_path_gamma_{gamma}.png",
        )
        plot_pnl_histogram(
            {"Inventory (audit)": audit_paired["inventory_audit"],
             "Symmetric (audit)": audit_paired["symmetric_audit"]},
            gamma=gamma,
            out_path=FIG_DIR / f"exp3_pnl_hist_gamma_{gamma}.png",
            suffix=" — audit",
        )
        plot_inventory_histogram(
            {"Inventory (audit)": audit_paired["inventory_audit"],
             "Symmetric (audit)": audit_paired["symmetric_audit"]},
            gamma=gamma,
            out_path=FIG_DIR / f"exp3_inv_hist_gamma_{gamma}.png",
            suffix=" — audit",
        )

    summary_audit = build_summary_table(per_gamma_audit)
    summary_primary = build_summary_table(per_gamma_primary)
    render_summary_table_csv(summary_audit, RESULTS_DIR / "exp3_summary.csv")

    # Side-by-side comparison: audit vs primary for the inventory strategy.
    rows = []
    for gamma in params.gammas:
        for tag, paired in (("inventory", "inventory"),
                            ("symmetric", "symmetric")):
            primary_res = per_gamma_primary[gamma][f"{tag}_primary"]
            audit_res = per_gamma_audit[gamma][f"{tag}_audit"]
            for label, res in (("primary", primary_res), ("audit", audit_res)):
                row = {"gamma": gamma, "strategy": tag, "interpretation": label}
                row.update(summarize(res))
                rows.append(row)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(RESULTS_DIR / "exp3_comparison.csv", index=False)
    print("[exp_3] Comparison table:")
    print(comparison.round(4).to_string(index=False))
    return comparison


if __name__ == "__main__":
    run()
