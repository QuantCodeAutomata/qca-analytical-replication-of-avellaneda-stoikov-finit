"""Aggregation utilities for the Avellaneda-Stoikov Monte Carlo outputs."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .simulator import SimulationResult


def summarize(result: SimulationResult) -> Dict[str, float]:
    """Compute the paper's standard summary block from a SimulationResult.

    Returns dict with: ``spread``, ``mean_pnl``, ``std_pnl``,
    ``mean_inventory``, ``std_inventory``.
    """
    return {
        "spread": float(result.avg_target_spread),
        "mean_pnl": float(np.mean(result.terminal_wealth)),
        "std_pnl": float(np.std(result.terminal_wealth, ddof=1)),
        "mean_inventory": float(np.mean(result.terminal_inventory)),
        "std_inventory": float(np.std(result.terminal_inventory, ddof=1)),
    }


def build_summary_table(
    per_gamma_results: Dict[float, Dict[str, SimulationResult]],
) -> pd.DataFrame:
    """Build a tidy DataFrame: rows = (gamma, strategy), columns = metrics."""
    rows = []
    for gamma, strat_results in per_gamma_results.items():
        for strategy, result in strat_results.items():
            row = {"gamma": gamma, "strategy": strategy}
            row.update(summarize(result))
            rows.append(row)
    df = pd.DataFrame(rows)
    return df.sort_values(["gamma", "strategy"]).reset_index(drop=True)
