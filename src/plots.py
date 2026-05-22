"""Visualization helpers built on seaborn (with matplotlib backend).

The instructions ask for visualizations using a dedicated plotting library;
we use **seaborn** as the high-level styling layer and matplotlib as the
canvas backend.  All figures are saved to ``results/figures``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping

import matplotlib

matplotlib.use("Agg")  # headless backend for batch runs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .simulator import SimulationResult

sns.set_theme(style="whitegrid", context="talk")


def plot_sample_path(
    result: SimulationResult, title: str, out_path: Path
) -> None:
    """Plot the first MC path: mid, reservation price, bid quote, ask quote."""
    sp = result.sample_path
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax1.plot(sp["time"], sp["mid"], label="Mid S_t", color="black", linewidth=1.5)
    ax1.plot(sp["time"], sp["reservation"], label="Reservation r_t",
             color="tab:blue", linestyle="--", linewidth=1.4)
    ax1.plot(sp["time"], sp["ask"], label="Ask quote p^a", color="tab:red",
             linewidth=0.9, alpha=0.85)
    ax1.plot(sp["time"], sp["bid"], label="Bid quote p^b", color="tab:green",
             linewidth=0.9, alpha=0.85)
    ax1.set_ylabel("Price")
    ax1.set_title(title)
    ax1.legend(loc="best", fontsize=10)

    ax2.step(sp["time"], sp["inventory"], where="post", color="tab:purple")
    ax2.set_ylabel("Inventory q_t")
    ax2.set_xlabel("Time")
    ax2.axhline(0, color="grey", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_pnl_histogram(
    results: Mapping[str, SimulationResult],
    gamma: float,
    out_path: Path,
    suffix: str = "",
) -> None:
    """Histogram comparison of terminal P&L between strategies for fixed gamma."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    palette = sns.color_palette("deep", len(results))
    for (label, res), color in zip(results.items(), palette):
        sns.histplot(
            res.terminal_wealth,
            bins=40,
            stat="density",
            label=label,
            color=color,
            alpha=0.45,
            ax=ax,
        )
    ax.set_xlabel(r"Terminal wealth $\Pi_T$")
    ax.set_ylabel("Density")
    ax.set_title(f"Terminal P&L histogram, gamma = {gamma}{suffix}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_inventory_histogram(
    results: Mapping[str, SimulationResult],
    gamma: float,
    out_path: Path,
    suffix: str = "",
) -> None:
    """Histogram comparison of terminal inventory between strategies."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    palette = sns.color_palette("deep", len(results))
    for (label, res), color in zip(results.items(), palette):
        sns.histplot(
            res.terminal_inventory,
            bins=40,
            stat="density",
            label=label,
            color=color,
            alpha=0.45,
            ax=ax,
        )
    ax.set_xlabel(r"Terminal inventory $q_T$")
    ax.set_ylabel("Density")
    ax.set_title(f"Terminal inventory histogram, gamma = {gamma}{suffix}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_analytical_curves(
    gammas, T: float, sigma: float, k: float, out_path: Path
) -> None:
    """Plot total spread vs t and reservation price vs q for each gamma."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    t_grid = np.linspace(0, T, 200)
    q_grid = np.arange(-10, 11)

    for gamma in gammas:
        spread = gamma * sigma ** 2 * (T - t_grid) + (2.0 / gamma) * np.log1p(gamma / k)
        axes[0].plot(t_grid, spread, label=f"gamma = {gamma}")
        r_minus_s = -q_grid * gamma * sigma ** 2 * T
        axes[1].plot(q_grid, r_minus_s, marker="o", label=f"gamma = {gamma}")
    axes[0].set_xlabel("t")
    axes[0].set_ylabel(r"$\delta^a + \delta^b$")
    axes[0].set_title("Approximate total spread vs t (T=1)")
    axes[0].legend()

    axes[1].set_xlabel("q")
    axes[1].set_ylabel(r"$r(s,q,0) - s$")
    axes[1].set_title("Reservation-price shift at t=0")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def render_summary_table_csv(df: pd.DataFrame, out_path: Path) -> None:
    """Persist a summary DataFrame to CSV (rounded for readability)."""
    df.round(4).to_csv(out_path, index=False)
