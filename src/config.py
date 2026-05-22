"""Global parameters for the Avellaneda-Stoikov replication.

These constants match the paper's main experimental setup:
    S0 = 100, T = 1, dt = 0.005 (N = 200 steps),
    sigma = 2, A = 140, k = 1.5,
    q0 = 0, X0 = 0, 1000 Monte Carlo paths,
    gamma in {0.1, 0.01, 0.5}.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class ASParams:
    """Container for all Avellaneda-Stoikov simulation parameters."""

    S0: float = 100.0
    T: float = 1.0
    dt: float = 0.005
    sigma: float = 2.0
    A: float = 140.0
    k: float = 1.5
    q0: int = 0
    X0: float = 0.0
    n_paths: int = 1000
    gammas: Tuple[float, ...] = (0.1, 0.01, 0.5)
    seed: int = 20240101

    @property
    def n_steps(self) -> int:
        """Number of discrete time steps on [0, T] with step dt."""
        return int(round(self.T / self.dt))


DEFAULT_PARAMS: ASParams = ASParams()
