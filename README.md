# Avellaneda-Stoikov Finite-Horizon Replication

Three-experiment replication of Avellaneda & Stoikov, *High-Frequency Trading in a
Limit Order Book* (2008), finite-horizon section.

| Experiment | Description |
|-----------|-------------|
| **exp_1** | Analytical (sympy) replication of the closed-form frozen-inventory value, reservation bid/ask/mid prices, optimal quote distances and total spread. |
| **exp_2** | Primary Monte Carlo replication: inventory-based strategy vs symmetric benchmark using the **published time-dependent** spread. |
| **exp_3** | Audit replication with the **constant** spread `2/γ·ln(1+γ/k)` that better matches the paper's reported spread column. |

## Repository layout

```
src/         # analytics, strategies, simulator, metrics, plots
exp/         # exp_1, exp_2, exp_3, run_all drivers
tests/       # pytest unit + regression tests
data/        # (empty — no external data required; pure synthetic Monte Carlo)
results/     # RESULTS.md, CSV tables, figures/, raw/*.npz
```

## Setup

```bash
pip install numpy pandas sympy scipy matplotlib seaborn pytest tabulate
```

## Running

```bash
# Individual experiments
python -m exp.exp_1_analytical
python -m exp.exp_2_primary_mc
python -m exp.exp_3_audit

# Full pipeline (writes results/RESULTS.md)
python -m exp.run_all

# Tests
pytest -q
```

## Parameters (paper defaults)

`S0=100`, `T=1`, `dt=0.005` (N=200 steps), `σ=2`, `A=140`, `k=1.5`,
`q0=0`, `X0=0`, 1000 Monte Carlo paths, `γ ∈ {0.1, 0.01, 0.5}`.
All randomness is seeded; the two strategies in each γ block are simulated
under **common random numbers** to make the comparison noise-free.

## Key formulas reproduced

| Quantity | Formula |
|----------|---------|
| Value function | `v = -exp(-γx)·exp(-γqs)·exp(γ²q²σ²(T-t)/2)` |
| Reservation ask | `r^a = s + (1-2q)γσ²(T-t)/2` |
| Reservation bid | `r^b = s + (-1-2q)γσ²(T-t)/2` |
| Reservation price | `r = (r^a + r^b)/2 = s - qγσ²(T-t)` |
| δ^a, δ^b (primary) | `δ^{a,b} = (1∓2q)γσ²(T-t)/2 + (1/γ)·ln(1+γ/k)` |
| Total spread | `δ^a + δ^b = γσ²(T-t) + (2/γ)·ln(1+γ/k)` |
| Audit half-spread | `h = (1/γ)·ln(1+γ/k)` |
