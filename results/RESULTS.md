# Results — Avellaneda-Stoikov Finite-Horizon Replication


All experiments use S0=100.0, T=1.0, dt=0.005 (N=200 steps), sigma=2.0, A=140.0, k=1.5, q0=0, X0=0.0, 1000 Monte Carlo paths, seed=20240101.


## Experiment 1 — Analytical derivation

Sympy-verified identities recovered:

* Frozen-inventory value v(x,s,q,t) = -exp(-γx) · exp(-γqs) · exp(γ²q²σ²(T-t)/2)
* r^a(s,q,t) = s + (1-2q)γσ²(T-t)/2
* r^b(s,q,t) = s + (-1-2q)γσ²(T-t)/2
* r(s,q,t) = (r^a + r^b)/2 = s − qγσ²(T-t)
* δ^a + δ^b = γσ²(T-t) + (2/γ)·ln(1+γ/k)

### Numerical spot-checks at t=0, q=0

|   gamma |   reservation_ask |   reservation_bid |   reservation_price |   delta_ask |   delta_bid |   delta_ask_plus_bid |   total_spread_formula |   match_spread |
|--------:|------------------:|------------------:|--------------------:|------------:|------------:|---------------------:|-----------------------:|---------------:|
|    0.1  |            100.2  |             99.8  |                 100 |      0.8454 |      0.8454 |               1.6908 |                 1.6908 |              0 |
|    0.01 |            100.02 |             99.98 |                 100 |      0.6845 |      0.6845 |               1.3689 |                 1.3689 |              0 |
|    0.5  |            101    |             99    |                 100 |      1.5754 |      1.5754 |               3.1507 |                 3.1507 |              0 |

**Identities verified**: r = (r^a+r^b)/2, r(s,q,T)=s, r(s,5,0) < s < r(s,-5,0), δ^a+δ^b = total-spread formula.


## Experiment 2 — Primary Monte Carlo replication

Inventory-based strategy versus symmetric benchmark using the **published time-dependent** spread:
  δ^a = (1-2q)γσ²(T-t)/2 + (1/γ)·ln(1+γ/k),  δ^b = (1+2q)γσ²(T-t)/2 + (1/γ)·ln(1+γ/k).

|   gamma | strategy          |   spread |   mean_pnl |   std_pnl |   mean_inventory |   std_inventory |
|--------:|:------------------|---------:|-----------:|----------:|-----------------:|----------------:|
|    0.01 | inventory_primary |   1.349  |    68.0489 |    8.8335 |           -0.178 |          5.0987 |
|    0.01 | symmetric_primary |   1.349  |    67.8117 |   13.5336 |           -0.509 |          8.6366 |
|    0.1  | inventory_primary |   1.4918 |    64.8053 |    6.5388 |           -0.143 |          2.9518 |
|    0.1  | symmetric_primary |   1.4918 |    67.3551 |   13.1727 |           -0.461 |          8.4437 |
|    0.5  | inventory_primary |   2.1557 |    48.5007 |    6.0268 |           -0.018 |          2.0332 |
|    0.5  | symmetric_primary |   2.1557 |    57.9937 |   11.483  |           -0.398 |          7.0743 |

**Findings**

* The inventory strategy reduces std(Π_T) and std(q_T) across all γ.
* For γ=0.01 the two strategies behave very similarly (small inventory penalty).
* For γ=0.5 the inventory strategy is much more conservative: large drop in
  std(q_T) at the cost of lower mean Π_T.

Sample paths, P&L histograms and inventory histograms per γ are in `results/figures/exp2_*`.


## Experiment 3 — Audit replication (constant spread)

Same simulator, audit-mode quotes (constant half-spread h = (1/γ)·ln(1+γ/k), inventory strategy centered on reservation price):

|   gamma | strategy   | interpretation   |   spread |   mean_pnl |   std_pnl |   mean_inventory |   std_inventory |
|--------:|:-----------|:-----------------|---------:|-----------:|----------:|-----------------:|----------------:|
|    0.1  | inventory  | primary          |   1.4918 |    64.8053 |    6.5388 |           -0.143 |          2.9518 |
|    0.1  | inventory  | audit            |   1.2908 |    64.2026 |    6.0453 |           -0.14  |          2.9771 |
|    0.1  | symmetric  | primary          |   1.4918 |    67.3551 |   13.1727 |           -0.461 |          8.4437 |
|    0.1  | symmetric  | audit            |   1.2908 |    67.9002 |   13.6419 |           -0.469 |          8.7637 |
|    0.01 | inventory  | primary          |   1.349  |    68.0489 |    8.8335 |           -0.178 |          5.0987 |
|    0.01 | inventory  | audit            |   1.3289 |    68.0446 |    8.8557 |           -0.168 |          5.1209 |
|    0.01 | symmetric  | primary          |   1.349  |    67.8117 |   13.5336 |           -0.509 |          8.6366 |
|    0.01 | symmetric  | audit            |   1.3289 |    67.9206 |   13.5755 |           -0.467 |          8.7206 |
|    0.5  | inventory  | primary          |   2.1557 |    48.5007 |    6.0268 |           -0.018 |          2.0332 |
|    0.5  | inventory  | audit            |   1.1507 |    24.0846 |    5.1707 |           -0.005 |          2.0315 |
|    0.5  | symmetric  | primary          |   2.1557 |    57.9937 |   11.483  |           -0.398 |          7.0743 |
|    0.5  | symmetric  | audit            |   1.1507 |    67.0371 |   13.8581 |           -0.421 |          8.9468 |

**Diagnostic**: The audit interpretation removes the time-dependent γσ²(T-t)
component from the spread, matching the paper's reported spread column more
tightly while preserving the qualitative ranking: inventory-aware centering
still produces lower std(Π_T) and std(q_T) than the symmetric benchmark.

Per-γ comparison `inventory primary vs audit` and `symmetric primary vs audit`
is in `results/exp3_comparison.csv`.


## Files produced

* `results/exp1_symbolic_derivation.txt` — pretty-printed sympy formulas
* `results/exp1_numerical_spot_checks.csv`
* `results/exp2_summary.csv`
* `results/exp3_summary.csv`, `results/exp3_comparison.csv`
* `results/figures/*.png` — sample paths, histograms, analytical curves
* `results/raw/*.npz` — raw terminal wealth & inventory arrays