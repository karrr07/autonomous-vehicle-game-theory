# Game-Theoretic Modeling of Autonomous Vehicle Interaction at Unsignalized Intersections

This repository provides the complete, reproducible Python implementation, automated verification tests, generated datasets, and publication figures for:

> S. Srinivasan, S. Karthikeya, K. V. Rashikaa, and R. Kamali, "Game-Theoretic Modeling of Autonomous Vehicle Interaction at Unsignalized Intersections: A Nash Equilibrium Analysis of the Game of Chicken."

## Scope and Limitations

This repository implements a **static, symmetric, two-player, two-action, one-shot mathematical game** with illustrative, uncalibrated normalized cost parameters (`C`, `D`, `W`). It is **not** a physical traffic simulator and **not** an operational autonomous-vehicle controller. It does **not** estimate physical collision probability, crash severity, vehicle trajectories, acceleration/braking, time-to-collision (TTC), post-encroachment time (PET), delay in seconds, queue length, throughput, or real-world safety performance.

## Mathematical Model

Each vehicle simultaneously chooses **Go (G)** or **Yield (Y)** with the symmetric payoff matrix (negative normalized costs):

| Vehicle A \ Vehicle B | Go | Yield |
|---|---|---|
| **Go** | `(-C, -C)` | `(0, -D)` |
| **Yield** | `(-D, 0)` | `(-W, -W)` |

Under `C > D > 0` and `W > 0`:
- **Pure-strategy Nash equilibria:** `(Go, Yield)` with payoff `(0, -D)`, and `(Yield, Go)` with payoff `(-D, 0)`.
- **Symmetric mixed-strategy Nash equilibrium:** each vehicle chooses Go with probability `p* = W / (C - D + W)`.
- **Joint-action probabilities (independent mixing):** `P(G,G) = p*^2`, `P(G,Y) = P(Y,G) = p*(1 - p*)`, `P(Y,Y) = (1 - p*)^2`.
- **Expected mixed-equilibrium payoff:** `u* = -p* * C = -CW / (C - D + W)`.

Because the baseline `W = 2 > D = 1` does not satisfy the strict textbook Chicken ranking (`W < D`), the model uses "Chicken" in the broader anti-coordination (Snowdrift / Hawk-Dove) sense.

## Baseline Parameters and Sensitivity Ranges

| Parameter | Baseline | Range / Policy | Type |
|---|---:|---|---|
| `C` (conflict penalty) | `5.0` | `[1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0]` | Analytical + Monte Carlo (common seed `20261024`) |
| `D` (yielding cost) | `1.0` | `[0.25, 0.5, 1.0, 2.0, 3.0, 4.0]` | Analytical only |
| `W` (mutual-waiting cost) | `2.0` | `[0.5, 1.0, 2.0, 3.0, 5.0, 8.0]` | Analytical only |
| `N` (encounters per run) | `10,000` | `[100, 1000, 10000, 100000, 1000000]` | Convergence check (200 replicates each) |
| Baseline seed | `20261024` | Fixed PCG64 seed (`np.random.default_rng`) | Baseline & common-random-number `C` sweep |
| Replicates master seed | `2026102401` | `SeedSequence.spawn(2000)` | 2,000 independent baseline replicates |
| Convergence master seed | `2026102402` | `SeedSequence.spawn(5)` -> `spawn(200)` | 200 independent replicates per `N` |

## Tested Software Environment

See `environment.txt` and `requirements.txt`:
- Python `3.14.7`
- `numpy==2.5.3`
- `scipy==1.18.1`
- `matplotlib==3.11.2`
- `pytest==9.2.0`

## Installation and Execution

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python intersection_game_simulation.py
python -m pytest -v
```

## Table and Figure Provenance Map

| Manuscript Item | Generating Function | Output File |
|---|---|---|
| Table 4 (baseline results + 95% Wilson CIs + chi-square) | `simulate_baseline()` | `data/baseline_results.csv` |
| 2,000 baseline replicates (Section 5.3 / 6.1) | `run_baseline_replicates()` | `data/baseline_replicates.csv`, `data/baseline_replicates_summary.csv` |
| Table 5 (`C` sweep, common seed `20261024`) | `run_conflict_penalty_sweep()` | `data/conflict_penalty_sweep.csv` |
| Table 6 (`D` and `W` analytical sensitivity) | `run_analytical_dw_sensitivity()` | `data/D_W_sensitivity.csv` |
| Fig. 2 (`p*` vs `C` and `W`, analytical) | `generate_figures_from_csv()` | `figures/go_probability_sensitivity.png` |
| Fig. 3 (baseline comparison + 95% Wilson CIs) | `generate_figures_from_csv()` | `figures/baseline_comparison.png` |
| Fig. 4 (joint-action probabilities vs `C`) | `generate_figures_from_csv()` | `figures/joint_action_sensitivity.png` |
| Fig. 5 (convergence error, 200 replicates per `N`) | `run_convergence_experiment()` + `generate_figures_from_csv()` | `data/convergence_replicates.csv`, `data/convergence_summary.csv`, `figures/convergence_error.png` |

## Expected Baseline Output

- `p* = 0.333333` (`1/3`)
- `Go/Go`: `1,053` (`0.1053`, theory `0.1111`)
- `Go/Yield`: `2,255` (`0.2255`, theory `0.2222`)
- `Yield/Go`: `2,216` (`0.2216`, theory `0.2222`)
- `Yield/Yield`: `4,476` (`0.4476`, theory `0.4444`)
- Pearson chi-square: `3.76415`, `df = 3`, `p = 0.28808`

This goodness-of-fit test is a numerical consistency check of the Monte Carlo sampling implementation, not empirical validation of real autonomous-vehicle behavior.
