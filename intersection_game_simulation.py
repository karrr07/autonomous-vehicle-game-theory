"""Reproducible analytical and Monte Carlo implementation for the symmetric
two-player Game of Chicken model at an unsignalized intersection.

Scope note:
    This script implements a static, symmetric, one-shot mathematical game
    with illustrative, uncalibrated normalized cost parameters (C, D, W).
    It is NOT a physical traffic simulator or an operational autonomous-vehicle
    controller. It does NOT estimate physical collision probability, delay in
    seconds, queue length, throughput, or real-world safety.

Run from the repository root:
    python intersection_game_simulation.py

Outputs are written to data/ and figures/.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chisquare, norm

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIGURES_DIR = ROOT / "figures"

# Baseline parameters (illustrative, uncalibrated normalized utility units)
C_BASE = 5.0
D_BASE = 1.0
W_BASE = 2.0
N_BASE = 10_000
SEED_BASE = 20261024

# Exact parameter grids matching the revised manuscript
C_SWEEP_VALUES = [1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0]
D_SWEEP_VALUES = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0]
W_SWEEP_VALUES = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]

# Replication and convergence settings
N_BASELINE_REPLICATES = 2_000
SEED_REPLICATES_MASTER = 2026102401
CONVERGENCE_SAMPLE_SIZES = [100, 1_000, 10_000, 100_000, 1_000_000]
N_CONVERGENCE_REPLICATES = 200
SEED_CONVERGENCE_MASTER = 2026102402

OUTCOME_LABELS = ["Go/Go", "Go/Yield", "Yield/Go", "Yield/Yield"]


def validate_parameters(C: float, D: float, W: float) -> None:
    """Validate that parameters satisfy C > D > 0 and W > 0."""
    if not (C > D > 0.0 and W > 0.0):
        raise ValueError(
            f"Parameters must satisfy C > D > 0 and W > 0; got C={C}, D={D}, W={W}."
        )


def equilibrium_go_probability(C: float, D: float, W: float) -> float:
    """Return symmetric mixed-strategy Nash equilibrium probability p* = W/(C-D+W)."""
    validate_parameters(C, D, W)
    return float(W / (C - D + W))


def joint_action_probabilities(p: float) -> Dict[str, float]:
    """Return theoretical joint-action probabilities under independent mixing."""
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"Probability p must be in [0, 1]; got {p}.")
    return {
        "Go/Go": float(p * p),
        "Go/Yield": float(p * (1.0 - p)),
        "Yield/Go": float((1.0 - p) * p),
        "Yield/Yield": float((1.0 - p) * (1.0 - p)),
    }


def expected_equilibrium_payoff(C: float, D: float, W: float) -> float:
    """Return mixed-strategy expected payoff u* = -C*W/(C-D+W) per player."""
    validate_parameters(C, D, W)
    return float(-C * W / (C - D + W))


def comparative_statics_derivatives(C: float, D: float, W: float) -> Dict[str, float]:
    """Return analytical partial derivatives of p* and u*."""
    validate_parameters(C, D, W)
    S = C - D + W
    return {
        "dp_dC": float(-W / (S * S)),
        "dp_dD": float(W / (S * S)),
        "dp_dW": float((C - D) / (S * S)),
        "du_dC": float(W * (D - W) / (S * S)),
    }


def pure_nash_equilibria(C: float, D: float, W: float) -> List[Tuple[str, str]]:
    """Verify and return all pure-strategy Nash equilibria via best responses."""
    validate_parameters(C, D, W)
    # Payoff matrix (A, B)
    payoffs = {
        ("Go", "Go"): (-C, -C),
        ("Go", "Yield"): (0.0, -D),
        ("Yield", "Go"): (-D, 0.0),
        ("Yield", "Yield"): (-W, -W),
    }
    actions = ["Go", "Yield"]
    equilibria: List[Tuple[str, str]] = []
    for a in actions:
        for b in actions:
            u_a, u_b = payoffs[(a, b)]
            best_a = max(payoffs[(alt_a, b)][0] for alt_a in actions)
            best_b = max(payoffs[(a, alt_b)][1] for alt_b in actions)
            if u_a >= best_a and u_b >= best_b:
                equilibria.append((a, b))
    return equilibria


def wilson_score_interval(count: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Compute the two-sided Wilson score confidence interval for a proportion."""
    if n <= 0:
        raise ValueError("n must be positive.")
    if not (0 <= count <= n):
        raise ValueError("count must satisfy 0 <= count <= n.")
    z = float(norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    p_hat = count / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half_width = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def simulate_counts(
    p: float, n: int, rng: np.random.Generator
) -> Tuple[Dict[str, int], float, float]:
    """Draw n independent encounter pairs with probability p of choosing Go."""
    a_go = rng.random(n) < p
    b_go = rng.random(n) < p
    counts = {
        "Go/Go": int(np.count_nonzero(a_go & b_go)),
        "Go/Yield": int(np.count_nonzero(a_go & ~b_go)),
        "Yield/Go": int(np.count_nonzero(~a_go & b_go)),
        "Yield/Yield": int(np.count_nonzero(~a_go & ~b_go)),
    }
    return counts, float(np.mean(a_go)), float(np.mean(b_go))


def simulate_baseline(
    C: float = C_BASE,
    D: float = D_BASE,
    W: float = W_BASE,
    n: int = N_BASE,
    seed: int = SEED_BASE,
) -> Dict[str, float | int | str]:
    """Run baseline Monte Carlo experiment with Wilson intervals and chi-square test."""
    p = equilibrium_go_probability(C, D, W)
    theo = joint_action_probabilities(p)
    rng = np.random.default_rng(seed)
    counts, pA_emp, pB_emp = simulate_counts(p, n, rng)

    obs_counts = [counts[k] for k in OUTCOME_LABELS]
    exp_counts = [theo[k] * n for k in OUTCOME_LABELS]
    chi = chisquare(obs_counts, f_exp=exp_counts)

    row: Dict[str, float | int | str] = {
        "C": float(C),
        "D": float(D),
        "W": float(W),
        "N": int(n),
        "seed": int(seed),
        "p_theory": p,
        "u_star_theory": expected_equilibrium_payoff(C, D, W),
        "pA_empirical": pA_emp,
        "pB_empirical": pB_emp,
        "chi_square": float(chi.statistic),
        "chi_square_df": 3,
        "chi_square_p_value": float(chi.pvalue),
    }

    for k in OUTCOME_LABELS:
        safe = k.replace("/", "_")
        freq = counts[k] / n
        abs_dev = abs(freq - theo[k])
        rel_dev = abs_dev / theo[k] if theo[k] > 0 else float("nan")
        lo, hi = wilson_score_interval(counts[k], n, confidence=0.95)
        row[f"{safe}_count"] = counts[k]
        row[f"{safe}_empirical"] = freq
        row[f"{safe}_theory"] = theo[k]
        row[f"{safe}_expected_count"] = theo[k] * n
        row[f"{safe}_abs_dev"] = abs_dev
        row[f"{safe}_rel_dev"] = rel_dev
        row[f"{safe}_wilson_lo"] = lo
        row[f"{safe}_wilson_hi"] = hi

    return row


def run_baseline_replicates(
    n_replicates: int = N_BASELINE_REPLICATES,
    n: int = N_BASE,
    master_seed: int = SEED_REPLICATES_MASTER,
) -> Tuple[List[Dict[str, float | int]], Dict[str, float | int]]:
    """Run independent-seed baseline replicates using SeedSequence.spawn."""
    p = equilibrium_go_probability(C_BASE, D_BASE, W_BASE)
    theo = joint_action_probabilities(p)
    exp_counts = np.array([theo[k] * n for k in OUTCOME_LABELS], dtype=float)

    ss = np.random.SeedSequence(master_seed)
    child_seeds = ss.spawn(n_replicates)

    rows: List[Dict[str, float | int]] = []
    gg_freqs = np.empty(n_replicates, dtype=float)

    for idx, child_ss in enumerate(child_seeds):
        rng = np.random.default_rng(child_ss)
        counts, _, _ = simulate_counts(p, n, rng)
        obs = np.array([counts[k] for k in OUTCOME_LABELS], dtype=float)
        chi = chisquare(obs, f_exp=exp_counts)
        gg_freq = counts["Go/Go"] / n
        gg_freqs[idx] = gg_freq
        rows.append(
            {
                "replicate_id": idx + 1,
                "seed_entropy": int(child_ss.entropy),
                "spawn_key": int(child_ss.spawn_key[0]),
                "Go_Go_count": counts["Go/Go"],
                "Go_Yield_count": counts["Go/Yield"],
                "Yield_Go_count": counts["Yield/Go"],
                "Yield_Yield_count": counts["Yield/Yield"],
                "Go_Go_freq": gg_freq,
                "Go_Yield_freq": counts["Go/Yield"] / n,
                "Yield_Go_freq": counts["Yield/Go"] / n,
                "Yield_Yield_freq": counts["Yield/Yield"] / n,
                "chi_square": float(chi.statistic),
                "chi_square_p_value": float(chi.pvalue),
            }
        )

    p_gg_theo = theo["Go/Go"]
    theo_sd = math.sqrt(p_gg_theo * (1.0 - p_gg_theo) / n)
    p2_5, p97_5 = np.percentile(gg_freqs, [2.5, 97.5])
    summary = {
        "n_replicates": int(n_replicates),
        "N_per_replicate": int(n),
        "master_seed": int(master_seed),
        "Go_Go_theory": float(p_gg_theo),
        "Go_Go_mean": float(np.mean(gg_freqs)),
        "Go_Go_sd": float(np.std(gg_freqs, ddof=1)),
        "Go_Go_theory_sd": float(theo_sd),
        "Go_Go_p2_5": float(p2_5),
        "Go_Go_p97_5": float(p97_5),
        "Go_Go_min": float(np.min(gg_freqs)),
        "Go_Go_max": float(np.max(gg_freqs)),
    }
    return rows, summary


def run_conflict_penalty_sweep(
    c_values: Sequence[float] = C_SWEEP_VALUES,
    D: float = D_BASE,
    W: float = W_BASE,
    n: int = N_BASE,
    seed: int = SEED_BASE,
) -> List[Dict[str, float | int]]:
    """Sweep conflict penalty C using a common random seed (CRN) across C values."""
    rows: List[Dict[str, float | int]] = []
    for c in c_values:
        c_f = float(c)
        res = simulate_baseline(C=c_f, D=D, W=W, n=n, seed=seed)
        p = float(res["p_theory"])
        theo = joint_action_probabilities(p)
        one_go_theo = theo["Go/Yield"] + theo["Yield/Go"]
        one_go_emp = float(res["Go_Yield_empirical"]) + float(res["Yield_Go_empirical"])
        max_abs_dev = max(
            float(res["Go_Go_abs_dev"]),
            float(res["Go_Yield_abs_dev"]),
            float(res["Yield_Go_abs_dev"]),
            float(res["Yield_Yield_abs_dev"]),
        )
        rows.append(
            {
                "C": c_f,
                "D": float(D),
                "W": float(W),
                "N": int(n),
                "seed": int(seed),
                "p_theory": p,
                "u_star_theory": float(res["u_star_theory"]),
                "GG_theory": theo["Go/Go"],
                "GG_empirical": float(res["Go_Go_empirical"]),
                "GG_count": int(res["Go_Go_count"]),
                "GY_theory": theo["Go/Yield"],
                "GY_empirical": float(res["Go_Yield_empirical"]),
                "GY_count": int(res["Go_Yield_count"]),
                "YG_theory": theo["Yield/Go"],
                "YG_empirical": float(res["Yield_Go_empirical"]),
                "YG_count": int(res["Yield_Go_count"]),
                "OneGo_theory": one_go_theo,
                "OneGo_empirical": one_go_emp,
                "YY_theory": theo["Yield/Yield"],
                "YY_empirical": float(res["Yield_Yield_empirical"]),
                "YY_count": int(res["Yield_Yield_count"]),
                "GG_abs_dev": float(res["Go_Go_abs_dev"]),
                "GY_abs_dev": float(res["Go_Yield_abs_dev"]),
                "YG_abs_dev": float(res["Yield_Go_abs_dev"]),
                "YY_abs_dev": float(res["Yield_Yield_abs_dev"]),
                "max_abs_dev": max_abs_dev,
            }
        )
    return rows


def run_analytical_dw_sensitivity(
    d_values: Sequence[float] = D_SWEEP_VALUES,
    w_values: Sequence[float] = W_SWEEP_VALUES,
    C: float = C_BASE,
    D_fixed: float = D_BASE,
    W_fixed: float = W_BASE,
) -> List[Dict[str, float | str]]:
    """Compute closed-form D and W sensitivity analyses (no Monte Carlo)."""
    rows: List[Dict[str, float | str]] = []
    for d in d_values:
        d_f = float(d)
        p = equilibrium_go_probability(C, d_f, W_fixed)
        theo = joint_action_probabilities(p)
        rows.append(
            {
                "sweep_param": "D",
                "param_value": d_f,
                "C": float(C),
                "D": d_f,
                "W": float(W_fixed),
                "p_theory": p,
                "P_GG": theo["Go/Go"],
                "P_GY": theo["Go/Yield"],
                "P_YG": theo["Yield/Go"],
                "P_YY": theo["Yield/Yield"],
                "u_star_theory": expected_equilibrium_payoff(C, d_f, W_fixed),
            }
        )
    for w in w_values:
        w_f = float(w)
        p = equilibrium_go_probability(C, D_fixed, w_f)
        theo = joint_action_probabilities(p)
        rows.append(
            {
                "sweep_param": "W",
                "param_value": w_f,
                "C": float(C),
                "D": float(D_fixed),
                "W": w_f,
                "p_theory": p,
                "P_GG": theo["Go/Go"],
                "P_GY": theo["Go/Yield"],
                "P_YG": theo["Yield/Go"],
                "P_YY": theo["Yield/Yield"],
                "u_star_theory": expected_equilibrium_payoff(C, D_fixed, w_f),
            }
        )
    return rows


def run_convergence_experiment(
    sample_sizes: Sequence[int] = CONVERGENCE_SAMPLE_SIZES,
    n_replicates: int = N_CONVERGENCE_REPLICATES,
    master_seed: int = SEED_CONVERGENCE_MASTER,
) -> Tuple[List[Dict[str, float | int]], List[Dict[str, float | int]]]:
    """Run convergence experiment using exact multinomial draws equivalent to independent coin flips."""
    p = equilibrium_go_probability(C_BASE, D_BASE, W_BASE)
    theo_dict = joint_action_probabilities(p)
    theo = np.array([theo_dict[k] for k in OUTCOME_LABELS], dtype=float)

    ss = np.random.SeedSequence(master_seed)
    level_seeds = ss.spawn(len(sample_sizes))

    rep_rows: List[Dict[str, float | int]] = []
    summary_rows: List[Dict[str, float | int]] = []

    for n_val, level_ss in zip(sample_sizes, level_seeds):
        n_int = int(n_val)
        child_seeds = level_ss.spawn(n_replicates)
        max_errors = np.empty(n_replicates, dtype=float)
        for rep_idx, child_ss in enumerate(child_seeds):
            rng = np.random.default_rng(child_ss)
            counts = rng.multinomial(n_int, theo)
            freqs = counts / n_int
            abs_errs = np.abs(freqs - theo)
            max_err = float(np.max(abs_errs))
            max_errors[rep_idx] = max_err
            rep_rows.append(
                {
                    "N": n_int,
                    "replicate_id": rep_idx + 1,
                    "spawn_key_N": int(level_ss.spawn_key[0]),
                    "spawn_key_rep": int(child_ss.spawn_key[1]),
                    "Go_Go_freq": float(freqs[0]),
                    "Go_Yield_freq": float(freqs[1]),
                    "Yield_Go_freq": float(freqs[2]),
                    "Yield_Yield_freq": float(freqs[3]),
                    "max_abs_error": max_err,
                }
            )
        p2_5, p50, p97_5 = np.percentile(max_errors, [2.5, 50.0, 97.5])
        summary_rows.append(
            {
                "N": n_int,
                "n_replicates": int(n_replicates),
                "mean_max_abs_error": float(np.mean(max_errors)),
                "sd_max_abs_error": float(np.std(max_errors, ddof=1)),
                "median_max_abs_error": float(p50),
                "p2_5_max_abs_error": float(p2_5),
                "p97_5_max_abs_error": float(p97_5),
            }
        )

    return rep_rows, summary_rows


def write_csv(path: Path, rows: Sequence[Dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generate_figures_from_csv() -> None:
    """Generate all four manuscript figures directly from saved CSV files."""
    # Fig 3: Baseline comparison with 95% Wilson intervals
    base_row = read_csv_rows(DATA_DIR / "baseline_results.csv")[0]
    theo_vals = [float(base_row[f"{k.replace('/', '_')}_theory"]) for k in OUTCOME_LABELS]
    emp_vals = [float(base_row[f"{k.replace('/', '_')}_empirical"]) for k in OUTCOME_LABELS]
    err_lo = [emp_vals[i] - float(base_row[f"{OUTCOME_LABELS[i].replace('/', '_')}_wilson_lo"]) for i in range(4)]
    err_hi = [float(base_row[f"{OUTCOME_LABELS[i].replace('/', '_')}_wilson_hi"]) - emp_vals[i] for i in range(4)]

    x = np.arange(len(OUTCOME_LABELS))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.bar(x - width / 2, theo_vals, width, label="Theory", color="#5b8db8")
    ax.bar(
        x + width / 2,
        emp_vals,
        width,
        yerr=[err_lo, err_hi],
        capsize=4,
        label=f"Simulation (N = {int(base_row['N']):,})",
        color="#d96b27",
        error_kw={"elinewidth": 1.2, "ecolor": "#333333"},
    )
    for i, tv in enumerate(theo_vals):
        ax.text(x[i] - width / 2, tv + 0.012, f"{tv:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(OUTCOME_LABELS)
    ax.set_ylabel("Joint-profile probability")
    ax.set_title("Baseline: C = 5, D = 1, W = 2")
    ax.set_ylim(0, 0.54)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "baseline_comparison.png", dpi=220)
    plt.close(fig)

    # Fig 2: Analytical equilibrium Go probability p* sensitivity (two panels)
    c_grid = np.linspace(1.01, 20.0, 300)
    w_grid = np.linspace(0.01, 10.0, 300)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.9))

    for w_val, ls, lbl in [(1.0, "-", "W = 1"), (2.0, "-", "W = 2 (baseline)"), (4.0, "--", "W = 4")]:
        ps = [equilibrium_go_probability(c, 1.0, w_val) for c in c_grid]
        ax1.plot(c_grid, ps, linestyle=ls, linewidth=1.8, label=lbl)
    ax1.plot([5.0], [1.0 / 3.0], "ko", markersize=5)
    ax1.annotate("C = 5, p* = 1/3", xy=(5.0, 1.0 / 3.0), xytext=(7.2, 0.43),
                 arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.8}, fontsize=8.5)
    ax1.set_xlabel("Conflict penalty C (normalized units)")
    ax1.set_ylabel("Equilibrium Go probability p*")
    ax1.set_title("(a) Varying C, D = 1 fixed")
    ax1.set_ylim(0, 1.02)
    ax1.set_xlim(1, 20)
    ax1.grid(True, alpha=0.3)
    ax1.legend(frameon=False, fontsize=8.5)

    for c_val, ls, lbl in [(3.0, "-", "C = 3"), (5.0, "-", "C = 5 (baseline)"), (8.0, "--", "C = 8")]:
        ps = [equilibrium_go_probability(c_val, 1.0, w) for w in w_grid]
        ax2.plot(w_grid, ps, linestyle=ls, linewidth=1.8, label=lbl)
    ax2.plot([2.0], [1.0 / 3.0], "ko", markersize=5)
    ax2.set_xlabel("Mutual-waiting cost W (normalized units)")
    ax2.set_ylabel("Equilibrium Go probability p*")
    ax2.set_title("(b) Varying W, D = 1 fixed")
    ax2.set_ylim(0, 1.02)
    ax2.set_xlim(0, 10)
    ax2.grid(True, alpha=0.3)
    ax2.legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "go_probability_sensitivity.png", dpi=220)
    plt.close(fig)

    # Fig 4: Joint-action probabilities vs C (from conflict_penalty_sweep.csv)
    sweep_rows = read_csv_rows(DATA_DIR / "conflict_penalty_sweep.csv")
    cs = np.array([float(r["C"]) for r in sweep_rows])
    gg_t = np.array([float(r["GG_theory"]) for r in sweep_rows])
    gg_e = np.array([float(r["GG_empirical"]) for r in sweep_rows])
    og_t = np.array([float(r["OneGo_theory"]) for r in sweep_rows])
    og_e = np.array([float(r["OneGo_empirical"]) for r in sweep_rows])
    yy_t = np.array([float(r["YY_theory"]) for r in sweep_rows])
    yy_e = np.array([float(r["YY_empirical"]) for r in sweep_rows])

    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    c_smooth = np.linspace(1.5, 20.0, 300)
    p_smooth = np.array([equilibrium_go_probability(c, D_BASE, W_BASE) for c in c_smooth])
    ax.plot(c_smooth, p_smooth ** 2, color="#d95f02", linewidth=1.6, label="Go/Go (theory)")
    ax.scatter(cs, gg_e, marker="o", facecolors="none", edgecolors="#d95f02", s=34, label="Go/Go (sim.)")
    ax.plot(c_smooth, 2 * p_smooth * (1 - p_smooth), color="#3182bd", linewidth=1.6, label="One goes, one yields (theory)")
    ax.scatter(cs, og_e, marker="s", facecolors="none", edgecolors="#3182bd", s=34, label="One goes, one yields (sim.)")
    ax.plot(c_smooth, (1 - p_smooth) ** 2, color="#636363", linewidth=1.6, label="Yield/Yield (theory)")
    ax.scatter(cs, yy_e, marker="^", facecolors="none", edgecolors="#636363", s=38, label="Yield/Yield (sim.)")
    ax.set_xlabel("Conflict penalty C (D = 1, W = 2)")
    ax.set_ylabel("Profile probability")
    ax.set_title("Lines: theory; markers: simulation (N = 10,000, seed 20261024)")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(1, 20.5)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8.2, loc="center right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "joint_action_sensitivity.png", dpi=220)
    plt.close(fig)

    # Fig 5: Convergence plot from convergence_summary.csv
    conv_rows = read_csv_rows(DATA_DIR / "convergence_summary.csv")
    ns = np.array([float(r["N"]) for r in conv_rows])
    errs = np.array([float(r["mean_max_abs_error"]) for r in conv_rows])
    # Anchor N^(-1/2) reference line at N = 10,000
    idx_10k = int(np.argmin(np.abs(ns - 10_000.0)))
    ref = errs[idx_10k] * np.sqrt(ns[idx_10k] / ns)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.loglog(ns, errs, "o-", color="#2b6cb0", linewidth=1.8, markersize=5.5,
              label=f"Mean max. abs. error ({int(conv_rows[0]['n_replicates'])} runs)")
    ax.loglog(ns, ref, "--", color="#555555", linewidth=1.2, label=r"$\propto N^{-1/2}$ reference")
    ax.set_xlabel("Number of encounters N")
    ax.set_ylabel("Error in profile frequencies")
    ax.set_title("Sampling error versus sample size")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "convergence_error.png", dpi=220)
    plt.close(fig)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1/5 Running baseline Monte Carlo experiment...")
    baseline = simulate_baseline()
    write_csv(DATA_DIR / "baseline_results.csv", [baseline])
    print(
        f"    Baseline: p*={baseline['p_theory']:.6f}, "
        f"GG={baseline['Go_Go_empirical']:.4f}, GY={baseline['Go_Yield_empirical']:.4f}, "
        f"YG={baseline['Yield_Go_empirical']:.4f}, YY={baseline['Yield_Yield_empirical']:.4f}, "
        f"chi2={baseline['chi_square']:.5f}, p={baseline['chi_square_p_value']:.5f}"
    )

    print(f"2/5 Running {N_BASELINE_REPLICATES:,} independent-seed baseline replicates...")
    rep_rows, rep_summary = run_baseline_replicates()
    write_csv(DATA_DIR / "baseline_replicates.csv", rep_rows)
    write_csv(DATA_DIR / "baseline_replicates_summary.csv", [rep_summary])
    print(
        f"    Replicates: mean={rep_summary['Go_Go_mean']:.5f}, "
        f"sd={rep_summary['Go_Go_sd']:.5f} (theory {rep_summary['Go_Go_theory_sd']:.5f}), "
        f"95% pct=[{rep_summary['Go_Go_p2_5']:.5f}, {rep_summary['Go_Go_p97_5']:.5f}]"
    )

    print("3/5 Running conflict-penalty C sensitivity sweep (common seed 20261024)...")
    c_rows = run_conflict_penalty_sweep()
    write_csv(DATA_DIR / "conflict_penalty_sweep.csv", c_rows)
    print(f"    C sweep: {len(c_rows)} rows, max abs dev={max(r['max_abs_dev'] for r in c_rows):.5f}")

    print("4/5 Computing analytical D and W sensitivity tables...")
    dw_rows = run_analytical_dw_sensitivity()
    write_csv(DATA_DIR / "D_W_sensitivity.csv", dw_rows)
    print(f"    D/W sensitivity: {len(dw_rows)} rows")

    print(f"5/5 Running convergence experiment ({N_CONVERGENCE_REPLICATES} reps x {len(CONVERGENCE_SAMPLE_SIZES)} N values)...")
    conv_rep_rows, conv_sum_rows = run_convergence_experiment()
    write_csv(DATA_DIR / "convergence_replicates.csv", conv_rep_rows)
    write_csv(DATA_DIR / "convergence_summary.csv", conv_sum_rows)
    for r in conv_sum_rows:
        print(f"    N={int(r['N']):>9,}: mean max abs error = {r['mean_max_abs_error']:.5f}")

    print("Generating figures from saved CSV files...")
    generate_figures_from_csv()
    print("Done. All CSVs written to data/ and all figures written to figures/.")


if __name__ == "__main__":
    main()
