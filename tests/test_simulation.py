"""Automated verification tests for generated simulation CSVs and figures."""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIGURES_DIR = ROOT / "figures"


def _load_csv(name: str):
    path = DATA_DIR / name
    assert path.exists(), f"Missing CSV: {path}"
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_baseline_csv():
    rows = _load_csv("baseline_results.csv")
    assert len(rows) == 1
    r = rows[0]
    n = int(r["N"])
    assert n == 10_000
    assert int(r["seed"]) == 20261024
    assert math.isclose(float(r["p_theory"]), 1.0 / 3.0, rel_tol=1e-12)

    counts = [int(r[f"{k}_count"]) for k in ["Go_Go", "Go_Yield", "Yield_Go", "Yield_Yield"]]
    freqs = [float(r[f"{k}_empirical"]) for k in ["Go_Go", "Go_Yield", "Yield_Go", "Yield_Yield"]]
    assert sum(counts) == n
    assert math.isclose(sum(freqs), 1.0, rel_tol=1e-12)
    assert int(r["chi_square_df"]) == 3
    assert 0.0 <= float(r["chi_square_p_value"]) <= 1.0

    for k in ["Go_Go", "Go_Yield", "Yield_Go", "Yield_Yield"]:
        lo = float(r[f"{k}_wilson_lo"])
        hi = float(r[f"{k}_wilson_hi"])
        emp = float(r[f"{k}_empirical"])
        assert 0.0 <= lo <= emp <= hi <= 1.0


def test_baseline_replicates_csv():
    rows = _load_csv("baseline_replicates.csv")
    assert len(rows) == 2_000
    summary = _load_csv("baseline_replicates_summary.csv")[0]
    assert int(summary["n_replicates"]) == 2_000
    assert 0.10 < float(summary["Go_Go_mean"]) < 0.12
    assert 0.002 < float(summary["Go_Go_sd"]) < 0.005


def test_conflict_penalty_sweep_csv():
    rows = _load_csv("conflict_penalty_sweep.csv")
    cs = [float(r["C"]) for r in rows]
    assert cs[0] == 1.5
    assert cs[-1] == 20.0
    for r in rows:
        assert int(r["seed"]) == 20261024
        tot = int(r["GG_count"]) + int(r["GY_count"]) + int(r["YG_count"]) + int(r["YY_count"])
        assert tot == int(r["N"])
        p_sum = float(r["GG_theory"]) + float(r["GY_theory"]) + float(r["YG_theory"]) + float(r["YY_theory"])
        assert math.isclose(p_sum, 1.0, rel_tol=1e-12)


def test_dw_sensitivity_csv():
    rows = _load_csv("D_W_sensitivity.csv")
    d_rows = [r for r in rows if r["sweep_param"] == "D"]
    w_rows = [r for r in rows if r["sweep_param"] == "W"]
    assert float(d_rows[0]["param_value"]) == 0.25
    assert float(d_rows[-1]["param_value"]) == 4.0
    assert float(w_rows[0]["param_value"]) == 0.5
    assert float(w_rows[-1]["param_value"]) == 8.0


def test_convergence_csv():
    rep_rows = _load_csv("convergence_replicates.csv")
    sum_rows = _load_csv("convergence_summary.csv")
    assert len(sum_rows) == 5
    assert len(rep_rows) == 5 * 200
    errs = [float(r["mean_max_abs_error"]) for r in sum_rows]
    # Error should strictly decrease as sample size increases from 100 to 1,000,000
    assert all(errs[i] > errs[i + 1] for i in range(len(errs) - 1))


def test_figures_exist():
    expected = [
        "baseline_comparison.png",
        "go_probability_sensitivity.png",
        "joint_action_sensitivity.png",
        "convergence_error.png",
    ]
    for name in expected:
        p = FIGURES_DIR / name
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or empty figure: {p}"
