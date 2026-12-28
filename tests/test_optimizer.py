"""Phase 6 tests: cost-matrix optimality, sensitivity monotonicity, and Phase 6 contract."""

from __future__ import annotations

import json

import numpy as np

from src.pipeline.metrics import bayes_optimal_threshold
from src.pipeline.optimizer import optimize_cost_threshold_grid, optimize_f1_threshold_grid
from src.pipeline.schema import PROJECT_ROOT


def test_cost_grid_recovers_bayes_optimum_on_calibrated_synthetic() -> None:
    rng = np.random.default_rng(42)
    n = 30000
    p = rng.uniform(0.01, 0.55, size=n)
    y = rng.binomial(1, p)
    amt = np.full(n, 15000.0)

    thr_bayes = bayes_optimal_threshold(15000.0, 0.16, 0.75, 150.0)
    thr_grid, _ = optimize_cost_threshold_grid(y, p, amt, 0.16, 0.75, 150.0)
    assert abs(thr_grid - thr_bayes) < 0.03

    thr_f1, f1_val = optimize_f1_threshold_grid(y, p)
    assert 0.05 <= thr_f1 <= 0.80
    assert 0.0 < f1_val <= 1.0


def test_bayes_threshold_monotonic_in_lgd_and_yield() -> None:
    t_low_lgd = bayes_optimal_threshold(15000.0, 0.16, 0.50, 150.0)
    t_high_lgd = bayes_optimal_threshold(15000.0, 0.16, 0.85, 150.0)
    assert t_low_lgd > t_high_lgd

    t_low_yld = bayes_optimal_threshold(15000.0, 0.10, 0.75, 150.0)
    t_high_yld = bayes_optimal_threshold(15000.0, 0.22, 0.75, 150.0)
    assert t_high_yld > t_low_yld


def test_phase6_report_contract_and_profit_lift() -> None:
    path = PROJECT_ROOT / "reports" / "metrics_phase_6.json"
    assert path.exists(), "reports/metrics_phase_6.json missing"
    with path.open("r", encoding="utf-8") as fh:
        m = json.load(fh)

    assert m["seed"] == 42
    assert 0 < m["peak_rss_mb"] < 4096
    assert len(m["window_policies"]) == 3
    assert len(m["sensitivity"]) == 12
    assert (PROJECT_ROOT / m["figure_path"]).exists()

    p = m["pooled_oot_policies"]
    best_cal = p[m["lifts"]["best_calibrated_policy"]]["net_value_per_10k_usd"]
    assert best_cal > p["approve_all"]["net_value_per_10k_usd"]
    assert best_cal > p["uncalibrated_050"]["net_value_per_10k_usd"]
    assert best_cal > p["uncalibrated_f1"]["net_value_per_10k_usd"]
