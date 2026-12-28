"""Phase 7 tests: PSI and KS from-scratch correctness, scipy parity, and Phase 7 contract."""

from __future__ import annotations

import json

import numpy as np
from scipy.stats import ks_2samp

from src.pipeline.drift import (
    classify_psi,
    ks_2samp_scratch,
    psi_categorical_scratch,
    psi_numeric_scratch,
)
from src.pipeline.schema import PROJECT_ROOT


def test_psi_numeric_and_categorical_properties() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=5000)
    shifted = rng.normal(1.2, 1.3, size=5000)

    assert abs(psi_numeric_scratch(ref, ref)) < 1e-10
    assert psi_numeric_scratch(ref, shifted) > 0.25
    assert classify_psi(0.05) == "OK"
    assert classify_psi(0.15) == "WARNING"
    assert classify_psi(0.30) == "ALERT"

    c_ref = np.array(["A"] * 500 + ["B"] * 500)
    c_shift = np.array(["A"] * 100 + ["B"] * 900)
    assert abs(psi_categorical_scratch(c_ref, c_ref)) < 1e-10
    assert psi_categorical_scratch(c_ref, c_shift) > 0.25


def test_ks_2samp_matches_scipy_with_ties() -> None:
    rng = np.random.default_rng(42)
    a = np.round(rng.normal(0.0, 1.0, size=1000), 1)
    b = np.round(rng.normal(0.3, 1.2, size=800), 1)
    d_s, p_s = ks_2samp_scratch(a, b)
    res_sp = ks_2samp(a, b)
    assert abs(d_s - float(res_sp.statistic)) < 1e-6
    assert 0.0 <= p_s <= 1.0


def test_phase7_report_contract() -> None:
    path = PROJECT_ROOT / "reports" / "metrics_phase_7.json"
    assert path.exists(), "reports/metrics_phase_7.json missing"
    with path.open("r", encoding="utf-8") as fh:
        m = json.load(fh)

    assert m["seed"] == 42
    assert 0 < m["peak_rss_mb"] < 4096
    assert m["ks_max_diff_vs_scipy"] < 1e-6
    assert m["months_monitored"] == 60
    assert len(m["window_summaries"]) == 3
    assert len(m["monthly_score_vs_coverage"]) == 36
    assert (PROJECT_ROOT / m["figure_path"]).exists()
