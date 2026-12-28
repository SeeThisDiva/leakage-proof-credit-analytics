"""Phase 8 tests: end-to-end reproducibility artifacts, privacy scrub, and simulator helpers."""

from __future__ import annotations

import json
import py_compile
import re
from pathlib import Path

import numpy as np

from app.simulator import compute_policy_comparison, compute_threshold_curve, load_simulator_data
from src.pipeline.schema import PROJECT_ROOT

EXPECTED_FIGURES = (
    "figures/phase2_leakage_gap.png",
    "figures/phase3_survival_curves.png",
    "figures/phase4_reliability_diagrams.png",
    "figures/phase5_conformal_coverage.png",
    "figures/phase6_cost_profit_curve.png",
    "figures/phase7_drift_dashboard.png",
)


def test_all_phase_reports_and_figures_exist() -> None:
    for n in range(1, 9):
        p = PROJECT_ROOT / "reports" / f"metrics_phase_{n}.json"
        assert p.exists(), f"Missing report: {p}"
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        assert data["seed"] == 42
        assert 0 < data["peak_rss_mb"] < 4096

    for rel in EXPECTED_FIGURES:
        p = PROJECT_ROOT / rel
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or tiny figure: {rel}"


def test_readme_complete_with_no_tbd_placeholders() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "TBD" not in readme, "README.md still contains TBD placeholders"
    assert "One-line finding:" in readme or "**One-line finding" in readme


def test_zero_location_specific_inr_references_in_repo() -> None:
    pattern = re.compile(r"₹|\bINR\b|\bIndia\b|\bIndian\b|\bLakh\b|\b2L\b|PIN code|rupee", re.IGNORECASE)
    offenders: list[str] = []
    for path in PROJECT_ROOT.rglob("*"):
        if not path.is_file():
            continue
        parts = set(path.parts)
        if ".git" in parts or ".venv" in parts or "data" in parts or "__pycache__" in parts or ".pytest_cache" in parts:
            continue
        if path.suffix.lower() in {".png", ".jpg", ".gz", ".parquet", ".pyc"}:
            continue
        if path.name == "test_reproducibility.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if pattern.search(text):
            offenders.append(str(path.relative_to(PROJECT_ROOT)))
    assert offenders == [], f"Found unexpected location-specific references in: {offenders}"


def test_simulator_compiles_and_helpers_return_valid_values() -> None:
    sim_path = PROJECT_ROOT / "app" / "simulator.py"
    py_compile.compile(str(sim_path), doraise=True)

    preds, cfg, reports = load_simulator_data(PROJECT_ROOT)
    assert preds.height > 100_000
    assert "cost_matrix_usd" in cfg
    assert len(reports) == 7

    y = preds["y_true"].to_numpy()[:5000]
    p_sel = preds["p_venn_abers"].to_numpy()[:5000]
    p_raw = preds["p_raw"].to_numpy()[:5000]
    amt = preds["loan_amnt"].to_numpy()[:5000]

    rows = compute_policy_comparison(y, p_sel, p_raw, amt, 0.16, 0.75, 150.0, 0.16, True)
    assert len(rows) == 4
    for r in rows:
        assert np.isfinite(r["_net_value"])
        assert 0.0 <= r["_approval_rate"] <= 1.0

    grid, vals = compute_threshold_curve(y, p_sel, amt, 0.16, 0.75, 150.0)
    assert grid.size == vals.size == 59
    assert np.all(np.isfinite(vals))
