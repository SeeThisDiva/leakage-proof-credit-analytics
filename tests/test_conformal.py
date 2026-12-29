"""Phase 5 tests: split conformal guarantee, MAPIE parity, and Phase 5 report contract."""

from __future__ import annotations

import json

import numpy as np

from src.pipeline.conformal import SplitConformalBinaryClassifier, evaluate_conformal_sets
from src.pipeline.schema import PROJECT_ROOT


def test_exchangeable_finite_sample_guarantee() -> None:
    rng = np.random.default_rng(42)
    n = 6000
    z = rng.normal(0.0, 1.0, size=n)
    p = 1.0 / (1.0 + np.exp(-z))
    y = rng.binomial(1, p)

    sc = SplitConformalBinaryClassifier(alpha=0.10).fit_calibration(p[:3000], y[:3000])
    ps = sc.predict_set(p[3000:])
    assert ps.shape == (3000, 2)
    res = evaluate_conformal_sets(y[3000:], ps)
    # Finite-sample marginal guarantee should hold around >= 0.89-0.90 on 3k exchangeable draws
    assert res["coverage"] >= 0.885
    assert res["empty_rate"] == 0.0


def test_phase5_metrics_and_mapie_parity() -> None:
    path = PROJECT_ROOT / "reports" / "metrics_phase_5.json"
    assert path.exists(), "reports/metrics_phase_5.json missing"
    with path.open("r", encoding="utf-8") as fh:
        m = json.load(fh)

    assert m["seed"] == 42
    assert 0 < m["peak_rss_mb"] < 4096
    assert m["mapie_parity"]["set_exact_match_rate"] >= 0.999999
    assert m["mapie_parity"]["coverage_abs_diff"] < 1e-6
    assert len(m["windows"]) == 3
    assert m["months_total"] == 36
    assert (PROJECT_ROOT / m["figure_path"]).exists()

    # Exchangeable control should stay near/above 90%
    for ctrl in m["exchangeable_control"]:
        assert ctrl["coverage"] >= 0.885
