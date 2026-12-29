"""Phase 4 tests: Platt parity, calibration bounds, Venn-ABERS intervals, and zero leakage."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from src.pipeline.calibration import PlattScalerScratch, _logit
from src.pipeline.schema import PROJECT_ROOT


def test_platt_scaler_matches_sklearn() -> None:
    rng = np.random.default_rng(42)
    z = rng.normal(0.0, 1.5, size=3000)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(1.3 * z - 0.6))))
    p_raw = 1.0 / (1.0 + np.exp(-z))

    scratch = PlattScalerScratch().fit(p_raw[:2000], y[:2000])
    p_s = scratch.predict_proba(p_raw[2000:])

    lr = LogisticRegression(alpha=1e-6, solver="lbfgs", max_iter=500)
    lr.fit(_logit(p_raw[:2000]).reshape(-1, 1), y[:2000])
    p_ref = lr.predict_proba(_logit(p_raw[2000:]).reshape(-1, 1))[:, 1]

    assert np.max(np.abs(p_s - p_ref)) < 1e-4
    assert np.all((p_s >= 0.0) & (p_s <= 1.0))


def test_phase4_report_and_caches_valid() -> None:
    path = PROJECT_ROOT / "reports" / "metrics_phase_4.json"
    assert path.exists(), "reports/metrics_phase_4.json missing"
    with path.open("r", encoding="utf-8") as fh:
        m = json.load(fh)

    assert m["seed"] == 42
    assert 0 < m["peak_rss_mb"] < 4096
    assert m["parity_checks"]["platt_vs_sklearn_max_abs_diff"] < 1e-4
    assert m["parity_checks"]["brier_vs_sklearn_max_abs_diff"] < 1e-6
    assert len(m["windows"]) == 3
    assert (PROJECT_ROOT / m["figure_path"]).exists()

    # Check strict month-boundary date ordering: proper_train < cal < embargo < val
    for w in m["windows"]:
        pt_end = date.fromisoformat(w["proper_train_range"].split("..")[1])
        cal_start, cal_end = (date.fromisoformat(s) for s in w["cal_range"].split(".."))
        val_start = date.fromisoformat(w["val_range"].split("..")[0])
        assert pt_end < cal_start
        gap_months = (val_start.year - cal_end.year) * 12 + (val_start.month - cal_end.month)
        assert gap_months > 12

    cal_df = pl.read_parquet(PROJECT_ROOT / m["caches"]["cal_preds"])
    for col in ("p_platt_oof", "p_isotonic_oof", "p_venn_abers_oof"):
        assert col in cal_df.columns
        arr = cal_df[col].to_numpy()
        assert np.all(np.isfinite(arr))
        assert np.all((arr >= 0.0) & (arr <= 1.0))

    oot_df = pl.read_parquet(PROJECT_ROOT / m["caches"]["oot_preds"])
    for col in ("p_raw", "p_platt", "p_isotonic", "p_venn_abers", "va_p0", "va_p1"):
        arr = oot_df[col].to_numpy()
        assert np.all(np.isfinite(arr))
        assert np.all((arr >= 0.0) & (arr <= 1.0))

    # Venn-ABERS multiprobability interval validity
    p0 = oot_df["va_p0"].to_numpy()
    p_va = oot_df["p_venn_abers"].to_numpy()
    p1 = oot_df["va_p1"].to_numpy()
    assert np.all(p0 - 1e-6 <= p_va) and np.all(p_va <= p1 + 1e-6)
