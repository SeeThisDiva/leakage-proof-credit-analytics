"""Phase 3 tests: survival curves, RMST parity, IPCW IBS, and Phase 3 contract."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import polars as pl
from lifelines.utils import restricted_mean_survival_time

from src.pipeline.schema import PROJECT_ROOT, get_feature_matrix
from src.pipeline.survival import (
    EVAL_TIMES,
    DiscreteTimeHazardLGBM,
    ipcw_integrated_brier_score_scratch,
    rmst_from_survival_curves,
)


def test_rmst_matches_lifelines() -> None:
    t = np.arange(1, 37, dtype=np.float64)
    surv = np.exp(-0.02 * t)[None, :]
    rmst_s = float(rmst_from_survival_curves(surv, t)[0])

    s_df = pd.DataFrame(
        {"KM": np.concatenate(([1.0], surv[0]))},
        index=np.concatenate(([0.0], t)),
    )
    rmst_ref = float(restricted_mean_survival_time(s_df, t=36.0))
    assert abs(rmst_s - rmst_ref) < 1e-4


def test_ipcw_ibs_perfect_vs_inverted_curves() -> None:
    rng = np.random.default_rng(42)
    n = 400
    tr_T = rng.integers(1, 40, size=n).astype(np.float64)
    tr_E = rng.binomial(1, 0.4, size=n)
    te_T = rng.integers(1, 37, size=n).astype(np.float64)
    te_E = rng.binomial(1, 0.5, size=n)
    times = np.arange(1, 25, dtype=np.float64)

    # Ideal oracle survival for uncensored outcomes vs poor opposite forecast
    oracle = np.ones((n, times.size))
    for i in range(n):
        if te_E[i] == 1:
            oracle[i, times >= te_T[i]] = 0.0
    bad = 1.0 - oracle

    ibs_good, _ = ipcw_integrated_brier_score_scratch(tr_T, tr_E, te_T, te_E, oracle, times)
    ibs_bad, _ = ipcw_integrated_brier_score_scratch(tr_T, tr_E, te_T, te_E, bad, times)
    assert 0.0 <= ibs_good < ibs_bad


def test_discrete_time_hazard_monotonic_and_bounded() -> None:
    df = pl.read_parquet(PROJECT_ROOT / "data" / "processed" / "loans.parquet").head(2500)
    X_tr = get_feature_matrix(df.slice(0, 2000))
    T_tr = df["duration_months"].slice(0, 2000).to_numpy()
    E_tr = df["event_observed"].slice(0, 2000).to_numpy()
    X_te = get_feature_matrix(df.slice(2000, 500))

    model = DiscreteTimeHazardLGBM(seed=42, n_jobs=2)
    model.fit(X_tr, T_tr, E_tr)
    curves = model.predict_survival_curves(X_te, times=EVAL_TIMES)

    assert curves.shape == (500, EVAL_TIMES.size)
    assert np.all(curves >= 0.0) and np.all(curves <= 1.0)
    # Non-increasing survival curves
    assert np.all(np.diff(curves, axis=1) <= 1e-6)


def test_phase3_metrics_report_contract() -> None:
    path = PROJECT_ROOT / "reports" / "metrics_phase_3.json"
    assert path.exists(), "reports/metrics_phase_3.json missing"
    with path.open("r", encoding="utf-8") as fh:
        m = json.load(fh)

    assert m["seed"] == 42
    assert 0 < m["peak_rss_mb"] < 4096
    assert m["rmst_parity_abs_diff"] < 1e-4

    models = m["models"]
    assert abs(models["kaplan_meier"]["c_index_oot"] - 0.5) < 1e-6
    assert models["cox_ph"]["c_index_oot"] > 0.65
    assert models["discrete_time_hazard_lgbm"]["c_index_oot"] > 0.65
    assert (PROJECT_ROOT / m["figure_path"]).exists()
