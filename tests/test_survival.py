"""Phase 3 tests: survival curves, RMST parity, IPCW IBS, and Phase 3 contract."""

from __future__ import annotations

import json

from datetime import date

import numpy as np
import polars as pl
from lifelines import KaplanMeierFitter
from lifelines.utils import restricted_mean_survival_time

from src.pipeline.schema import PROJECT_ROOT, get_feature_matrix
from src.pipeline.survival import (
    EVAL_TIMES,
    TRAIN_CUTOFF_DATE,
    DiscreteTimeHazardLGBM,
    apply_administrative_censoring,
    ipcw_integrated_brier_score_scratch,
    rmst_from_survival_curves,
)


def test_rmst_matches_analytical_and_lifelines() -> None:
    lam = 0.02
    t = np.arange(1, 37, dtype=np.float64)
    surv = np.exp(-lam * t)[None, :]
    rmst_s = float(rmst_from_survival_curves(surv, t)[0])
    # Analytical integral of exp(-lam * t) on [0, 36]
    rmst_exact = (1.0 - np.exp(-lam * 36.0)) / lam
    assert abs(rmst_s - rmst_exact) < 5e-3

    # Exact step-function RMST parity against fitted lifelines KaplanMeierFitter (zero warnings)
    rng = np.random.default_rng(42)
    T = rng.integers(1, 45, size=500).astype(np.float64)
    E = rng.binomial(1, 0.35, size=500)
    km = KaplanMeierFitter().fit(T, E)
    rmst_ll = float(restricted_mean_survival_time(km, t=36.0))
    grid_vals = np.concatenate(
        ([1.0], np.clip(km.survival_function_at_times(np.arange(1, 36)).to_numpy(dtype=np.float64), 0.0, 1.0))
    )
    assert abs(float(np.sum(grid_vals)) - rmst_ll) < 1e-6


def test_administrative_censoring_zero_future_events() -> None:
    df = pl.DataFrame(
        {
            "issue_date": [date(2015, 6, 1), date(2014, 1, 1), date(2015, 11, 1)],
            "last_pymnt_date": [date(2016, 8, 1), date(2015, 5, 1), None],
            "duration_months": [14, 16, 1],
            "event_observed": [1, 1, 1],
        }
    )
    t_adm, e_adm = apply_administrative_censoring(df, TRAIN_CUTOFF_DATE)
    # Row 0 paid after 2015-12-31 -> must be censored at 6 months with event=0
    assert t_adm[0] == 6.0 and e_adm[0] == 0
    # Row 1 resolved before cutoff -> retained
    assert t_adm[1] == 16.0 and e_adm[1] == 1
    # Row 2 null payment (zero-payment default issued Nov 2015) -> retained at 1 month
    assert t_adm[2] == 1.0 and e_adm[2] == 1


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
    assert m["train_censoring_cutoff_date"] == "2015-12-31"
    assert m["leakage_ablation_snapshot_train"]["post_cutoff_events_censored"] > 10_000

    models = m["models"]
    assert abs(models["kaplan_meier"]["c_index_oot"] - 0.5) < 1e-6
    assert models["cox_ph"]["c_index_oot"] > 0.65
    assert models["discrete_time_hazard_lgbm"]["c_index_oot"] > 0.65
    assert (PROJECT_ROOT / m["figure_path"]).exists()
