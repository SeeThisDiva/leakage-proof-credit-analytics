"""Comprehensive adversarial stress tests across all pipeline modules, UI, and docs."""

from __future__ import annotations

import json
import math
import re
import warnings
from datetime import date

import numpy as np
import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

from app.simulator import compute_threshold_curve
from src.pipeline.calibration import PlattScalerScratch, log_loss_scratch
from src.pipeline.conformal import SplitConformalBinaryClassifier, evaluate_conformal_sets
from src.pipeline.drift import (
    classify_psi,
    ks_2samp_scratch,
    psi_categorical_scratch,
    psi_numeric_scratch,
)
from src.pipeline.ingest import _compute_stratified_quotas
from src.pipeline.metrics import (
    bayes_optimal_threshold,
    brier_score_scratch,
    expected_calibration_error_scratch,
    format_usd,
    format_usd_millions,
    portfolio_net_value_per_10k_usd,
    pr_auc_scratch,
    roc_auc_scratch,
)
from src.pipeline.optimizer import optimize_cost_threshold_grid, optimize_f1_threshold_grid
from src.pipeline.schema import ORIGINATION_FEATURES, PROJECT_ROOT, get_feature_matrix
from src.pipeline.splits import FoldPreprocessor, PurgedRollingOriginSplitter
from src.pipeline.survival import (
    CoxFeatureEncoder,
    DiscreteTimeHazardLGBM,
    apply_administrative_censoring,
    ipcw_integrated_brier_score_scratch,
    rmst_from_survival_curves,
)


def test_schema_and_ingest_guards() -> None:
    df = pl.read_parquet(PROJECT_ROOT / "data" / "processed" / "loans.parquet").head(5)
    with pytest.raises(ValueError, match="non-empty"):
        get_feature_matrix(df, ())
    with pytest.raises(ValueError, match="Duplicate"):
        get_feature_matrix(df, ("loan_amnt", "loan_amnt"))

    with pytest.raises(ValueError, match="max_rows"):
        _compute_stratified_quotas({2015: 10}, 0)
    with pytest.raises(ValueError, match="non-empty"):
        _compute_stratified_quotas({}, 100)


def test_metrics_reject_invalid_inputs_and_format_usd() -> None:
    assert format_usd(-838971) == "-$838,971"
    assert format_usd(0) == "$0"
    assert format_usd(2290210.4) == "$2,290,210"
    assert format_usd_millions(-8125334.26) == "-$8.13M"

    with pytest.raises(ValueError):
        brier_score_scratch(np.array([0, 1]), np.array([0.5, np.nan]))
    with pytest.raises(ValueError):
        brier_score_scratch(np.array([0, 1]), np.array([-0.1, 0.5]))
    with pytest.raises(ValueError):
        brier_score_scratch(np.array([[0, 1]]), np.array([[0.2, 0.8]]))
    with pytest.raises(ValueError):
        expected_calibration_error_scratch(np.array([0, 2]), np.array([0.2, 0.8]))
    with pytest.raises(ValueError):
        expected_calibration_error_scratch(np.array([0, 1]), np.array([0.5, np.inf]))
    with pytest.raises(ValueError):
        roc_auc_scratch(np.array([0, 1, 0, 1]), np.array([0.1, np.nan, 0.3, 0.8]))
    with pytest.raises(ValueError):
        roc_auc_scratch(np.array([[0, 1]]), np.array([[0.2, 0.8]]))
    with pytest.raises(ValueError):
        pr_auc_scratch(np.array([0, 1, 0, 1]), np.array([0.1, np.nan, 0.3, 0.8]))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert bayes_optimal_threshold(0.0, 0.16, 0.75, 150.0) == 0.0
        assert bayes_optimal_threshold(15000.0, 0.0, 0.0, 150.0) == 0.0
        arr = bayes_optimal_threshold(np.array([0.0, -500.0, 15000.0]), 0.16, 0.75, 150.0)
        assert arr[0] == 0.0 and arr[1] == 0.0 and arr[2] > 0.0
    assert caught == [], f"Unexpected warnings: {[str(w.message) for w in caught]}"

    with pytest.raises(ValueError):
        bayes_optimal_threshold(np.array([np.nan, 15000.0]), 0.16, 0.75, 150.0)
    with pytest.raises(ValueError):
        portfolio_net_value_per_10k_usd(
            np.array([0, 1]), np.array([0.1, 0.2]), np.array([1000, 1000]),
            np.array([0.5, 0.5, 0.5]), 0.16, 0.75, 150.0,
        )
    with pytest.raises(ValueError):
        portfolio_net_value_per_10k_usd(
            np.array([0, 2]), np.array([0.1, 0.2]), np.array([1000, 1000]),
            0.5, 0.16, 0.75, 150.0,
        )


def test_splits_and_preprocessor_extreme_edge_cases() -> None:
    with pytest.raises(ValueError, match="null"):
        PurgedRollingOriginSplitter(embargo_months=12, n_windows=1).split(
            pl.Series([date(2012, 1, 1), None, date(2015, 1, 1)])
        )
    with pytest.raises(ValueError, match="null"):
        PurgedRollingOriginSplitter(embargo_months=12, n_windows=1).split(
            [date(2012, 1, 1), None, date(2015, 1, 1)]
        )

    df = pl.read_parquet(PROJECT_ROOT / "data" / "processed" / "loans.parquet").head(20)
    with pytest.raises(ValueError, match="non-empty"):
        FoldPreprocessor().fit(df.head(0))

    corrupted = df.with_columns(
        pl.when(pl.int_range(pl.len()) < 5)
        .then(pl.lit(float("nan"), dtype=pl.Float32))
        .when(pl.int_range(pl.len()) < 10)
        .then(pl.lit(float("inf"), dtype=pl.Float32))
        .otherwise(pl.col("dti"))
        .alias("dti")
    )
    prep = FoldPreprocessor().fit(corrupted)
    X_out = prep.transform(corrupted)
    assert X_out.shape == (20, len(ORIGINATION_FEATURES))
    assert np.all(np.isfinite(X_out))
    assert np.isfinite(prep.medians_["dti"])


def test_survival_extreme_edge_cases() -> None:
    df = pl.read_parquet(PROJECT_ROOT / "data" / "processed" / "loans.parquet").head(300)
    with pytest.raises(ValueError, match="after cutoff_date"):
        apply_administrative_censoring(
            df.with_columns(pl.lit(date(2016, 1, 1)).alias("issue_date")), date(2015, 12, 31)
        )

    # RMST handles t=0 cleanly and rejects unsorted/negative times
    assert abs(float(rmst_from_survival_curves(np.array([[1.0, 0.8]]), np.array([0.0, 1.0]))[0]) - 0.9) < 1e-12
    with pytest.raises(ValueError, match="strictly increasing"):
        rmst_from_survival_curves(np.array([[0.9, 0.8]]), np.array([2.0, 1.0]))
    with pytest.raises(ValueError, match=">= 0"):
        rmst_from_survival_curves(np.array([[0.9, 0.8]]), np.array([-1.0, 1.0]))

    # IPCW IBS rejects empty test and bad g_min
    with pytest.raises(ValueError):
        ipcw_integrated_brier_score_scratch(
            np.array([1, 2]), np.array([1, 0]), np.array([]), np.array([]), np.zeros((0, 2)), np.array([1, 2])
        )
    with pytest.raises(ValueError, match="g_min"):
        ipcw_integrated_brier_score_scratch(
            np.array([1, 2]), np.array([1, 0]), np.array([1, 2]), np.array([1, 0]),
            np.array([[0.5, 0.2], [0.8, 0.6]]), np.array([1, 2]), g_min=0.0,
        )

    # CoxFeatureEncoder unfitted guard and IEEE NaN/Inf sanitization
    enc = CoxFeatureEncoder()
    with pytest.raises(RuntimeError, match="fit before"):
        enc.transform_df(df)
    nan_df = df.with_columns(pl.lit(float("nan"), dtype=pl.Float32).alias("dti"))
    cox_out = CoxFeatureEncoder().fit(nan_df).transform_df(nan_df)
    assert int(cox_out.isna().sum().sum()) == 0

    # DiscreteTimeHazardLGBM: reject duration=0, handle t=0 and unsorted times accurately
    haz = DiscreteTimeHazardLGBM(n_intervals=4, bin_width=3, n_jobs=1)
    with pytest.raises(ValueError, match=">= 1"):
        haz._expand_person_period(np.zeros((2, 3), dtype=np.float32), np.array([0, 4]), np.array([1, 0]))
    haz.fit(df, df["duration_months"].to_numpy(), df["event_observed"].to_numpy())
    s_sorted = haz.predict_survival_curves(df.head(5), times=np.array([0, 1, 6, 12]))
    s_unsorted = haz.predict_survival_curves(df.head(5), times=np.array([12, 6, 1, 0]))
    assert np.allclose(s_sorted[:, 0], 1.0)
    assert np.allclose(s_unsorted, s_sorted[:, ::-1])
    with pytest.raises(ValueError):
        haz.predict_survival_curves(df.head(5), times=np.array([13]))


def test_calibration_conformal_optimizer_and_drift_edge_cases() -> None:
    # Platt guards
    with pytest.raises(RuntimeError, match="fit before"):
        PlattScalerScratch().predict_proba(np.array([0.5]))
    for p, y in (
        (np.array([]), np.array([])),
        (np.array([0.1, np.nan, 0.9]), np.array([0, 1, 1])),
        (np.array([0.1, 0.5, 0.9]), np.array([0, 0, 0])),
        (np.array([0.1, 0.5, 0.9]), np.array([1, 1, 1])),
    ):
        with pytest.raises(ValueError):
            PlattScalerScratch().fit(p, y)
    with pytest.raises(ValueError):
        log_loss_scratch(np.array([0, 1]), np.array([0.5]))

    # Conformal exact finite-sample quantile: k > n -> +inf, 100% coverage!
    sc_tiny = SplitConformalBinaryClassifier(alpha=0.10).fit_calibration(np.array([0.2, 0.3]), np.array([0, 1]))
    assert math.isinf(sc_tiny.q_hat_) and sc_tiny.q_hat_ > 0
    ps_tiny = sc_tiny.predict_set(np.array([0.1, 0.9]))
    assert bool(np.all(ps_tiny))
    # Exact order statistic check for n=100, alpha=0.10 -> k = ceil(101 * 0.9) = 91 -> index 90
    scores_100 = np.linspace(0.0, 1.0, 100)
    sc_100 = SplitConformalBinaryClassifier(alpha=0.10).fit_calibration(1.0 - scores_100, np.ones(100))
    assert abs(sc_100.q_hat_ - scores_100[90]) < 1e-12
    with pytest.raises(ValueError):
        evaluate_conformal_sets(np.array([0, 2]), np.array([[True, False], [False, True]]))
    with pytest.raises(ValueError):
        SplitConformalBinaryClassifier(alpha=0.10).fit_calibration(np.array([0.2, np.nan]), np.array([0, 1]))

    # Optimizer guards & all-default portfolio approves 0 loans
    with pytest.raises(ValueError):
        optimize_cost_threshold_grid(
            np.array([0, 1]), np.array([0.2, 0.8]), np.array([15000, 15000]), 0.16, 0.75, 150.0, grid=np.array([])
        )
    thr_zero, res_zero = optimize_cost_threshold_grid(
        np.array([1, 1, 1]), np.array([0.05, 0.10, 0.50]), np.array([15000, 15000, 15000]), 0.16, 0.75, 150.0
    )
    assert thr_zero == 0.0 and res_zero["n_approved"] == 0 and res_zero["total_net_usd"] == 0.0
    with pytest.raises(ValueError):
        optimize_f1_threshold_grid(np.array([]), np.array([]))

    # Drift guards: constant & binary numeric shifts must NOT return 0.0!
    assert psi_numeric_scratch(np.array([5.0] * 100), np.array([999.0] * 100)) > 0.25
    assert psi_numeric_scratch(np.array([5.0] * 100), np.array([5.0] * 100)) < 1e-10
    assert psi_numeric_scratch(np.array([0.0] * 99 + [1.0]), np.array([0.0] + [1.0] * 99)) > 0.25
    assert psi_categorical_scratch(np.array(["A", None, "B"], dtype=object), np.array(["A", np.nan, "B"], dtype=object)) < 1e-10
    with pytest.raises(ValueError):
        classify_psi(float("nan"))
    with pytest.raises(ValueError):
        psi_numeric_scratch(np.array([1.0, 2.0]), np.array([1.0, 2.0]), n_bins=0)
    with pytest.raises(ValueError):
        psi_numeric_scratch(np.array([1.0, 2.0]), np.array([1.0, 2.0]), eps=0.0)
    d_stat, p_val = ks_2samp_scratch(np.array([1.0, np.nan, 2.0]), np.array([1.0, np.inf, 3.0]))
    assert 0.0 <= d_stat <= 1.0 and 0.0 <= p_val <= 1.0


def test_vectorized_threshold_curve_matches_scalar_exact() -> None:
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=4000)
    p = rng.uniform(0.0, 0.7, size=4000)
    p[:10] = 0.10  # tie right on a grid boundary
    amt = rng.uniform(2000.0, 35000.0, size=4000)
    grid = np.linspace(0.0, 0.65, 27)
    g_vec, v_vec = compute_threshold_curve(y, p, amt, 0.16, 0.75, 150.0, grid=grid)
    v_scalar = np.array(
        [
            portfolio_net_value_per_10k_usd(y, p, amt, float(t), 0.16, 0.75, 150.0)["net_value_per_10k_usd"]
            for t in grid
        ]
    )
    assert np.allclose(g_vec, grid)
    assert np.max(np.abs(v_vec - v_scalar)) <= 0.01


def test_streamlit_simulator_stress_and_negative_delta_direction() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "simulator.py"), default_timeout=30)
    at.run()
    assert not at.exception

    # All 16 cohort x model combos
    for cohort in ("All OOT (2015-2017)", "2015", "2016", "2017"):
        at.sidebar.selectbox[0].select(cohort)
        for model in ("Venn-ABERS", "Platt scaling", "Isotonic regression", "Raw LightGBM"):
            at.sidebar.selectbox[1].select(model)
            at.run()
            assert not at.exception, f"Exception on {cohort} / {model}: {at.exception}"

    # Uncheck Bayes -> push manual cutoff to 0.60 -> verify leading '-$' and RED DOWN arrow!
    at.sidebar.selectbox[0].select("All OOT (2015-2017)")
    at.sidebar.selectbox[1].select("Venn-ABERS")
    at.sidebar.checkbox[0].set_value(False)
    at.run()
    at.sidebar.slider[3].set_value(0.60)
    at.run()
    assert not at.exception
    net_metric = at.metric[3]
    assert net_metric.value.startswith("-$"), f"Expected '-$...' got {net_metric.value!r}"
    assert net_metric.delta.startswith("-$"), f"Expected '-$...' delta got {net_metric.delta!r}"
    assert net_metric.proto.direction == 0, "Negative loss delta must render DOWN arrow (0)"
    assert net_metric.proto.color == 0, "Negative loss delta must render RED (0)"

    # Extreme sliders (min yield, max LGD, max orig cost) + Reset button
    at.sidebar.slider[0].set_value(0.06)
    at.sidebar.slider[1].set_value(0.95)
    at.sidebar.slider[2].set_value(500)
    at.run()
    assert not at.exception

    at.sidebar.button[0].click()
    at.run()
    assert not at.exception
    assert abs(at.sidebar.slider[0].value - 0.16) < 1e-9
    assert abs(at.sidebar.slider[1].value - 0.75) < 1e-9
    assert at.sidebar.slider[2].value == 150
    assert at.sidebar.checkbox[0].value is True


def test_readme_numbers_match_phase_reports() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    p2 = json.loads((PROJECT_ROOT / "reports" / "metrics_phase_2.json").read_text(encoding="utf-8"))
    p3 = json.loads((PROJECT_ROOT / "reports" / "metrics_phase_3.json").read_text(encoding="utf-8"))
    p4 = json.loads((PROJECT_ROOT / "reports" / "metrics_phase_4.json").read_text(encoding="utf-8"))
    p6 = json.loads((PROJECT_ROOT / "reports" / "metrics_phase_6.json").read_text(encoding="utf-8"))

    expected_tokens = [
        f"{p2['strategies']['naive_5fold_censored_as_zero']['pooled']['roc_auc']:.4f}",
        f"{p2['strategies']['purged_rolling_origin_12m']['pooled']['roc_auc']:.4f}",
        f"{p3['models']['cox_ph']['c_index_oot']:.4f}",
        f"{p3['models']['discrete_time_hazard_lgbm']['c_index_oot']:.4f}",
        f"{p3['models']['discrete_time_hazard_lgbm']['ibs_36m_oot']:.4f}",
        f"{p4['pooled_oot']['venn_abers']['ece']:.4f}",
        f"{p4['pooled_oot']['isotonic']['ece']:.4f}",
        format_usd(p6["pooled_oot_policies"]["venn_abers_bayes"]["net_value_per_10k_usd"]),
        format_usd(p6["pooled_oot_policies"]["uncalibrated_050"]["net_value_per_10k_usd"]),
    ]
    missing = [tok for tok in expected_tokens if not re.search(re.escape(tok), readme)]
    assert missing == [], f"README.md out of sync with reports for tokens: {missing}"
