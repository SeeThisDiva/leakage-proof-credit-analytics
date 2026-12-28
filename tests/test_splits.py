"""Phase 2 tests: purged rolling-origin splitter, fold preprocessor, and scratch metrics."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.pipeline.metrics import (
    bayes_optimal_threshold,
    brier_score_scratch,
    expected_calibration_error_scratch,
    portfolio_net_value_per_10k_usd,
    pr_auc_scratch,
    roc_auc_scratch,
)
from src.pipeline.schema import ORIGINATION_FEATURES, PROJECT_ROOT
from src.pipeline.splits import FoldPreprocessor, PurgedRollingOriginSplitter


def test_splitter_synthetic_embargo_and_expanding_windows() -> None:
    dates = [
        date(2012 + m // 12, (m % 12) + 1, 1)
        for m in range(72)
        for _ in range(3)
    ]
    for embargo in (0, 6, 12):
        splitter = PurgedRollingOriginSplitter(
            embargo_months=embargo,
            n_windows=3,
            val_window_months=12,
            min_train_months=24,
            step_months=12,
        )
        folds = splitter.split(dates)
        assert len(folds) == 3

        prev_train_size = 0
        prev_val_end = None
        for f in folds:
            assert np.intersect1d(f.train_idx, f.val_idx).size == 0
            assert f.train_idx.size > prev_train_size
            prev_train_size = f.train_idx.size

            max_train_ym = f.train_end.year * 12 + (f.train_end.month - 1)
            min_val_ym = f.val_start.year * 12 + (f.val_start.month - 1)
            assert min_val_ym - max_train_ym == embargo + 1

            if embargo == 0:
                assert f.n_purged_embargo == 0
            else:
                assert f.n_purged_embargo == embargo * 3

            if prev_val_end is not None:
                assert f.val_start > prev_val_end
            prev_val_end = f.val_end


def test_splitter_on_real_parquet() -> None:
    df = pl.read_parquet(PROJECT_ROOT / "data" / "processed" / "loans.parquet")
    df_term = df.filter(pl.col("default_flag").is_not_null() & (pl.col("issue_year") <= 2017))
    splitter = PurgedRollingOriginSplitter(embargo_months=12, n_windows=3)
    folds = splitter.split(df_term["issue_date"])
    assert len(folds) == 3

    expected_val_years = [2015, 2016, 2017]
    for f, yr in zip(folds, expected_val_years):
        assert f.val_start.year == yr
        assert f.val_end.year == yr
        assert f.train_end.year == yr - 2
        assert f.n_purged_embargo > 0
        assert np.intersect1d(f.train_idx, f.val_idx).size == 0


def test_fold_preprocessor_fit_on_train_only() -> None:
    df = pl.read_parquet(PROJECT_ROOT / "data" / "processed" / "loans.parquet").head(2000)
    train_df = df.slice(0, 1500)
    val_df = df.slice(1500, 500)

    # Corrupt validation slice with extreme numeric outliers and unseen categorical labels.
    val_perturbed = val_df.with_columns(
        [
            pl.lit(1e9).cast(pl.Float32).alias("annual_inc"),
            pl.lit("ZZ_UNSEEN_STATE").alias("addr_state"),
        ]
    )

    p1 = FoldPreprocessor().fit(train_df)
    p2 = FoldPreprocessor().fit(train_df)
    assert p1.medians_ == p2.medians_
    assert p1.cat_maps_ == p2.cat_maps_

    X_val_p = p1.transform(val_perturbed)
    assert X_val_p.shape == (500, len(ORIGINATION_FEATURES))
    state_idx = ORIGINATION_FEATURES.index("addr_state")
    assert (X_val_p[:, state_idx] == -1.0).all()

    # Refitting on perturbed data changes the median, proving p1 never touched validation data.
    p_full = FoldPreprocessor().fit(pl.concat([train_df, val_perturbed]))
    assert p_full.medians_["annual_inc"] != p1.medians_["annual_inc"]


def test_scratch_metrics_match_sklearn_with_ties() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=5000)
    # Deliberately create lots of tied probabilities plus exact 0.0 and 1.0 boundaries.
    y_prob = np.round(rng.uniform(0.0, 1.0, size=5000), 2)
    y_prob[:10] = 0.0
    y_prob[10:20] = 1.0

    assert abs(roc_auc_scratch(y_true, y_prob) - roc_auc_score(y_true, y_prob)) < 1e-6
    assert abs(pr_auc_scratch(y_true, y_prob) - average_precision_score(y_true, y_prob)) < 1e-6
    assert abs(brier_score_scratch(y_true, y_prob) - brier_score_loss(y_true, y_prob)) < 1e-6

    ece = expected_calibration_error_scratch(y_true, y_prob, n_bins=15)
    assert 0.0 <= ece <= 1.0
    # Perfect calibration case
    assert expected_calibration_error_scratch(np.array([0, 1]), np.array([0.0, 1.0])) == 0.0


def test_bayes_threshold_and_net_value_math() -> None:
    thr = bayes_optimal_threshold(15000.0, 0.16, 0.75, 150.0)
    expected_thr = (15000.0 * 0.16 - 150.0) / (15000.0 * (0.16 + 0.75))
    assert abs(thr - expected_thr) < 1e-12

    y = np.array([0, 1, 0])
    p = np.array([0.10, 0.40, 0.15])
    amt = np.array([15000.0, 15000.0, 15000.0])
    res = portfolio_net_value_per_10k_usd(y, p, amt, thr, 0.16, 0.75, 150.0)
    assert res["n_approved"] == 2
    assert res["realized_default_rate"] == 0.0
    expected_total = 2.0 * (15000.0 * 0.16 - 150.0)
    assert abs(res["total_net_usd"] - expected_total) < 1e-6


def test_phase2_metrics_report_contract() -> None:
    metrics_path = PROJECT_ROOT / "reports" / "metrics_phase_2.json"
    assert metrics_path.exists(), "reports/metrics_phase_2.json missing"
    with metrics_path.open("r", encoding="utf-8") as fh:
        metrics = json.load(fh)

    assert metrics["seed"] == 42
    assert 0 < metrics["peak_rss_mb"] < 4096
    assert metrics["sklearn_parity_max_abs_diff"] < 1e-6
    assert len(metrics["strategies"]["purged_rolling_origin_12m"]["folds"]) == 3
    assert (PROJECT_ROOT / metrics["figure_path"]).exists()
