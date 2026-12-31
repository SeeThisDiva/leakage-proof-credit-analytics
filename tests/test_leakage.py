"""Phase 1 leakage, temporal integrity, censoring, and schema test suite."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import polars as pl
import pytest
import yaml

from src.pipeline.schema import (
    AUDIT_QUARANTINE_IN_PARQUET,
    CATEGORICAL_ORIGINATION_FEATURES,
    CENSORED_STATUSES,
    CONFIG_PATH,
    EVENT_STATUSES,
    EXPECTED_PARQUET_COLUMNS,
    FORBIDDEN_FEATURE_SUBSTRINGS,
    METADATA_COLUMNS,
    NUMERIC_ORIGINATION_FEATURES,
    ORIGINATION_FEATURES,
    PAID_STATUSES,
    POST_ORIGINATION_COLUMNS,
    PROJECT_ROOT,
    SNAPSHOT_DATE,
    TARGET_COLUMNS,
    VALID_STATUSES,
    get_feature_matrix,
)


@pytest.fixture(scope="module")
def cfg() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="module")
def loans_df(cfg: dict) -> pl.DataFrame:
    parquet_path: Path = PROJECT_ROOT / cfg["data"]["processed_path"]
    assert parquet_path.exists(), f"Processed Parquet missing: {parquet_path}"
    return pl.read_parquet(parquet_path)


def test_origination_features_disjoint_from_quarantine_and_targets() -> None:
    x_set = set(ORIGINATION_FEATURES)
    assert x_set.isdisjoint(POST_ORIGINATION_COLUMNS)
    assert x_set.isdisjoint(TARGET_COLUMNS)
    assert x_set.isdisjoint(METADATA_COLUMNS)
    assert x_set.isdisjoint(AUDIT_QUARANTINE_IN_PARQUET)
    assert len(ORIGINATION_FEATURES) == len(x_set)
    assert (
        len(NUMERIC_ORIGINATION_FEATURES) + len(CATEGORICAL_ORIGINATION_FEATURES)
        == len(ORIGINATION_FEATURES)
    )


def test_no_forbidden_substrings_in_origination_features() -> None:
    for col in ORIGINATION_FEATURES:
        lower = col.lower()
        for bad in FORBIDDEN_FEATURE_SUBSTRINGS:
            assert bad not in lower, f"Suspicious substring '{bad}' found in '{col}'"


def test_core_leakage_columns_are_quarantined() -> None:
    core_leakage = {
        "last_pymnt_d",
        "last_pymnt_amnt",
        "total_pymnt",
        "total_rec_prncp",
        "total_rec_int",
        "recoveries",
        "collection_recovery_fee",
        "out_prncp",
        "last_fico_range_high",
        "last_fico_range_low",
        "debt_settlement_flag",
        "hardship_flag",
        "pymnt_plan",
    }
    assert core_leakage.issubset(POST_ORIGINATION_COLUMNS)
    assert core_leakage.isdisjoint(ORIGINATION_FEATURES)


def test_parquet_schema_matches_contract(loans_df: pl.DataFrame) -> None:
    assert tuple(loans_df.columns) == EXPECTED_PARQUET_COLUMNS
    # Ensure no raw post-origination numeric leakage columns were accidentally persisted
    persisted_forbidden = set(POST_ORIGINATION_COLUMNS) - {"loan_status"}
    assert set(loans_df.columns).isdisjoint(persisted_forbidden)


def test_feature_matrix_guard_blocks_injection(loans_df: pl.DataFrame) -> None:
    X = get_feature_matrix(loans_df)
    assert tuple(X.columns) == ORIGINATION_FEATURES
    assert set(X.columns).isdisjoint(POST_ORIGINATION_COLUMNS)
    assert set(X.columns).isdisjoint(TARGET_COLUMNS)
    assert set(X.columns).isdisjoint(AUDIT_QUARANTINE_IN_PARQUET)

    for bad_col in ["loan_status", "last_pymnt_date", "duration_months", "default_flag", "issue_date"]:
        with pytest.raises(ValueError, match="Leakage guard blocked"):
            get_feature_matrix(loans_df, ORIGINATION_FEATURES + (bad_col,))


def test_unique_ids_and_sample_bounds(loans_df: pl.DataFrame, cfg: dict) -> None:
    assert loans_df["id"].null_count() == 0
    assert loans_df["id"].n_unique() == loans_df.height
    assert loans_df.height == int(cfg["data"]["max_rows"])
    years = sorted(loans_df["issue_year"].unique().to_list())
    assert years == list(range(int(cfg["data"]["start_year"]), int(cfg["data"]["end_year"]) + 1))


def test_temporal_ordering_and_no_future_dates(loans_df: pl.DataFrame, cfg: dict) -> None:
    start_bound = date(int(cfg["data"]["start_year"]), 1, 1)
    end_bound = date(int(cfg["data"]["end_year"]), 12, 31)

    assert loans_df["issue_date"].null_count() == 0
    assert loans_df["issue_date"].min() >= start_bound
    assert loans_df["issue_date"].max() <= end_bound
    assert (loans_df["snapshot_date"] == SNAPSHOT_DATE).all()
    assert (loans_df["issue_date"] <= loans_df["snapshot_date"]).all()

    non_null_pay = loans_df.filter(pl.col("last_pymnt_date").is_not_null())
    assert (non_null_pay["last_pymnt_date"] >= non_null_pay["issue_date"]).all()
    assert (non_null_pay["last_pymnt_date"] <= non_null_pay["snapshot_date"]).all()

    non_null_ch = loans_df.filter(pl.col("credit_history_months").is_not_null())
    assert (non_null_ch["credit_history_months"] >= 0).all()


def test_survival_duration_integrity(loans_df: pl.DataFrame) -> None:
    assert loans_df["duration_months"].null_count() == 0
    assert (loans_df["duration_months"] >= 1).all()
    assert loans_df["observed_months"].null_count() == 0
    assert (loans_df["observed_months"] >= 1).all()
    assert (loans_df["duration_months"] <= loans_df["observed_months"]).all()

    # Exact consistency check against last_pymnt_date / issue_date
    recomputed = loans_df.select(
        pl.max_horizontal(
            pl.lit(1),
            (
                pl.min_horizontal(
                    pl.col("last_pymnt_date").fill_null(pl.col("issue_date")),
                    pl.col("snapshot_date"),
                ).dt.year()
                - pl.col("issue_date").dt.year()
            )
            * 12
            + (
                pl.min_horizontal(
                    pl.col("last_pymnt_date").fill_null(pl.col("issue_date")),
                    pl.col("snapshot_date"),
                ).dt.month()
                - pl.col("issue_date").dt.month()
            ),
        ).alias("expected_dur")
    )["expected_dur"]
    assert (loans_df["duration_months"] == recomputed).all()


def test_right_censoring_and_target_mapping(loans_df: pl.DataFrame) -> None:
    assert set(loans_df["loan_status"].unique().to_list()).issubset(VALID_STATUSES)

    events = loans_df.filter(pl.col("loan_status").is_in(sorted(EVENT_STATUSES)))
    paid = loans_df.filter(pl.col("loan_status").is_in(sorted(PAID_STATUSES)))
    censored = loans_df.filter(pl.col("loan_status").is_in(sorted(CENSORED_STATUSES)))

    assert events.height > 0
    assert paid.height > 0
    assert censored.height > 0, "Right-censored active loans must be preserved!"

    assert (events["event_observed"] == 1).all()
    assert (events["is_censored"] == 0).all()
    assert (events["default_flag"] == 1).all()

    assert (paid["event_observed"] == 0).all()
    assert (paid["is_censored"] == 0).all()
    assert (paid["default_flag"] == 0).all()

    # Active/late/grace loans must remain right-censored and NOT falsely marked as negative (0)
    assert (censored["event_observed"] == 0).all()
    assert (censored["is_censored"] == 1).all()
    assert censored["default_flag"].null_count() == censored.height

    # Recent 2018 originations must show heavy right-censoring (>80%)
    censor_rate_2018 = float(
        loans_df.filter(pl.col("issue_year") == 2018)["is_censored"].mean()
    )
    assert censor_rate_2018 > 0.80


def test_phase1_metrics_and_memory_budget(cfg: dict) -> None:
    metrics_path = PROJECT_ROOT / "reports" / "metrics_phase_1.json"
    assert metrics_path.exists(), "reports/metrics_phase_1.json missing"
    with metrics_path.open("r", encoding="utf-8") as fh:
        metrics = json.load(fh)

    assert metrics["seed"] == 42
    assert metrics["peak_rss_mb"] > 0
    assert metrics["peak_rss_mb"] < 4096
    assert metrics["sampled_row_count"] == int(cfg["data"]["max_rows"])
    assert "cost_matrix_usd" in cfg
    assert cfg["cost_matrix_usd"]["currency"] == "USD"
