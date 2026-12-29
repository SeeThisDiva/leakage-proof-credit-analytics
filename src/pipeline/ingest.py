"""Phase 1: Memory-safe Polars lazy ingestion, quarantine, and target construction."""

from __future__ import annotations

import json
import os
import platform
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from src.pipeline.schema import (
    CATEGORICAL_ORIGINATION_FEATURES,
    CENSORED_STATUSES,
    CONFIG_PATH,
    EVENT_STATUSES,
    EXPECTED_PARQUET_COLUMNS,
    NUMERIC_ORIGINATION_FEATURES,
    ORIGINATION_FEATURES,
    PAID_STATUSES,
    POST_ORIGINATION_COLUMNS,
    PROJECT_ROOT,
    RAW_ORIGINATION_INPUTS,
    SNAPSHOT_DATE,
    VALID_STATUSES,
    get_peak_rss_mb,
)


def load_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _months_diff(later: pl.Expr, earlier: pl.Expr) -> pl.Expr:
    return (later.dt.year() - earlier.dt.year()) * 12 + (
        later.dt.month() - earlier.dt.month()
    )


def _parse_term_months() -> pl.Expr:
    return (
        pl.col("term")
        .str.strip_chars()
        .str.extract(r"(\d+)", 1)
        .cast(pl.Int16)
        .alias("term_months")
    )


def _parse_emp_length_years() -> pl.Expr:
    cleaned = pl.col("emp_length").str.strip_chars()
    return (
        pl.when(cleaned.is_null())
        .then(None)
        .when(cleaned == "< 1 year")
        .then(0)
        .when(cleaned == "10+ years")
        .then(10)
        .otherwise(cleaned.str.extract(r"(\d+)", 1).cast(pl.Int16))
        .cast(pl.Int16)
        .alias("emp_length_years")
    )


def _compute_stratified_quotas(
    year_counts: dict[int, int], max_rows: int
) -> dict[int, int]:
    """Allocate exact integer sample quotas per year summing to min(max_rows, total)."""
    if max_rows <= 0:
        raise ValueError("max_rows must be > 0.")
    if not year_counts:
        raise ValueError("year_counts must be non-empty.")
    total = sum(year_counts.values())
    if total <= 0:
        raise ValueError("year_counts total must be > 0.")
    if max_rows >= total:
        return dict(year_counts)

    exact = {yr: (cnt * max_rows) / total for yr, cnt in year_counts.items()}
    quotas = {yr: int(val) for yr, val in exact.items()}
    remainder = max_rows - sum(quotas.values())
    order = sorted(
        year_counts.keys(),
        key=lambda yr: (exact[yr] - quotas[yr], year_counts[yr]),
        reverse=True,
    )
    for yr in order[:remainder]:
        quotas[yr] += 1
    return quotas


def _collect_hardware_info() -> dict[str, Any]:
    total_ram_gb = None
    if os.name == "nt":
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            total_ram_gb = round(stat.ullTotalPhys / (1024**3), 2)
    else:
        try:
            total_ram_gb = round(
                os.sysconf("SC_PAGE_SIZE")
                * os.sysconf("SC_PHYS_PAGES")
                / (1024**3),
                2,
            )
        except (AttributeError, ValueError):
            total_ram_gb = None

    return {
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "total_ram_gb": total_ram_gb,
        "python_version": platform.python_version(),
        "polars_version": pl.__version__,
        "numpy_version": np.__version__,
    }


def run_phase1(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)

    raw_path = PROJECT_ROOT / cfg["data"]["raw_path"]
    out_path = PROJECT_ROOT / cfg["data"]["processed_path"]
    start_year = int(cfg["data"]["start_year"])
    end_year = int(cfg["data"]["end_year"])
    max_rows = int(cfg["data"]["max_rows"])
    if start_year > end_year:
        raise ValueError(f"start_year ({start_year}) must be <= end_year ({end_year}).")
    if max_rows <= 0:
        raise ValueError(f"max_rows ({max_rows}) must be > 0.")

    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {raw_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Read ONLY needed columns lazily: id, issue_d, origination raw inputs, and minimal
    # outcome columns (loan_status, last_pymnt_d) strictly for target/duration derivation.
    scan_cols = list(
        dict.fromkeys(
            ["id", "issue_d", "loan_status", "last_pymnt_d"]
            + list(RAW_ORIGINATION_INPUTS)
        )
    )

    schema_lf = pl.scan_csv(
        str(raw_path),
        infer_schema_length=10000,
        ignore_errors=True,
        null_values=["", "NA", "null", "None"],
        low_memory=True,
    )
    raw_columns = schema_lf.collect_schema().names()

    raw_lf = pl.scan_csv(
        str(raw_path),
        infer_schema_length=10000,
        ignore_errors=True,
        null_values=["", "NA", "null", "None"],
        low_memory=True,
    ).select(scan_cols)

    # Count total raw rows lazily (via a single column pushdown).
    raw_row_count = int(
        pl.scan_csv(
            str(raw_path),
            infer_schema_length=0,
            null_values=["", "NA", "null", "None"],
            low_memory=True,
        )
        .select(pl.len().alias("n"))
        .collect()
        .item()
    )

    snap_expr = pl.lit(SNAPSHOT_DATE).cast(pl.Date)

    filtered_lf = (
        raw_lf.with_columns(
            [
                pl.col("id").cast(pl.Int64, strict=False).alias("id"),
                pl.col("issue_d")
                .str.strptime(pl.Date, "%b-%Y", strict=False)
                .alias("issue_date"),
                pl.col("last_pymnt_d")
                .str.strptime(pl.Date, "%b-%Y", strict=False)
                .alias("last_pymnt_date"),
                pl.col("earliest_cr_line")
                .str.strptime(pl.Date, "%b-%Y", strict=False)
                .alias("_earliest_cr_date"),
            ]
        )
        .filter(
            pl.col("id").is_not_null()
            & pl.col("issue_date").is_not_null()
            & pl.col("issue_date").dt.year().is_between(start_year, end_year)
            & pl.col("loan_status").is_in(sorted(VALID_STATUSES))
        )
    )

    # Consolidate year counts and null last_pymnt_date counts into a single lazy pass
    # over the minimal columns (avoiding redundant .csv.gz decompressions).
    meta_stats_df = (
        filtered_lf.select(
            [
                pl.col("issue_date").dt.year().alias("issue_year"),
                pl.col("loan_status"),
                pl.col("last_pymnt_date").is_null().alias("_is_null_pay"),
            ]
        )
        .group_by(["issue_year", "loan_status", "_is_null_pay"])
        .len()
        .collect()
    )
    year_counts_df = (
        meta_stats_df.group_by("issue_year")
        .agg(pl.col("len").sum().alias("len"))
        .sort("issue_year")
    )
    year_counts = {
        int(row["issue_year"]): int(row["len"])
        for row in year_counts_df.iter_rows(named=True)
    }
    filtered_row_count = sum(year_counts.values())
    quotas = _compute_stratified_quotas(year_counts, max_rows)

    null_last_pymnt_by_status_df = (
        meta_stats_df.filter(pl.col("_is_null_pay"))
        .group_by("loan_status")
        .agg(pl.col("len").sum().alias("len"))
        .sort("len", descending=True)
    )
    null_last_pymnt_population = {
        row["loan_status"]: int(row["len"])
        for row in null_last_pymnt_by_status_df.iter_rows(named=True)
    }

    # Deterministic proportional stratified sampling per origination year.
    # Sorting by id within each year guarantees invariance to raw CSV row order.
    sampled_parts: list[pl.DataFrame] = []
    for yr in sorted(quotas.keys()):
        q = quotas[yr]
        yr_df = (
            filtered_lf.filter(pl.col("issue_date").dt.year() == yr)
            .with_columns(
                [
                    pl.col("issue_date").dt.year().cast(pl.Int16).alias("issue_year"),
                    pl.col("issue_date").dt.month().cast(pl.Int8).alias("issue_month"),
                    snap_expr.alias("snapshot_date"),
                    _months_diff(snap_expr, pl.col("issue_date"))
                    .cast(pl.Int32)
                    .alias("observed_months"),
                    _parse_term_months(),
                    _parse_emp_length_years(),
                    pl.max_horizontal(
                        pl.lit(0),
                        _months_diff(pl.col("issue_date"), pl.col("_earliest_cr_date")),
                    )
                    .cast(pl.Int32)
                    .alias("credit_history_months"),
                ]
            )
            .with_columns(
                [
                    # End date for default-time survival:
                    # - When last_pymnt_date is missing (zero-payment default/late), anchor at issue_date -> clamped to 1 month.
                    # - Always clip upper bound to snapshot_date so no future date past cutoff is recorded.
                    pl.min_horizontal(
                        pl.col("last_pymnt_date").fill_null(pl.col("issue_date")),
                        pl.col("snapshot_date"),
                    ).alias("_end_date"),
                    pl.when(pl.col("loan_status").is_in(sorted(EVENT_STATUSES)))
                    .then(1)
                    .otherwise(0)
                    .cast(pl.Int8)
                    .alias("event_observed"),
                    pl.when(pl.col("loan_status").is_in(sorted(CENSORED_STATUSES)))
                    .then(1)
                    .otherwise(0)
                    .cast(pl.Int8)
                    .alias("is_censored"),
                    pl.when(pl.col("loan_status").is_in(sorted(EVENT_STATUSES)))
                    .then(1)
                    .when(pl.col("loan_status").is_in(sorted(PAID_STATUSES)))
                    .then(0)
                    .otherwise(None)
                    .cast(pl.Int8)
                    .alias("default_flag"),
                ]
            )
            .with_columns(
                pl.max_horizontal(
                    pl.lit(1),
                    _months_diff(pl.col("_end_date"), pl.col("issue_date")),
                )
                .cast(pl.Int32)
                .alias("duration_months")
            )
            .with_columns(
                [
                    pl.col(c).cast(pl.Float32)
                    for c in NUMERIC_ORIGINATION_FEATURES
                    if c not in {"term_months", "emp_length_years", "credit_history_months"}
                ]
                + [pl.col(c).cast(pl.String) for c in CATEGORICAL_ORIGINATION_FEATURES]
            )
            .select(list(EXPECTED_PARQUET_COLUMNS))
            .collect()
            .sort("id")
        )
        if q < yr_df.height:
            yr_df = yr_df.sample(n=q, with_replacement=False, shuffle=False, seed=seed + yr)
        sampled_parts.append(yr_df)

    final_df = pl.concat(sampled_parts, how="vertical").sort(["issue_date", "id"])
    final_df.write_parquet(out_path, compression="zstd", compression_level=6)

    # Audit stats computed directly on written Parquet (no Pandas).
    verify_df = pl.read_parquet(out_path)
    parquet_size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)

    year_status_rows = (
        verify_df.group_by("issue_year")
        .agg(
            [
                pl.len().alias("rows"),
                pl.col("event_observed").sum().alias("events"),
                pl.col("is_censored").sum().alias("censored"),
                (pl.col("default_flag") == 0).sum().alias("fully_paid"),
                pl.col("is_censored").mean().round(4).alias("censor_rate"),
                pl.col("default_flag").mean().round(4).alias("default_rate_terminal"),
                pl.col("loan_amnt").mean().round(2).alias("mean_loan_amnt_usd"),
            ]
        )
        .sort("issue_year")
        .to_dicts()
    )

    status_counts = {
        row["loan_status"]: int(row["len"])
        for row in verify_df.group_by("loan_status")
        .len()
        .sort("len", descending=True)
        .iter_rows(named=True)
    }

    missingness = {
        col: round(float(verify_df[col].null_count()) / verify_df.height, 4)
        for col in ORIGINATION_FEATURES
        if verify_df[col].null_count() > 0
    }

    duration_stats = verify_df.select(
        [
            pl.col("duration_months").min().alias("min"),
            pl.col("duration_months").quantile(0.25).alias("p25"),
            pl.col("duration_months").median().alias("median"),
            pl.col("duration_months").mean().round(2).alias("mean"),
            pl.col("duration_months").quantile(0.75).alias("p75"),
            pl.col("duration_months").max().alias("max"),
        ]
    ).to_dicts()[0]

    quarantined_present_in_raw = sorted(set(raw_columns) & set(POST_ORIGINATION_COLUMNS))
    elapsed_s = round(time.perf_counter() - t0, 2)
    peak_rss_mb = get_peak_rss_mb()

    metrics: dict[str, Any] = {
        "phase": 1,
        "seed": seed,
        "config_snapshot": cfg,
        "hardware": _collect_hardware_info(),
        "snapshot_date": SNAPSHOT_DATE.isoformat(),
        "runtime_seconds": elapsed_s,
        "peak_rss_mb": peak_rss_mb,
        "peak_rss_limit_mb": 4096,
        "raw_file": str(raw_path.relative_to(PROJECT_ROOT)),
        "raw_columns_total": len(raw_columns),
        "raw_row_count": raw_row_count,
        "filtered_row_count_2012_2018": filtered_row_count,
        "sampled_row_count": verify_df.height,
        "parquet_path": str(out_path.relative_to(PROJECT_ROOT)),
        "parquet_size_mb": parquet_size_mb,
        "parquet_column_count": verify_df.width,
        "origination_feature_count": len(ORIGINATION_FEATURES),
        "origination_features": list(ORIGINATION_FEATURES),
        "post_origination_quarantine_count": len(POST_ORIGINATION_COLUMNS),
        "quarantined_columns_found_in_raw": quarantined_present_in_raw,
        "null_last_pymnt_d_population": null_last_pymnt_population,
        "loan_status_counts": status_counts,
        "censoring_summary": {
            "total_events": int(verify_df["event_observed"].sum()),
            "total_censored": int(verify_df["is_censored"].sum()),
            "total_fully_paid": int((verify_df["default_flag"] == 0).sum()),
            "overall_censor_rate": round(float(verify_df["is_censored"].mean()), 4),
            "terminal_default_rate": round(float(verify_df["default_flag"].mean()), 4),
        },
        "portfolio_usd_summary": {
            "mean_loan_amnt_usd": round(float(verify_df["loan_amnt"].mean()), 2),
            "median_loan_amnt_usd": round(float(verify_df["loan_amnt"].median()), 2),
            "mean_int_rate_pct": round(float(verify_df["int_rate"].mean()), 2),
        },
        "duration_months_stats": duration_stats,
        "by_year": year_status_rows,
        "missingness_gt_0": missingness,
    }

    metrics_path = reports_dir / "metrics_phase_1.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    return metrics


def main() -> None:
    metrics = run_phase1()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
