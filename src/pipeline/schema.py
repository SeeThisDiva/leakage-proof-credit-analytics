"""Schema definitions and strict leakage-quarantine contracts for LendingClub."""

from __future__ import annotations

import ctypes
import sys
from datetime import date
from pathlib import Path
from typing import Final

import polars as pl

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
CONFIG_PATH: Final[Path] = PROJECT_ROOT / "configs" / "config.yaml"

# Observed data extract cutoff (max non-null last_pymnt_d in accepted_2007_to_2018Q4.csv.gz)
SNAPSHOT_DATE: Final[date] = date(2019, 3, 1)

# Origination features strictly known at issue_d with consistent availability across 2012-2018.
# Raw 'term', 'emp_length', and 'earliest_cr_line' are transformed at ingestion into
# 'term_months', 'emp_length_years', and 'credit_history_months'.
RAW_ORIGINATION_INPUTS: Final[tuple[str, ...]] = (
    "loan_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "purpose",
    "addr_state",
    "dti",
    "delinq_2yrs",
    "earliest_cr_line",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "collections_12_mths_ex_med",
    "application_type",
    "acc_now_delinq",
    "chargeoff_within_12_mths",
    "delinq_amnt",
    "pub_rec_bankruptcies",
    "tax_liens",
)

NUMERIC_ORIGINATION_FEATURES: Final[tuple[str, ...]] = (
    "loan_amnt",
    "term_months",
    "int_rate",
    "installment",
    "emp_length_years",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "credit_history_months",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "collections_12_mths_ex_med",
    "acc_now_delinq",
    "chargeoff_within_12_mths",
    "delinq_amnt",
    "pub_rec_bankruptcies",
    "tax_liens",
)

CATEGORICAL_ORIGINATION_FEATURES: Final[tuple[str, ...]] = (
    "grade",
    "sub_grade",
    "home_ownership",
    "verification_status",
    "purpose",
    "addr_state",
    "application_type",
)

ORIGINATION_FEATURES: Final[tuple[str, ...]] = (
    NUMERIC_ORIGINATION_FEATURES + CATEGORICAL_ORIGINATION_FEATURES
)

# Strictly quarantined columns observed after origination (never allowed in feature matrix X).
# Includes the 13 core LendingClub post-origination fields plus 28 additional lifecycle columns.
POST_ORIGINATION_COLUMNS: Final[tuple[str, ...]] = (
    # Core post-origination quarantine list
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
    # Additional post-origination columns caught in 151-column schema audit
    "loan_status",
    "funded_amnt_inv",
    "out_prncp_inv",
    "total_pymnt_inv",
    "total_rec_late_fee",
    "next_pymnt_d",
    "last_credit_pull_d",
    "disbursement_method",
    # Hardship lifecycle columns
    "hardship_type",
    "hardship_reason",
    "hardship_status",
    "deferral_term",
    "hardship_amount",
    "hardship_start_date",
    "hardship_end_date",
    "payment_plan_start_date",
    "hardship_length",
    "hardship_dpd",
    "hardship_loan_status",
    "orig_projected_additional_accrued_interest",
    "hardship_payoff_balance_amount",
    "hardship_last_payment_amount",
    # Debt settlement lifecycle columns
    "debt_settlement_flag_date",
    "settlement_status",
    "settlement_date",
    "settlement_amount",
    "settlement_percentage",
    "settlement_term",
)

# Substrings that must never appear inside ORIGINATION_FEATURES
FORBIDDEN_FEATURE_SUBSTRINGS: Final[tuple[str, ...]] = (
    "last_pymnt",
    "next_pymnt",
    "last_credit_pull",
    "total_pymnt",
    "total_rec",
    "recover",
    "out_prncp",
    "last_fico",
    "hardship",
    "settlement",
    "pymnt_plan",
    "loan_status",
    "deferral",
    "disbursement",
    "default_flag",
    "event_observed",
    "is_censored",
    "duration_months",
    "observed_months",
    "snapshot_date",
)

METADATA_COLUMNS: Final[tuple[str, ...]] = (
    "id",
    "issue_date",
    "issue_year",
    "issue_month",
    "snapshot_date",
    "observed_months",
)

TARGET_COLUMNS: Final[tuple[str, ...]] = (
    "duration_months",
    "event_observed",
    "is_censored",
    "default_flag",
)

# Retained in loans.parquet strictly for downstream leakage/duration audit assertions.
# Excluded from ORIGINATION_FEATURES and blocked by get_feature_matrix().
AUDIT_QUARANTINE_IN_PARQUET: Final[tuple[str, ...]] = (
    "loan_status",
    "last_pymnt_date",
)

EXPECTED_PARQUET_COLUMNS: Final[tuple[str, ...]] = (
    METADATA_COLUMNS
    + ORIGINATION_FEATURES
    + TARGET_COLUMNS
    + AUDIT_QUARANTINE_IN_PARQUET
)

EVENT_STATUSES: Final[frozenset[str]] = frozenset({"Charged Off", "Default"})
PAID_STATUSES: Final[frozenset[str]] = frozenset({"Fully Paid"})
CENSORED_STATUSES: Final[frozenset[str]] = frozenset(
    {
        "Current",
        "In Grace Period",
        "Late (16-30 days)",
        "Late (31-120 days)",
    }
)
VALID_STATUSES: Final[frozenset[str]] = EVENT_STATUSES | PAID_STATUSES | CENSORED_STATUSES


def get_feature_matrix(
    df: pl.DataFrame,
    feature_cols: tuple[str, ...] = ORIGINATION_FEATURES,
) -> pl.DataFrame:
    """Return strictly origination-only features, refusing any quarantined column."""
    requested = list(feature_cols)
    if not requested:
        raise ValueError("feature_cols must be non-empty.")
    if len(set(requested)) != len(requested):
        seen: set[str] = set()
        dupes = sorted({c for c in requested if c in seen or seen.add(c)})
        raise ValueError(f"Duplicate feature columns requested: {dupes}")
    forbidden = (
        set(POST_ORIGINATION_COLUMNS)
        | set(TARGET_COLUMNS)
        | set(METADATA_COLUMNS)
        | set(AUDIT_QUARANTINE_IN_PARQUET)
    )
    leaked = sorted(set(requested) & forbidden)
    if leaked:
        raise ValueError(f"Leakage guard blocked forbidden columns in X: {leaked}")
    disallowed = sorted(set(requested) - set(ORIGINATION_FEATURES))
    if disallowed:
        raise ValueError(
            f"Leakage guard blocked non-whitelisted columns in X: {disallowed}"
        )
    missing = sorted(set(requested) - set(df.columns))
    if missing:
        raise ValueError(f"Missing expected origination feature columns: {missing}")
    return df.select(requested)


def get_peak_rss_mb() -> float:
    """Return peak resident set size (working set on Windows) in MiB."""
    if sys.platform == "win32":
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
        return 0.0

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(usage / (1024 * 1024), 2)
    return round(usage / 1024, 2)
