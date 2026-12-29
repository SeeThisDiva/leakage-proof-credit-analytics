"""From-scratch NumPy evaluation metrics and USD portfolio decision math."""

from __future__ import annotations

from typing import Any

import numpy as np


def format_usd(value: float, decimals: int = 0) -> str:
    """Format a USD amount with leading minus sign before '$' (e.g. '-$1,234')."""
    v = float(value)
    if not np.isfinite(v):
        raise ValueError("USD value must be finite.")
    sign = "-" if v < 0.0 else ""
    return f"{sign}${abs(v):,.{decimals}f}"


def format_usd_millions(value: float, decimals: int = 2) -> str:
    """Format a USD amount in millions with leading minus sign before '$' (e.g. '-$8.13M')."""
    v = float(value)
    if not np.isfinite(v):
        raise ValueError("USD value must be finite.")
    sign = "-" if v < 0.0 else ""
    return f"{sign}${abs(v) / 1e6:,.{decimals}f}M"


def _validate_1d_finite(arr: Any, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array.")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must contain only finite values.")
    return a


def _validate_1d_binary_y(arr: Any, name: str = "y_true") -> np.ndarray:
    a = _validate_1d_finite(arr, name)
    if not np.all((a == 0.0) | (a == 1.0)):
        raise ValueError(f"{name} must contain only binary values 0 and 1.")
    return a.astype(np.int64)


def brier_score_scratch(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute mean squared probability error (Brier score) from scratch."""
    y = _validate_1d_binary_y(y_true, "y_true").astype(np.float64)
    p = _validate_1d_finite(y_prob, "y_prob")
    if y.shape != p.shape:
        raise ValueError("y_true and y_prob must have identical shape.")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("y_prob must lie in [0, 1].")
    return float(np.mean((p - y) ** 2))


def expected_calibration_error_scratch(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15
) -> float:
    """Compute equal-width Expected Calibration Error (ECE) on [0, 1] from scratch."""
    y = _validate_1d_binary_y(y_true, "y_true").astype(np.float64)
    p = _validate_1d_finite(y_prob, "y_prob")
    if y.shape != p.shape:
        raise ValueError("y_true and y_prob must have identical shape.")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("y_prob must lie in [0, 1].")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")

    p_clipped = np.clip(p, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Assign each probability to [0, n_bins - 1], placing p == 1.0 in the last bin.
    bin_ids = np.searchsorted(edges, p_clipped, side="right") - 1
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)

    n = float(y.size)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(p_clipped[mask]))
            avg_acc = float(np.mean(y[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def roc_auc_scratch(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC-AUC via Mann-Whitney U statistic with average-rank tie handling."""
    y = _validate_1d_binary_y(y_true, "y_true")
    s = _validate_1d_finite(y_score, "y_score")
    if y.shape != s.shape:
        raise ValueError("y_true and y_score must have identical shape.")

    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("y_true must contain both binary classes 0 and 1.")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    # Identify contiguous runs of tied scores and assign 1-based average ranks.
    n = s_sorted.size
    change = np.flatnonzero(np.diff(s_sorted) != 0) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))
    avg_ranks = 0.5 * (starts + 1 + ends)  # mean of [start+1 .. end]
    counts = ends - starts
    ranks = np.repeat(avg_ranks, counts)

    pos_rank_sum = float(np.sum(ranks[y_sorted == 1]))
    u_stat = pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


def pr_auc_scratch(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact step-function Average Precision (matching sklearn average_precision_score)."""
    y = _validate_1d_binary_y(y_true, "y_true")
    s = _validate_1d_finite(y_score, "y_score")
    if y.shape != s.shape:
        raise ValueError("y_true and y_score must have identical shape.")

    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        raise ValueError("y_true must be binary with at least one positive example.")

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    distinct_idx = np.flatnonzero(np.diff(s_sorted) != 0)
    threshold_idx = np.concatenate((distinct_idx, [y_sorted.size - 1]))

    tps = np.cumsum(y_sorted, dtype=np.float64)[threshold_idx]
    fps = (1.0 + threshold_idx.astype(np.float64)) - tps
    precision = tps / (tps + fps)
    recall = tps / float(n_pos)
    prev_recall = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - prev_recall) * precision))


def bayes_optimal_threshold(
    loan_amnt: np.ndarray | float,
    performing_net_yield: float,
    loss_given_default: float,
    origination_cost_usd: float,
) -> np.ndarray | float:
    """Analytical break-even PD threshold p* = (A*r - c) / (A*(r + LGD)), clipped to [0, 1]."""
    for name, val in (
        ("performing_net_yield", performing_net_yield),
        ("loss_given_default", loss_given_default),
        ("origination_cost_usd", origination_cost_usd),
    ):
        if not np.isfinite(float(val)):
            raise ValueError(f"{name} must be finite.")

    is_scalar = np.ndim(loan_amnt) == 0
    amt = np.asarray(loan_amnt, dtype=np.float64)
    if not np.all(np.isfinite(amt)):
        raise ValueError("loan_amnt must contain only finite values.")

    denom = amt * (float(performing_net_yield) + float(loss_given_default))
    numer = amt * float(performing_net_yield) - float(origination_cost_usd)
    out = np.zeros_like(numer, dtype=np.float64)
    np.divide(numer, denom, out=out, where=denom > 0.0)
    thr = np.clip(out, 0.0, 1.0)
    return float(thr) if is_scalar else thr


def portfolio_net_value_per_10k_usd(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    loan_amnt: np.ndarray,
    threshold: float | np.ndarray,
    performing_net_yield: float,
    loss_given_default: float,
    origination_cost_usd: float,
) -> dict[str, Any]:
    """Compute approval metrics and net expected USD profit/loss per 10,000 applications."""
    y = _validate_1d_binary_y(y_true, "y_true").astype(np.float64)
    p = _validate_1d_finite(y_prob, "y_prob")
    amt = _validate_1d_finite(loan_amnt, "loan_amnt")
    if y.shape != p.shape or y.shape != amt.shape:
        raise ValueError("y_true, y_prob, and loan_amnt must have identical 1D shape.")

    for name, val in (
        ("performing_net_yield", performing_net_yield),
        ("loss_given_default", loss_given_default),
        ("origination_cost_usd", origination_cost_usd),
    ):
        if not np.isfinite(float(val)):
            raise ValueError(f"{name} must be finite.")

    thr = np.asarray(threshold, dtype=np.float64)
    if thr.ndim == 0:
        if not np.isfinite(float(thr)):
            raise ValueError("threshold must be finite.")
    elif thr.ndim == 1 and thr.shape == y.shape:
        if not np.all(np.isfinite(thr)):
            raise ValueError("threshold array must contain only finite values.")
    else:
        raise ValueError(
            "threshold must be a scalar or a 1D array matching y_true.shape."
        )

    approve = p < thr
    n_approved = int(np.sum(approve))
    approval_rate = float(n_approved / y.size)

    if n_approved > 0:
        y_app = y[approve]
        amt_app = amt[approve]
        pnl = np.where(
            y_app == 0.0,
            amt_app * performing_net_yield - origination_cost_usd,
            -amt_app * loss_given_default - origination_cost_usd,
        )
        total_net_usd = float(np.sum(pnl))
        realized_default_rate = float(np.mean(y_app))
    else:
        total_net_usd = 0.0
        realized_default_rate = 0.0

    net_value_per_10k = total_net_usd * (10000.0 / float(y.size))
    return {
        "n_apps": int(y.size),
        "n_approved": n_approved,
        "approval_rate": round(approval_rate, 4),
        "realized_default_rate": round(realized_default_rate, 4),
        "total_net_usd": round(total_net_usd, 2),
        "net_value_per_10k_usd": round(net_value_per_10k, 2),
    }
