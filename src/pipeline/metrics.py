"""From-scratch NumPy evaluation metrics and USD portfolio decision math."""

from __future__ import annotations

from typing import Any

import numpy as np


def brier_score_scratch(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute mean squared probability error (Brier score) from scratch."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    if y.shape != p.shape or y.size == 0:
        raise ValueError("y_true and y_prob must be non-empty arrays with identical shape.")
    return float(np.mean((p - y) ** 2))


def expected_calibration_error_scratch(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15
) -> float:
    """Compute equal-width Expected Calibration Error (ECE) on [0, 1] from scratch."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    if y.shape != p.shape or y.size == 0:
        raise ValueError("y_true and y_prob must be non-empty arrays with identical shape.")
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
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    if y.shape != s.shape or y.size == 0:
        raise ValueError("y_true and y_score must be non-empty arrays with identical shape.")

    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0 or (n_pos + n_neg != y.size):
        raise ValueError("y_true must contain both binary classes 0 and 1 only.")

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
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    if y.shape != s.shape or y.size == 0:
        raise ValueError("y_true and y_score must be non-empty arrays with identical shape.")

    n_pos = int(np.sum(y == 1))
    if n_pos == 0 or int(np.sum((y != 0) & (y != 1))) > 0:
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
    is_scalar = np.ndim(loan_amnt) == 0
    amt = np.asarray(loan_amnt, dtype=np.float64)
    denom = amt * (performing_net_yield + loss_given_default)
    numer = amt * performing_net_yield - origination_cost_usd
    thr = np.where(denom > 0.0, numer / denom, 0.0)
    thr = np.clip(thr, 0.0, 1.0)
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
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    amt = np.asarray(loan_amnt, dtype=np.float64)
    thr = np.asarray(threshold, dtype=np.float64)

    if y.shape != p.shape or y.shape != amt.shape or y.size == 0:
        raise ValueError("y_true, y_prob, and loan_amnt must be non-empty with identical shape.")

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
