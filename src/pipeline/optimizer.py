"""Phase 6: From-scratch USD business cost-matrix threshold optimizer."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import polars as pl
import yaml

from src.pipeline.ingest import _collect_hardware_info
from src.pipeline.metrics import (
    bayes_optimal_threshold,
    format_usd_millions,
    portfolio_net_value_per_10k_usd,
)
from src.pipeline.schema import CONFIG_PATH, PROJECT_ROOT, get_peak_rss_mb

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def optimize_cost_threshold_grid(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    loan_amnt_cal: np.ndarray,
    performing_net_yield: float,
    loss_given_default: float,
    origination_cost_usd: float,
    grid: np.ndarray | None = None,
) -> tuple[float, dict[str, Any]]:
    """Select the scalar PD cutoff maximizing realized USD profit strictly on calibration data."""
    if grid is None:
        grid = np.linspace(0.0, 0.60, 121)
    g = np.asarray(grid, dtype=np.float64)
    if g.ndim != 1 or g.size == 0 or not np.all(np.isfinite(g)):
        raise ValueError("grid must be a non-empty 1D array of finite thresholds.")
    best_thr = float(g[0])
    best_res: dict[str, Any] | None = None
    best_val = -float("inf")

    for t in g:
        res = portfolio_net_value_per_10k_usd(
            y_cal,
            p_cal,
            loan_amnt_cal,
            float(t),
            performing_net_yield,
            loss_given_default,
            origination_cost_usd,
        )
        val = float(res["total_net_usd"])
        if val > best_val:
            best_val = val
            best_thr = float(t)
            best_res = res

    assert best_res is not None
    return best_thr, best_res


def optimize_f1_threshold_grid(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    grid: np.ndarray | None = None,
) -> tuple[float, float]:
    """Select the PD cutoff maximizing default-class F1 score strictly on calibration data."""
    if grid is None:
        grid = np.linspace(0.05, 0.80, 76)
    g = np.asarray(grid, dtype=np.float64)
    if g.ndim != 1 or g.size == 0 or not np.all(np.isfinite(g)):
        raise ValueError("grid must be a non-empty 1D array of finite thresholds.")
    yt_f = np.asarray(y_cal, dtype=np.float64)
    p = np.asarray(p_cal, dtype=np.float64)
    if yt_f.ndim != 1 or p.ndim != 1 or yt_f.size == 0 or yt_f.shape != p.shape:
        raise ValueError("y_cal and p_cal must be non-empty 1D arrays of identical shape.")
    if not np.all(np.isfinite(yt_f)) or not np.all(np.isfinite(p)):
        raise ValueError("y_cal and p_cal must contain only finite values.")
    if not np.all((yt_f == 0.0) | (yt_f == 1.0)):
        raise ValueError("y_cal must contain only binary values 0 and 1.")
    yt = yt_f.astype(np.int64)

    best_thr = float(g[0])
    best_f1 = -1.0
    for t in g:
        pred = (p >= t).astype(np.int64)
        tp = float(np.sum((pred == 1) & (yt == 1)))
        fp = float(np.sum((pred == 1) & (yt == 0)))
        fn = float(np.sum((pred == 0) & (yt == 1)))
        denom = 2.0 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0.0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(t)
    return best_thr, best_f1


def _summarize_policy_on_oot(
    y: np.ndarray,
    p: np.ndarray,
    amt: np.ndarray,
    thr: np.ndarray | float,
    cost_cfg: dict[str, Any],
    fixed_ticket_usd: float,
) -> dict[str, Any]:
    r = float(cost_cfg["performing_net_yield"])
    lgd = float(cost_cfg["loss_given_default"])
    c = float(cost_cfg["origination_cost_usd"])
    actual = portfolio_net_value_per_10k_usd(y, p, amt, thr, r, lgd, c)
    fixed_amt = np.full_like(amt, fixed_ticket_usd, dtype=np.float64)
    fixed = portfolio_net_value_per_10k_usd(y, p, fixed_amt, thr, r, lgd, c)
    actual["net_value_per_10k_usd_fixed_15k"] = fixed["net_value_per_10k_usd"]
    actual["mean_threshold"] = round(float(np.mean(thr)), 4)
    return actual


def _plot_profit_curve(
    grid: np.ndarray,
    curves: dict[str, list[float]],
    policy_points: list[tuple[str, float, float, str]],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.set_title(
        "Phase 6: Out-of-Time Net Portfolio Value vs PD Approval Threshold (2015-2017)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )

    styles = [
        ("raw", "Raw LightGBM", "#64748b", "--"),
        ("platt", "Platt calibrated", "#1f6f8b", "-"),
        ("venn_abers", "Venn-ABERS calibrated", "#2a9d8f", "-."),
    ]
    for key, label, color, ls in styles:
        vals_m = np.array(curves[key]) / 1e6
        ax.plot(grid, vals_m, label=label, color=color, linestyle=ls, linewidth=2.1)

    ax.axhline(0.0, color="#1e293b", linewidth=0.9, alpha=0.8)
    offset_map = {
        "Venn-ABERS Bayes": (18, 22),
        "F1-opt": (-95, -42),
        "0.50": (-82, 34),
    }
    for label, thr, val_usd, color in policy_points:
        ax.scatter([thr], [val_usd / 1e6], s=75, color=color, edgecolor="white", linewidth=1.2, zorder=5)
        offset_xy = offset_map.get(label, (12, 12))
        ax.annotate(
            f"{label}\n({thr:.2f}, {format_usd_millions(val_usd)})",
            xy=(thr, val_usd / 1e6),
            xytext=offset_xy,
            textcoords="offset points",
            fontsize=8.2,
            color="#1e293b",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec="#cbd5e1", alpha=0.92),
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.9, shrinkA=0, shrinkB=4),
        )
    ax.set_ylim(-10.2, 4.3)

    ax.set_xlabel("PD approval cutoff (approve if predicted PD < cutoff)")
    ax.set_ylabel("Net expected value per 10,000 applications ($M USD)")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=9.0, loc="lower left")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_phase6(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)

    cost_cfg = cfg["cost_matrix_usd"]
    r = float(cost_cfg["performing_net_yield"])
    lgd = float(cost_cfg["loss_given_default"])
    c = float(cost_cfg["origination_cost_usd"])
    avg_ticket = float(cost_cfg["avg_ticket_usd"])

    cal_df = pl.read_parquet(PROJECT_ROOT / "data" / "processed" / "phase4_cal_preds.parquet")
    oot_df = pl.read_parquet(PROJECT_ROOT / "data" / "processed" / "phase4_oot_preds.parquet")

    # Learn ALL thresholds strictly on each fold's calibration set (zero test peeking).
    learned_thresholds: list[dict[str, Any]] = []
    oof_store: dict[str, dict[str, list[np.ndarray]]] = {}
    policy_names = (
        "approve_all",
        "uncalibrated_050",
        "uncalibrated_f1",
        "uncalibrated_cost_grid",
        "platt_bayes",
        "platt_cost_grid",
        "isotonic_bayes",
        "venn_abers_bayes",
        "venn_abers_cost_grid",
    )
    for name in policy_names:
        oof_store[name] = {"y": [], "p": [], "amt": [], "thr": []}

    window_policies: list[dict[str, Any]] = []
    for fold_id in (1, 2, 3):
        c_sub = cal_df.filter(pl.col("fold_id") == fold_id)
        o_sub = oot_df.filter(pl.col("fold_id") == fold_id)
        val_year = int(o_sub["issue_year"][0])

        yc = c_sub["y_true"].to_numpy().astype(np.int64)
        ac = c_sub["loan_amnt"].to_numpy().astype(np.float64)
        yo = o_sub["y_true"].to_numpy().astype(np.int64)
        ao = o_sub["loan_amnt"].to_numpy().astype(np.float64)

        p_raw_c, p_raw_o = c_sub["p_raw"].to_numpy(), o_sub["p_raw"].to_numpy()
        # Use strictly out-of-fold calibrated scores inside cal_idx for learned cost-grid thresholds.
        p_pl_c, p_pl_o = c_sub["p_platt_oof"].to_numpy(), o_sub["p_platt"].to_numpy()
        p_iso_o = o_sub["p_isotonic"].to_numpy()
        p_va_c, p_va_o = c_sub["p_venn_abers_oof"].to_numpy(), o_sub["p_venn_abers"].to_numpy()

        thr_f1_raw, cal_f1 = optimize_f1_threshold_grid(yc, p_raw_c)
        thr_cost_raw, _ = optimize_cost_threshold_grid(yc, p_raw_c, ac, r, lgd, c)
        thr_cost_pl, _ = optimize_cost_threshold_grid(yc, p_pl_c, ac, r, lgd, c)
        thr_cost_va, _ = optimize_cost_threshold_grid(yc, p_va_c, ac, r, lgd, c)
        thr_bayes_o = bayes_optimal_threshold(ao, r, lgd, c)

        learned_thresholds.append(
            {
                "fold_id": fold_id,
                "val_year": val_year,
                "f1_thr_raw_cal": round(thr_f1_raw, 4),
                "f1_score_cal": round(cal_f1, 4),
                "cost_grid_thr_raw_cal": round(thr_cost_raw, 4),
                "cost_grid_thr_platt_cal": round(thr_cost_pl, 4),
                "cost_grid_thr_va_cal": round(thr_cost_va, 4),
                "bayes_thr_mean_oot": round(float(np.mean(thr_bayes_o)), 4),
            }
        )

        fold_specs = {
            "approve_all": (p_raw_o, np.full(yo.size, 2.0)),
            "uncalibrated_050": (p_raw_o, np.full(yo.size, 0.50)),
            "uncalibrated_f1": (p_raw_o, np.full(yo.size, thr_f1_raw)),
            "uncalibrated_cost_grid": (p_raw_o, np.full(yo.size, thr_cost_raw)),
            "platt_bayes": (p_pl_o, thr_bayes_o),
            "platt_cost_grid": (p_pl_o, np.full(yo.size, thr_cost_pl)),
            "isotonic_bayes": (p_iso_o, thr_bayes_o),
            "venn_abers_bayes": (p_va_o, thr_bayes_o),
            "venn_abers_cost_grid": (p_va_o, np.full(yo.size, thr_cost_va)),
        }
        w_res: dict[str, Any] = {"fold_id": fold_id, "val_year": val_year, "policies": {}}
        for name, (po, thro) in fold_specs.items():
            oof_store[name]["y"].append(yo)
            oof_store[name]["p"].append(po)
            oof_store[name]["amt"].append(ao)
            oof_store[name]["thr"].append(np.asarray(thro, dtype=np.float64))
            w_res["policies"][name] = _summarize_policy_on_oot(
                yo, po, ao, thro, cost_cfg, avg_ticket
            )
        window_policies.append(w_res)

    pooled_policies: dict[str, Any] = {}
    for name in policy_names:
        y_p = np.concatenate(oof_store[name]["y"])
        p_p = np.concatenate(oof_store[name]["p"])
        amt_p = np.concatenate(oof_store[name]["amt"])
        thr_p = np.concatenate(oof_store[name]["thr"])
        pooled_policies[name] = _summarize_policy_on_oot(
            y_p, p_p, amt_p, thr_p, cost_cfg, avg_ticket
        )

    # Full OOT profit-vs-threshold curve for diagnostic visualization
    grid = np.linspace(0.02, 0.60, 59)
    y_pool = oot_df["y_true"].to_numpy().astype(np.int64)
    amt_pool = oot_df["loan_amnt"].to_numpy().astype(np.float64)
    curves: dict[str, list[float]] = {}
    for key, col in (("raw", "p_raw"), ("platt", "p_platt"), ("venn_abers", "p_venn_abers")):
        p_col = oot_df[col].to_numpy()
        curves[key] = [
            portfolio_net_value_per_10k_usd(y_pool, p_col, amt_pool, float(t), r, lgd, c)[
                "net_value_per_10k_usd"
            ]
            for t in grid
        ]

    # Sensitivity matrix over yield and LGD (using calibrated Venn-ABERS + analytical Bayes threshold)
    sensitivity: list[dict[str, Any]] = []
    p_va_pool = oot_df["p_venn_abers"].to_numpy()
    for lgd_s in (0.60, 0.70, 0.75, 0.85):
        for yld_s in (0.12, 0.16, 0.20):
            thr_s = bayes_optimal_threshold(amt_pool, yld_s, lgd_s, c)
            res_s = portfolio_net_value_per_10k_usd(y_pool, p_va_pool, amt_pool, thr_s, yld_s, lgd_s, c)
            sensitivity.append(
                {
                    "lgd": lgd_s,
                    "performing_net_yield": yld_s,
                    "bayes_threshold_mean": round(float(np.mean(thr_s)), 4),
                    "approval_rate": res_s["approval_rate"],
                    "realized_default_rate": res_s["realized_default_rate"],
                    "net_value_per_10k_usd": res_s["net_value_per_10k_usd"],
                }
            )

    # Profit lift comparisons
    best_cal_key = max(
        ("platt_bayes", "platt_cost_grid", "venn_abers_bayes", "venn_abers_cost_grid"),
        key=lambda k: pooled_policies[k]["net_value_per_10k_usd"],
    )
    best_val = pooled_policies[best_cal_key]["net_value_per_10k_usd"]
    lifts = {
        "best_calibrated_policy": best_cal_key,
        "vs_approve_all_usd_per_10k": round(
            best_val - pooled_policies["approve_all"]["net_value_per_10k_usd"], 2
        ),
        "vs_uncalibrated_050_usd_per_10k": round(
            best_val - pooled_policies["uncalibrated_050"]["net_value_per_10k_usd"], 2
        ),
        "vs_uncalibrated_f1_usd_per_10k": round(
            best_val - pooled_policies["uncalibrated_f1"]["net_value_per_10k_usd"], 2
        ),
        "vs_uncalibrated_cost_grid_usd_per_10k": round(
            best_val - pooled_policies["uncalibrated_cost_grid"]["net_value_per_10k_usd"], 2
        ),
    }

    fig_path = PROJECT_ROOT / "figures" / "phase6_cost_profit_curve.png"
    policy_points = [
        (
            "0.50",
            0.50,
            pooled_policies["uncalibrated_050"]["net_value_per_10k_usd"],
            "#c0392b",
        ),
        (
            "F1-opt",
            pooled_policies["uncalibrated_f1"]["mean_threshold"],
            pooled_policies["uncalibrated_f1"]["net_value_per_10k_usd"],
            "#d97706",
        ),
        (
            "Venn-ABERS Bayes",
            pooled_policies["venn_abers_bayes"]["mean_threshold"],
            pooled_policies["venn_abers_bayes"]["net_value_per_10k_usd"],
            "#2a9d8f",
        ),
    ]
    _plot_profit_curve(grid, curves, policy_points, fig_path)

    metrics: dict[str, Any] = {
        "phase": 6,
        "seed": seed,
        "config_snapshot": cfg,
        "hardware": _collect_hardware_info(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": get_peak_rss_mb(),
        "peak_rss_limit_mb": 4096,
        "learned_thresholds_by_fold": learned_thresholds,
        "pooled_oot_policies": pooled_policies,
        "window_policies": window_policies,
        "lifts": lifts,
        "sensitivity": sensitivity,
        "curve_grid": [round(float(t), 4) for t in grid],
        "curves_net_value_per_10k_usd": curves,
        "figure_path": str(fig_path.relative_to(PROJECT_ROOT)),
    }

    reports_path = PROJECT_ROOT / "reports" / "metrics_phase_6.json"
    with reports_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    return metrics


def main() -> None:
    metrics = run_phase6()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
