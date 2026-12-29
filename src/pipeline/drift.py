"""Phase 7: From-scratch PSI/KS temporal drift monitor joined with conformal coverage decay."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import polars as pl
import yaml
from scipy.stats import ks_2samp as scipy_ks_2samp

from src.pipeline.ingest import _collect_hardware_info
from src.pipeline.schema import CONFIG_PATH, PROJECT_ROOT, get_peak_rss_mb

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NUMERIC_MONITOR_COLS = (
    "int_rate",
    "dti",
    "loan_amnt",
    "annual_inc",
    "fico_range_low",
    "revol_util",
)
CATEGORICAL_MONITOR_COLS = (
    "term_months",
    "grade",
    "purpose",
    "application_type",
)


def psi_numeric_scratch(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) using quantile bins fit strictly on reference."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")
    if not np.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError("eps must be finite and > 0.")

    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if ref.size == 0 or cur.size == 0:
        return 0.0

    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, qs))
    if edges.size == 1:
        # Constant reference value c: partition into (< c, == c, > c) so shifts still alert.
        c = float(edges[0])
        ref_counts = np.array(
            [np.sum(ref < c), np.sum(ref == c), np.sum(ref > c)], dtype=np.float64
        )
        cur_counts = np.array(
            [np.sum(cur < c), np.sum(cur == c), np.sum(cur > c)], dtype=np.float64
        )
    elif edges.size == 2:
        # Binary/two-value numeric reference: split at midpoint into 2 bins.
        mid = 0.5 * (float(edges[0]) + float(edges[1]))
        bins = np.array([-np.inf, mid, np.inf], dtype=np.float64)
        ref_counts, _ = np.histogram(ref, bins=bins)
        cur_counts, _ = np.histogram(cur, bins=bins)
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_counts, _ = np.histogram(ref, bins=edges)
        cur_counts, _ = np.histogram(cur, bins=edges)

    e = np.clip(ref_counts / float(ref.size), eps, None)
    a = np.clip(cur_counts / float(cur.size), eps, None)
    e = e / np.sum(e)
    a = a / np.sum(a)
    return float(np.sum((a - e) * np.log(a / e)))


def _normalize_cat_value(v: Any) -> str:
    if v is None:
        return "__MISSING__"
    if isinstance(v, (float, np.floating)) and math.isnan(float(v)):
        return "__MISSING__"
    return str(v)


def psi_categorical_scratch(
    reference: np.ndarray,
    current: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute categorical PSI over the union of categories with epsilon smoothing."""
    if not np.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError("eps must be finite and > 0.")

    ref_s = [_normalize_cat_value(v) for v in reference]
    cur_s = [_normalize_cat_value(v) for v in current]
    n_ref = len(ref_s)
    n_cur = len(cur_s)
    if n_ref == 0 or n_cur == 0:
        return 0.0

    cats = sorted(set(ref_s) | set(cur_s))
    ref_map: dict[str, int] = {c: 0 for c in cats}
    cur_map: dict[str, int] = {c: 0 for c in cats}
    for v in ref_s:
        ref_map[v] += 1
    for v in cur_s:
        cur_map[v] += 1

    e = np.array([max(ref_map[c] / float(n_ref), eps) for c in cats], dtype=np.float64)
    a = np.array([max(cur_map[c] / float(n_cur), eps) for c in cats], dtype=np.float64)
    e = e / np.sum(e)
    a = a / np.sum(a)
    return float(np.sum((a - e) * np.log(a / e)))


def _kolmogorov_asymptotic_pvalue(d_stat: float, n_eff: float) -> float:
    if d_stat <= 0.0 or n_eff <= 0.0:
        return 1.0
    lam = (math.sqrt(n_eff) + 0.12 + 0.11 / math.sqrt(n_eff)) * d_stat
    if lam < 0.2:
        return 1.0
    total = 0.0
    for k in range(1, 101):
        term = ((-1) ** (k - 1)) * math.exp(-2.0 * (k * k) * (lam * lam))
        total += term
        if abs(term) < 1e-12:
            break
    return float(min(1.0, max(0.0, 2.0 * total)))


def ks_2samp_scratch(
    reference: np.ndarray, current: np.ndarray
) -> tuple[float, float]:
    """Compute exact two-sample KS supremum statistic D and asymptotic p-value."""
    x = np.asarray(reference, dtype=np.float64)
    y = np.asarray(current, dtype=np.float64)
    x = np.sort(x[np.isfinite(x)])
    y = np.sort(y[np.isfinite(y)])
    n1, n2 = x.size, y.size
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0

    combined = np.concatenate((x, y))
    cdf1 = np.searchsorted(x, combined, side="right") / float(n1)
    cdf2 = np.searchsorted(y, combined, side="right") / float(n2)
    d_stat = float(np.max(np.abs(cdf1 - cdf2)))
    n_eff = (n1 * n2) / float(n1 + n2)
    p_val = _kolmogorov_asymptotic_pvalue(d_stat, n_eff)
    return d_stat, p_val


def classify_psi(
    psi: float, warn_threshold: float = 0.10, alert_threshold: float = 0.25
) -> str:
    val = float(psi)
    w_thr = float(warn_threshold)
    a_thr = float(alert_threshold)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"psi must be finite and >= 0, got {psi}.")
    if not (np.isfinite(w_thr) and np.isfinite(a_thr) and 0.0 <= w_thr <= a_thr):
        raise ValueError("Thresholds must be finite with 0 <= warn_threshold <= alert_threshold.")
    if val >= a_thr:
        return "ALERT"
    if val >= w_thr:
        return "WARNING"
    return "OK"


def _plot_drift_dashboard(
    monthly_feat: list[dict[str, Any]],
    score_cov_rows: list[dict[str, Any]],
    warn_thr: float,
    alert_thr: float,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    yms = [r["ym"] for r in monthly_feat]
    xs = np.arange(len(yms))

    fig, axes = plt.subplots(3, 1, figsize=(13.2, 9.6))
    fig.suptitle(
        "Phase 7: Temporal Drift Dashboard (Reference Baseline = 2012-2013 Originations)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )

    # Panel 1: Monthly PSI for top drifting features
    ax0 = axes[0]
    ax0.axhline(warn_thr, color="#d97706", linestyle="--", linewidth=1.1, label=f"Warning ({warn_thr:.2f})")
    ax0.axhline(alert_thr, color="#c0392b", linestyle="--", linewidth=1.2, label=f"Alert ({alert_thr:.2f})")
    tracked = [
        ("int_rate", "#1f6f8b"),
        ("dti", "#2a9d8f"),
        ("purpose", "#7c3aed"),
        ("application_type", "#c0392b"),
        ("loan_amnt", "#64748b"),
    ]
    for feat, color in tracked:
        vals = [r["feature_psi"][feat] for r in monthly_feat]
        ax0.plot(xs, vals, color=color, linewidth=1.8, label=feat)
    ax0.set_title("Monthly Feature PSI (2014-01 to 2018-12)", fontsize=10.5)
    ax0.set_ylabel("PSI")
    ax0.set_xticks(xs[::6])
    ax0.set_xticklabels([yms[i] for i in range(0, len(yms), 6)], rotation=25, ha="right")
    ax0.grid(alpha=0.3, linestyle="--")
    ax0.legend(fontsize=8.0, loc="upper left", ncol=4)

    # Panel 2: Monthly KS Statistic for key numeric features
    ax1 = axes[1]
    for feat, color in (("int_rate", "#1f6f8b"), ("dti", "#2a9d8f"), ("fico_range_low", "#d97706"), ("loan_amnt", "#64748b")):
        vals = [r["feature_ks"][feat] for r in monthly_feat]
        ax1.plot(xs, vals, color=color, linewidth=1.8, label=feat)
    ax1.set_title("Monthly Two-Sample KS Statistic vs 2012-2013 Baseline", fontsize=10.5)
    ax1.set_ylabel("KS statistic D")
    ax1.set_xticks(xs[::6])
    ax1.set_xticklabels([yms[i] for i in range(0, len(yms), 6)], rotation=25, ha="right")
    ax1.grid(alpha=0.3, linestyle="--")
    ax1.legend(fontsize=8.0, loc="upper left", ncol=4)

    # Panel 3: Score PSI vs Rolling Conformal Coverage (2015-01 to 2017-12)
    ax2 = axes[2]
    s_yms = [r["ym"] for r in score_cov_rows]
    s_xs = np.arange(len(s_yms))
    cov_vals = [r["conformal_coverage_raw"] for r in score_cov_rows]
    psi_vals = [r["score_psi_raw"] for r in score_cov_rows]
    ax2.plot(s_xs, cov_vals, color="#1f6f8b", linewidth=2.0, marker="o", markersize=3.5, label="Conformal coverage (Raw LGBM)")
    ax2.axhline(0.90, color="#c0392b", linestyle="--", linewidth=1.2, label="90% coverage target")
    ax2.set_ylabel("Conformal coverage", color="#1f6f8b")
    ax2.set_ylim(0.75, 0.96)
    ax2.set_xticks(s_xs[::3])
    ax2.set_xticklabels([s_yms[i] for i in range(0, len(s_yms), 3)], rotation=25, ha="right")
    ax2.grid(alpha=0.3, linestyle="--")

    ax2_r = ax2.twinx()
    ax2_r.bar(s_xs, psi_vals, color="#d97706", alpha=0.35, width=0.72, label="Score PSI (vs own fold cal)")
    ax2_r.set_ylabel("Predicted risk score PSI", color="#b45309")
    max_psi_bar = max(psi_vals) if psi_vals else 0.10
    ax2_r.set_ylim(0.0, max(0.12, max_psi_bar * 1.45))

    lines_l, labels_l = ax2.get_legend_handles_labels()
    lines_r, labels_r = ax2_r.get_legend_handles_labels()
    ax2.legend(
        lines_l + lines_r,
        labels_l + labels_r,
        fontsize=8.0,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        framealpha=0.92,
    )
    ax2.set_ylim(0.75, 0.99)
    ax2.set_title("Conformal Coverage Decay vs Predicted Risk Score PSI (2015-01 to 2017-12)", fontsize=10.5)

    plt.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_phase7(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)

    warn_thr = float(cfg["drift"]["psi_warning_threshold"])
    alert_thr = float(cfg["drift"]["psi_alert_threshold"])
    ks_alpha = float(cfg["drift"]["ks_alpha"])

    df = pl.read_parquet(PROJECT_ROOT / cfg["data"]["processed_path"])
    ref_df = df.filter(pl.col("issue_year").is_between(2012, 2013))
    mon_df = df.filter(pl.col("issue_year").is_between(2014, 2018))

    ref_num = {c: ref_df[c].to_numpy().astype(np.float64) for c in NUMERIC_MONITOR_COLS}
    ref_cat = {c: ref_df[c].cast(pl.String).to_list() for c in CATEGORICAL_MONITOR_COLS}

    # Verify scratch KS matches scipy.stats.ks_2samp across all numeric columns on 2017 cohort
    check_2017 = mon_df.filter(pl.col("issue_year") == 2017)
    ks_max_diff_vs_scipy = 0.0
    for c in NUMERIC_MONITOR_COLS:
        cur_arr = check_2017[c].to_numpy().astype(np.float64)
        d_s, _ = ks_2samp_scratch(ref_num[c], cur_arr)
        d_sp = float(scipy_ks_2samp(ref_num[c][np.isfinite(ref_num[c])], cur_arr[np.isfinite(cur_arr)]).statistic)
        ks_max_diff_vs_scipy = max(ks_max_diff_vs_scipy, abs(d_s - d_sp))

    monthly_records: list[dict[str, Any]] = []
    ym_keys = (
        mon_df.select(["issue_year", "issue_month"])
        .unique()
        .sort(["issue_year", "issue_month"])
        .iter_rows(named=True)
    )
    for key in ym_keys:
        yr, mo = int(key["issue_year"]), int(key["issue_month"])
        sub = mon_df.filter((pl.col("issue_year") == yr) & (pl.col("issue_month") == mo))
        feat_psi: dict[str, float] = {}
        feat_ks: dict[str, float] = {}
        ks_alerts = 0
        for c in NUMERIC_MONITOR_COLS:
            arr = sub[c].to_numpy().astype(np.float64)
            feat_psi[c] = round(psi_numeric_scratch(ref_num[c], arr), 5)
            d_stat, p_val = ks_2samp_scratch(ref_num[c], arr)
            feat_ks[c] = round(d_stat, 5)
            if p_val < ks_alpha:
                ks_alerts += 1
        for c in CATEGORICAL_MONITOR_COLS:
            arr_c = sub[c].cast(pl.String).to_list()
            feat_psi[c] = round(psi_categorical_scratch(ref_cat[c], arr_c), 5)

        max_psi = max(feat_psi.values())
        max_feat = max(feat_psi, key=feat_psi.get)
        mean_psi = float(np.mean(list(feat_psi.values())))
        monthly_records.append(
            {
                "ym": f"{yr:04d}-{mo:02d}",
                "year": yr,
                "month": mo,
                "n": int(sub.height),
                "max_psi": round(max_psi, 5),
                "max_psi_feature": max_feat,
                "mean_psi": round(mean_psi, 5),
                "drift_flag": classify_psi(max_psi, warn_thr, alert_thr),
                "ks_numeric_alerts": ks_alerts,
                "feature_psi": feat_psi,
                "feature_ks": feat_ks,
            }
        )

    # Join Window 1 calibration score reference + Phase 5 conformal coverage across 2015-2017
    cal_preds = pl.read_parquet(PROJECT_ROOT / "data" / "processed" / "phase4_cal_preds.parquet")
    oot_preds = pl.read_parquet(PROJECT_ROOT / "data" / "processed" / "phase4_oot_preds.parquet")
    with (PROJECT_ROOT / "reports" / "metrics_phase_5.json").open("r", encoding="utf-8") as fh:
        p5 = json.load(fh)
    cov_by_ym = {r["ym"]: r for r in p5["monthly_coverage"]}

    # Compare each OOT month against its own deployed fold's calibration score reference
    # (avoiding model-retraining shift), while also recording fixed Window-1 baseline PSI.
    ref_fold1_raw = cal_preds.filter(pl.col("fold_id") == 1)["p_raw"].to_numpy()
    ref_by_fold_raw = {
        fid: cal_preds.filter(pl.col("fold_id") == fid)["p_raw"].to_numpy()
        for fid in (1, 2, 3)
    }
    ref_by_fold_va = {
        fid: cal_preds.filter(pl.col("fold_id") == fid)["p_venn_abers"].to_numpy()
        for fid in (1, 2, 3)
    }
    score_cov_rows: list[dict[str, Any]] = []
    oot_yms = (
        oot_preds.select(["fold_id", "issue_year", "issue_month"])
        .unique()
        .sort(["issue_year", "issue_month"])
        .iter_rows(named=True)
    )
    for key in oot_yms:
        fid = int(key["fold_id"])
        yr, mo = int(key["issue_year"]), int(key["issue_month"])
        ym = f"{yr:04d}-{mo:02d}"
        sub = oot_preds.filter((pl.col("issue_year") == yr) & (pl.col("issue_month") == mo))
        s_psi_raw = psi_numeric_scratch(ref_by_fold_raw[fid], sub["p_raw"].to_numpy())
        s_psi_va = psi_numeric_scratch(ref_by_fold_va[fid], sub["p_venn_abers"].to_numpy())
        s_psi_f1 = psi_numeric_scratch(ref_fold1_raw, sub["p_raw"].to_numpy())
        c_row = cov_by_ym[ym]
        score_cov_rows.append(
            {
                "ym": ym,
                "fold_id": fid,
                "year": yr,
                "score_psi_raw": round(s_psi_raw, 5),
                "score_psi_venn_abers": round(s_psi_va, 5),
                "score_psi_vs_fold1_raw": round(s_psi_f1, 5),
                "conformal_coverage_raw": c_row["raw_coverage"],
                "conformal_coverage_va": c_row["venn_abers_coverage"],
                "below_90_raw": c_row["below_target_raw"],
            }
        )

    # Window-level summary for README Table C (2015, 2016, 2017)
    window_summaries: list[dict[str, Any]] = []
    for fid, yr in ((1, 2015), (2, 2016), (3, 2017)):
        yr_feats = [r for r in monthly_records if r["year"] == yr]
        yr_scores = [r for r in score_cov_rows if r["year"] == yr]
        yr_sub_df = mon_df.filter(pl.col("issue_year") == yr)
        feat_psi_yr: dict[str, float] = {}
        for c in NUMERIC_MONITOR_COLS:
            feat_psi_yr[c] = round(
                psi_numeric_scratch(ref_num[c], yr_sub_df[c].to_numpy().astype(np.float64)), 5
            )
        for c in CATEGORICAL_MONITOR_COLS:
            feat_psi_yr[c] = round(
                psi_categorical_scratch(ref_cat[c], yr_sub_df[c].cast(pl.String).to_list()), 5
            )
        max_f = max(feat_psi_yr, key=feat_psi_yr.get)
        max_p = feat_psi_yr[max_f]
        # Exclude newly-introduced Joint App for core numeric/credit-risk PSI check too
        core_psi_yr = {k: v for k, v in feat_psi_yr.items() if k != "application_type"}
        max_core_f = max(core_psi_yr, key=core_psi_yr.get)
        max_core_p = core_psi_yr[max_core_f]
        mean_score_psi = float(np.mean([r["score_psi_raw"] for r in yr_scores]))

        window_summaries.append(
            {
                "fold_id": fid,
                "val_year": yr,
                "max_feature_psi": max_p,
                "max_feature_psi_name": max_f,
                "max_core_feature_psi": max_core_p,
                "max_core_feature_name": max_core_f,
                "mean_monthly_score_psi_raw": round(mean_score_psi, 5),
                "core_drift_flag": classify_psi(max_core_p, warn_thr, alert_thr),
                "overall_drift_flag": classify_psi(max_p, warn_thr, alert_thr),
                "score_drift_flag": classify_psi(mean_score_psi, warn_thr, alert_thr),
                "feature_psi_year": feat_psi_yr,
                "n_months_alert": sum(1 for r in yr_feats if r["drift_flag"] == "ALERT"),
            }
        )

    # Correlation between monthly score PSI and raw conformal coverage (2015-2017)
    score_arr = np.array([r["score_psi_raw"] for r in score_cov_rows])
    cov_arr = np.array([r["conformal_coverage_raw"] for r in score_cov_rows])
    corr_psi_cov = (
        round(float(np.corrcoef(score_arr, cov_arr)[0, 1]), 4)
        if np.std(score_arr) > 0 and np.std(cov_arr) > 0
        else 0.0
    )

    fig_path = PROJECT_ROOT / "figures" / "phase7_drift_dashboard.png"
    _plot_drift_dashboard(monthly_records, score_cov_rows, warn_thr, alert_thr, fig_path)

    metrics: dict[str, Any] = {
        "phase": 7,
        "seed": seed,
        "config_snapshot": cfg,
        "hardware": _collect_hardware_info(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": get_peak_rss_mb(),
        "peak_rss_limit_mb": 4096,
        "reference_baseline": {
            "years": "2012-2013",
            "rows": int(ref_df.height),
        },
        "ks_max_diff_vs_scipy": ks_max_diff_vs_scipy,
        "corr_score_psi_vs_conformal_coverage": corr_psi_cov,
        "window_summaries": window_summaries,
        "months_monitored": len(monthly_records),
        "monthly_feature_drift": monthly_records,
        "monthly_score_vs_coverage": score_cov_rows,
        "figure_path": str(fig_path.relative_to(PROJECT_ROOT)),
    }

    reports_path = PROJECT_ROOT / "reports" / "metrics_phase_7.json"
    with reports_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    return metrics


def main() -> None:
    metrics = run_phase7()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
