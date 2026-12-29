"""Phase 5: From-scratch split conformal prediction verified against MAPIE."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import mapie
import matplotlib
import numpy as np
import polars as pl
import yaml
from mapie.classification import SplitConformalClassifier
from mapie.metrics.classification import classification_coverage_score

from src.pipeline.calibration import split_train_cal_by_month
from src.pipeline.ingest import _collect_hardware_info
from src.pipeline.schema import CONFIG_PATH, PROJECT_ROOT, get_feature_matrix, get_peak_rss_mb
from src.pipeline.splits import FoldPreprocessor, PurgedRollingOriginSplitter

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class SplitConformalBinaryClassifier:
    """From-scratch LAC split conformal wrapper for binary probability predictors."""

    def __init__(self, alpha: float = 0.10) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie strictly in (0, 1).")
        self.alpha = float(alpha)
        self.q_hat_: float | None = None
        self.n_cal_: int = 0
        self.quantile_level_: float | None = None

    @staticmethod
    def _nonconformity_scores(p_pos: np.ndarray, y: np.ndarray) -> np.ndarray:
        p_arr = np.asarray(p_pos, dtype=np.float64)
        yt_f = np.asarray(y, dtype=np.float64)
        if p_arr.ndim != 1 or yt_f.ndim != 1 or p_arr.size == 0 or p_arr.shape != yt_f.shape:
            raise ValueError("p_pos and y must be non-empty 1D arrays of identical shape.")
        if not np.all(np.isfinite(p_arr)) or not np.all(np.isfinite(yt_f)):
            raise ValueError("p_pos and y must contain only finite values.")
        if not np.all((yt_f == 0.0) | (yt_f == 1.0)):
            raise ValueError("y must contain only binary values 0 and 1.")
        p = np.clip(p_arr, 0.0, 1.0)
        yt = yt_f.astype(np.int64)
        p_true = np.where(yt == 1, p, 1.0 - p)
        return 1.0 - p_true

    def fit_calibration(
        self, p_pos_cal: np.ndarray, y_cal: np.ndarray
    ) -> "SplitConformalBinaryClassifier":
        scores = self._nonconformity_scores(p_pos_cal, y_cal)
        n = int(scores.size)
        # Exact finite-sample split conformal quantile: k = ceil((n + 1) * (1 - alpha)).
        # If k > n (small sample), return +inf to preserve the >= 1 - alpha guarantee.
        k = math.ceil((n + 1) * (1.0 - self.alpha))
        if k > n:
            self.q_hat_ = float("inf")
            self.quantile_level_ = 1.0
        else:
            sorted_scores = np.sort(scores)
            self.q_hat_ = float(sorted_scores[k - 1])
            self.quantile_level_ = float(k) / float(n)
        self.n_cal_ = n
        return self

    def predict_set(self, p_pos: np.ndarray) -> np.ndarray:
        if self.q_hat_ is None:
            raise RuntimeError("Call fit_calibration before predict_set.")
        p_arr = np.asarray(p_pos, dtype=np.float64)
        if p_arr.ndim != 1 or p_arr.size == 0 or not np.all(np.isfinite(p_arr)):
            raise ValueError("p_pos must be a non-empty 1D array of finite values.")
        p = np.clip(p_arr, 0.0, 1.0)
        s0 = p  # 1 - (1 - p)
        s1 = 1.0 - p
        sets = np.column_stack([s0 <= self.q_hat_, s1 <= self.q_hat_])
        return sets.astype(bool)


def evaluate_conformal_sets(y_true: np.ndarray, pred_sets: np.ndarray) -> dict[str, float]:
    yt_f = np.asarray(y_true, dtype=np.float64)
    ps = np.asarray(pred_sets, dtype=bool)
    if yt_f.ndim != 1 or yt_f.size == 0 or not np.all(np.isfinite(yt_f)):
        raise ValueError("y_true must be a non-empty 1D array of finite binary labels.")
    if not np.all((yt_f == 0.0) | (yt_f == 1.0)):
        raise ValueError("y_true must contain only binary values 0 and 1.")
    yt = yt_f.astype(np.int64)
    if ps.shape != (yt.size, 2):
        raise ValueError("pred_sets must have shape (len(y_true), 2).")

    covered = ps[np.arange(yt.size), yt]
    set_sizes = ps.sum(axis=1)
    mask0 = yt == 0
    mask1 = yt == 1
    cov0 = float(np.mean(covered[mask0])) if np.any(mask0) else 0.0
    cov1 = float(np.mean(covered[mask1])) if np.any(mask1) else 0.0
    return {
        "n_eval": int(yt.size),
        "coverage": round(float(np.mean(covered)), 6),
        "avg_set_size": round(float(np.mean(set_sizes)), 6),
        "singleton_rate": round(float(np.mean(set_sizes == 1)), 6),
        "ambiguous_rate": round(float(np.mean(set_sizes == 2)), 6),
        "empty_rate": round(float(np.mean(set_sizes == 0)), 6),
        "coverage_class_0": round(cov0, 6),
        "coverage_class_1": round(cov1, 6),
        "base_rate": round(float(np.mean(yt)), 4),
    }


def _verify_mapie_parity(
    df_term: pl.DataFrame, alpha: float, seed: int
) -> dict[str, Any]:
    """Compare scratch SplitConformalBinaryClassifier vs MAPIE SplitConformalClassifier on Fold 1."""
    splitter = PurgedRollingOriginSplitter(embargo_months=12, n_windows=1)
    sf = splitter.split(df_term["issue_date"])[0]
    prop_idx, cal_idx = split_train_cal_by_month(df_term["issue_date"], sf.train_idx, target_train_frac=0.75)
    val_idx = sf.val_idx

    X_all = get_feature_matrix(df_term)
    y_all = df_term["default_flag"].to_numpy().astype(np.int64)
    prep = FoldPreprocessor()
    X_prop = prep.fit_transform(X_all[prop_idx])
    X_cal = prep.transform(X_all[cal_idx])
    X_val = prep.transform(X_all[val_idx])
    y_prop, y_cal, y_val = y_all[prop_idx], y_all[cal_idx], y_all[val_idx]

    clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        random_state=seed,
        n_jobs=6,
        verbose=-1,
    )
    clf.fit(X_prop, y_prop, categorical_feature=prep.categorical_indices)

    # Scratch
    p_cal = clf.predict_proba(X_cal)[:, 1]
    p_val = clf.predict_proba(X_val)[:, 1]
    scratch = SplitConformalBinaryClassifier(alpha=alpha).fit_calibration(p_cal, y_cal)
    ps_scratch = scratch.predict_set(p_val)
    cov_scratch = float(np.mean(ps_scratch[np.arange(y_val.size), y_val]))

    # MAPIE reference
    scc = SplitConformalClassifier(
        estimator=clf,
        confidence_level=1.0 - alpha,
        conformity_score="lac",
        prefit=True,
    )
    scc.conformalize(X_cal, y_cal)
    _, ps_mapie_3d = scc.predict_set(X_val)
    ps_mapie = ps_mapie_3d[:, :, 0].astype(bool)
    cov_mapie = float(classification_coverage_score(y_val, ps_mapie_3d)[0])

    element_agree = float(np.mean(ps_scratch == ps_mapie))
    exact_row_agree = float(np.mean(np.all(ps_scratch == ps_mapie, axis=1)))
    return {
        "n_cal": int(y_cal.size),
        "n_val": int(y_val.size),
        "scratch_q_hat": round(float(scratch.q_hat_), 6),
        "scratch_coverage": round(cov_scratch, 6),
        "mapie_coverage": round(cov_mapie, 6),
        "coverage_abs_diff": round(abs(cov_scratch - cov_mapie), 6),
        "elementwise_agreement": round(element_agree, 6),
        "set_exact_match_rate": round(exact_row_agree, 6),
    }


def _plot_conformal_coverage(
    monthly_rows: list[dict[str, Any]], target_cov: float, out_path: Path
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    months = [r["ym"] for r in monthly_rows]
    xs = np.arange(len(months))
    cov_raw = [r["raw_coverage"] for r in monthly_rows]
    cov_va = [r["venn_abers_coverage"] for r in monthly_rows]
    cov_c1 = [r["raw_coverage_class_1"] for r in monthly_rows]
    base_rates = [r["base_rate"] for r in monthly_rows]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.0, 7.2), sharex=True)
    fig.suptitle(
        "Phase 5: Split Conformal Coverage Under Temporal Shift (Target = 90%)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    ax1.axhline(target_cov, color="#c0392b", linestyle="--", linewidth=1.4, label="Target 90% floor")
    ax1.plot(xs, cov_raw, color="#1f6f8b", linewidth=2.0, marker="o", markersize=3.5, label="Marginal coverage (Raw LGBM)")
    ax1.plot(xs, cov_va, color="#2a9d8f", linewidth=1.8, marker="s", markersize=3.0, linestyle="-.", label="Marginal coverage (Venn-ABERS)")
    ax1.plot(xs, cov_c1, color="#d97706", linewidth=1.4, alpha=0.85, label="Conditional coverage (Defaults, y=1)")
    ax1.fill_between(
        xs,
        cov_raw,
        target_cov,
        where=np.array(cov_raw) < target_cov,
        color="#c0392b",
        alpha=0.14,
        label="Below-target shortfall",
    )
    ax1.set_ylabel("Empirical coverage")
    ax1.set_ylim(0.25, 1.03)
    ax1.grid(alpha=0.3, linestyle="--")
    ax1.legend(fontsize=8.5, loc="center left", ncol=2)

    ax2.bar(xs, base_rates, color="#64748b", alpha=0.75, width=0.75, label="Monthly realized default rate")
    ax2.set_ylabel("Default rate")
    ax2.set_xlabel("Origination cohort month")
    ax2.set_xticks(xs[::3])
    ax2.set_xticklabels([months[i] for i in range(0, len(months), 3)], rotation=35, ha="right")
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    ax2.legend(fontsize=8.5, loc="upper left")

    for boundary in (11.5, 23.5):
        ax1.axvline(boundary, color="#475569", linestyle=":", linewidth=1.1)
        ax2.axvline(boundary, color="#475569", linestyle=":", linewidth=1.1)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_phase5(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)

    target_cov = float(cfg["conformal"]["target_coverage"])
    alpha = 1.0 - target_cov

    cal_df = pl.read_parquet(PROJECT_ROOT / "data" / "processed" / "phase4_cal_preds.parquet")
    oot_df = pl.read_parquet(PROJECT_ROOT / "data" / "processed" / "phase4_oot_preds.parquet")

    df_term = (
        pl.read_parquet(PROJECT_ROOT / cfg["data"]["processed_path"])
        .filter(pl.col("default_flag").is_not_null() & (pl.col("issue_year") <= 2017))
        .sort(["issue_date", "id"])
    )
    mapie_parity = _verify_mapie_parity(df_term, alpha=alpha, seed=seed)

    # 1. Exchangeable control: random 50/50 split within each calibration fold
    rng = np.random.default_rng(seed)
    exchangeable_control: list[dict[str, Any]] = []
    window_results: list[dict[str, Any]] = []
    monthly_raw_records: list[pl.DataFrame] = []

    for fold_id in (1, 2, 3):
        c_sub = cal_df.filter(pl.col("fold_id") == fold_id)
        o_sub = oot_df.filter(pl.col("fold_id") == fold_id)
        val_year = int(o_sub["issue_year"][0])

        perm = rng.permutation(c_sub.height)
        half = c_sub.height // 2
        idx_a, idx_b = perm[:half], perm[half:]
        ctrl_sc = SplitConformalBinaryClassifier(alpha=alpha).fit_calibration(
            c_sub["p_raw"].to_numpy()[idx_a], c_sub["y_true"].to_numpy()[idx_a]
        )
        ctrl_sets = ctrl_sc.predict_set(c_sub["p_raw"].to_numpy()[idx_b])
        ctrl_eval = evaluate_conformal_sets(c_sub["y_true"].to_numpy()[idx_b], ctrl_sets)
        ctrl_eval["fold_id"] = fold_id
        ctrl_eval["q_hat"] = round(float(ctrl_sc.q_hat_), 6)
        exchangeable_control.append(ctrl_eval)

        by_method: dict[str, Any] = {}
        pred_set_cols: dict[str, np.ndarray] = {}
        # Use strictly out-of-fold calibrated scores inside cal_idx for Platt and Venn-ABERS
        # to eliminate in-sample calibration reuse bias when fitting conformal q_hat.
        for key, cal_col, oot_col in (
            ("raw", "p_raw", "p_raw"),
            ("platt", "p_platt_oof", "p_platt"),
            ("venn_abers", "p_venn_abers_oof", "p_venn_abers"),
        ):
            sc = SplitConformalBinaryClassifier(alpha=alpha).fit_calibration(
                c_sub[cal_col].to_numpy(), c_sub["y_true"].to_numpy()
            )
            ps = sc.predict_set(o_sub[oot_col].to_numpy())
            res = evaluate_conformal_sets(o_sub["y_true"].to_numpy(), ps)
            res["q_hat"] = round(float(sc.q_hat_), 6)
            res["below_target"] = bool(res["coverage"] < target_cov)
            by_method[key] = res
            pred_set_cols[key] = ps

        window_results.append(
            {
                "fold_id": fold_id,
                "val_year": val_year,
                "n_cal": int(c_sub.height),
                "n_oot": int(o_sub.height),
                "methods": by_method,
            }
        )

        y_o = o_sub["y_true"].to_numpy().astype(np.int64)
        idx_o = np.arange(y_o.size)
        monthly_raw_records.append(
            pl.DataFrame(
                {
                    "issue_year": o_sub["issue_year"],
                    "issue_month": o_sub["issue_month"],
                    "y_true": y_o.astype(np.int8),
                    "cov_raw": pred_set_cols["raw"][idx_o, y_o].astype(np.int8),
                    "size_raw": pred_set_cols["raw"].sum(axis=1).astype(np.int8),
                    "cov_va": pred_set_cols["venn_abers"][idx_o, y_o].astype(np.int8),
                    "size_va": pred_set_cols["venn_abers"].sum(axis=1).astype(np.int8),
                }
            )
        )

    monthly_df = pl.concat(monthly_raw_records, how="vertical")
    monthly_grouped = (
        monthly_df.group_by(["issue_year", "issue_month"])
        .agg(
            [
                pl.len().alias("n"),
                pl.col("y_true").mean().alias("base_rate"),
                pl.col("cov_raw").mean().alias("raw_coverage"),
                pl.col("size_raw").mean().alias("raw_avg_set_size"),
                pl.col("cov_va").mean().alias("venn_abers_coverage"),
                pl.col("size_va").mean().alias("va_avg_set_size"),
                pl.col("cov_raw").filter(pl.col("y_true") == 1).mean().alias("raw_coverage_class_1"),
                pl.col("cov_raw").filter(pl.col("y_true") == 0).mean().alias("raw_coverage_class_0"),
            ]
        )
        .sort(["issue_year", "issue_month"])
    )

    monthly_rows: list[dict[str, Any]] = []
    months_below_raw: list[str] = []
    months_below_va: list[str] = []
    for r in monthly_grouped.iter_rows(named=True):
        ym = f"{int(r['issue_year']):04d}-{int(r['issue_month']):02d}"
        rc = round(float(r["raw_coverage"]), 6)
        vc = round(float(r["venn_abers_coverage"]), 6)
        if rc < target_cov:
            months_below_raw.append(ym)
        if vc < target_cov:
            months_below_va.append(ym)
        monthly_rows.append(
            {
                "ym": ym,
                "n": int(r["n"]),
                "base_rate": round(float(r["base_rate"]), 4),
                "raw_coverage": rc,
                "raw_avg_set_size": round(float(r["raw_avg_set_size"]), 4),
                "venn_abers_coverage": vc,
                "va_avg_set_size": round(float(r["va_avg_set_size"]), 4),
                "raw_coverage_class_0": round(float(r["raw_coverage_class_0"] or 0.0), 4),
                "raw_coverage_class_1": round(float(r["raw_coverage_class_1"] or 0.0), 4),
                "below_target_raw": bool(rc < target_cov),
            }
        )

    fig_path = PROJECT_ROOT / "figures" / "phase5_conformal_coverage.png"
    _plot_conformal_coverage(monthly_rows, target_cov, fig_path)

    hw = _collect_hardware_info()
    hw["mapie_version"] = mapie.__version__
    hw["lightgbm_version"] = lgb.__version__

    metrics: dict[str, Any] = {
        "phase": 5,
        "seed": seed,
        "config_snapshot": cfg,
        "hardware": hw,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": get_peak_rss_mb(),
        "peak_rss_limit_mb": 4096,
        "target_coverage": target_cov,
        "alpha": round(alpha, 4),
        "mapie_parity": mapie_parity,
        "exchangeable_control": exchangeable_control,
        "windows": window_results,
        "months_total": len(monthly_rows),
        "months_below_target_raw": months_below_raw,
        "months_below_target_venn_abers": months_below_va,
        "monthly_coverage": monthly_rows,
        "figure_path": str(fig_path.relative_to(PROJECT_ROOT)),
    }

    reports_path = PROJECT_ROOT / "reports" / "metrics_phase_5.json"
    with reports_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    return metrics


def main() -> None:
    metrics = run_phase5()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
