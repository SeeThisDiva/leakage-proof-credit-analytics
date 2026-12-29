"""Phase 4: Out-of-time probability calibration audit (Raw, Platt, Isotonic, Venn-ABERS)."""

from __future__ import annotations

import json
import random
import time
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import mapie
import matplotlib
import numpy as np
import polars as pl
import yaml
from mapie.calibration import VennAbers
from mapie.metrics.calibration import expected_calibration_error as mapie_ece
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold

from src.pipeline.ingest import _collect_hardware_info
from src.pipeline.metrics import (
    brier_score_scratch,
    expected_calibration_error_scratch,
    roc_auc_scratch,
)
from src.pipeline.schema import CONFIG_PATH, PROJECT_ROOT, get_feature_matrix, get_peak_rss_mb
from src.pipeline.splits import FoldPreprocessor, PurgedRollingOriginSplitter

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EPS = 1e-6


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, EPS, 1.0 - EPS)
    return np.log(p_clip / (1.0 - p_clip))


class PlattScalerScratch:
    """From-scratch logistic (Platt) recalibrator in logit-probability space."""

    def __init__(self) -> None:
        self.coef_: float = 1.0
        self.intercept_: float = 0.0
        self._fitted: bool = False

    def fit(self, p_cal: np.ndarray, y_cal: np.ndarray) -> "PlattScalerScratch":
        p_arr = np.asarray(p_cal, dtype=np.float64)
        y = np.asarray(y_cal, dtype=np.float64)
        if p_arr.ndim != 1 or y.ndim != 1 or p_arr.size == 0 or p_arr.shape != y.shape:
            raise ValueError("p_cal and y_cal must be non-empty 1D arrays of identical shape.")
        if not np.all(np.isfinite(p_arr)) or not np.all(np.isfinite(y)):
            raise ValueError("p_cal and y_cal must contain only finite values.")
        if not np.all((y == 0.0) | (y == 1.0)):
            raise ValueError("y_cal must contain only binary values 0 and 1.")
        if int(np.sum(y == 1.0)) == 0 or int(np.sum(y == 0.0)) == 0:
            raise ValueError("y_cal must contain both binary classes 0 and 1.")

        x = _logit(p_arr)

        def _nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            a, b = params[0], params[1]
            z = a * x + b
            q = _sigmoid(z)
            # Numerically stable binary cross-entropy
            loss = float(np.mean(np.logaddexp(0.0, z) - y * z))
            diff = q - y
            grad_a = float(np.mean(diff * x))
            grad_b = float(np.mean(diff))
            return loss, np.array([grad_a, grad_b], dtype=np.float64)

        res = minimize(
            _nll_and_grad,
            x0=np.array([1.0, 0.0]),
            jac=True,
            method="BFGS",
            options={"gtol": 1e-10},
        )
        self.coef_ = float(res.x[0])
        self.intercept_ = float(res.x[1])
        self._fitted = True
        return self

    def predict_proba(self, p: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("PlattScalerScratch must be fit before calling predict_proba.")
        p_arr = np.asarray(p, dtype=np.float64)
        if p_arr.ndim != 1 or p_arr.size == 0 or not np.all(np.isfinite(p_arr)):
            raise ValueError("p must be a non-empty 1D array of finite values.")
        z = self.coef_ * _logit(p_arr) + self.intercept_
        return np.clip(_sigmoid(z), 0.0, 1.0)


def log_loss_scratch(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p_raw = np.asarray(y_prob, dtype=np.float64)
    if y.ndim != 1 or p_raw.ndim != 1 or y.size == 0 or y.shape != p_raw.shape:
        raise ValueError("y_true and y_prob must be non-empty 1D arrays of identical shape.")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(p_raw)):
        raise ValueError("y_true and y_prob must contain only finite values.")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("y_true must contain only binary values 0 and 1.")
    p = np.clip(p_raw, EPS, 1.0 - EPS)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def split_train_cal_by_month(
    dates_all: pl.Series, train_idx: np.ndarray, target_train_frac: float = 0.75
) -> tuple[np.ndarray, np.ndarray]:
    """Chronologically split train_idx into proper-train and calibration on a strict month boundary."""
    if train_idx.size < 2:
        raise ValueError("train_idx must contain at least 2 rows.")
    sub_dates = dates_all[train_idx]
    ym = (
        sub_dates.dt.year().to_numpy().astype(np.int64) * 12
        + (sub_dates.dt.month().to_numpy().astype(np.int64) - 1)
    )
    unique_ym = np.sort(np.unique(ym))
    if unique_ym.size < 2:
        raise ValueError("Need at least 2 distinct months to split proper_train and cal cleanly.")

    target_n = int(round(train_idx.size * target_train_frac))
    counts = np.array([int(np.sum(ym == m)) for m in unique_ym], dtype=np.int64)
    cum = np.cumsum(counts)
    # Exclude the last month so calibration is always non-empty; choose closest boundary to target_n.
    best_k = int(np.argmin(np.abs(cum[:-1] - target_n)))
    cutoff_ym = int(unique_ym[best_k])
    prop_idx = train_idx[ym <= cutoff_ym]
    cal_idx = train_idx[ym > cutoff_ym]
    if prop_idx.size == 0 or cal_idx.size == 0:
        raise ValueError("Empty proper_train or cal split.")
    return prop_idx, cal_idx


def _evaluate_calibrator(y_true: np.ndarray, p_pred: np.ndarray) -> dict[str, float]:
    p_clip = np.clip(np.asarray(p_pred, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y_true, dtype=np.int64)
    return {
        "ece": round(expected_calibration_error_scratch(y, p_clip, n_bins=15), 6),
        "brier": round(brier_score_scratch(y, p_clip), 6),
        "log_loss": round(log_loss_scratch(y, p_clip), 6),
        "roc_auc": round(roc_auc_scratch(y, p_clip), 6),
        "mean_pred": round(float(np.mean(p_clip)), 6),
        "base_rate": round(float(np.mean(y)), 6),
        "bias": round(float(np.mean(p_clip) - np.mean(y)), 6),
    }


def _reliability_bins(
    y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 12
) -> tuple[np.ndarray, np.ndarray]:
    edges = np.linspace(0.0, 0.70, n_bins + 1)
    p = np.clip(p_pred, 0.0, 0.70)
    bin_ids = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    xs, ys = [], []
    for b in range(n_bins):
        mask = bin_ids == b
        if int(np.sum(mask)) >= 30:
            xs.append(float(np.mean(p_pred[mask])))
            ys.append(float(np.mean(y_true[mask])))
    return np.array(xs), np.array(ys)


def _plot_reliability_diagrams(oot_df: pl.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    fig.suptitle(
        "Phase 4: Out-of-Time Reliability Diagrams (Embargo = 12m, Calibrated on Past Fold Only)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    styles = [
        ("p_raw", "Raw LGBM", "#64748b", "--", "o"),
        ("p_platt", "Platt (scratch)", "#1f6f8b", "-", "s"),
        ("p_isotonic", "Isotonic", "#c0392b", "-", "^"),
        ("p_venn_abers", "Venn-ABERS (MAPIE)", "#2a9d8f", "-", "D"),
    ]

    for idx, fold_id in enumerate((1, 2, 3)):
        ax = axes[idx]
        sub = oot_df.filter(pl.col("fold_id") == fold_id)
        yr = int(sub["issue_year"][0])
        y = sub["y_true"].to_numpy()
        ax.plot([0, 0.70], [0, 0.70], linestyle=":", color="#1e293b", linewidth=1.2, label="Perfect")
        for col, label, color, ls, marker in styles:
            p = sub[col].to_numpy()
            xs, ys = _reliability_bins(y, p, n_bins=12)
            ece = expected_calibration_error_scratch(y, p, n_bins=15)
            ax.plot(
                xs,
                ys,
                linestyle=ls,
                marker=marker,
                markersize=4.5,
                linewidth=1.8,
                color=color,
                label=f"{label} (ECE={ece:.4f})",
            )
        ax.set_title(f"Window {fold_id}: {yr} OOT (base={np.mean(y):.1%})", fontsize=10.5)
        ax.set_xlabel("Mean predicted PD")
        ax.set_ylabel("Observed default rate")
        ax.set_xlim(0.0, 0.68)
        ax.set_ylim(0.0, 0.68)
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(fontsize=7.6, loc="upper left")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_phase4(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)

    df_term = (
        pl.read_parquet(PROJECT_ROOT / cfg["data"]["processed_path"])
        .filter(pl.col("default_flag").is_not_null() & (pl.col("issue_year") <= 2017))
        .sort(["issue_date", "id"])
    )
    X_all = get_feature_matrix(df_term)
    y_all = df_term["default_flag"].to_numpy().astype(np.int64)
    amt_all = df_term["loan_amnt"].to_numpy().astype(np.float64)
    dates_all = df_term["issue_date"]

    splitter = PurgedRollingOriginSplitter(
        embargo_months=int(cfg["splits"]["embargo_months"]),
        n_windows=int(cfg["splits"]["rolling_windows"]),
        val_window_months=12,
        min_train_months=24,
        step_months=12,
    )
    folds = splitter.split(dates_all)

    oot_parts: list[pl.DataFrame] = []
    cal_parts: list[pl.DataFrame] = []
    window_results: list[dict[str, Any]] = []
    platt_max_diff = 0.0
    brier_max_diff = 0.0
    ll_max_diff = 0.0

    for sf in folds:
        # Strict month-boundary chronological split inside training window:
        # ~75% proper train, ~25% calibration with ZERO shared boundary month.
        prop_idx, cal_idx = split_train_cal_by_month(dates_all, sf.train_idx, target_train_frac=0.75)
        val_idx = sf.val_idx

        max_prop_date = dates_all[prop_idx].max()
        min_cal_date = dates_all[cal_idx].min()
        max_cal_date = dates_all[cal_idx].max()
        assert max_prop_date < min_cal_date, f"Shared boundary month: {max_prop_date} vs {min_cal_date}"
        assert max_cal_date < sf.val_start

        prep = FoldPreprocessor()
        X_prop = prep.fit_transform(X_all[prop_idx])
        X_cal = prep.transform(X_all[cal_idx])
        X_val = prep.transform(X_all[val_idx])
        y_prop, y_cal, y_val = y_all[prop_idx], y_all[cal_idx], y_all[val_idx]

        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=6,
            verbose=-1,
        )
        model.fit(X_prop, y_prop, categorical_feature=prep.categorical_indices)
        p_cal_raw = model.predict_proba(X_cal)[:, 1]
        p_val_raw = model.predict_proba(X_val)[:, 1]

        # 1. Platt (from scratch vs sklearn LogisticRegression)
        platt = PlattScalerScratch().fit(p_cal_raw, y_cal)
        p_cal_platt = platt.predict_proba(p_cal_raw)
        p_val_platt = platt.predict_proba(p_val_raw)

        lr_ref = LogisticRegression(alpha=1e-9, solver="lbfgs", tol=1e-10, max_iter=1000)
        lr_ref.fit(_logit(p_cal_raw).reshape(-1, 1), y_cal)
        p_val_platt_sk = lr_ref.predict_proba(_logit(p_val_raw).reshape(-1, 1))[:, 1]
        platt_max_diff = max(platt_max_diff, float(np.max(np.abs(p_val_platt - p_val_platt_sk))))

        # 2. Isotonic regression
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(p_cal_raw, y_cal)
        p_cal_iso = np.clip(iso.predict(p_cal_raw), 0.0, 1.0)
        p_val_iso = np.clip(iso.predict(p_val_raw), 0.0, 1.0)

        # 3. Venn-ABERS (MAPIE reference)
        p_cal_2 = np.column_stack([1.0 - p_cal_raw, p_cal_raw])
        p_val_2 = np.column_stack([1.0 - p_val_raw, p_val_raw])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            va = VennAbers()
            va.fit(p_cal_2, y_cal, precision=4)
            p_cal_prime, _ = va.predict_proba(p_cal_2)
            p_val_prime, p_val_p0p1 = va.predict_proba(p_val_2)

        p_cal_va = np.clip(p_cal_prime[:, 1], 0.0, 1.0)
        p_val_va = np.clip(p_val_prime[:, 1], 0.0, 1.0)
        va_p0 = np.clip(np.minimum(p_val_p0p1[:, 0], p_val_p0p1[:, 1]), 0.0, 1.0)
        va_p1 = np.clip(np.maximum(p_val_p0p1[:, 0], p_val_p0p1[:, 1]), 0.0, 1.0)
        va_mean_width = float(np.mean(va_p1 - va_p0))

        # 4. Out-of-fold calibrated scores strictly inside cal_idx (5-fold StratifiedKFold)
        # so downstream Phase 5 (conformal) and Phase 6 (threshold grid) have ZERO in-sample bias.
        p_cal_platt_oof = np.empty_like(p_cal_raw, dtype=np.float64)
        p_cal_iso_oof = np.empty_like(p_cal_raw, dtype=np.float64)
        p_cal_va_oof = np.empty_like(p_cal_raw, dtype=np.float64)
        skf_cal = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr_c, ev_c in skf_cal.split(p_cal_raw, y_cal):
            pl_k = PlattScalerScratch().fit(p_cal_raw[tr_c], y_cal[tr_c])
            p_cal_platt_oof[ev_c] = pl_k.predict_proba(p_cal_raw[ev_c])

            iso_k = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso_k.fit(p_cal_raw[tr_c], y_cal[tr_c])
            p_cal_iso_oof[ev_c] = np.clip(iso_k.predict(p_cal_raw[ev_c]), 0.0, 1.0)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                va_k = VennAbers()
                va_k.fit(np.column_stack([1.0 - p_cal_raw[tr_c], p_cal_raw[tr_c]]), y_cal[tr_c], precision=4)
                p_ev_prime, _ = va_k.predict_proba(
                    np.column_stack([1.0 - p_cal_raw[ev_c], p_cal_raw[ev_c]])
                )
            p_cal_va_oof[ev_c] = np.clip(p_ev_prime[:, 1], 0.0, 1.0)

        # Check sklearn parity on Brier / log_loss
        brier_max_diff = max(
            brier_max_diff,
            abs(brier_score_scratch(y_val, p_val_raw) - float(brier_score_loss(y_val, p_val_raw))),
        )
        ll_max_diff = max(
            ll_max_diff,
            abs(log_loss_scratch(y_val, p_val_raw) - float(log_loss(y_val, np.clip(p_val_raw, EPS, 1 - EPS)))),
        )

        # Optional reference check vs MAPIE ECE (note: MAPIE uses quantile/uniform bin conventions)
        mapie_raw_ece = float(mapie_ece(y_val, p_val_raw, num_bins=15, split_strategy="uniform"))
        scratch_raw_ece = expected_calibration_error_scratch(y_val, p_val_raw, n_bins=15)

        cal_methods_oot = {
            "raw": _evaluate_calibrator(y_val, p_val_raw),
            "platt": _evaluate_calibrator(y_val, p_val_platt),
            "isotonic": _evaluate_calibrator(y_val, p_val_iso),
            "venn_abers": _evaluate_calibrator(y_val, p_val_va),
        }
        cal_methods_in_cal = {
            "raw": _evaluate_calibrator(y_cal, p_cal_raw),
            "platt": _evaluate_calibrator(y_cal, p_cal_platt),
            "isotonic": _evaluate_calibrator(y_cal, p_cal_iso),
            "venn_abers": _evaluate_calibrator(y_cal, p_cal_va),
        }

        window_results.append(
            {
                "fold_id": sf.fold_id,
                "proper_train_range": f"{dates_all[prop_idx].min()}..{max_prop_date}",
                "cal_range": f"{min_cal_date}..{max_cal_date}",
                "embargo_range": f"{sf.embargo_start}..{sf.embargo_end}",
                "val_range": f"{sf.val_start}..{sf.val_end}",
                "val_year": int(sf.val_start.year),
                "n_proper_train": int(prop_idx.size),
                "n_cal": int(cal_idx.size),
                "n_val": int(val_idx.size),
                "proper_train_base_rate": round(float(np.mean(y_prop)), 4),
                "cal_base_rate": round(float(np.mean(y_cal)), 4),
                "val_base_rate": round(float(np.mean(y_val)), 4),
                "base_rate_shift_cal_to_val": round(float(np.mean(y_val) - np.mean(y_cal)), 4),
                "va_mean_interval_width": round(va_mean_width, 6),
                "mapie_uniform_ece_raw": round(mapie_raw_ece, 6),
                "scratch_uniform_ece_raw": round(scratch_raw_ece, 6),
                "ece_diff_vs_mapie": round(abs(scratch_raw_ece - mapie_raw_ece), 6),
                "in_cal": cal_methods_in_cal,
                "oot": cal_methods_oot,
            }
        )

        oot_parts.append(
            pl.DataFrame(
                {
                    "fold_id": np.full(val_idx.size, sf.fold_id, dtype=np.int16),
                    "id": df_term["id"][val_idx],
                    "issue_date": dates_all[val_idx],
                    "issue_year": df_term["issue_year"][val_idx],
                    "issue_month": df_term["issue_month"][val_idx],
                    "loan_amnt": amt_all[val_idx].astype(np.float32),
                    "y_true": y_val.astype(np.int8),
                    "p_raw": p_val_raw.astype(np.float32),
                    "p_platt": p_val_platt.astype(np.float32),
                    "p_isotonic": p_val_iso.astype(np.float32),
                    "p_venn_abers": p_val_va.astype(np.float32),
                    "va_p0": va_p0.astype(np.float32),
                    "va_p1": va_p1.astype(np.float32),
                }
            )
        )
        cal_parts.append(
            pl.DataFrame(
                {
                    "fold_id": np.full(cal_idx.size, sf.fold_id, dtype=np.int16),
                    "id": df_term["id"][cal_idx],
                    "issue_date": dates_all[cal_idx],
                    "issue_year": df_term["issue_year"][cal_idx],
                    "loan_amnt": amt_all[cal_idx].astype(np.float32),
                    "y_true": y_cal.astype(np.int8),
                    "p_raw": p_cal_raw.astype(np.float32),
                    "p_platt": p_cal_platt.astype(np.float32),
                    "p_isotonic": p_cal_iso.astype(np.float32),
                    "p_venn_abers": p_cal_va.astype(np.float32),
                    "p_platt_oof": p_cal_platt_oof.astype(np.float32),
                    "p_isotonic_oof": p_cal_iso_oof.astype(np.float32),
                    "p_venn_abers_oof": p_cal_va_oof.astype(np.float32),
                }
            )
        )

    oot_df = pl.concat(oot_parts, how="vertical")
    cal_df = pl.concat(cal_parts, how="vertical")
    oot_cache = PROJECT_ROOT / "data" / "processed" / "phase4_oot_preds.parquet"
    cal_cache = PROJECT_ROOT / "data" / "processed" / "phase4_cal_preds.parquet"
    oot_df.write_parquet(oot_cache, compression="zstd")
    cal_df.write_parquet(cal_cache, compression="zstd")

    y_pool = oot_df["y_true"].to_numpy()
    pooled_oot = {
        "raw": _evaluate_calibrator(y_pool, oot_df["p_raw"].to_numpy()),
        "platt": _evaluate_calibrator(y_pool, oot_df["p_platt"].to_numpy()),
        "isotonic": _evaluate_calibrator(y_pool, oot_df["p_isotonic"].to_numpy()),
        "venn_abers": _evaluate_calibrator(y_pool, oot_df["p_venn_abers"].to_numpy()),
    }

    fig_path = PROJECT_ROOT / "figures" / "phase4_reliability_diagrams.png"
    _plot_reliability_diagrams(oot_df, fig_path)

    hw = _collect_hardware_info()
    hw["lightgbm_version"] = lgb.__version__
    hw["mapie_version"] = mapie.__version__

    metrics: dict[str, Any] = {
        "phase": 4,
        "seed": seed,
        "config_snapshot": cfg,
        "hardware": hw,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": get_peak_rss_mb(),
        "peak_rss_limit_mb": 4096,
        "parity_checks": {
            "platt_vs_sklearn_max_abs_diff": platt_max_diff,
            "brier_vs_sklearn_max_abs_diff": brier_max_diff,
            "log_loss_vs_sklearn_max_abs_diff": ll_max_diff,
        },
        "pooled_oot": pooled_oot,
        "windows": window_results,
        "caches": {
            "oot_preds": str(oot_cache.relative_to(PROJECT_ROOT)),
            "cal_preds": str(cal_cache.relative_to(PROJECT_ROOT)),
        },
        "figure_path": str(fig_path.relative_to(PROJECT_ROOT)),
    }

    reports_path = PROJECT_ROOT / "reports" / "metrics_phase_4.json"
    with reports_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    return metrics


def main() -> None:
    metrics = run_phase4()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
