"""Phase 2: Purged rolling-origin temporal splitter vs naive 5-fold CV baseline."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
import numpy as np
import polars as pl
import sklearn
import yaml
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.pipeline.ingest import _collect_hardware_info
from src.pipeline.metrics import (
    bayes_optimal_threshold,
    brier_score_scratch,
    expected_calibration_error_scratch,
    format_usd_millions,
    portfolio_net_value_per_10k_usd,
    pr_auc_scratch,
    roc_auc_scratch,
)
from src.pipeline.schema import (
    CATEGORICAL_ORIGINATION_FEATURES,
    CONFIG_PATH,
    NUMERIC_ORIGINATION_FEATURES,
    ORIGINATION_FEATURES,
    PROJECT_ROOT,
    get_feature_matrix,
    get_peak_rss_mb,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _ym_ordinal(d: date) -> int:
    return d.year * 12 + (d.month - 1)


def _ordinal_to_date(ym: int) -> date:
    year, month0 = divmod(ym, 12)
    return date(year, month0 + 1, 1)


def _dates_to_ym_array(dates: np.ndarray | list[date] | pl.Series) -> np.ndarray:
    if isinstance(dates, pl.Series):
        if dates.null_count() > 0:
            raise ValueError("dates must not contain null values.")
        years = dates.dt.year().to_numpy().astype(np.int64)
        months = dates.dt.month().to_numpy().astype(np.int64)
        return years * 12 + (months - 1)
    arr = list(dates)
    if any(d is None for d in arr):
        raise ValueError("dates must not contain null values.")
    return np.fromiter((_ym_ordinal(d) for d in arr), dtype=np.int64, count=len(arr))


@dataclass(frozen=True)
class SplitFold:
    """Single purged expanding-window temporal train/embargo/validation fold."""

    fold_id: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    train_start: date
    train_end: date
    embargo_start: date | None
    embargo_end: date | None
    val_start: date
    val_end: date
    n_purged_embargo: int


class PurgedRollingOriginSplitter:
    """From-scratch expanding-window temporal splitter with label-maturity embargo."""

    def __init__(
        self,
        embargo_months: int = 12,
        n_windows: int = 3,
        val_window_months: int = 12,
        min_train_months: int = 24,
        step_months: int = 12,
        first_val_start: date | None = None,
    ) -> None:
        if embargo_months < 0:
            raise ValueError("embargo_months must be >= 0.")
        if n_windows < 1:
            raise ValueError("n_windows must be >= 1.")
        if val_window_months < 1 or min_train_months < 1 or step_months < 1:
            raise ValueError("Window and step sizes must be >= 1 month.")

        self.embargo_months = embargo_months
        self.n_windows = n_windows
        self.val_window_months = val_window_months
        self.min_train_months = min_train_months
        self.step_months = step_months
        self.first_val_start = first_val_start

    def split(self, dates: np.ndarray | list[date] | pl.Series) -> list[SplitFold]:
        """Generate ordered expanding-window folds separated by embargo_months."""
        ym = _dates_to_ym_array(dates)
        if ym.size == 0:
            raise ValueError("dates must be non-empty.")

        min_ym = int(np.min(ym))
        max_ym = int(np.max(ym))

        if self.first_val_start is not None:
            first_val_ym = _ym_ordinal(self.first_val_start)
        else:
            first_val_ym = min_ym + self.min_train_months + self.embargo_months

        folds: list[SplitFold] = []
        for w in range(self.n_windows):
            val_start_ym = first_val_ym + w * self.step_months
            val_end_excl_ym = val_start_ym + self.val_window_months
            train_end_excl_ym = val_start_ym - self.embargo_months

            if val_start_ym > max_ym:
                raise ValueError(
                    f"Window {w + 1} starts at {_ordinal_to_date(val_start_ym)}, "
                    f"beyond max date {_ordinal_to_date(max_ym)}."
                )

            train_mask = ym < train_end_excl_ym
            val_mask = (ym >= val_start_ym) & (ym < val_end_excl_ym)
            if self.embargo_months > 0:
                embargo_mask = (ym >= train_end_excl_ym) & (ym < val_start_ym)
                embargo_start = _ordinal_to_date(train_end_excl_ym)
                embargo_end = _ordinal_to_date(val_start_ym - 1)
                n_purged = int(np.sum(embargo_mask))
            else:
                embargo_start = None
                embargo_end = None
                n_purged = 0

            train_idx = np.flatnonzero(train_mask)
            val_idx = np.flatnonzero(val_mask)
            if train_idx.size == 0 or val_idx.size == 0:
                raise ValueError(f"Empty train or validation slice in fold {w + 1}.")

            max_train_ym = int(np.max(ym[train_idx]))
            min_val_ym = int(np.min(ym[val_idx]))
            if min_val_ym - max_train_ym <= self.embargo_months:
                raise AssertionError(
                    f"Embargo violated in fold {w + 1}: gap={min_val_ym - max_train_ym}, "
                    f"required > {self.embargo_months}."
                )

            folds.append(
                SplitFold(
                    fold_id=w + 1,
                    train_idx=train_idx,
                    val_idx=val_idx,
                    train_start=_ordinal_to_date(int(np.min(ym[train_idx]))),
                    train_end=_ordinal_to_date(max_train_ym),
                    embargo_start=embargo_start,
                    embargo_end=embargo_end,
                    val_start=_ordinal_to_date(min_val_ym),
                    val_end=_ordinal_to_date(int(np.max(ym[val_idx]))),
                    n_purged_embargo=n_purged,
                )
            )
        return folds


class FoldPreprocessor:
    """Strictly fold-scoped numeric median imputer + categorical vocabulary encoder."""

    def __init__(self) -> None:
        self.medians_: dict[str, float] = {}
        self.cat_maps_: dict[str, dict[str, int]] = {}
        self.feature_order_: tuple[str, ...] = ORIGINATION_FEATURES
        self.categorical_indices: list[int] = [
            ORIGINATION_FEATURES.index(c) for c in CATEGORICAL_ORIGINATION_FEATURES
        ]
        self._fitted = False

    def fit(self, X_train: pl.DataFrame) -> "FoldPreprocessor":
        X_clean = get_feature_matrix(X_train)
        if X_clean.height == 0:
            raise ValueError("X_train must be non-empty.")
        self.medians_ = {}
        self.cat_maps_ = {}

        for col in NUMERIC_ORIGINATION_FEATURES:
            s = X_clean[col]
            if s.dtype.is_float():
                s = X_clean.select(
                    pl.when(pl.col(col).is_finite())
                    .then(pl.col(col))
                    .otherwise(None)
                    .alias(col)
                )[col]
            med = s.median()
            self.medians_[col] = float(med) if (med is not None and np.isfinite(float(med))) else 0.0

        for col in CATEGORICAL_ORIGINATION_FEATURES:
            uniq = (
                X_clean[col]
                .drop_nulls()
                .unique()
                .sort()
                .to_list()
            )
            self.cat_maps_[col] = {str(val): idx for idx, val in enumerate(uniq)}

        self._fitted = True
        return self

    def transform(self, X_df: pl.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("FoldPreprocessor must be fit on a training fold first.")
        X_clean = get_feature_matrix(X_df)
        n_rows = X_clean.height
        out = np.empty((n_rows, len(self.feature_order_)), dtype=np.float32)

        for j, col in enumerate(self.feature_order_):
            if col in self.medians_:
                med = self.medians_[col]
                if X_clean[col].dtype.is_float():
                    arr = (
                        X_clean.select(
                            pl.when(pl.col(col).is_finite())
                            .then(pl.col(col))
                            .otherwise(med)
                            .cast(pl.Float32)
                            .alias(col)
                        )[col].to_numpy()
                    )
                else:
                    arr = (
                        X_clean[col]
                        .fill_null(med)
                        .cast(pl.Float32)
                        .to_numpy()
                    )
                out[:, j] = arr
            else:
                mapping = self.cat_maps_[col]
                mapped = (
                    X_clean[col]
                    .cast(pl.String)
                    .replace_strict(mapping, default=-1, return_dtype=pl.Int32)
                    .fill_null(-1)
                    .to_numpy()
                )
                out[:, j] = mapped.astype(np.float32)
        return out

    def fit_transform(self, X_train: pl.DataFrame) -> np.ndarray:
        return self.fit(X_train).transform(X_train)


def _make_lgbm(seed: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )


def _evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    loan_amnt: np.ndarray,
    cost_cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, float]]:
    r = float(cost_cfg["performing_net_yield"])
    lgd = float(cost_cfg["loss_given_default"])
    orig_cost = float(cost_cfg["origination_cost_usd"])

    roc_s = roc_auc_scratch(y_true, y_prob)
    pr_s = pr_auc_scratch(y_true, y_prob)
    brier_s = brier_score_scratch(y_true, y_prob)
    ece_s = expected_calibration_error_scratch(y_true, y_prob, n_bins=15)

    roc_sk = float(roc_auc_score(y_true, y_prob))
    pr_sk = float(average_precision_score(y_true, y_prob))
    brier_sk = float(brier_score_loss(y_true, y_prob))
    diffs = {
        "roc_auc_abs_diff": abs(roc_s - roc_sk),
        "pr_auc_abs_diff": abs(pr_s - pr_sk),
        "brier_abs_diff": abs(brier_s - brier_sk),
    }

    bayes_thr = bayes_optimal_threshold(loan_amnt, r, lgd, orig_cost)
    val_bayes = portfolio_net_value_per_10k_usd(
        y_true, y_prob, loan_amnt, bayes_thr, r, lgd, orig_cost
    )
    val_050 = portfolio_net_value_per_10k_usd(
        y_true, y_prob, loan_amnt, 0.50, r, lgd, orig_cost
    )

    metrics = {
        "n_eval": int(y_true.size),
        "base_rate": round(float(np.mean(y_true)), 4),
        "roc_auc": round(roc_s, 6),
        "pr_auc": round(pr_s, 6),
        "brier_score": round(brier_s, 6),
        "ece": round(ece_s, 6),
        "mean_pred_prob": round(float(np.mean(y_prob)), 6),
        "bayes_threshold_mean": round(float(np.mean(bayes_thr)), 6),
        "policy_bayes": val_bayes,
        "policy_050": val_050,
    }
    return metrics, diffs


def _run_cv_strategy(
    df: pl.DataFrame,
    y: np.ndarray,
    loan_amnt: np.ndarray,
    folds: list[tuple[int, np.ndarray, np.ndarray, dict[str, Any]]],
    seed: int,
    cost_cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, float]]:
    X_all = get_feature_matrix(df)
    oof_y: list[np.ndarray] = []
    oof_p: list[np.ndarray] = []
    oof_amt: list[np.ndarray] = []
    fold_results: list[dict[str, Any]] = []
    max_diffs = {"roc_auc_abs_diff": 0.0, "pr_auc_abs_diff": 0.0, "brier_abs_diff": 0.0}

    for fold_id, tr_idx, va_idx, meta in folds:
        t_fold = time.perf_counter()
        prep = FoldPreprocessor()
        X_tr = prep.fit_transform(X_all[tr_idx])
        X_va = prep.transform(X_all[va_idx])
        y_tr = y[tr_idx]
        y_va = y[va_idx]
        amt_va = loan_amnt[va_idx]

        model = _make_lgbm(seed)
        model.fit(
            X_tr,
            y_tr,
            categorical_feature=prep.categorical_indices,
        )
        p_va = model.predict_proba(X_va)[:, 1]
        m_fold, d_fold = _evaluate_predictions(y_va, p_va, amt_va, cost_cfg)
        m_fold["fold_id"] = fold_id
        m_fold["n_train"] = int(tr_idx.size)
        m_fold["train_base_rate"] = round(float(np.mean(y_tr)), 4)
        m_fold["fit_eval_seconds"] = round(time.perf_counter() - t_fold, 2)
        m_fold.update(meta)
        fold_results.append(m_fold)

        for k in max_diffs:
            max_diffs[k] = max(max_diffs[k], d_fold[k])

        oof_y.append(y_va)
        oof_p.append(p_va)
        oof_amt.append(amt_va)

    pooled_y = np.concatenate(oof_y)
    pooled_p = np.concatenate(oof_p)
    pooled_amt = np.concatenate(oof_amt)
    pooled_metrics, d_pool = _evaluate_predictions(pooled_y, pooled_p, pooled_amt, cost_cfg)
    for k in max_diffs:
        max_diffs[k] = max(max_diffs[k], d_pool[k])

    return {
        "pooled": pooled_metrics,
        "folds": fold_results,
    }, max_diffs


def _plot_leakage_gap(metrics: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    strategies = metrics["strategies"]
    labels = [
        "Naive 5-Fold\n(Censored = 0)",
        "Naive 5-Fold\n(Terminal Only)",
        "Purged Rolling\n(Embargo = 12m)",
    ]
    keys = [
        "naive_5fold_censored_as_zero",
        "naive_5fold_terminal_only",
        "purged_rolling_origin_12m",
    ]
    colors = ["#c0392b", "#e67e22", "#1f6f8b"]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8))
    fig.suptitle(
        "Phase 2: Naive 5-Fold CV vs Purged Rolling-Origin (Embargo = 12 Months)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    panels = [
        ("roc_auc", "ROC-AUC (higher looks better)", "{:.3f}", axes[0, 0]),
        ("pr_auc", "PR-AUC / Avg Precision", "{:.3f}", axes[0, 1]),
        ("ece", "Expected Calibration Error (lower is better)", "{:.4f}", axes[1, 0]),
    ]
    for metric_key, title, fmt, ax in panels:
        vals = [strategies[k]["pooled"][metric_key] for k in keys]
        bars = ax.bar(labels, vals, color=colors, width=0.58)
        ax.set_title(title, fontsize=10.5, pad=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ymax = max(vals) * 1.22 if max(vals) > 0 else 1.0
        ax.set_ylim(0, ymax)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + ymax * 0.02,
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    ax_val = axes[1, 1]
    net_vals = [
        strategies[k]["pooled"]["policy_bayes"]["net_value_per_10k_usd"] / 1e6
        for k in keys
    ]
    bars = ax_val.bar(labels, net_vals, color=colors, width=0.58)
    ax_val.set_title("Est. Net Value / 10k Loans ($M USD, Bayes Threshold)", fontsize=10.5, pad=8)
    ax_val.axhline(0.0, color="#333333", linewidth=0.9)
    ax_val.grid(axis="y", linestyle="--", alpha=0.35)
    ax_val.set_axisbelow(True)
    span = max(abs(min(net_vals)), abs(max(net_vals)), 0.1)
    y_lo = min(0.0, min(net_vals) - span * 0.25)
    y_hi = max(0.0, max(net_vals) + span * 0.25)
    ax_val.set_ylim(y_lo, y_hi)
    for bar, v in zip(bars, net_vals):
        va = "bottom" if v >= 0 else "top"
        offset = span * 0.03 if v >= 0 else -span * 0.03
        ax_val.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + offset,
            format_usd_millions(v * 1e6),
            ha="center",
            va=va,
            fontsize=9.5,
            fontweight="bold",
        )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_phase2(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)

    embargo_months = int(cfg["splits"]["embargo_months"])
    rolling_windows = int(cfg["splits"]["rolling_windows"])
    cost_cfg = cfg["cost_matrix_usd"]
    parquet_path = PROJECT_ROOT / cfg["data"]["processed_path"]

    df_all = pl.read_parquet(parquet_path)

    # Universe 1: ALL 300k loans (2012-2018), naively treating censored active loans as 0
    y_all_naive = df_all["event_observed"].to_numpy().astype(np.int64)
    amt_all = df_all["loan_amnt"].to_numpy().astype(np.float64)
    skf1 = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds_naive_all = [
        (i + 1, tr, va, {"strategy": "naive_5fold_censored_as_zero"})
        for i, (tr, va) in enumerate(skf1.split(np.zeros(y_all_naive.size), y_all_naive))
    ]
    res_naive_all, d1 = _run_cv_strategy(
        df_all, y_all_naive, amt_all, folds_naive_all, seed, cost_cfg
    )

    # Universe 2: Terminal loans only (2012-2017) — excludes 88.6%-censored 2018 cohort
    df_term = df_all.filter(
        pl.col("default_flag").is_not_null() & (pl.col("issue_year") <= 2017)
    )
    y_term = df_term["default_flag"].to_numpy().astype(np.int64)
    amt_term = df_term["loan_amnt"].to_numpy().astype(np.float64)
    skf2 = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds_naive_term = [
        (i + 1, tr, va, {"strategy": "naive_5fold_terminal_only"})
        for i, (tr, va) in enumerate(skf2.split(np.zeros(y_term.size), y_term))
    ]
    res_naive_term, d2 = _run_cv_strategy(
        df_term, y_term, amt_term, folds_naive_term, seed, cost_cfg
    )

    # Universe 3: Same terminal loans (2012-2017), Purged Rolling-Origin (Embargo = 12m)
    splitter = PurgedRollingOriginSplitter(
        embargo_months=embargo_months,
        n_windows=rolling_windows,
        val_window_months=12,
        min_train_months=24,
        step_months=12,
    )
    split_folds = splitter.split(df_term["issue_date"])
    folds_purged = [
        (
            sf.fold_id,
            sf.train_idx,
            sf.val_idx,
            {
                "strategy": "purged_rolling_origin_12m",
                "train_range": f"{sf.train_start.isoformat()}..{sf.train_end.isoformat()}",
                "embargo_range": (
                    f"{sf.embargo_start.isoformat()}..{sf.embargo_end.isoformat()}"
                    if sf.embargo_start and sf.embargo_end
                    else None
                ),
                "val_range": f"{sf.val_start.isoformat()}..{sf.val_end.isoformat()}",
                "n_purged_embargo": sf.n_purged_embargo,
            },
        )
        for sf in split_folds
    ]
    res_purged, d3 = _run_cv_strategy(
        df_term, y_term, amt_term, folds_purged, seed, cost_cfg
    )

    parity_diffs = {
        k: max(d1[k], d2[k], d3[k])
        for k in ("roc_auc_abs_diff", "pr_auc_abs_diff", "brier_abs_diff")
    }
    parity_max_diff = max(parity_diffs.values())

    def _delta(a: dict[str, Any], b: dict[str, Any]) -> dict[str, float]:
        return {
            "roc_auc": round(a["roc_auc"] - b["roc_auc"], 6),
            "pr_auc": round(a["pr_auc"] - b["pr_auc"], 6),
            "brier_score": round(a["brier_score"] - b["brier_score"], 6),
            "ece": round(a["ece"] - b["ece"], 6),
            "net_value_per_10k_usd_bayes": round(
                a["policy_bayes"]["net_value_per_10k_usd"]
                - b["policy_bayes"]["net_value_per_10k_usd"],
                2,
            ),
            "net_value_per_10k_usd_050": round(
                a["policy_050"]["net_value_per_10k_usd"]
                - b["policy_050"]["net_value_per_10k_usd"],
                2,
            ),
        }

    hw = _collect_hardware_info()
    hw["lightgbm_version"] = lgb.__version__
    hw["sklearn_version"] = sklearn.__version__

    metrics: dict[str, Any] = {
        "phase": 2,
        "seed": seed,
        "config_snapshot": cfg,
        "hardware": hw,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": get_peak_rss_mb(),
        "peak_rss_limit_mb": 4096,
        "sklearn_parity_diffs": parity_diffs,
        "sklearn_parity_max_abs_diff": parity_max_diff,
        "universes": {
            "all_2012_2018_rows": int(df_all.height),
            "terminal_2012_2017_rows": int(df_term.height),
            "all_naive_default_rate": round(float(np.mean(y_all_naive)), 4),
            "terminal_2012_2017_default_rate": round(float(np.mean(y_term)), 4),
        },
        "strategies": {
            "naive_5fold_censored_as_zero": res_naive_all,
            "naive_5fold_terminal_only": res_naive_term,
            "purged_rolling_origin_12m": res_purged,
        },
        "inflation_deltas": {
            "naive_censored_minus_purged": _delta(
                res_naive_all["pooled"], res_purged["pooled"]
            ),
            "naive_terminal_minus_purged": _delta(
                res_naive_term["pooled"], res_purged["pooled"]
            ),
        },
    }

    fig_path = PROJECT_ROOT / "figures" / "phase2_leakage_gap.png"
    _plot_leakage_gap(metrics, fig_path)
    metrics["figure_path"] = str(fig_path.relative_to(PROJECT_ROOT))

    reports_path = PROJECT_ROOT / "reports" / "metrics_phase_2.json"
    with reports_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    return metrics


def main() -> None:
    metrics = run_phase2()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
