"""Phase 3: Right-censored survival modelling (KM, CoxPH, Discrete-Time Hazard LGBM)."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import lifelines
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import polars as pl
import yaml
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index, restricted_mean_survival_time

from src.pipeline.ingest import _collect_hardware_info
from src.pipeline.schema import (
    CONFIG_PATH,
    NUMERIC_ORIGINATION_FEATURES,
    PROJECT_ROOT,
    get_feature_matrix,
    get_peak_rss_mb,
)
from src.pipeline.splits import FoldPreprocessor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EVAL_HORIZON_MONTHS = 36
EVAL_TIMES = np.arange(1, EVAL_HORIZON_MONTHS + 1, dtype=np.int32)
BIN_WIDTH_MONTHS = 3
N_INTERVALS = EVAL_HORIZON_MONTHS // BIN_WIDTH_MONTHS  # 12 quarterly intervals
BATCH_SIZE = 25000


def rmst_from_survival_curves(
    surv_matrix: np.ndarray, times: np.ndarray = EVAL_TIMES
) -> np.ndarray:
    """Compute Restricted Mean Survival Time (RMST) from survival curves via trapezoid rule."""
    s = np.clip(np.asarray(surv_matrix, dtype=np.float64), 0.0, 1.0)
    t = np.asarray(times, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] != t.size:
        raise ValueError("surv_matrix must have shape (n_samples, len(times)).")
    full_t = np.concatenate(([0.0], t))
    ones = np.ones((s.shape[0], 1), dtype=np.float64)
    full_s = np.concatenate((ones, s), axis=1)
    return np.trapezoid(full_s, full_t, axis=1)


def ipcw_integrated_brier_score_scratch(
    train_T: np.ndarray,
    train_E: np.ndarray,
    test_T: np.ndarray,
    test_E: np.ndarray,
    surv_matrix: np.ndarray,
    times: np.ndarray = EVAL_TIMES,
    g_min: float = 0.05,
) -> tuple[float, np.ndarray]:
    """Compute IPCW-weighted Integrated Brier Score with G(t) fit strictly on train fold."""
    tr_t = np.asarray(train_T, dtype=np.float64)
    tr_e = np.asarray(train_E, dtype=np.int64)
    te_t = np.asarray(test_T, dtype=np.float64)
    te_e = np.asarray(test_E, dtype=np.int64)
    s_mat = np.clip(np.asarray(surv_matrix, dtype=np.float64), 0.0, 1.0)
    grid = np.asarray(times, dtype=np.float64)

    if s_mat.shape != (te_t.size, grid.size):
        raise ValueError("surv_matrix shape must match (len(test_T), len(times)).")

    # Censoring survival function G(t) = P(C > t) fit ONLY on training fold.
    censor_event = 1 - tr_e
    km_c = KaplanMeierFitter()
    km_c.fit(durations=tr_t, event_observed=censor_event)

    def _g_at(vals: np.ndarray) -> np.ndarray:
        vals_safe = np.maximum(vals, 0.0)
        g_vals = km_c.survival_function_at_times(vals_safe).to_numpy(dtype=np.float64)
        return np.clip(g_vals, g_min, 1.0)

    # For event at T_i <= t, standard IPCW uses G(T_i -), approximated cleanly on discrete
    # monthly times as G(T_i - 1) with G(0) = 1.0.
    g_event_weights = 1.0 / _g_at(te_t - 1.0)
    g_grid_weights = 1.0 / _g_at(grid)

    bs_curve = np.zeros(grid.size, dtype=np.float64)
    n_test = float(te_t.size)
    for j, t_val in enumerate(grid):
        s_t = s_mat[:, j]
        is_event = (te_t <= t_val) & (te_e == 1)
        is_alive = te_t > t_val
        contrib = np.zeros(te_t.size, dtype=np.float64)
        contrib[is_event] = g_event_weights[is_event] * (s_t[is_event] ** 2)
        contrib[is_alive] = g_grid_weights[j] * ((1.0 - s_t[is_alive]) ** 2)
        bs_curve[j] = float(np.sum(contrib) / n_test)

    span = float(grid[-1] - grid[0])
    ibs = float(np.trapezoid(bs_curve, grid) / span) if span > 0 else float(bs_curve[0])
    return ibs, bs_curve


class CoxFeatureEncoder:
    """Strictly train-fold encoder producing compact standardized matrix for CoxPHFitter."""

    def __init__(self, top_k_purposes: int = 6) -> None:
        self.top_k_purposes = top_k_purposes
        self.medians_: dict[str, float] = {}
        self.means_: dict[str, float] = {}
        self.stds_: dict[str, float] = {}
        self.cat_levels_: dict[str, list[str]] = {}
        self.top_purposes_: list[str] = []
        self.feature_names_: list[str] = []

    def fit(self, X_train: pl.DataFrame) -> "CoxFeatureEncoder":
        X_clean = get_feature_matrix(X_train)
        self.medians_ = {}
        self.means_ = {}
        self.stds_ = {}
        self.feature_names_ = []

        for col in NUMERIC_ORIGINATION_FEATURES:
            med = X_clean[col].median()
            med_f = float(med) if med is not None else 0.0
            arr = X_clean[col].fill_null(med_f).to_numpy().astype(np.float64)
            mean_f = float(np.mean(arr))
            std_f = float(np.std(arr))
            self.medians_[col] = med_f
            self.means_[col] = mean_f
            self.stds_[col] = std_f if std_f > 1e-8 else 1.0
            self.feature_names_.append(col)

        # Compact one-hot encoding with drop-first baseline to avoid collinearity.
        for col in ("grade", "home_ownership", "verification_status", "application_type"):
            levels = sorted(X_clean[col].drop_nulls().unique().to_list())
            kept = levels[1:]  # drop first as reference category
            self.cat_levels_[col] = kept
            for lv in kept:
                self.feature_names_.append(f"{col}__{lv}")

        purpose_counts = (
            X_clean.group_by("purpose")
            .len()
            .sort("len", descending=True)
            .head(self.top_k_purposes)
        )
        self.top_purposes_ = [
            str(r["purpose"])
            for r in purpose_counts.iter_rows(named=True)
            if r["purpose"] is not None
        ][1:]  # drop most common purpose as reference
        for lv in self.top_purposes_:
            self.feature_names_.append(f"purpose__{lv}")

        return self

    def transform_df(self, X_df: pl.DataFrame) -> pd.DataFrame:
        X_clean = get_feature_matrix(X_df)
        data: dict[str, np.ndarray] = {}

        for col in NUMERIC_ORIGINATION_FEATURES:
            med_f = self.medians_[col]
            arr = X_clean[col].fill_null(med_f).to_numpy().astype(np.float64)
            z = (arr - self.means_[col]) / self.stds_[col]
            data[col] = np.clip(z, -10.0, 10.0).astype(np.float32)

        for col, kept in self.cat_levels_.items():
            s = X_clean[col].cast(pl.String).fill_null("__MISSING__").to_numpy()
            for lv in kept:
                data[f"{col}__{lv}"] = (s == lv).astype(np.float32)

        p_arr = X_clean["purpose"].cast(pl.String).fill_null("__MISSING__").to_numpy()
        for lv in self.top_purposes_:
            data[f"purpose__{lv}"] = (p_arr == lv).astype(np.float32)

        return pd.DataFrame(data, columns=self.feature_names_)


class DiscreteTimeHazardLGBM:
    """Person-period discrete-time hazard LightGBM survival model."""

    def __init__(
        self,
        n_intervals: int = N_INTERVALS,
        bin_width: int = BIN_WIDTH_MONTHS,
        seed: int = 42,
        n_jobs: int = 6,
    ) -> None:
        self.n_intervals = n_intervals
        self.bin_width = bin_width
        self.seed = seed
        self.n_jobs = n_jobs
        self.preprocessor_ = FoldPreprocessor()
        self.model_: lgb.LGBMClassifier | None = None
        self.n_person_periods_: int = 0

    def _expand_person_period(
        self, X: np.ndarray, durations: np.ndarray, events: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        d = np.asarray(durations, dtype=np.int32)
        e = np.asarray(events, dtype=np.int8)
        last_bin = np.clip((d - 1) // self.bin_width, 0, self.n_intervals - 1)
        counts = last_bin + 1

        row_ids = np.repeat(np.arange(X.shape[0], dtype=np.int32), counts)
        # Vectorized interval index 0..last_bin for each loan
        starts = np.cumsum(counts) - counts
        offsets = np.arange(row_ids.size, dtype=np.int32) - np.repeat(starts, counts)
        interval_col = (offsets + 1).astype(np.float32).reshape(-1, 1)

        X_exp = np.hstack((X[row_ids], interval_col))
        y_exp = np.zeros(row_ids.size, dtype=np.int8)
        end_positions = starts + counts - 1
        event_in_horizon = (e == 1) & (d <= self.n_intervals * self.bin_width)
        y_exp[end_positions[event_in_horizon]] = 1
        return X_exp, y_exp

    def fit(
        self, X_train_pl: pl.DataFrame, durations: np.ndarray, events: np.ndarray
    ) -> "DiscreteTimeHazardLGBM":
        X_tr = self.preprocessor_.fit_transform(X_train_pl)
        X_exp, y_exp = self._expand_person_period(X_tr, durations, events)
        self.n_person_periods_ = int(X_exp.shape[0])

        self.model_ = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=self.seed,
            n_jobs=self.n_jobs,
            verbose=-1,
        )
        self.model_.fit(
            X_exp,
            y_exp,
            categorical_feature=self.preprocessor_.categorical_indices,
        )
        return self

    def predict_survival_curves(
        self,
        X_pl: pl.DataFrame,
        times: np.ndarray = EVAL_TIMES,
        batch_size: int = BATCH_SIZE,
    ) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Model must be fit before predicting.")
        X_mat = self.preprocessor_.transform(X_pl)
        n = X_mat.shape[0]
        max_t = int(np.max(times))
        if max_t > self.n_intervals * self.bin_width:
            raise ValueError(
                f"Requested horizon {max_t} exceeds model horizon "
                f"{self.n_intervals * self.bin_width}."
            )

        out = np.empty((n, times.size), dtype=np.float32)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = X_mat[start:end]
            m = xb.shape[0]
            # Stack intervals 1..K for this batch in Fortran-friendly order
            hazards = np.empty((m, self.n_intervals), dtype=np.float64)
            interval_vec = np.empty((m, 1), dtype=np.float32)
            for k in range(self.n_intervals):
                interval_vec.fill(float(k + 1))
                xk = np.hstack((xb, interval_vec))
                hazards[:, k] = np.clip(self.model_.predict_proba(xk)[:, 1], 0.0, 1.0 - 1e-9)

            # Piecewise constant-hazard interpolation onto monthly grid 1..36
            surv_full = np.empty((m, self.n_intervals * self.bin_width), dtype=np.float64)
            s_prev = np.ones(m, dtype=np.float64)
            for k in range(self.n_intervals):
                one_minus_h = 1.0 - hazards[:, k]
                for r in range(1, self.bin_width + 1):
                    col_idx = k * self.bin_width + (r - 1)
                    surv_full[:, col_idx] = s_prev * np.power(one_minus_h, r / float(self.bin_width))
                s_prev = s_prev * one_minus_h

            surv_sel = surv_full[:, times - 1]
            surv_sel = np.clip(surv_sel, 0.0, 1.0)
            surv_sel = np.minimum.accumulate(surv_sel, axis=1)
            out[start:end] = surv_sel.astype(np.float32)
        return out


def _evaluate_survival_model(
    name: str,
    train_T: np.ndarray,
    train_E: np.ndarray,
    test_T: np.ndarray,
    test_E: np.ndarray,
    test_years: np.ndarray,
    surv_matrix: np.ndarray,
    train_time_s: float,
    predict_time_s: float,
) -> tuple[dict[str, Any], np.ndarray]:
    rmst_36 = rmst_from_survival_curves(surv_matrix, EVAL_TIMES)
    c_idx_oot = float(concordance_index(test_T, rmst_36, test_E))
    ibs_36, bs_curve = ipcw_integrated_brier_score_scratch(
        train_T, train_E, test_T, test_E, surv_matrix, EVAL_TIMES
    )

    by_year: dict[str, Any] = {}
    for yr, horizon in ((2016, 36), (2017, 24), (2018, 12)):
        mask = test_years == yr
        if int(np.sum(mask)) == 0:
            continue
        t_sub = EVAL_TIMES[:horizon]
        s_sub = surv_matrix[mask, :horizon]
        rmst_sub = rmst_from_survival_curves(s_sub, t_sub)
        c_yr = float(concordance_index(test_T[mask], rmst_sub, test_E[mask]))
        ibs_yr, _ = ipcw_integrated_brier_score_scratch(
            train_T, train_E, test_T[mask], test_E[mask], s_sub, t_sub
        )
        by_year[str(yr)] = {
            "n_loans": int(np.sum(mask)),
            "events": int(np.sum(test_E[mask])),
            "censor_rate": round(float(1.0 - np.mean(test_E[mask])), 4),
            "c_index": round(c_yr, 6),
            "ibs_horizon_months": horizon,
            "ibs": round(ibs_yr, 6),
            "mean_rmst_horizon": round(float(np.mean(rmst_sub)), 4),
        }

    # Predicted survival probability at 12, 24, 36 months
    return {
        "model": name,
        "c_index_oot": round(c_idx_oot, 6),
        "ibs_36m_oot": round(ibs_36, 6),
        "mean_rmst_36m": round(float(np.mean(rmst_36)), 4),
        "median_rmst_36m": round(float(np.median(rmst_36)), 4),
        "mean_surv_12m": round(float(np.mean(surv_matrix[:, 11])), 4),
        "mean_surv_24m": round(float(np.mean(surv_matrix[:, 23])), 4),
        "mean_surv_36m": round(float(np.mean(surv_matrix[:, 35])), 4),
        "train_time_seconds": round(train_time_s, 2),
        "predict_time_seconds": round(predict_time_s, 2),
        "by_oot_year": by_year,
    }, bs_curve


def _plot_survival_figures(
    train_T: np.ndarray,
    train_E: np.ndarray,
    train_grades: np.ndarray,
    bs_curves: dict[str, np.ndarray],
    haz_surv_oot: np.ndarray,
    test_grades: np.ndarray,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    fig.suptitle(
        "Phase 3: Right-Censored Survival Analysis (Train 2012-2015, OOT Test 2016-2018)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )

    palette = ["#1b4332", "#2d6a4f", "#40916c", "#d97706", "#c2410c", "#b91c1c", "#7f1d1d"]
    grades = ["A", "B", "C", "D", "E", "F", "G"]

    # Panel 1: Grade-stratified Kaplan-Meier on 2012-2015 training cohort
    ax0 = axes[0]
    for g, col in zip(grades, palette):
        mask = train_grades == g
        if int(np.sum(mask)) < 20:
            continue
        km = KaplanMeierFitter()
        km.fit(train_T[mask], train_E[mask], timeline=np.arange(0, EVAL_HORIZON_MONTHS + 1))
        ax0.plot(
            km.survival_function_.index,
            km.survival_function_["KM_estimate"],
            label=f"Grade {g}",
            color=col,
            linewidth=1.8,
        )
    ax0.set_title("Kaplan-Meier Survival by Grade (Train)", fontsize=10.5)
    ax0.set_xlabel("Months since origination")
    ax0.set_ylabel("Default-free survival probability")
    ax0.set_ylim(0.45, 1.02)
    ax0.grid(alpha=0.3, linestyle="--")
    ax0.legend(fontsize=8, loc="lower left", ncol=2)

    # Panel 2: Mean Predicted Survival Curves on OOT Test by Grade (Discrete-Time Hazard LGBM)
    ax1 = axes[1]
    for g, col in zip(grades, palette):
        mask = test_grades == g
        if int(np.sum(mask)) < 20:
            continue
        mean_curve = np.concatenate(([1.0], np.mean(haz_surv_oot[mask], axis=0)))
        ax1.plot(
            np.arange(0, EVAL_HORIZON_MONTHS + 1),
            mean_curve,
            label=f"Grade {g}",
            color=col,
            linewidth=1.8,
        )
    ax1.set_title("Hazard LGBM Predicted OOT Survival", fontsize=10.5)
    ax1.set_xlabel("Months since origination")
    ax1.set_ylabel("Predicted default-free survival")
    ax1.set_ylim(0.45, 1.02)
    ax1.grid(alpha=0.3, linestyle="--")
    ax1.legend(fontsize=8, loc="lower left", ncol=2)

    # Panel 3: IPCW Brier Score over time (lower is better)
    ax2 = axes[2]
    model_styles = [
        ("Kaplan-Meier", "#64748b", "--"),
        ("CoxPHFitter", "#d97706", "-"),
        ("Discrete-Time Hazard LGBM", "#1f6f8b", "-"),
    ]
    for label, col, ls in model_styles:
        ax2.plot(EVAL_TIMES, bs_curves[label], label=label, color=col, linestyle=ls, linewidth=2.0)
    ax2.set_title("OOT IPCW Brier Score by Horizon", fontsize=10.5)
    ax2.set_xlabel("Months since origination")
    ax2.set_ylabel("Brier score (lower is better)")
    ax2.grid(alpha=0.3, linestyle="--")
    ax2.legend(fontsize=8.5, loc="upper left")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_phase3(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)

    df = pl.read_parquet(PROJECT_ROOT / cfg["data"]["processed_path"])
    train_df = df.filter(pl.col("issue_year") <= 2015)
    test_df = df.filter(pl.col("issue_year") >= 2016)

    train_T = train_df["duration_months"].to_numpy().astype(np.float64)
    train_E = train_df["event_observed"].to_numpy().astype(np.int64)
    test_T = test_df["duration_months"].to_numpy().astype(np.float64)
    test_E = test_df["event_observed"].to_numpy().astype(np.int64)
    test_years = test_df["issue_year"].to_numpy().astype(np.int32)
    train_grades = train_df["grade"].to_numpy()
    test_grades = test_df["grade"].to_numpy()

    X_train_pl = get_feature_matrix(train_df)
    X_test_pl = get_feature_matrix(test_df)

    # 1. Kaplan-Meier baseline
    t_km = time.perf_counter()
    km = KaplanMeierFitter()
    km.fit(durations=train_T, event_observed=train_E)
    km_train_s = time.perf_counter() - t_km

    t_km_p = time.perf_counter()
    km_curve = np.clip(
        km.survival_function_at_times(EVAL_TIMES).to_numpy(dtype=np.float64), 0.0, 1.0
    )
    km_surv_oot = np.broadcast_to(km_curve[None, :], (test_df.height, EVAL_TIMES.size)).copy()
    km_pred_s = time.perf_counter() - t_km_p

    # Verify RMST parity vs lifelines on KM curve
    rmst_scratch_km = float(rmst_from_survival_curves(km_curve[None, :], EVAL_TIMES)[0])
    km_sf_df = pd.DataFrame(
        {"KM": np.concatenate(([1.0], km_curve))},
        index=np.concatenate(([0.0], EVAL_TIMES.astype(np.float64))),
    )
    rmst_lifelines_km = float(restricted_mean_survival_time(km_sf_df, t=float(EVAL_HORIZON_MONTHS)))
    rmst_parity_abs_diff = abs(rmst_scratch_km - rmst_lifelines_km)

    res_km, bs_km = _evaluate_survival_model(
        "Kaplan-Meier",
        train_T,
        train_E,
        test_T,
        test_E,
        test_years,
        km_surv_oot,
        km_train_s,
        km_pred_s,
    )

    # 2. lifelines CoxPHFitter (penalized, standardized train-only encoding)
    t_cox = time.perf_counter()
    cox_enc = CoxFeatureEncoder(top_k_purposes=6).fit(X_train_pl)
    cox_train_pd = cox_enc.transform_df(X_train_pl)
    cox_train_pd["duration_months"] = train_T
    cox_train_pd["event_observed"] = train_E
    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(cox_train_pd, duration_col="duration_months", event_col="event_observed")
    cox_train_s = time.perf_counter() - t_cox
    del cox_train_pd

    t_cox_p = time.perf_counter()
    cox_surv_oot = np.empty((test_df.height, EVAL_TIMES.size), dtype=np.float32)
    for start in range(0, test_df.height, BATCH_SIZE):
        end = min(start + BATCH_SIZE, test_df.height)
        batch_pd = cox_enc.transform_df(X_test_pl.slice(start, end - start))
        sf = cph.predict_survival_function(batch_pd, times=EVAL_TIMES)
        arr = np.clip(sf.to_numpy(dtype=np.float64).T, 0.0, 1.0)
        arr = np.minimum.accumulate(arr, axis=1)
        cox_surv_oot[start:end] = arr.astype(np.float32)
    cox_pred_s = time.perf_counter() - t_cox_p

    res_cox, bs_cox = _evaluate_survival_model(
        "CoxPHFitter",
        train_T,
        train_E,
        test_T,
        test_E,
        test_years,
        cox_surv_oot,
        cox_train_s,
        cox_pred_s,
    )

    # Extract top hazard ratios from CoxPHFitter summary for interpretability
    summary = cph.summary[["coef", "exp(coef)", "p"]].sort_values("coef", key=np.abs, ascending=False)
    top_hazard_ratios = [
        {
            "feature": str(idx),
            "coef": round(float(row["coef"]), 4),
            "hazard_ratio": round(float(row["exp(coef)"]), 4),
            "p_value": float(row["p"]),
        }
        for idx, row in summary.head(10).iterrows()
    ]

    # 3. Custom Discrete-Time Hazard LightGBM
    t_haz = time.perf_counter()
    haz_model = DiscreteTimeHazardLGBM(
        n_intervals=N_INTERVALS, bin_width=BIN_WIDTH_MONTHS, seed=seed, n_jobs=6
    )
    haz_model.fit(X_train_pl, train_T, train_E)
    haz_train_s = time.perf_counter() - t_haz

    t_haz_p = time.perf_counter()
    haz_surv_oot = haz_model.predict_survival_curves(X_test_pl, times=EVAL_TIMES)
    haz_pred_s = time.perf_counter() - t_haz_p

    res_haz, bs_haz = _evaluate_survival_model(
        "Discrete-Time Hazard LGBM",
        train_T,
        train_E,
        test_T,
        test_E,
        test_years,
        haz_surv_oot,
        haz_train_s,
        haz_pred_s,
    )
    res_haz["n_person_period_rows"] = haz_model.n_person_periods_

    fig_path = PROJECT_ROOT / "figures" / "phase3_survival_curves.png"
    _plot_survival_figures(
        train_T,
        train_E,
        train_grades,
        {
            "Kaplan-Meier": bs_km,
            "CoxPHFitter": bs_cox,
            "Discrete-Time Hazard LGBM": bs_haz,
        },
        haz_surv_oot,
        test_grades,
        fig_path,
    )

    hw = _collect_hardware_info()
    hw["lifelines_version"] = lifelines.__version__
    hw["lightgbm_version"] = lgb.__version__

    metrics: dict[str, Any] = {
        "phase": 3,
        "seed": seed,
        "config_snapshot": cfg,
        "hardware": hw,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": get_peak_rss_mb(),
        "peak_rss_limit_mb": 4096,
        "eval_horizon_months": EVAL_HORIZON_MONTHS,
        "rmst_parity_abs_diff": rmst_parity_abs_diff,
        "split": {
            "train_years": "2012-2015",
            "train_rows": int(train_df.height),
            "train_events": int(np.sum(train_E)),
            "train_censor_rate": round(float(train_df["is_censored"].mean()), 4),
            "oot_years": "2016-2018",
            "oot_rows": int(test_df.height),
            "oot_events": int(np.sum(test_E)),
            "oot_censor_rate": round(float(test_df["is_censored"].mean()), 4),
        },
        "models": {
            "kaplan_meier": res_km,
            "cox_ph": res_cox,
            "discrete_time_hazard_lgbm": res_haz,
        },
        "cox_top_hazard_ratios": top_hazard_ratios,
        "cox_feature_count": len(cox_enc.feature_names_),
        "brier_curve_months": EVAL_TIMES.tolist(),
        "brier_curves": {
            "kaplan_meier": [round(float(v), 6) for v in bs_km],
            "cox_ph": [round(float(v), 6) for v in bs_cox],
            "discrete_time_hazard_lgbm": [round(float(v), 6) for v in bs_haz],
        },
        "figure_path": str(fig_path.relative_to(PROJECT_ROOT)),
    }

    reports_path = PROJECT_ROOT / "reports" / "metrics_phase_3.json"
    with reports_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    return metrics


def main() -> None:
    metrics = run_phase3()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
