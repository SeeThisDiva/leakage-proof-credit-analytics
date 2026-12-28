"""Interactive Streamlit cost-threshold and temporal risk simulator."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.metrics import bayes_optimal_threshold, portfolio_net_value_per_10k_usd  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CALIBRATOR_COLS: dict[str, str] = {
    "Venn-ABERS": "p_venn_abers",
    "Platt scaling": "p_platt",
    "Isotonic regression": "p_isotonic",
    "Raw LightGBM": "p_raw",
}


def load_simulator_data(root: Path = ROOT) -> tuple[pl.DataFrame, dict[str, Any], dict[int, dict[str, Any]]]:
    """Load OOT prediction cache, YAML config, and Phase 1-7 JSON reports."""
    preds = pl.read_parquet(root / "data" / "processed" / "phase4_oot_preds.parquet")
    with (root / "configs" / "config.yaml").open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    reports: dict[int, dict[str, Any]] = {}
    for phase in range(1, 8):
        p = root / "reports" / f"metrics_phase_{phase}.json"
        if p.exists():
            with p.open("r", encoding="utf-8") as fh:
                reports[phase] = json.load(fh)
    return preds, cfg, reports


def compute_policy_comparison(
    y_true: np.ndarray,
    p_selected: np.ndarray,
    p_raw: np.ndarray,
    loan_amnt: np.ndarray,
    performing_net_yield: float,
    loss_given_default: float,
    origination_cost_usd: float,
    custom_threshold: float,
    use_bayes_per_loan: bool,
) -> list[dict[str, Any]]:
    """Compute side-by-side policy outcomes scaled per 10,000 applications."""
    bayes_thr = bayes_optimal_threshold(
        loan_amnt, performing_net_yield, loss_given_default, origination_cost_usd
    )
    active_thr = bayes_thr if use_bayes_per_loan else custom_threshold
    active_label = "Selected model (Bayes per loan)" if use_bayes_per_loan else f"Selected model ({custom_threshold:.2f} cutoff)"

    specs = [
        ("Approve all", p_raw, 2.0),
        ("Raw LightGBM (0.50 cutoff)", p_raw, 0.50),
        ("Raw LightGBM (Bayes per loan)", p_raw, bayes_thr),
        (active_label, p_selected, active_thr),
    ]
    rows: list[dict[str, Any]] = []
    for name, probs, thr in specs:
        res = portfolio_net_value_per_10k_usd(
            y_true,
            probs,
            loan_amnt,
            thr,
            performing_net_yield,
            loss_given_default,
            origination_cost_usd,
        )
        rows.append(
            {
                "Policy": name,
                "Approval rate": f"{res['approval_rate'] * 100:.1f}%",
                "Realized default rate": f"{res['realized_default_rate'] * 100:.2f}%",
                "Net value / 10k apps (USD)": f"${res['net_value_per_10k_usd']:,.0f}",
                "_net_value": res["net_value_per_10k_usd"],
                "_approval_rate": res["approval_rate"],
                "_default_rate": res["realized_default_rate"],
            }
        )
    return rows


def compute_threshold_curve(
    y_true: np.ndarray,
    p_selected: np.ndarray,
    loan_amnt: np.ndarray,
    performing_net_yield: float,
    loss_given_default: float,
    origination_cost_usd: float,
    grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate net USD value per 10k applications across a grid of PD cutoffs."""
    if grid is None:
        grid = np.linspace(0.02, 0.60, 59)
    vals = np.array(
        [
            portfolio_net_value_per_10k_usd(
                y_true,
                p_selected,
                loan_amnt,
                float(t),
                performing_net_yield,
                loss_given_default,
                origination_cost_usd,
            )["net_value_per_10k_usd"]
            for t in grid
        ],
        dtype=np.float64,
    )
    return grid, vals


def _render_app() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="Temporal Credit Risk Simulator",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .stApp { background-color: #f8fafc; color: #0f172a; }
        [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; color: #0f172a; }
        [data-testid="stSidebar"] { background-color: #f1f5f9; border-right: 1px solid #cbd5e1; }
        h1, h2, h3 { color: #0f172a; letter-spacing: -0.02em; }
        .accent-note {
            border: 1px solid #cbd5e1;
            background: #ffffff;
            border-radius: 8px;
            padding: 12px 16px;
            color: #334155;
            font-size: 0.92rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Temporal credit risk and survival simulator")
    st.caption(
        "Out-of-time LendingClub portfolio evaluation (2015 to 2017 cohorts, 12-month embargo, USD native scale)"
    )

    preds, cfg, reports = load_simulator_data()
    cost_defaults = cfg["cost_matrix_usd"]

    with st.sidebar:
        st.header("Portfolio assumptions")
        cohort = st.selectbox(
            "Evaluation cohort",
            options=["All OOT (2015-2017)", "2015", "2016", "2017"],
            index=0,
        )
        cal_label = st.selectbox(
            "Probability model",
            options=list(CALIBRATOR_COLS.keys()),
            index=0,
        )
        performing_yield = st.slider(
            "Performing net yield",
            min_value=0.06,
            max_value=0.30,
            value=float(cost_defaults["performing_net_yield"]),
            step=0.01,
            format="%.2f",
        )
        lgd = st.slider(
            "Loss given default",
            min_value=0.30,
            max_value=0.95,
            value=float(cost_defaults["loss_given_default"]),
            step=0.01,
            format="%.2f",
        )
        orig_cost = st.slider(
            "Origination cost (USD)",
            min_value=0,
            max_value=500,
            value=int(cost_defaults["origination_cost_usd"]),
            step=25,
        )
        use_bayes = st.checkbox("Use analytical per-loan Bayes cutoff", value=True)
        custom_thr = st.slider(
            "Manual PD approval cutoff",
            min_value=0.04,
            max_value=0.60,
            value=0.16,
            step=0.01,
            disabled=use_bayes,
        )

    sub = preds if cohort.startswith("All") else preds.filter(pl.col("issue_year") == int(cohort))
    y = sub["y_true"].to_numpy().astype(np.int64)
    amt = sub["loan_amnt"].to_numpy().astype(np.float64)
    p_sel = sub[CALIBRATOR_COLS[cal_label]].to_numpy().astype(np.float64)
    p_raw = sub["p_raw"].to_numpy().astype(np.float64)

    rows = compute_policy_comparison(
        y, p_sel, p_raw, amt, performing_yield, lgd, float(orig_cost), custom_thr, use_bayes
    )
    active = rows[-1]
    raw_050 = rows[1]
    lift_vs_050 = active["_net_value"] - raw_050["_net_value"]

    tab_sim, tab_audit, tab_surv = st.tabs(
        ["Decision simulator", "Leakage and calibration", "Survival and drift"]
    )

    with tab_sim:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Applications evaluated", f"{y.size:,}")
        c2.metric("Approval rate", active["Approval rate"])
        c3.metric("Realized default rate", active["Realized default rate"])
        c4.metric(
            "Net value / 10k apps",
            active["Net value / 10k apps (USD)"],
            delta=f"${lift_vs_050:,.0f} vs 0.50 cutoff",
        )

        st.subheader("Policy comparison")
        display_rows = [
            {k: v for k, v in r.items() if not k.startswith("_")}
            for r in rows
        ]
        st.dataframe(display_rows, use_container_width=True, hide_index=True)

        st.subheader("Net value curve by PD cutoff")
        grid, vals = compute_threshold_curve(
            y, p_sel, amt, performing_yield, lgd, float(orig_cost)
        )
        fig, ax = plt.subplots(figsize=(9.5, 4.2))
        ax.plot(grid, vals / 1e6, color="#1f6f8b", linewidth=2.2, label=cal_label)
        ax.axhline(0.0, color="#334155", linewidth=0.9)
        mean_bayes = float(np.mean(bayes_optimal_threshold(amt, performing_yield, lgd, float(orig_cost))))
        mark_t = mean_bayes if use_bayes else custom_thr
        ax.axvline(mark_t, color="#0f172a", linestyle="--", linewidth=1.2, label=f"Active cutoff ({mark_t:.3f})")
        ax.axvline(0.50, color="#b91c1c", linestyle=":", linewidth=1.2, label="Naive 0.50 cutoff")
        ax.set_xlabel("PD approval cutoff (approve if predicted PD < cutoff)")
        ax.set_ylabel("Net value per 10k applications ($M USD)")
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(fontsize=8.5, loc="lower left")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.markdown(
            "<div class='accent-note'>Break-even PD is computed per loan as "
            "<code>(loan_amnt * yield - origination_cost) / (loan_amnt * (yield + LGD))</code>. "
            "Historical calibration lags future default base-rate shifts by the 12-month embargo.</div>",
            unsafe_allow_html=True,
        )

    with tab_audit:
        if 2 in reports:
            st.subheader("Validation leakage audit (Phase 2)")
            p2 = reports[2]["strategies"]
            st.dataframe(
                [
                    {
                        "Strategy": "Naive 5-fold (censored as 0)",
                        "ROC-AUC": f"{p2['naive_5fold_censored_as_zero']['pooled']['roc_auc']:.4f}",
                        "ECE": f"{p2['naive_5fold_censored_as_zero']['pooled']['ece']:.4f}",
                        "Net value / 10k": f"${p2['naive_5fold_censored_as_zero']['pooled']['policy_bayes']['net_value_per_10k_usd']:,.0f}",
                    },
                    {
                        "Strategy": "Naive 5-fold (terminal only)",
                        "ROC-AUC": f"{p2['naive_5fold_terminal_only']['pooled']['roc_auc']:.4f}",
                        "ECE": f"{p2['naive_5fold_terminal_only']['pooled']['ece']:.4f}",
                        "Net value / 10k": f"${p2['naive_5fold_terminal_only']['pooled']['policy_bayes']['net_value_per_10k_usd']:,.0f}",
                    },
                    {
                        "Strategy": "Purged rolling-origin (12m embargo)",
                        "ROC-AUC": f"{p2['purged_rolling_origin_12m']['pooled']['roc_auc']:.4f}",
                        "ECE": f"{p2['purged_rolling_origin_12m']['pooled']['ece']:.4f}",
                        "Net value / 10k": f"${p2['purged_rolling_origin_12m']['pooled']['policy_bayes']['net_value_per_10k_usd']:,.0f}",
                    },
                ],
                use_container_width=True,
                hide_index=True,
            )

        for title, rel in (
            ("Leakage gap breakdown", "figures/phase2_leakage_gap.png"),
            ("Out-of-time reliability diagrams", "figures/phase4_reliability_diagrams.png"),
            ("Split conformal coverage under shift", "figures/phase5_conformal_coverage.png"),
        ):
            img_path = ROOT / rel
            if img_path.exists():
                st.subheader(title)
                st.image(str(img_path), use_container_width=True)

    with tab_surv:
        if 3 in reports:
            st.subheader("Survival modelling benchmarks (Phase 3)")
            models = reports[3]["models"]
            st.dataframe(
                [
                    {
                        "Model": v["model"],
                        "C-index (OOT)": f"{v['c_index_oot']:.4f}",
                        "IBS (36m)": f"{v['ibs_36m_oot']:.4f}",
                        "Mean RMST (36m)": f"{v['mean_rmst_36m']:.2f} mo",
                        "Train time (s)": f"{v['train_time_seconds']:.2f}",
                    }
                    for v in models.values()
                ],
                use_container_width=True,
                hide_index=True,
            )

        for title, rel in (
            ("Survival curves and IPCW Brier score", "figures/phase3_survival_curves.png"),
            ("Monthly PSI, KS drift, and conformal coverage decay", "figures/phase7_drift_dashboard.png"),
        ):
            img_path = ROOT / rel
            if img_path.exists():
                st.subheader(title)
                st.image(str(img_path), use_container_width=True)


if __name__ == "__main__":
    _render_app()
