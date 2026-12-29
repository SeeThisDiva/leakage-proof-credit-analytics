"""Unified Phase 1-7 reproducibility runner writing reports/metrics_phase_8.json."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from src.pipeline.calibration import run_phase4
from src.pipeline.conformal import run_phase5
from src.pipeline.drift import run_phase7
from src.pipeline.ingest import _collect_hardware_info, run_phase1
from src.pipeline.optimizer import run_phase6
from src.pipeline.schema import CONFIG_PATH, PROJECT_ROOT, get_peak_rss_mb
from src.pipeline.splits import run_phase2
from src.pipeline.survival import run_phase3


def run_all(
    skip_ingest: bool = False, config_path: Path = CONFIG_PATH
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    steps: list[tuple[str, Any]] = []
    processed_path = PROJECT_ROOT / cfg["data"]["processed_path"]
    phase1_report = PROJECT_ROOT / "reports" / "metrics_phase_1.json"
    if not skip_ingest or not processed_path.exists() or not phase1_report.exists():
        steps.append(("phase_1_ingest", run_phase1))
    else:
        print("Skipping Phase 1 ingest (using existing loans.parquet and metrics_phase_1.json).")

    steps.extend(
        [
            ("phase_2_splits", run_phase2),
            ("phase_3_survival", run_phase3),
            ("phase_4_calibration", run_phase4),
            ("phase_5_conformal", run_phase5),
            ("phase_6_optimizer", run_phase6),
            ("phase_7_drift", run_phase7),
        ]
    )

    timings: dict[str, float] = {}
    phase_summaries: dict[str, dict[str, Any]] = {}

    for label, fn in steps:
        print(f"[run_all] Running {label} ...")
        ts = time.perf_counter()
        res = fn(config_path=config_path)
        elapsed = round(time.perf_counter() - ts, 2)
        timings[label] = elapsed
        phase_summaries[label] = {
            "runtime_seconds": elapsed,
            "peak_rss_mb": res.get("peak_rss_mb"),
        }
        print(f"[run_all] Finished {label} in {elapsed:.2f}s (peak RSS {res.get('peak_rss_mb')} MB)")

    total_s = round(time.perf_counter() - t0, 2)
    peak_mb = get_peak_rss_mb()

    # Load headline snapshots from reports/metrics_phase_1..7.json
    def _load(n: int) -> dict[str, Any]:
        with (PROJECT_ROOT / "reports" / f"metrics_phase_{n}.json").open("r", encoding="utf-8") as fh:
            return json.load(fh)

    p1, p2, p3, p4, p5, p6, p7 = (_load(i) for i in range(1, 8))
    summary = {
        "phase": 8,
        "seed": int(cfg["seed"]),
        "config_snapshot": cfg,
        "hardware": _collect_hardware_info(),
        "skip_ingest": skip_ingest,
        "runtime_seconds": total_s,
        "peak_rss_mb": peak_mb,
        "peak_rss_limit_mb": 4096,
        "phase_timings_seconds": timings,
        "phase_runs": phase_summaries,
        "headline_metrics": {
            "sampled_rows": p1["sampled_row_count"],
            "censor_rate_overall": p1["censoring_summary"]["overall_censor_rate"],
            "leakage_roc_auc_gap_censored_as_zero": p2["inflation_deltas"]["naive_censored_minus_purged"]["roc_auc"],
            "leakage_usd_gap_censored_as_zero_per_10k": p2["inflation_deltas"]["naive_censored_minus_purged"]["net_value_per_10k_usd_bayes"],
            "hazard_lgbm_c_index": p3["models"]["discrete_time_hazard_lgbm"]["c_index_oot"],
            "hazard_lgbm_ibs_36m": p3["models"]["discrete_time_hazard_lgbm"]["ibs_36m_oot"],
            "raw_oot_ece": p4["pooled_oot"]["raw"]["ece"],
            "venn_abers_oot_ece": p4["pooled_oot"]["venn_abers"]["ece"],
            "conformal_months_below_90_raw": len(p5["months_below_target_raw"]),
            "best_calibrated_policy": p6["lifts"]["best_calibrated_policy"],
            "best_calibrated_usd_per_10k": p6["pooled_oot_policies"][p6["lifts"]["best_calibrated_policy"]]["net_value_per_10k_usd"],
            "drift_corr_psi_vs_coverage": p7["corr_score_psi_vs_conformal_coverage"],
        },
    }

    out_path = PROJECT_ROOT / "reports" / "metrics_phase_8.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== Reproducibility Run Summary ===")
    print(f"{'Phase':24s} {'Runtime (s)':>12s} {'Peak RSS (MB)':>15s}")
    for label, meta in phase_summaries.items():
        print(f"{label:24s} {meta['runtime_seconds']:12.2f} {str(meta['peak_rss_mb']):>15s}")
    print(f"{'TOTAL':24s} {total_s:12.2f} {peak_mb:15.2f}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run temporal-credit-survival Phases 1-7.")
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Skip Phase 1 CSV ingestion if data/processed/loans.parquet exists.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()
    run_all(skip_ingest=args.skip_ingest, config_path=args.config)


if __name__ == "__main__":
    main()
