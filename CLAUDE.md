# Agent Operating Rules — temporal-credit-survival

## Mission
Build a reproducible, leakage-proof temporal credit risk and survival pipeline in Python. Every core statistical component (purged rolling-origin splitter, ECE/Brier, split conformal wrapper, USD ($) cost-matrix optimizer, PSI/KS drift checks) must be implemented from scratch in NumPy/Python first, then verified against reference libraries (`lifelines`, `MAPIE`, `scikit-learn`).

## Hard Technical Constraints
1. **Memory & Disk Discipline:** Never load the raw multi-GB CSV with Pandas. Use Polars lazy scans (`pl.scan_csv`) or DuckDB to filter, type-cast, and write compressed Parquet (`data/processed/loans.parquet`). Keep peak RAM under 4 GB and target a reproducible slice of ~250k–300k loans (2012–2018 originations) so all phases run fast on a standard CPU.
2. **Zero Silent Leakage:**
   - Strictly separate `ORIGINATION_FEATURES` (known at `issue_d`) from `POST_ORIGINATION_COLUMNS` (`last_pymnt_d`, `last_pymnt_amnt`, `total_pymnt`, `total_rec_prncp`, `total_rec_int`, `recoveries`, `collection_recovery_fee`, `out_prncp`, `last_fico_range_high`, `last_fico_range_low`, `debt_settlement_flag`, `hardship_flag`, `pymnt_plan`).
   - `POST_ORIGINATION_COLUMNS` may ONLY be used to derive survival duration (`duration_months`) and outcome labels—never inside the feature matrix `X`.
   - Never fit imputers, scalers, encoders, or calibrators outside a training fold.
3. **Tests Before Models:** Phase 1 must produce passing `pytest` leakage and schema tests before any model code is written.
4. **Reproducibility:** Set fixed seeds (`SEED = 42`) across `random`, `numpy`, and `lightgbm`. Save every phase's metrics, timings, hardware info, and config snapshot to `reports/metrics_phase_<N>.json`.
5. **Honest Reporting:** Never hide negative results. If isotonic calibration degrades out-of-time or conformal coverage drops below 90% under temporal shift, record it clearly and log the finding in `decisions_and_failures.md`.

## Workflow Protocol
- Work strictly one phase at a time.
- STOP at the end of each phase, run `pytest`, print the exact metrics and memory/runtime stats, and wait for human approval before starting the next phase.
- Whenever a bug takes more than one debugging cycle or a modelling assumption breaks, append an entry to `decisions_and_failures.md`.
