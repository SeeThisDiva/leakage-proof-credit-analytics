# Temporal Credit Risk & Survival Pipeline

A leakage-proof credit default and survival modelling engine proving how naive random splits inflate risk metrics, how probability calibration and split conformal prediction behave under temporal shift, and how cost-matrix optimization translates probabilities into net USD ($) portfolio value.

> **One-line finding:** Naive 5-fold CV (treating active loans as non-default) inflated ROC-AUC by `+0.0493` and overstated net expected portfolio value by `+$7.92M` per 10,000 loans; out-of-time, calibrated Venn-ABERS + analytical Bayes thresholding earned `+$2.29M` per 10,000 applications (`+$1.17M` over F1-optimal and `+$10.42M` over fixed `0.50` thresholding).

## 1. Benchmark Results

### A. Leakage Audit: Naive 5-Fold CV vs Purged Rolling-Origin Splits
| Validation Strategy | ROC-AUC | PR-AUC | Brier Score | ECE | Est. Net Value / 10k Loans ($) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive 5-Fold CV (Censored = 0, 2012–2018) | 0.7529 | 0.2847* | 0.0948 | 0.0054 | +$9,644,595 |
| Naive 5-Fold CV (Terminal Only, 2012–2017) | 0.7182 | 0.3879 | 0.1454 | 0.0037 | +$3,832,624 |
| Purged Rolling-Origin (Embargo = 12m, 2015–2017 OOT) | 0.7037 | 0.3846 | 0.1590 | 0.0599 | +$1,724,255 |
| **Phantom Gap (Censored=0 − Purged)** | **+0.0493** | **-0.0999*** | **-0.0643** | **-0.0546** | **+$7,920,340** |
| **Phantom Gap (Terminal Naive − Purged)** | **+0.0145** | **+0.0033** | **-0.0137** | **-0.0562** | **+$2,108,369** |

*\*PR-AUC is mechanically lower on the Censored=0 run because treating 41.0% right-censored loans as negatives drops the base rate from 21.76% (OOT terminal) to 11.85%.*

### B. Survival Modelling (Right-Censored Loans Included)
| Model | Concordance Index (C-index) | Integrated Brier Score (36m) | Mean RMST (36m) | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: |
| Kaplan-Meier (Baseline) | 0.5000 | 0.0525 | 32.20 mo | 0.02 |
| `lifelines` CoxPHFitter (Reference) | 0.6942 | 0.0492 | 32.42 mo | 1.28 |
| Discrete-Time Hazard LightGBM (Custom) | 0.7032 | 0.0484 | 32.48 mo | 7.74 |

### C. Out-of-Time Calibration & Conformal Coverage (Target = 90%)
| Test Cohort | Raw ECE | Platt ECE | Isotonic ECE | Venn-ABERS ECE | Empirical Coverage (Raw / VA) | PSI Drift Flag (Feature / Score) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Window 1 (2015) | 0.0594 | 0.0582 | 0.0590 | 0.0564 | 86.7% / 87.0% | WARNING / OK |
| Window 2 (2016) | 0.0786 | 0.0493 | 0.0496 | 0.0479 | 86.2% / 87.5% | WARNING / OK |
| Window 3 (2017) | 0.0546 | 0.0351 | 0.0338 | 0.0330 | 86.7% / 87.0% | ALERT / OK |
| **Pooled OOT (2015–2017)** | **0.0647** | **0.0499** | **0.0504** | **0.0485** | **Below 90% in 36/36 mo** | **ALERT (2017) / OK** |

*Exchangeable control (random 50/50 within each calibration fold) achieved 90.7%, 89.3%, and 90.2% coverage; out-of-time parity vs `MAPIE` `SplitConformalClassifier` matched 99.98% of prediction sets exactly.*

### D. Business Decision Impact (Unsecured Personal Loan Portfolio, USD)
*Cost assumptions documented in `configs/config.yaml` (native LendingClub loan amounts, avg ~$15,000, 16% performing net interest margin, 75% loss-given-default on charge-offs, $150 origination cost per approved loan). All learned cutoffs were fit strictly on in-fold calibration sets.*

| Policy | Approval Rate | Realized Default Rate | Net Expected Value / 10k Apps ($) |
| :--- | :---: | :---: | :---: |
| Approve All | 100.0% | 21.76% | -$9,224,304 |
| Uncalibrated LightGBM (0.50 cutoff) | 98.4% | 21.23% | -$8,125,334 |
| Uncalibrated LightGBM (F1-optimal, cal fold) | 64.3% | 14.49% | +$1,117,641 |
| Uncalibrated LightGBM (cost-grid, cal fold) | 55.7% | 12.91% | +$2,123,061 |
| Platt + Bayes per-loan | 54.1% | 13.12% | +$1,836,970 |
| **Venn-ABERS + Bayes per-loan** | **50.3%** | **12.36%** | **+$2,290,210** |

## 2. Where This Breaks (Known Limitations)
- **Conformal exchangeability failure under temporal shift:** Marginal coverage held at 89.3%–90.7% on exchangeable controls, yet dropped below the 90% target in **all 36 out of 36** out-of-time months (`2015-01` through `2017-12`, averaging 86.2%–87.5%). Worse, default-class (`y=1`) conditional coverage collapsed to **34.5%–45.6%** while non-default coverage stayed near 100%, exposing how marginal LAC coverage hides minority-class failure.
- **Isotonic regression overfits small calibration windows:** Isotonic reached `ECE = 0.0000` in-calibration, yet degraded out-of-time (`ECE 0.0504`, `log-loss 0.4933`, `ROC-AUC 0.6959`) relative to both Venn-ABERS (`0.0485`, `0.4910`) and Platt scaling (`0.0499`, `0.4911`).
- **Predicted-score PSI misses label/prior shift:** Score PSI stayed `"OK"` (`< 0.10`, mean `0.020`–`0.055`) across all three OOT windows and showed near-zero correlation (`r = +0.0629`) with monthly conformal coverage decay, even while feature PSI triggered `WARNING` (`int_rate`, `revol_util`) and `ALERT` (`application_type` PSI `1.107` in 2017 after `Joint App` rollout) and realized default rates climbed by `+2.4` to `+5.1` percentage points.
- **Persistent calibration lag from embargoed base-rate shift:** Historical calibrators reduced bias from `-0.0638` to `-0.0472`, meaning the analytical Bayes threshold (`~0.157`) remained slightly more aggressive than the ex-post OOT peak (`~0.11`, ~$3.0M).
- **Competing risks & feature availability shift:** `Fully Paid` loans are treated as non-default closures (cause-specific hazard assumption), and post-2012/2015 credit-bureau fields were excluded from `ORIGINATION_FEATURES` to avoid year-proxy null-pattern leakage.

## 3. Generated Figures
- [`figures/phase2_leakage_gap.png`](figures/phase2_leakage_gap.png) — Naive 5-Fold CV vs Purged Rolling-Origin leakage delta
- [`figures/phase3_survival_curves.png`](figures/phase3_survival_curves.png) — Grade-stratified survival curves & IPCW Brier over time
- [`figures/phase4_reliability_diagrams.png`](figures/phase4_reliability_diagrams.png) — OOT reliability diagrams across 2015–2017
- [`figures/phase5_conformal_coverage.png`](figures/phase5_conformal_coverage.png) — Monthly marginal & default-class conformal coverage vs 90% target
- [`figures/phase6_cost_profit_curve.png`](figures/phase6_cost_profit_curve.png) — Net USD value per 10k apps vs PD approval cutoff
- [`figures/phase7_drift_dashboard.png`](figures/phase7_drift_dashboard.png) — Monthly feature PSI, KS statistic, and score PSI vs coverage decay

## 4. Reproduce Everything
```bash
make test             # Run full pytest suite
make reproduce        # Run Phases 1-7 end-to-end + pytest
make reproduce-fast   # Run Phases 2-7 from cached Parquet + pytest
make app              # Launch Streamlit simulator (app/simulator.py)
```

## 5. Build & Failure Log
See [`decisions_and_failures.md`](decisions_and_failures.md) for every leakage bug caught, failed hypothesis, and architectural trade-off.
