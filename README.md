# Temporal Credit Risk & Survival Pipeline

A leakage-proof credit default and survival modelling engine proving how naive random splits inflate risk metrics, how probability calibration and split conformal prediction behave under temporal shift, and how cost-matrix optimization translates probabilities into net USD ($) portfolio value.

> **One-line finding (update after Phase 6):** Naive 5-fold CV inflated ROC-AUC by `+TBD` and overstated net expected portfolio value by `$TBD` per 10,000 loans; calibrated out-of-time cost optimization recovered `$TBD` vs default F1 thresholding.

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
| Test Cohort | Raw ECE | Platt ECE | Isotonic ECE | Venn-ABERS ECE | Empirical Coverage | PSI Drift Flag |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Window 1 (2015) | 0.0594 | 0.0582 | 0.0590 | 0.0564 | TBD% | TBD |
| Window 2 (2016) | 0.0786 | 0.0493 | 0.0496 | 0.0479 | TBD% | TBD |
| Window 3 (2017) | 0.0546 | 0.0351 | 0.0338 | 0.0330 | TBD% | TBD |
| **Pooled OOT (2015–2017)** | **0.0647** | **0.0499** | **0.0504** | **0.0485** | **TBD%** | **TBD** |

### D. Business Decision Impact (Unsecured Personal Loan Portfolio, USD)
*Cost assumptions documented in `configs/config.yaml` (e.g., avg ticket $15,000, interest margin on performing loans vs loss-given-default on charge-offs).*

| Policy | Approval Rate | Realized Default Rate | Net Expected Value / 10k Apps ($) |
| :--- | :---: | :---: | :---: |
| Approve All | 100% | TBD% | TBD |
| Uncalibrated LightGBM (0.50 threshold) | TBD% | TBD% | TBD |
| Uncalibrated LightGBM (F1-optimal) | TBD% | TBD% | TBD |
| **Calibrated + Cost-Optimal Policy** | **TBD%** | **TBD%** | **TBD%** |

## 2. Where This Breaks (Known Limitations)
*Document honest failure modes discovered during runs: e.g., conformal exchangeability breakdown during macroeconomic regime shifts, isotonic calibration overfitting on small calibration windows, and label maturity bias on recent originations.*

## 3. Reproduce Everything
```bash
make test
make reproduce
streamlit run app/simulator.py
```

## 4. Build & Failure Log
See [`decisions_and_failures.md`](decisions_and_failures.md) for every leakage bug caught, failed hypothesis, and architectural trade-off.
