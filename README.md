# Temporal Credit Risk & Survival Pipeline

A leakage-proof credit default and survival modelling engine proving how naive random splits inflate risk metrics, how probability calibration and split conformal prediction behave under temporal shift, and how cost-matrix optimization translates probabilities into net USD ($) portfolio value.

> **One-line finding (update after Phase 6):** Naive 5-fold CV inflated ROC-AUC by `+TBD` and overstated net expected portfolio value by `$TBD` per 10,000 loans; calibrated out-of-time cost optimization recovered `$TBD` vs default F1 thresholding.

## 1. Benchmark Results

### A. Leakage Audit: Naive 5-Fold CV vs Purged Rolling-Origin Splits
| Validation Strategy | ROC-AUC | PR-AUC | Brier Score | ECE | Est. Net Value / 10k Loans ($) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive 5-Fold CV (Leaky) | TBD | TBD | TBD | TBD | TBD |
| Purged Rolling-Origin (Embargo = 12m) | TBD | TBD | TBD | TBD | TBD |
| **Phantom Inflation Gap** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** |

### B. Survival Modelling (Right-Censored Loans Included)
| Model | Concordance Index (C-index) | Integrated Brier Score | Train Time (s) |
| :--- | :---: | :---: | :---: |
| Kaplan-Meier (Baseline) | TBD | TBD | TBD |
| `lifelines` CoxPHFitter (Reference) | TBD | TBD | TBD |
| Discrete-Time Hazard LightGBM (Custom) | TBD | TBD | TBD |

### C. Out-of-Time Calibration & Conformal Coverage (Target = 90%)
| Test Cohort | Raw ECE | Platt ECE | Isotonic ECE | Venn-ABERS ECE | Empirical Coverage | PSI Drift Flag |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Window 1 | TBD | TBD | TBD | TBD | TBD% | TBD |
| Window 2 | TBD | TBD | TBD | TBD | TBD% | TBD |
| Window 3 | TBD | TBD | TBD | TBD | TBD% | TBD |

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
