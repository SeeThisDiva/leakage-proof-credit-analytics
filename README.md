<div align="center">

# Leakage-Proof Credit Analytics

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-43%20passed-2a9d8f?style=for-the-badge&logo=pytest&logoColor=white)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate?style=for-the-badge)](LICENSE)
[![Streamlit App](https://img.shields.io/badge/UI-Streamlit%20Simulator-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](app/simulator.py)

<p><b>Leakage-proof credit default &amp; survival ML pipeline: purged rolling-origin splits, probability calibration, conformal prediction, drift monitoring, and a USD risk simulator.</b></p>

<p>
  <a href="#what-this-project-does">What It Does</a> &bull;
  <a href="#interactive-simulator-preview">Simulator Preview</a> &bull;
  <a href="#quick-start-5-steps">Quick Start</a> &bull;
  <a href="#benchmark-results">Benchmarks</a> &bull;
  <a href="#where-this-breaks-known-limitations">Limitations</a>
</p>

</div>

---

> **One-line finding:** Naive 5-fold CV (treating active loans as non-default) inflated ROC-AUC by `+0.0493` and overstated net expected portfolio value by `+$7.92M` per 10,000 loans; out-of-time, calibrated Venn-ABERS + OOF cost-grid thresholding earned `+$2.27M` per 10,000 applications (`+$853K` over F1-optimal and `+$10.36M` over fixed `0.50` thresholding).

## What This Project Does

Most credit-risk tutorials shuffle loans randomly into train/test splits and stop at ROC-AUC. Real lenders cannot peek into the future, ignore active loans whose outcomes are not finished yet, or approve loans using arbitrary `0.50` probability cutoffs. This project builds the honest alternative in plain Python:

- **Catches data leakage before training:** Quarantines 41 post-origination columns (payments, recoveries, credit pulls, hardship, settlements) so models only ever see information available the day a loan was issued.
- **Handles time and unfinished loans properly:** Uses purged rolling-origin splits with a 12-month maturity embargo, point-in-time administrative censoring for survival models (`Kaplan-Meier`, `CoxPHFitter`, discrete-time hazard `LightGBM`), and checks where probability calibration and conformal prediction break under future shift.
- **Turns risk scores into USD decisions:** Optimizes approval cutoffs for actual portfolio profit (yield on performing loans minus charge-off loss and origination cost) and ships an interactive **Streamlit** dashboard so anyone can test assumptions live.

## Interactive Simulator Preview

![Temporal Credit Risk Simulator](figures/phase8_simulator_preview.png)

## Pipeline Architecture

```mermaid
flowchart LR
    A["Raw LendingClub CSV.gz<br/>(2012-2018 slice)"] --> B["Phase 1: Polars Lazy Scan<br/>41-col Leakage Quarantine"]
    B --> C["Phase 2: Purged Rolling-Origin CV<br/>vs Naive 5-Fold Leakage Audit"]
    B --> D["Phase 3: Survival Analysis<br/>Admin-Censored KM / CoxPH / Hazard LGBM"]
    C --> E["Phase 4: Calibration Audit<br/>Raw / Platt / Isotonic / Venn-ABERS"]
    E --> F["Phase 5: Split Conformal<br/>Exact Quantile vs MAPIE Parity"]
    E --> G["Phase 6: USD Cost Optimizer<br/>Bayes & OOF Cost-Grid Policies"]
    F --> H["Phase 7: Drift Monitor<br/>Monthly PSI / KS vs Coverage Decay"]
    G --> I["Phase 8: Streamlit Simulator<br/>& Reproducible CLI Runner"]
    H --> I
```

## Quick Start (5 Steps)

New to GitHub? You do not need Git installed to try this project—just click the green **`<> Code`** button at the top of this page and choose **`Download ZIP`**, extract it, and open a terminal inside the folder.

1. **Download the code** (via ZIP above, or with Git):
   ```bash
   git clone https://github.com/SeeThisDiva/leakage-proof-credit-analytics.git
   cd leakage-proof-credit-analytics
   ```

2. **Install Python dependencies** (Python 3.11+ recommended):

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\pip.exe install -r requirements.txt
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Add the LendingClub dataset** (free Kaggle account required):
   - Download `accepted_2007_to_2018Q4.csv.gz` from [Kaggle: LendingClub Loan Data](https://www.kaggle.com/datasets/wordsforthewise/lending-club).
   - Place the file at `data/raw/accepted_2007_to_2018Q4.csv.gz`. *(The `data/` folder is git-ignored so large files are never pushed to GitHub.)*

4. **Run the full pipeline and test suite** (`~2.5 min`, peak RAM `~1.4 GB` on CPU):

   **Windows (PowerShell):**
   ```powershell
   .\.venv\Scripts\python.exe -m src.pipeline.run_all
   .\.venv\Scripts\pytest.exe -v
   ```

   **macOS / Linux (with `.venv` active):**
   ```bash
   python -m src.pipeline.run_all
   pytest -v
   ```

5. **Launch the interactive simulator** and open `http://localhost:8501` in your browser:
   ```powershell
   # Windows (PowerShell)
   .\.venv\Scripts\streamlit.exe run app/simulator.py

   # macOS / Linux (with .venv active)
   streamlit run app/simulator.py
   ```

*(Optional shortcut if you have `make` installed: `make test`, `make reproduce`, `make reproduce-fast`, `make app`.)*

## Project Map

```text
leakage-proof-credit-analytics/
├── app/simulator.py            # Interactive Streamlit USD cost-threshold simulator
├── configs/config.yaml         # Single config: seed, date bounds, embargo, USD cost matrix
├── src/pipeline/
│   ├── schema.py               # Whitelisted origination features & 41-col leakage quarantine
│   ├── ingest.py               # Memory-safe Polars lazy CSV.gz -> compressed Parquet
│   ├── metrics.py              # From-scratch ROC-AUC, PR-AUC, Brier, ECE, Bayes USD math
│   ├── splits.py               # Purged rolling-origin splitter & naive CV leakage audit
│   ├── survival.py             # Admin censoring, KM, CoxPHFitter, Discrete-Time Hazard LGBM
│   ├── calibration.py          # Platt (scratch), Isotonic, Venn-ABERS, 5-fold OOF cache
│   ├── conformal.py            # Exact split conformal wrapper verified against MAPIE
│   ├── optimizer.py            # USD cost-matrix & F1 threshold optimizer
│   ├── drift.py                # From-scratch PSI/KS monitor joined with coverage decay
│   └── run_all.py              # Unified Phases 1-7 runner producing reports/metrics_phase_8.json
├── tests/                      # 43 pytest leakage, math, parity, UI & stress tests
├── figures/                    # Generated benchmark charts & simulator screenshot
├── reports/                    # Saved JSON metrics, runtimes, peak RSS & config snapshots
├── AUDIT_REPORT.md             # Full 15-defect stress-test audit & remediation catalog
└── decisions_and_failures.md   # Engineering log of leaks caught & failed hypotheses
```

<details>
<summary><b>Plain-English Glossary (click to expand)</b></summary>

- **Data Leakage:** Accidentally giving a model clues from the future (such as total payments made after a loan was issued), making test scores look artificially high.
- **Right-Censoring:** A loan that is still active (`Current`) when data was collected—we know it has not defaulted *yet*, so marking it "paid safely" (`0`) corrupts training.
- **Purged Rolling-Origin CV:** Training only on past cohorts, skipping a 12-month embargo buffer so labels can mature, and testing on future cohorts.
- **Administrative Censoring:** Cutting off training outcomes strictly at a historical calendar date (`2015-12-31`) so zero future defaults leak into survival models.
- **ECE (Expected Calibration Error):** Measures how closely predicted probabilities match reality (e.g., among loans scored `20%` risk, do `~20%` actually default?). Lower is better.
- **Venn-ABERS:** A probability calibration method built on isotonic regression that avoids overconfident predictions while outputting narrow probability bounds.
- **Conformal Prediction:** Wraps a classifier to output prediction sets (`{0}`, `{1}`, or `{0, 1}`) targeting a chosen coverage guarantee (here `90%`) when data stays exchangeable.
- **PSI / KS (Population Stability Index / Kolmogorov-Smirnov):** Statistics that measure how much feature or risk-score distributions shift between past and future months.

</details>

## Benchmark Results

### A. Leakage Audit: Naive 5-Fold CV vs Purged Rolling-Origin Splits
| Validation Strategy | ROC-AUC | PR-AUC | Brier Score | ECE | Est. Net Value / 10k Loans ($) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive 5-Fold CV (Censored = 0, 2012–2018) | 0.7529 | 0.2847* | 0.0948 | 0.0054 | +$9,644,595 |
| Naive 5-Fold CV (Terminal Only, 2012–2017) | 0.7182 | 0.3879 | 0.1454 | 0.0037 | +$3,832,624 |
| Purged Rolling-Origin (Embargo = 12m, 2015–2017 OOT) | 0.7037 | 0.3846 | 0.1590 | 0.0599 | +$1,724,255 |
| **Phantom Gap (Censored=0 − Purged)** | **+0.0493** | **-0.0999*** | **-0.0643** | **-0.0546** | **+$7,920,340** |
| **Phantom Gap (Terminal Naive − Purged)** | **+0.0145** | **+0.0033** | **-0.0137** | **-0.0562** | **+$2,108,369** |

*\*PR-AUC is mechanically lower on the Censored=0 run because treating 41.0% right-censored loans as negatives drops the base rate from 21.76% (OOT terminal) to 11.85%.*

![Leakage gap breakdown](figures/phase2_leakage_gap.png)

### B. Survival Modelling (Administratively Censored Train @ 2015-12-31)
| Model | Concordance Index (C-index) | Integrated Brier Score (36m) | Mean RMST (36m) | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: |
| Kaplan-Meier (Baseline) | 0.5000 | 0.1156 | 32.57 mo | 0.02 |
| `lifelines` CoxPHFitter (Reference) | 0.6899 | 0.1108 | 32.80 mo | 1.15 |
| Discrete-Time Hazard LightGBM (Custom) | 0.6908 | 0.1109 | 33.08 mo | 4.09 |

*Training loans (2012–2015) are administratively censored strictly at `2015-12-31` so zero 2016–2019 events leak into training or IPCW censoring weights. In our snapshot-leakage ablation, leaving `2019-03-01` outcomes uncensored leaked `12,847 / 19,910` (`64.5%`) future events into training and artificially deflated Hazard LGBM IBS from `0.1109` to `0.0484` (C-index `0.6908 -> 0.7032`).*

### C. Out-of-Time Calibration & Conformal Coverage (Target = 90%)
| Test Cohort | Raw ECE | Platt ECE | Isotonic ECE | Venn-ABERS ECE | Empirical Coverage (Raw / VA) | PSI Drift Flag (Feature / Score) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Window 1 (2015) | 0.0580 | 0.0597 | 0.0600 | 0.0569 | 86.4% / 88.2% | WARNING / OK |
| Window 2 (2016) | 0.0778 | 0.0481 | 0.0480 | 0.0462 | 86.3% / 86.3% | WARNING / OK |
| Window 3 (2017) | 0.0546 | 0.0368 | 0.0363 | 0.0351 | 86.8% / 87.2% | ALERT / OK |
| **Pooled OOT (2015–2017)** | **0.0637** | **0.0501** | **0.0500** | **0.0478** | **Below 90% in 36/36 mo** | **ALERT (2017) / OK** |

*Proper-train vs calibration splits occur on strict calendar month boundaries with zero shared month. Exchangeable controls achieved `89.5%`, `90.5%`, and `90.1%` coverage; exact order-statistic split conformal (`k = ceil((n + 1)(1 - alpha))`) matched `MAPIE` `SplitConformalClassifier` on **100.00%** of prediction sets (`coverage_abs_diff = 0.0`). Conformal calibration for Platt and Venn-ABERS uses 5-fold out-of-fold calibrated scores inside `cal_idx` to avoid in-sample calibration reuse.*

### D. Business Decision Impact (Unsecured Personal Loan Portfolio, USD)
*Cost assumptions documented in `configs/config.yaml` (native LendingClub loan amounts, avg ~$15,000, 16% performing net interest margin, 75% loss-given-default on charge-offs, $150 origination cost per approved loan). All learned cutoffs were fit strictly on out-of-fold calibration sets.*

| Policy | Approval Rate | Realized Default Rate | Net Expected Value / 10k Apps ($) |
| :--- | :---: | :---: | :---: |
| Approve All | 100.0% | 21.76% | -$9,224,304 |
| Uncalibrated LightGBM (0.50 cutoff) | 98.3% | 21.21% | -$8,081,633 |
| Uncalibrated LightGBM (F1-optimal, cal fold) | 62.3% | 14.00% | +$1,421,482 |
| Uncalibrated LightGBM (cost-grid, cal fold) | 56.0% | 12.91% | +$2,131,496 |
| Platt + Bayes per-loan | 54.0% | 13.07% | +$1,872,845 |
| Isotonic + Bayes per-loan | 53.8% | 13.16% | +$1,749,401 |
| Venn-ABERS + Bayes per-loan | 53.1% | 13.08% | +$1,793,096 |
| **Venn-ABERS + cost-grid (cal fold OOF)** | **53.7%** | **12.65%** | **+$2,274,536** |

![Net USD value curve vs PD approval threshold](figures/phase6_cost_profit_curve.png)

<details>
<summary><b>More Generated Figures (Survival, Reliability, Conformal &amp; Drift)</b></summary>

- **Phase 3 — Survival Curves &amp; IPCW Brier Score**
  ![Survival curves and IPCW Brier score](figures/phase3_survival_curves.png)
- **Phase 4 — Out-of-Time Reliability Diagrams**
  ![OOT reliability diagrams](figures/phase4_reliability_diagrams.png)
- **Phase 5 — Split Conformal Coverage Under Temporal Shift**
  ![Monthly conformal coverage vs 90% target](figures/phase5_conformal_coverage.png)
- **Phase 7 — Monthly PSI, KS Drift &amp; Coverage Decay Dashboard**
  ![Temporal drift dashboard](figures/phase7_drift_dashboard.png)

</details>

## Where This Breaks (Known Limitations)
- **Conformal exchangeability failure under temporal shift:** Marginal coverage held at `89.5%–90.5%` on exchangeable controls, yet dropped below the 90% target in **all 36 out of 36** out-of-time months (`2015-01` through `2017-12`, averaging `86.3%–88.2%`). Worse, default-class (`y=1`) conditional coverage collapsed to **`33.3%–44.1%`** while non-default coverage stayed near 100%, exposing how marginal LAC coverage hides minority-class failure.
- **Isotonic regression overfits small calibration windows:** Isotonic reached `ECE = 0.0000` in-calibration, yet degraded out-of-time (`ECE 0.0500`, `log-loss 0.4944`, `ROC-AUC 0.6956`) relative to Venn-ABERS (`0.0478`, `0.4910`) and Platt scaling (`0.0501`, `0.4913`).
- **Predicted-score PSI misses label/prior shift:** Score PSI (computed against each OOT cohort's own deployed fold calibration baseline) stayed `"OK"` (`< 0.10`, mean `0.014`–`0.034`) across all three OOT windows and showed weak correlation (`r = +0.1015`) with monthly conformal coverage decay, even while feature PSI triggered `WARNING` (`int_rate`, `revol_util`) and `ALERT` (`application_type` PSI `1.107` in 2017 after `Joint App` rollout).
- **Persistent calibration lag from embargoed base-rate shift:** Historical calibrators reduced bias from `-0.0624` to `-0.0465`, meaning the analytical Bayes threshold (`~0.157`) remained more aggressive than the ex-post OOT peak (`~0.11`, ~$3.0M).
- **Competing risks & feature availability shift:** `Fully Paid` loans are treated as non-default closures (cause-specific hazard assumption), and post-2012/2015 credit-bureau fields were excluded from `ORIGINATION_FEATURES` to avoid year-proxy null-pattern leakage.

## Audit & Engineering Logs
- [`AUDIT_REPORT.md`](AUDIT_REPORT.md) — Full end-to-end stress-test audit report (15 defects identified, fixed, and verified)
- [`decisions_and_failures.md`](decisions_and_failures.md) — Every leakage bug caught, failed hypothesis, and architectural trade-off

## License
Released under the [MIT License](LICENSE).
