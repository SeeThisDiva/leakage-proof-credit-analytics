# Project #3: Leakage-Proof Temporal Tabular & Survival Pipeline — Complete Guide

This guide packages everything you need before launching your AI coding agent: the Data Science safety rules, the full Project #3 blueprint, the 5-minute local setup instructions, and the copy-paste kickoff prompt.

---

## Part 1: Before You Run Your AI Agent (DS Safety Rules)

Four rules to enforce before pasting any kickoff prompt—they prevent the silent failures that turn agent-built Data Science repos into resume red flags:

1. **Freeze your split and leakage tests first.** Never let an agent write feature engineering before an automated test proves zero future timestamps, zero target leakage, and zero scaler/imputer fitting on validation folds.
2. **Lock random seeds and log hardware.** Every script must set fixed seeds (`random`, `numpy`, `lightgbm`, `torch`) and record CPU/RAM/runtime alongside metrics so every chart in your README is reproducible in one command.
3. **Cap memory explicitly.** Use Polars lazy frames or DuckDB queries on Parquet files instead of loading multi-GB CSVs straight into Pandas, so a stray join does not crash a 16 GB machine.
4. **Keep a `decisions_and_failures.md` log.** Every bug, leaked feature, or model that lost to a simpler baseline goes into this file—this is where your sharpest interview answers come from.

---

## Part 2: Project #3 Overview & Blueprint

| Field | Details |
| :--- | :--- |
| **Time** | 3 to 4 weeks (~10 hrs/week with an AI coding agent) |
| **Difficulty** | Medium-high |
| **Cost** | $0 (Free) |
| **Signals** | Core DS, Credit/Fintech Risk, Churn/Retention, MLOps & Reliability |

Build an end-to-end temporal risk and survival modelling engine on real timestamped, right-censored data—implementing purged rolling-origin cross-validation, probability calibration, conformal prediction intervals, a business cost-matrix decision optimizer, and a lightweight drift monitor. Then prove quantitatively how naive random k-fold CV inflates metrics and loses money in production.

### Why It Lands
Almost every tabular ML repo on GitHub uses `train_test_split(shuffle=True)`, reports an uncalibrated ROC-AUC, and stops. Real risk, lending, and subscription-retention teams (at fintechs, banks, and SaaS companies) care about *when* an event happens, how to handle active customers whose outcomes are still censored, whether a predicted 0.20 risk actually defaults 20% of the time, and what threshold maximises expected USD ($) profit. Packaging temporal hygiene, survival curves, conformal coverage, and drift detection into one reproducible pipeline hits four interview rounds at once.

### Why LendingClub Is the Recommended Dataset
LendingClub (`accepted_2007_to_2018Q4.csv.gz` from Kaggle: `wordsforthewise/lending-club`) gives you:
- Real origination dates (`issue_d`) for true rolling-origin splits.
- Real right-censored active loans (`Current`) for survival analysis.
- Real post-origination payment columns (`total_pymnt`, `recoveries`, `last_pymnt_d`) to compute true survival duration while proving your leakage guards catch and quarantine them.
- Real loan amounts and interest rates to ground your business cost matrix.

*(Alternative free dataset: KKBox Churn Prediction for subscription timelines.)*

### Stack
- **Core:** Python 3.11+, Polars or DuckDB (memory-safe data prep), NumPy, SciPy, LightGBM.
- **Benchmarks & Survival:** `lifelines` (`CoxPHFitter`, Kaplan-Meier, Restricted Mean Survival Time) and `MAPIE` (conformal prediction, Venn-ABERS calibration, risk monitoring).
- **Dataset (Free):** LendingClub Loan Data (subsampled to 250k–300k loans from 2012–2018 for fast local iteration).
- **Last Mile:** FastAPI or lightweight Streamlit dashboard (`app/simulator.py`) deployable free on Hugging Face Spaces, plus a one-command `Makefile`.

### Build Order (8 Phases)
1. **Temporal audit & leakage assertions:** Ingest raw data into Parquet using Polars lazy scan, inspect timestamps, and write automated `pytest` assertions verifying no feature uses post-cutoff information and all censored records are preserved properly (neither dropped nor falsely marked as negative).
2. **Naive vs purged rolling-origin splitter:** Implement a custom expanding-window temporal splitter with a configurable embargo/label-maturity gap. Train an identical LightGBM baseline on naive 5-fold CV vs your purged rolling-origin splits to measure the exact **leakage inflation gap**.
3. **Survival modelling:** Fit Kaplan-Meier baselines and a `CoxPHFitter` (plus a discrete-time hazard LightGBM model) to output individual survival curves and Restricted Mean Survival Time (RMST) rather than just a binary score.
4. **Calibration layer:** Implement Expected Calibration Error (ECE) and Brier score from scratch; compare raw LightGBM probabilities against Platt scaling, isotonic regression, and Venn-ABERS calibration on out-of-time folds.
5. **Conformal prediction & uncertainty:** Implement split conformal prediction from scratch for prediction intervals/sets, verify empirical coverage against the target `1 - alpha` level across time windows, and benchmark against `MAPIE`.
6. **Business cost-matrix optimizer:** Define an explicit USD ($) decision table (native LendingClub unsecured personal loan scale: ~$15,000 average ticket, realistic interest margin on performing loans vs principal loss-given-default on charge-offs). Optimize the operating threshold on out-of-time validation and prove that **calibrated probabilities + cost-optimal threshold** beat default 0.50 / F1-optimal thresholds in net USD ($) saved.
7. **Drift & coverage monitor:** Track monthly PSI, KS, and rolling conformal coverage across sequential future cohorts; trigger alerts when empirical coverage drops below `1 - alpha` due to covariate or label shift.
8. **Ship the artifact:** Wrap inference and the cost-threshold slider into a clean single-command CLI (`make reproduce`) and a minimal Streamlit simulator (`app/simulator.py`).

### The Numbers to Publish
- **Leakage delta:** e.g., *"Naive 5-fold CV inflated ROC-AUC from 0.714 to 0.802 (+0.088 phantom gain) and overstated net expected value by $184K per 10,000 accounts."*
- **Calibration & coverage:** Raw vs calibrated ECE and Brier score across sequential out-of-time windows, plus conformal coverage decay under temporal shift.
- **Decision impact:** Net USD ($) profit/loss per 10,000 decisions comparing Approve-All, uncalibrated 0.50, uncalibrated F1-optimal, and calibrated cost-optimal policies.

### What Will Eat Your Week (Watch Out For These)
- **Label maturity / delayed feedback:** A loan issued 2 months before your split cutoff has not had time to default yet. Treating it as "non-default" silently corrupts your training labels—use an embargo window or survival censoring.
- **Target-encoding leakage:** Computing group means (e.g., default rate by ZIP code or grade) across the whole dataset before splitting leaks the future. Fit all encoders strictly inside each training fold.
- **Calibration drift over time:** Isotonic regression looks great on the validation fold and then collapses two quarters later when base rates shift. Publish that failure when it happens.
- **Conformal exchangeability breaks under shift:** Split conformal guarantees only hold under exchangeability; showing *exactly when* rolling coverage drops below 90% in future months is a major seniority signal.

---

## Part 3: Five-Minute Local Setup

1. **Extract this starter kit** and enter the project directory:
   ```bash
   unzip temporal-credit-survival-starter-kit.zip
   cd temporal-credit-survival
   ```
2. **Download the raw dataset (Free):**
   - Download `accepted_2007_to_2018Q4.csv.gz` from Kaggle (`wordsforthewise/lending-club`).
   - Place it inside `data/raw/`. (The `data/` directory is already in `.gitignore` so you will never accidentally commit multi-GB files.)
3. **Initialize Git & Python environment:**
   Run the included setup script:
   ```bash
   chmod +x setup.sh
   ./setup.sh
   ```
   Or run manually:
   ```bash
   git init
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install polars duckdb pyarrow numpy scipy scikit-learn lightgbm lifelines mapie pytest matplotlib streamlit pyyaml
   ```
4. **Make your first commit (Day-1 skeleton):**
   ```bash
   git add .
   git commit -m "chore: initialize temporal-credit-survival Day-1 skeleton, rules, and README"
   ```
5. **Launch your AI coding agent:**
   - Open your agent inside `temporal-credit-survival/`.
   - It will automatically see `AGENTS.md` (and `CLAUDE.md`).
   - Copy and paste the contents of `KICKOFF_PROMPT.txt` to begin Phase 1.
