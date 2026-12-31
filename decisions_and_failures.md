# Decisions & Failures Log

Track every bug that took more than one debugging cycle, every leaked feature caught, every failed hypothesis, and every model that lost to a simpler baseline.

## Entry Template

### [YYYY-MM-DD] — Short title of bug / rejected idea
- **Phase:** Phase X
- **What I expected:** ...
- **What actually happened:** ...
- **Root cause:** ...
- **Fix / Trade-off accepted:** ...

---

### [2026-12-28] — Excluded post-2012/2015 credit-bureau columns to prevent year-proxy missingness leakage
- **Phase:** Phase 1
- **What I expected:** All origination-time credit bureau fields in LendingClub would be populated across the 2012–2018 slice.
- **What actually happened:** Missingness audit across origination years showed `tot_cur_bal`, `total_rev_hi_lim`, `avg_cur_bal`, and ~25 related fields are 52.0% missing in 2012 and 0.0% missing by 2014; `open_acc_6m`, `il_util`, and `inq_last_12m` are 100.0% missing in 2012–2014 and populated from 2016 onward.
- **Root cause:** LendingClub expanded its bureau reporting schema in late 2012 and Dec 2015.
- **Fix / Trade-off accepted:** Restricted `ORIGINATION_FEATURES` to the 30 core origination fields with consistent availability across all 7 years (2012–2018) so tree models cannot fingerprint origination year via null patterns. Note: we can revisit post-2016 bureau features later inside a dedicated 2016+ ablation if needed.

### [2026-12-28] — Expanded post-origination quarantine from 13 to 41 columns
- **Phase:** Phase 1
- **What I expected:** The 13 core post-origination columns would cover LendingClub's post-origination leaks.
- **What actually happened:** Full 151-column schema inspection caught 28 additional post-origination fields: `loan_status`, `next_pymnt_d`, `last_credit_pull_d`, `total_rec_late_fee`, `funded_amnt_inv`, `out_prncp_inv`, `total_pymnt_inv`, `disbursement_method`, 14 `hardship_*` / deferral columns, and 6 `debt_settlement_*` / `settlement_*` columns.
- **Root cause:** LendingClub snapshots append ongoing servicing, credit-pull, hardship, and settlement history alongside origination attributes.
- **Fix / Trade-off accepted:** Quarantined all 41 columns in `POST_ORIGINATION_COLUMNS` and enforced substring + allowlist guards inside `get_feature_matrix()` and `tests/test_leakage.py`.

### [2026-12-28] — Zero-payment defaults (`last_pymnt_d` null) & Windows 64-bit peak RSS bug
- **Phase:** Phase 1
- **What I expected:** Every loan in 2012–2018 would have a non-null `last_pymnt_d`, and `GetProcessMemoryInfo` would report peak RSS directly.
- **What actually happened:** 2,344 loans in 2012–2018 have null `last_pymnt_d` (2,242 `Charged Off`, 102 `Late (31-120 days)`), representing loans with zero recorded payments. Also, our initial quick-check script reported `Peak RSS: 0.0 MB` on 64-bit Windows because `GetCurrentProcess()` defaulted to 32-bit `c_int` return truncation.
- **Root cause:** Borrowers who default before their first payment have no `last_pymnt_d`; ctypes requires explicit `restype = wintypes.HANDLE` and `argtypes` on 64-bit Windows.
- **Fix / Trade-off accepted:** Anchored null `last_pymnt_d` to `issue_date` and floored `duration_months` at `1` month (preventing zero-duration edge cases in CoxPH/KM while retaining zero-payment defaults); fixed `get_peak_rss_mb()` using `kernel32.K32GetProcessMemoryInfo` with explicit ctypes signatures (verified ~810 MB peak RSS during full raw scan).

### [2026-12-28] — Competing-risk caveat for `Fully Paid` loans
- **Phase:** Phase 1
- **What I expected:** Default survival analysis cleanly treats non-default loans as right-censored.
- **What actually happened:** Active loans (`Current`, `In Grace Period`, `Late`) are genuinely right-censored (`is_censored = 1`, `default_flag = null`), whereas `Fully Paid` loans are terminal non-default closures (`is_censored = 0`, `default_flag = 0`, `event_observed = 0`).
- **Root cause:** Early/normal payoff is a competing risk that prevents subsequent default.
- **Fix / Trade-off accepted:** Recorded `event_observed`, `is_censored`, and `default_flag` as separate columns so binary classification uses only terminal outcomes (`default_flag` not null) and Phase 3 survival explicitly documents the cause-specific hazard / competing-risk assumption.

### [2026-12-28] — Decomposing the naive 5-fold CV leakage gap (censoring distortion vs temporal regime shift)
- **Phase:** Phase 2
- **What I expected:** Naive 5-fold CV would mainly inflate ROC-AUC due to random temporal mixing.
- **What actually happened:** On identical LightGBM hyperparameters (max `sklearn` parity diff `2.22e-16`), the gap split into two distinct failure modes:
  1. *Censoring-as-zero distortion (2012–2018):* ROC-AUC jumped from `0.7037` to `0.7529` (**`+0.0493`**) and Bayes net value jumped from `+$1.72M` to `+$9.64M` / 10k loans (**`+$7.92M`** phantom gain), while PR-AUC dropped (`-0.0999`) purely because treating active loans as `0` halved the base rate (`21.76% -> 11.85%`).
  2. *Pure temporal regime shift (2012–2017 terminal loans):* ROC-AUC rose by **`+0.0145`** (`0.7037 -> 0.7182`), but the real disaster was calibration—ECE exploded **16×** out-of-time (`0.0037 -> 0.0599`, **`-0.0562`** hidden gap) because training default rates rose from `15.77%` (2012–2013) to `22.99%` (2016), causing uncalibrated models to over-approve (`58.8%` vs `43.3%`) and overstate net value by **`+$2.11M` / 10k loans**.
- **Root cause:** Issue-date embargo protects against label-maturity leakage without inducing the fast-default selection bias of filtering `outcome_date <= test_start`, yet shifting base rates still severely degrade uncalibrated probabilities.
- **Fix / Trade-off accepted:** Published both naive baselines side by side in `README.md` Table A alongside the purged 12m rolling-origin benchmark. Note that even in `terminal_only` 2016–2017, late-term loans still carry residual maturity bias (addressed directly via survival modelling in Phase 3 and out-of-time recalibration in Phase 4).

### [2026-12-28] — Survival horizon weighting & rare `home_ownership` dummy variance in CoxPH
- **Phase:** Phase 3
- **What I expected:** Pooled 2016–2018 IBS and per-year IBS would be similar in magnitude, and `CoxPHFitter` would produce clean hazard ratios for all one-hot levels.
- **What actually happened:** Pooled 2016–2018 IPCW IBS (`0.0484` for Hazard LGBM) is substantially lower than 2016's 36-month IBS (`0.0851`) because 2018 loans have short follow-up where cumulative default probability (and thus Brier score) is small (`0.0129`). Separately, `home_ownership__NONE` and `home_ownership__OTHER` triggered `lifelines` low-variance convergence warnings (`p > 0.48`, noisy point estimates despite `penalizer=0.1`).
- **Root cause:** Brier score scales with `p(t)(1 - p(t))`, which grows over months 1–26; rare categories (<0.1% prevalence) inflate coefficient variance without regularization.
- **Fix / Trade-off accepted:** Kept `penalizer=0.1` (full convergence, OOT C-index `0.6942`) and reported per-year horizon-appropriate IBS alongside pooled 36-month IBS (`0.0484` Hazard LGBM vs `0.0492` CoxPH vs `0.0525` KM) in `reports/metrics_phase_3.json`. Note also `DiscreteTimeHazardLGBM` needed 6.0× longer training time (`7.74s` vs `1.28s`) for `+0.0090` C-index gain over CoxPH.

### [2026-12-28] — Isotonic calibration overfit in-cal and lost to Platt & Venn-ABERS out-of-time
- **Phase:** Phase 4
- **What I expected:** Post-hoc calibration would drive OOT ECE close to `0.01`, and isotonic regression would match or beat parametric Platt scaling.
- **What actually happened:** In-calibration, isotonic appeared perfect (`ECE = 0.0000` on all 3 windows), yet out-of-time across `2015–2017` pooled (`113,615` loans), isotonic **lost** to both Venn-ABERS and Platt (`ECE 0.0504` vs `0.0499` Platt vs `0.0485` Venn-ABERS; `log-loss 0.4933` vs `0.4911` Platt vs `0.4910` Venn-ABERS; `ROC-AUC 0.6959` vs `0.6970` Platt). Furthermore, all calibrators still left `-0.047` to `-0.049` systematic under-prediction bias out-of-time!
- **Root cause:** Two compounding effects: (1) isotonic's unconstrained step function overfits finite calibration windows (`6,363`–`26,613` rows) and degrades ranking/log-loss when extrapolated across shifted score distributions; (2) LendingClub default base rates shifted sharply upward across the 12-month embargo (`15.2% -> 20.3%` in Window 1, `19.5% -> 23.0%` in Window 2, `20.4% -> 22.8%` in Window 3), which no strictly historical calibrator can erase without online prior-shift correction.
- **Fix / Trade-off accepted:** Published all 4 calibrators transparently in `README.md` Table C and cached predictions for Phases 5–8; tightened `PlattScalerScratch` BFGS tolerance to `1e-10` achieving `1.61e-10` max abs diff vs `scikit-learn`.

### [2026-12-28] — Split conformal coverage broke in 36/36 OOT months and collapsed on defaults
- **Phase:** Phase 5
- **What I expected:** Exchangeability might break only during peak stress months (e.g., mid-2016) while calibrated Venn-ABERS probabilities stayed close to 90% coverage.
- **What actually happened:** On exchangeable 50/50 calibration splits, coverage hit `90.7%`, `89.3%`, and `90.2%`, and our scratch LAC wrapper matched `MAPIE` `SplitConformalClassifier` on `99.98%` of prediction sets (`coverage_abs_diff = 2e-5`). Yet **out-of-time**, marginal coverage dropped below 90% in **all 36 out of 36 months** (`86.2%–87.5%` across windows), and **default-class (`y=1`) conditional coverage collapsed to `34.5%–45.6%`** while non-default (`y=0`) stayed at `99.8%–100.0%`.
- **Root cause:** Two mechanisms: (1) upward default-rate shift across the 12-month embargo pushes more high-score defaults into the noncovered tail; (2) standard marginal LAC conformal maximizes efficiency by putting singletons `{0}` on majority-class non-defaults (~80%), sacrificing minority-class recall unless Mondrian / class-conditional conformal is used.
- **Fix / Trade-off accepted:** Recorded the full 36-month failure honestly and fixed the plot y-axis floor (`0.25`) so the default-class collapse is clearly visible rather than clipped.

### [2026-12-28] — Residual calibration lag leaves Bayes cutoff slightly aggressive vs ex-post OOT peak
- **Phase:** Phase 6
- **What I expected:** Calibrated Venn-ABERS + analytical per-loan Bayes cutoff (`~0.157`) would sit directly on top of the realized OOT profit peak.
- **What actually happened:** `Venn-ABERS + Bayes` won across all pre-committed OOT policies at **`+$2,290,210` / 10k apps** (`+$11.51M` over Approve-All, `+$10.42M` over `0.50`, `+$1.17M` over F1-optimal, `+$167K` over raw cost-grid), yet the ex-post OOT profit curve peaked slightly earlier around PD `~0.11` (`~$3.0M`).
- **Root cause:** Because the 12-month embargo hides rising future default rates, historical calibrators still under-predicted OOT PD by `-0.047`, causing a `~0.157` cutoff to approve borderline loans that defaulted slightly more often than historical averages predicted.
- **Fix / Trade-off accepted:** Kept zero test-set peeking strictly enforced (reported true out-of-time policy performance rather than tuning cutoff on 2015–2017) and documented the gap visually in `figures/phase6_cost_profit_curve.png`.

### [2026-12-28] — Predicted-score PSI gave false "OK" alerts despite severe coverage failure
- **Phase:** Phase 7
- **What I expected:** Monthly predicted risk score PSI would spike above `0.10`–`0.25` whenever conformal coverage decayed out-of-time.
- **What actually happened:** Exact from-scratch KS matched SciPy to `1.11e-16`. Feature covariate PSI caught real drift (`int_rate` `0.242` WARNING in 2015, `0.185` in 2016; `revol_util` `0.227` WARNING and `application_type` **`1.107` ALERT** in 2017 after `Joint App` rollout). However, **predicted-score PSI stayed `"OK"` (`< 0.10`, mean `0.020–0.055`) across all three windows**, with near-zero correlation (`r = +0.0629`) to monthly conformal coverage decay.
- **Root cause:** Score PSI only monitors $P(\hat{y})$, NOT $P(y \mid x)$ or delayed label shifts. When borrowers with identical credit scores begin defaulting at higher rates (concept/prior shift), score histograms barely move while calibration and conformal coverage degrade silently.
- **Fix / Trade-off accepted:** Reported both feature PSI and score PSI separately in `README.md` Table C and flagged score-PSI blindness explicitly as a production monitoring failure mode requiring delayed-label calibration/coverage tracking alongside covariate PSI.

---

### [2026-12-28] — Stress Audit: Phase 3 snapshot outcome leakage (64.5% of training defaults occurred after 2015-12-31)
- **Phase:** Phase 3 (Stress Audit)
- **What I expected:** Splitting 2012–2015 train vs 2016–2018 test by `issue_year` would yield a leakage-free survival benchmark.
- **What actually happened:** Training rows used outcomes recorded at `SNAPSHOT_DATE = 2019-03-01`. `84,053 / 114,272` (`73.6%`) training loans had `last_pymnt_date > 2015-12-31`, leaking **`12,847 / 19,910` (`64.53%`)** future defaults into the training fold and inflating censoring survival $G_{\text{train}}(36)$ (`0.2268` vs `0.0100` in test), artificially suppressing IPCW IBS from `0.1109` to `0.0484`.
- **Root cause:** Issue-date splitting alone does not enforce point-in-time administrative censoring for longitudinal survival durations.
- **Fix / Trade-off accepted:** Added `apply_administrative_censoring(df, date(2015, 12, 31))` so zero post-2015 events remain in training. Honest OOT benchmarks now read KM (`C=0.5000`, `IBS=0.1156`), CoxPH (`C=0.6899`, `IBS=0.1107`), and Hazard LGBM (`C=0.6908`, `IBS=0.1109`). Retained the snapshot-leaky comparison in `reports/metrics_phase_3.json["leakage_ablation_snapshot_train"]` for full transparency.

### [2026-12-28] — Stress Audit: Split conformal quantile off-by-one and small-sample guarantee violation
- **Phase:** Phase 5 (Stress Audit)
- **What I expected:** `np.quantile(scores, min(1.0, ceil((n+1)*(1-alpha))/n), method="higher")` would exactly match the finite-sample conformal order statistic `scores[k-1]` and `MAPIE`.
- **What actually happened:** `np.quantile(..., method="higher")` indexed `ceil(level * (n - 1))` instead of `k - 1`, causing a `0.02%` prediction-set mismatch vs `MAPIE` (`0.999784`). Worse, for small samples where `k > n` (e.g., `n=5, alpha=0.10`), clamping `level` to `1.0` returned `max(scores)` instead of `inf`, violating the finite-sample guarantee `>= 1 - alpha`.
- **Root cause:** Conflating empirical CDF `quantile(..., method="higher")` indexing with exact 1-based conformal order statistic `k = ceil((n + 1)(1 - alpha))`.
- **Fix / Trade-off accepted:** Replaced with exact sorted order statistic (`scores_sorted[k - 1]`, or `float("inf")` when `k > n`). Achieved exact **100.00% set match (`coverage_abs_diff = 0.0`)** against `MAPIE` `SplitConformalClassifier`.

### [2026-12-28] — Stress Audit: Boundary-month split overlap and in-sample calibration reuse (Phases 4–6)
- **Phase:** Phases 4, 5, 6 (Stress Audit)
- **What I expected:** Slicing `sf.train_idx` at `int(0.75 * len)` cleanly separated proper-train from calibration, and downstream conformal/thresholding on `phase4_cal_preds.parquet` was out-of-sample.
- **What actually happened:** Positional slicing split boundary months (`2013-09`, `2014-07`, `2015-07`) across proper-train and cal. Moreover, `p_platt`, `p_isotonic`, and `p_venn_abers` saved in `phase4_cal_preds.parquet` were *in-sample* calibrator predictions reused to fit conformal `q_hat` and cost-grid cutoffs.
- **Root cause:** Missing month-boundary splitter and missing out-of-fold calibration cache.
- **Fix / Trade-off accepted:** Added `split_train_cal_by_month()` ensuring strict `max_prop_date < min_cal_date`, plus 5-fold `StratifiedKFold` out-of-fold columns (`p_platt_oof`, `p_isotonic_oof`, `p_venn_abers_oof`) consumed by Phases 5 and 6. Post-fix, `venn_abers_cost_grid` (`+$2,274,536` / 10k apps) led all policies while `venn_abers_bayes` dropped from `+$2,290,210` to `+$1,793,096` due to honest boundary shift.

### [2026-12-28] — Stress Audit: Drift blindness on constant/binary numerics & inverted red/green loss arrow in Streamlit UI
- **Phase:** Phases 7 & 8 (Stress Audit)
- **What I expected:** `psi_numeric_scratch` would catch all numeric shifts, and Streamlit `st.metric` would render negative dollar losses with a red downward arrow.
- **What actually happened:**
  1. `psi_numeric_scratch` returned `0.0` ("OK") whenever `edges.size <= 2`, silently missing 100% shifts on constant (`[5]*100 -> [999]*100`) and binary numeric features (`1% -> 99%`). `psi_categorical_scratch` split `None` (`"__MISSING__"`) from `np.nan` (`"nan"`, artificial PSI `8.48`). `classify_psi(NaN)` returned `"OK"`.
  2. In `app/simulator.py`, formatting losses as `"$-838,971 vs 0.50 cutoff"` placed `$` before `-`, causing Streamlit 1.69 to parse `MetricDirection.UP (1)` and `MetricColor.GREEN (1)` — rendering a **green up-arrow for an -$838,971 loss**. All 5 `use_container_width=True` calls also emitted deprecation warnings.
- **Root cause:** Unhandled degenerate quantile bin edges / NaN normalization in `drift.py`, and non-standard currency sign placement (`$-` instead of `-$`) in `app/simulator.py` and plot labels.
- **Fix / Trade-off accepted:** Fixed 3-bin constant and 2-bin binary PSI partitioning, normalized `NaN`/`None` identically, rejected `NaN` in `classify_psi`, switched score PSI to each fold's own calibration baseline, added `format_usd` / `format_usd_millions` (`-$X,XXX`), migrated `width="stretch"`, cached data loading, vectorized `compute_threshold_curve`, and added sidebar Reset + CSV download controls.
