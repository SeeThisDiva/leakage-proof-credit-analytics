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
- **What I expected:** The 13 core columns in `AGENTS.md` would cover LendingClub's post-origination leaks.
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
