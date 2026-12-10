> Note: this plan was written before the ablation was run, but it was added to the repo on 2026-12-10, after the results. Its git timestamp is not evidence of pre-registration.

# Model Complexity Ablation: Plan (Draft)

**Owner:** Yi-Ting · **Team deadline:** Fri Dec 4 · **Status:** draft for the Mon Nov 30 meeting

> **Update Nov 29: all arms (A0–A7) have been run, with a paired bootstrap test. See [Results (Nov 29)](#results-nov-29) at the end.** Code and results are on branch `ablation-daily`, PR #17 (into `part3-holdout-v2`).

## The question

The midterm feedback asked whether GARCH-LSTM-t justifies its complexity against Student-t LSTM and ECM-GARCH-t. This ablation answers that by adding one component at a time and measuring what each one buys.

Compared with a plain LSTM, GARCH-LSTM-t adds three components:

1. **Student-t output head**: fat tails instead of a Gaussian.
2. **GARCH(1,1) volatility as an input feature** (`garch_sd`).
3. **Scale anchored on the GARCH sd**: predicted scale = softplus(s) × GARCH sd.

Two system-level choices are also tested: **the weekly model's drift fed into the daily model** (`w_drift`), and **the 3-seed ensemble**.

## Arms (daily KXAAAGASD model, lookback 7)

| Arm | Head | GARCH input | Scale anchored | w_drift | Code status |
|---|---|---|---|---|---|
| A0 Persistence / Momentum / Daily ECM | — | — | — | — | ✅ `daily_baselines` |
| A1 GARCH(1,1)-t alone | t | — | is the GARCH sd | — | ✅ already in `daily_stage` |
| A2 Gaussian LSTM | Gaussian | ✗ | ✗ | ✓ | ✅ `head="gauss"` |
| A3 Student-t LSTM, no GARCH | t | ✗ | ✗ | ✓ | ✅ run Nov 29 (`ablation_daily()`) |
| A4 Student-t LSTM + GARCH feature, not anchored | t | ✓ | ✗ | ✓ | ✅ `head="t_feat"` added Nov 29 |
| A5 **GARCH-LSTM-t (main model)** | t | ✓ | ✓ | ✓ | ✅ `head="t"` |
| A6 GARCH-LSTM-t without w_drift | t | ✓ | ✓ | ✗ | ✅ run Nov 29 (`feats` without `w_drift`) |
| A7 GARCH-LSTM-t, single seed vs ×3 | t | ✓ | ✓ | ✓ | ✅ computable from existing runs |

What each comparison isolates:

- **A2 → A3**: the value of fat tails (Student-t head).
- **A3 → A4**: the value of GARCH volatility as information.
- **A4 → A5**: the value of anchoring the scale on GARCH, which is structure rather than information.
- **A5 vs A1**: what the LSTM adds over GARCH on its own.
- **A5 vs A6**: whether the two-stage weekly → daily design is worth it.
- **A7**: whether the ensemble is needed.

The weekly model (`weekly_stage1`) already has Gaussian, `t_nog` and `t` runs; those results serve as supporting evidence.

## Evaluation

- **Metrics:** reuse `gaslab.evaluate`: `dist_metrics` (NLL as the primary metric) and `contract_metrics` on Kalshi contracts (Brier score, log loss).
- **Seeds:** 3 seeds per arm, reported as mean ± sd, so that differences can be told apart from seed noise.
- **Windows:** validation only (VA: Jul 1 – Aug 19, 2026).
  - ⚠️ **To decide Monday:** VA is only about 50 days, so differences may not be significant. TE (Aug 20 – Oct 19) was already reported at the midterm. Do we also report on it, labelled as a previously used test set? **The final holdout HO (Oct 20 – Nov 20) stays untouched**; `holdout_index()` refuses access until `results/FROZEN.json` exists.
- **Alignment with Wenjun:** A0 and A3 overlap with the baseline task. Use the same data commit, windows and seeds so the two sections report the same numbers.

## Code changes (small) (✅ done Nov 29)

1. `models.build_lstm`: add `head="t_feat"`, the same as `t_nog` but keeping `garch_sd` as an input (A4).
2. `pipeline.run_daily`: make the default `feats` keep `garch_sd` for `t_feat`; A6 passes `feats` explicitly.
3. New `experiments.ablation_daily()`: runs A1–A7 and writes `results/ablation_daily.csv`.

## Timeline

| Date | Work |
|---|---|
| Mon Nov 30 | Meeting: confirm the arms, the evaluation windows, and shared windows with Wenjun |
| Wed Dec 2 | Add `t_feat` and `ablation_daily()`; run every arm on VA |
| Thu Dec 3 | Save the results table in `results/` |
| Fri Dec 4 | Write the notebook section; hand off to Orville for integration |

> Progress: the Dec 2 and Dec 3 work was finished early, on Nov 29 (`t_feat`, `ablation_daily()`, `results/ablation_daily*.csv`).

## Prerequisite

`part3-holdout-v2` (the final holdout split and access lock) has been rebased onto the latest `main` and needs to be merged before Dec 2, so that all three analysis tasks run on the same split.

## Results (Nov 29)

**Setup:** daily KXAAAGASD model, lookback 7, seeds 0–2. Reported on both VA (Jul 1 – Aug 19, 50 days) and TE (Aug 20 – Oct 19, 61 days). **HO was not touched** (no new entries in `holdout_access.log`). Data: commit `0e5f906` (Nov 29 daily update), fingerprint `19756a31056d`. A second run reproduced every number exactly.

**To rerun:** `python tools/run_ablation.py` (about 16 minutes); bootstrap only: `python tools/run_ablation.py --bootstrap-only`.

### Scores by arm (3-seed ensemble, lower is better)

| Arm | VA NLL | TE NLL | VA Brier | TE Brier |
|---|---|---|---|---|
| A0 Daily ECM (best baseline) | 0.597 | 0.584 | 0.075 | 0.071 |
| A1 GARCH(1,1)-t alone | 0.569 | 0.267 | 0.106 | 0.095 |
| A2 Gaussian LSTM | 0.390 | 0.876 | 0.065 | 0.065 |
| A3 Student-t LSTM, no GARCH | −0.163 | **−0.189** | 0.060 | **0.060** |
| A4 + GARCH feature, not anchored | **−0.171** | −0.109 | **0.059** | 0.062 |
| A5 GARCH-LSTM-t (main model) | −0.169 | −0.134 | 0.062 | 0.063 |
| A6 main model without w_drift | −0.164 | −0.160 | 0.063 | 0.061 |
| Kalshi market (9 a.m.) | — | — | 0.053* | 0.049 |

\* Only 122 of 913 VA contracts have a market quote, so that row is not comparable. On TE the contract counts match, so it is.

Single-seed NLL standard deviation (VA): A2 0.201, A3 0.126, A4 0.082, **A5 0.017**, A6 0.029.

### Paired bootstrap (whole settlement days resampled, 5000 draws; A − B, negative = A better; ✅ = 95% CI excludes 0)

| Comparison | VA: NLL / Brier | TE: NLL / Brier | Verdict |
|---|---|---|---|
| A2 → A3 Student-t head | ✅ −0.55 / ✅ −0.005 | ✅ −1.07 / ✅ −0.005 | **helps** |
| A3 → A4 GARCH as a feature | −0.01 / −0.001 | +0.08 / +0.002 | no difference |
| A4 → A5 scale anchor | +0.00 / +0.003 | −0.03 / +0.001 | no difference |
| A3 → A5 both GARCH parts | −0.01 / +0.002 | +0.06 / +0.003 | no difference |
| A5 vs A1 LSTM vs GARCH alone | ✅ −0.74 / ✅ −0.044 | ✅ −0.40 / ✅ −0.032 | **helps** |
| A5 vs A6 weekly → daily drift | −0.01 / −0.001 | +0.03 / +0.002 | no difference |
| A5 vs A0 main model vs Daily ECM | ✅ −0.77 / ✅ −0.012 | ✅ −0.72 / −0.008 | NLL helps; TE Brier p = 0.08 |
| A7 ×3 ensemble vs seed 0 | −0.06 / −0.001 | −0.00 / −0.002 | no difference |

Log loss gives the same verdicts as Brier. Full numbers: `results/ablation_daily_bootstrap.csv`.

### Answer to the midterm feedback

1. GARCH-LSTM-t's improvement over ECM, GARCH alone and the Gaussian LSTM comes **mainly from the LSTM itself and the Student-t head**.
2. **GARCH as an input, GARCH scale anchoring, the weekly drift and the 3-seed ensemble** show no measurable improvement on VA or TE. The only visible benefit of the GARCH parts is **stability across seeds** (VA NLL sd 0.017 vs 0.126 for A3): stability, not accuracy.
3. Limits: with 50 VA days and 61 TE days the tests have limited power, so "no difference" means "not detectable at this sample size". TE has been looked at many times and is supporting evidence only. The bootstrap covers which days were sampled, not seed-to-seed training noise (see `ablation_daily_summary.csv` for that).
4. Every model still loses to the Kalshi market price on Brier and log loss (TE: 0.063 vs 0.049).

### To decide at the Nov 30 meeting

- [x] Simplify the final model to **A3** (Student-t LSTM, no GARCH), or keep A5 and justify it by stability across seeds? This has to be settled before `FROZEN.json` is written and HO is scored.
  - Decided: keep A5, justified by stability across seeds.
- [ ] Report TE alongside VA? (The two windows currently agree.)
- [ ] Align the data commit (this run used `0e5f906`), windows and seeds with Wenjun's Part 2 baselines.
