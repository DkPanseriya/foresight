# Exploratory: TabPFN model version, ensemble size and context size on the five-scene leave-one-out test (written before any scored call, Mon 23 Nov)

**Why.** Every offline TabPFN result so far used the hosted "default model", and nobody recorded which version that was. The robot loop used 3.5-Fast with one estimator. This test asks, on the LOSO5 test (`docs/LOSO5.md`): does the TabPFN version matter, does the ensemble size matter, does the context size matter, and do the open-licence v2 weights match the newer non-commercial ones?

## What the hosted client lets us select (read from `tabpfn-client 0.10.1`, no credits spent)

Files are under `.venv/Lib/site-packages/tabpfn_client/`.

- **Versions.** `api_models.py:233-239`, `class ModelVersion`: `v2`, `v2.5`, `v2.6`, `v3`, `v3.5`, `v3.5-fast`.
- **Pinning.**
  - `estimator.py:151-177`, `create_default_for_version(version)` sets `model_path = f"{version}_default"` (line 176).
  - `estimator.py:96-99` builds one `<version>_default` name per version. The regressor accepts these plus some named v2.5 checkpoints (`estimator.py:1657-1673`).
  - Selectable for regression: `v3.5-fast_default`, `v3.5_default`, `v3_default`, `v2.6_default`, `v2.5_default`, `v2_default` (`TabPFNRegressor.list_available_models()`, printed today).
- **"default" / "auto".**
  - `estimator.py:91-94`: `None`, `"auto"` and `"default"` all defer the choice to the server.
  - `estimator.py:1709-1713`: "auto" (or None) "lets the server pick the latest default model".
  - The server says which: `GetSettingsResponse.default_model_version` (`api_models.py:647`). **Today it returns `v3.5`.**
  - What it returned on 22 Nov, when the LOSO5 rows were made, was not recorded. The reproduction check below is the only evidence on that.
- **Default ensemble size.**
  - Docstring, `estimator.py:1715-1727`: v3.5 → 8, v3.5-fast → 4, v3 → 8 (more on wide data, up to 32). "These are server defaults and may change."
  - The cost quote echoes 8 for every version, v3.5-fast included, so it is not used as evidence.
  - The size actually used comes back in each response: `RegressorMetadata.n_estimators` and `billing_model_version` (`api_models.py:445-456`), stored on the estimator as `_last_meta` (`estimator.py:1572`). The script records both for every call.
- **Usage and limits.**
  - `config.py:161-170` `get_api_usage()`, wrapping `client.py:3201` `ServiceClient.get_api_usage`.
  - Fields include `current_usage`, `usage_limit`, `daily_*` and `monthly_*`. `daily_usage` equals `daily_tokens_used`, so it is one counter.
  - **Account 1 today: 8,670,000 used of 50,000,000 a month, so 41,330,000 remaining** (daily limit 50,000,000, 0 used today; resets 1 Dec).
- **Price of a predict.**
  - `cost.py:32-97` `estimate_cost(X_train, X_test, model_version, n_estimators)` asks the server for a quote without uploading data or spending quota.
  - `cost.py:48-49`: costs are "tokens for `quota_v3` and legacy cell-prediction credits for `legacy_v2`".
  - Quotes today at 1,500 × 39 context and 1,500 test rows:

| Version | Pricing | Quote per regressor call |
|---|---|---|
| v3.5, v3.5-fast, v3 (any ensemble size; 500 or 5,000 context rows) | `quota_v3` | 10,000 |
| v2, v2.5, v2.6, default ensemble | `legacy_v2` | 936,000 |
| v2, v2.6, 1 estimator | `legacy_v2` | 117,000 |

  - The legacy quote is exactly (1,500 + 1,500 rows) × 39 columns × 8 estimators. That is cell predictions.
  - Earlier runs measured 10,000 per call on the usage counter (feat_eng, highway correction in `results/api_usage.csv`), which matches `quota_v3`.
  - Whether a legacy "credit" counts one-for-one on the same counter is **not confirmed**, and no legacy call is made to find out.
- **Rate limit.** Not stated in the client source. The script keeps at least 1.5 s between calls (the documented 60 predicts per minute).

## Scope decision forced by the price (made before any run)

- The full v2 arm (30 calls) would cost about **28.1M** at the default ensemble size, and about **3.5M** at 1 estimator. The cap for this whole sweep is 4M.
- The same applies to v2.5 and v2.6 (v2.6 is selectable but was not in the brief).
- One scene and one seed of v2 (2 calls, ~1.87M) could not give the pooled five-scene interval that the wording below needs.
- **So the legacy arm (v2, v2.5, v2.6) is ON HOLD.** It is coded (`--step L --legacy`) but is not run under this rule. It goes back to Darshak with prices:
  - full v2 at 8 estimators, ~28.1M;
  - full v2 at 1 estimator, ~3.5M;
  - about 1.9M of the 4M cap remains after the rest.
- **The licence question ("do the open v2 weights match?") is therefore not answered by this run.**

## Design: identical to LOSO5

- **Held-out scene:** each of ETH, Hotel, Zara1, Zara2, Univ in turn. The same up to 1,500 test rows at h = 2.0 s (`random_state 0`). The script asserts that test rows and persons match `results/loso5_rows.csv`.
- **Context:** 1,500 rows, 375 per training scene, context seeds 0, 1, 2. f4 features (39 columns).
- **Quantiles** (0.05, 0.1, 0.5, 0.9, 0.95), one hosted regressor call per axis (dx, dy).
- **Metrics** at +2 s: pooled 90% interval score (primary), joint 5–95% coverage (target 81%), median error, 5–95% width. `scores()` comes from `tools/loso5.py`.

**Variants, one factor at a time:**

| Factor | Variant | `model_path` | `n_estimators` | Context rows | Calls |
|---|---|---|---|---|---|
| A (version) | `v3.5` | `v3.5_default` | server default | 1,500 | 30 |
| A | `v3` | `v3_default` | server default | 1,500 | 30 |
| A | `v3.5-fast` | `v3.5-fast_default` | server default | 1,500 | 30 |
| A (on hold) | `v2`, `v2.5`, `v2.6` | `v2_default`, … | server default | 1,500 | 30 each, not run |
| B (ensemble size) | `v3.5_n1`, `v3.5_n4` | `v3.5_default` | 1, 4 | 1,500 | 30 each |
| C (context size) | `v3.5_ctx500`, `v3.5_ctx5000` | `v3.5_default` | server default | 500 (125 per scene), 5,000 (1,250 per scene) | 30 each |

- The **newest selectable version is v3.5**, the server's `default_model_version`. v3.5-fast is a speed variant of the same generation and is only in factor A.
- Factor B skips a value equal to the default ensemble size. The default is read from the `n_estimators` the server reports for the factor-A `v3.5` calls.
- Factor C: the smallest training scene has 2,870 rows at h = 2.0 s (Hotel), so 1,250 per scene is available in every fold.
- Pinned variants are built directly on `tabpfn_client.TabPFNRegressor(model_path=…, n_estimators=…)`. They use the same `predict(output_type="quantiles")` call as `TabPFNQuantile` in `foresight/core/models.py`, which has no `model_path` argument and is not changed.
- **Pin check:** if a response's `billing_model_version` is not the pinned version, the script stops ("cannot be pinned").

**Reference:** the stored TabPFN rows in `results/loso5_rows.csv` (hosted default, 22 Nov, model `tabpfn`).
- **Reproduction check first.** The default is rerun exactly as `tools/loso5.py` ran it (`M.make("tabpfn", api=True)`, no `model_path`) for ETH, seed 0 (2 calls). It is compared with the stored rows.
- The check also compares that rerun with the `v3.5` pinned run on the same scene and seed, which shows whether "auto" is `v3.5_default` today.
- Wording, fixed now:
  - max row difference < 1e-6 → "reproduces exactly";
  - mean interval-score difference within 1% → "reproduces closely";
  - up to 10% → "differs; the stored reference is an earlier server build";
  - above 10% → the script **stops**, and nothing is fixed.
- `lgbm_all` is taken from the stored rows, not refit.

**Comparison:** paired person bootstrap (2,000 draws, persons resampled within scene) with `boot()` from `tools/loso5.py`.
- Each variant minus the reference (`tabpfn_ref`), per scene and pooled, for interval score, coverage and error.
- Each variant minus `lgbm_all` (stored rows).
- One rng (`default_rng(0)`) in a fixed order.

**Also recorded:** wall-clock seconds per regressor call (fit upload + server work + predict download). This is the **API round trip, not model latency**. Also the server's billed version, ensemble size and account index per call (`results/model_sweep_calls.csv`).

## Rule (fixed now)

- If a variant's pooled 95% interval (variant minus reference, interval score):
  - includes 0 → "version X gives the same result on this test";
  - lies entirely below 0 → "better";
  - lies entirely above 0 → "worse".
- If v2 (Apache-licensed weights) ties the reference → "the open-licence v2 weights match on this test". On hold, see above.
- Several variants are tested against one reference. An interval that only just excludes 0 should be read with that in mind.
- Per-scene intervals and the comparison with `lgbm_all` are reported without a verdict.

## Budget

- Runnable arms: 2 + 3 × 30 + 2 × 30 + 2 × 30 = **212 regressor calls**, quoted at 10,000 each = **2.12M**.
- **Cap 4,000,000** for the whole sweep, summed over all invocations (the `model_sweep` rows of `results/api_usage.csv`).
- The script quotes every variant before running and refuses if the quoted projection exceeds the cap.
- After the first call of each factor it projects the total from the measured server delta and stops above the cap. Before every call it checks that the next quote still fits.
- Every quantile array is cached per (variant, scene, seed, axis) in `results/model_sweep_cache/`, with a JSON of its metadata, so a restart never re-spends.
- At least 1.5 s between calls.
- Usage before and after goes to `results/api_usage.csv`, in its column format, with the account that served each call.
- Account 1 (`TABPFN_TOKEN`) serves everything. Account 2 is used only after a quota or limit error on account 1.
- **Order:** reference check and factor A first, committed, then B and C.

**Disclosure.** Before this doc was committed, the client source was read and the following were made, none of them a scored call: `get_settings`, `get_api_usage` on both accounts, `estimate_cost` quotes, and a `--count-only` pass of the script. No TabPFN prediction has been made for this sweep.

**Script:** `tools/model_sweep.py` (`--count-only`, `--step ref,A`, `--step B,C`, `--report`).
**Outputs:**
- `results/model_sweep.csv`: comparisons per scene and pooled;
- `results/model_sweep_rows.csv`: per-row scores of each variant;
- `results/model_sweep_calls.csv`: per call, round trip, billed version, ensemble size, account, server delta;
- `results/model_sweep.log`.

## Results, part 1: reference check and factor A (`results/model_sweep.csv`, `results/model_sweep_rows.csv`, `results/model_sweep_calls.csv`, `results/model_sweep.log`, `results/model_sweep_A_report.log`)

**Run facts:**
- 92 hosted regressor calls (2 reference + 3 × 30), all served by **account 1**. 920,000 credits by server delta (8,670,000 → 9,590,000), exactly 10,000 per call for every version. Logged in `results/api_usage.csv`.
- Every response was billed as the pinned version (`v3.5`, `v3`, `v3.5-fast`). So all three can be pinned.
- Ensemble sizes the server reported: v3.5 **8**, v3 **8**, v3.5-fast **4** (the docstring values; the cost quote's "8" for v3.5-fast was wrong).
- The test rows and persons match `results/loso5_rows.csv` in all five scenes.

**Reference reproduction check: reproduces exactly.**
- The rerun of the hosted default on ETH, seed 0 (`M.make("tabpfn", api=True)`, no `model_path`), today billed as v3.5 with 8 estimators, gives the stored interval score to the last digit: 1.522262 against 1.522262, max row difference 0.0.
- Its quantile arrays are bit-identical (max difference 0.0) to the pinned `v3.5_default` run on the same scene and seed.
- Over all 15 folds, the pinned `v3.5` scores equal the stored LOSO5 rows (largest row difference 5e-7, which is the 6-decimal rounding of the rows file).
- **So the "default model" behind LOSO5 and every offline test that reused its rows was TabPFN v3.5 with 8 estimators.** The 22 Nov server never recorded it, but it produced the same numbers as v3.5 does today.

**90% interval score at +2 s** (lower is better; mean over 3 context seeds):

| Model | ETH | Hotel | Zara1 | Zara2 | Univ | Pooled |
|---|---|---|---|---|---|---|
| Reference (LOSO5 stored, = v3.5) | 1.500 | 1.062 | 1.283 | 1.226 | 1.720 | 1.358 |
| v3.5 (8 est.) | 1.500 | 1.062 | 1.283 | 1.226 | 1.720 | 1.358 |
| v3 (8 est.) | 1.523 | **1.035** | 1.283 | 1.224 | 1.789 | 1.371 |
| v3.5-fast (4 est.) | 1.509 | 1.075 | 1.283 | 1.232 | 1.739 | 1.367 |
| LightGBM all rows (stored) | 1.521 | 1.035 | 1.252 | 1.251 | 1.770 | 1.366 |

**Pooled joint 5–95% coverage** (target 81%): reference/v3.5 82.8%, v3 79.4%, v3.5-fast 82.7%, LightGBM all rows 80.7%.
**Pooled median error:** reference/v3.5 0.333 m, v3 0.334 m, v3.5-fast 0.336 m, LightGBM 0.332 m.
**Pooled 5–95% width:** reference/v3.5 0.923 m, v3 0.842 m, v3.5-fast 0.926 m, LightGBM 0.876 m.

**Paired differences in interval score** (person bootstrap, 95% interval; \* = excludes 0):

| Comparison | ETH | Hotel | Zara1 | Zara2 | Univ | Pooled |
|---|---|---|---|---|---|---|
| v3.5 − reference | 0 | 0 | 0 | 0 | 0 | **0.000 [0.000, 0.000]** (identical rows) |
| v3 − reference | +0.023 \* | −0.027 \* | −0.001 | −0.002 | +0.069 \* | **+0.012 [+0.004, +0.022]** |
| v3.5-fast − reference | +0.009 | +0.013 \* | −0.000 | +0.006 | +0.019 \* | **+0.009 [+0.004, +0.014]** |
| v3.5 − LightGBM all | −0.021 | +0.027 \* | +0.032 \* | −0.025 | −0.050 \* | −0.008 [−0.024, +0.008] |
| v3 − LightGBM all | +0.002 | +0.000 | +0.031 | −0.028 | +0.019 | +0.005 [−0.011, +0.021] |
| v3.5-fast − LightGBM all | −0.012 | +0.040 \* | +0.031 | −0.019 | −0.031 | +0.002 [−0.014, +0.018] |

Other pooled differences against the reference:
- v3: coverage −3.5 pt [−3.9, −3.1], error +0.001 m [+0.000, +0.002].
- v3.5-fast: coverage −0.1 pt [−0.4, +0.1], error +0.003 m [+0.002, +0.004].

### Verdict by the rule (factor A)

- **v3.5 gives the same result on this test.** It is the reference, bit for bit.
- **v3 is worse on this test**: pooled +0.012 [+0.004, +0.022].
  - Its intervals are narrower (0.84 m against 0.92 m) and under-cover (79.4% against 82.8%).
  - It is better on Hotel (−0.027) and much worse on Univ (+0.069).
- **v3.5-fast (4 estimators) is worse on this test**: pooled +0.009 [+0.004, +0.014].
  - The size is small (0.7% of the score). Coverage is unchanged, and the median error is 3 mm worse.
  - Read with the multiple-comparison note: the interval excludes 0 clearly, but the effect is small.
- **v2, v2.5, v2.6: not run (on hold, legacy price).** No statement on the open-licence weights.
- Against LightGBM on all rows, all three versions are a pooled tie. The LOSO5 tie does not depend on the version.

**Implementation note (not a rule change).** The first report printed "worse" for v3.5 against the reference, because its bootstrap interval was [+1e-17, +1e-17] from float noise on identical rows. The verdict now rounds interval ends to 1e-9 before applying the rule (`tools/model_sweep.py`, `report()`).

## Results, part 2: factors B and C, and the whole sweep (`results/model_sweep.csv`, `results/model_sweep_rows.csv`, `results/model_sweep_calls.csv`, `results/model_sweep_BC.log`, `results/model_sweep_report.log`)

**Run facts:**
- Factors B and C: 120 hosted regressor calls, all served by account 1. 1,200,000 credits by server delta (9,590,000 → 10,790,000), 10,000 per call at every ensemble size and context size.
- **Whole sweep: 212 calls, 2,120,000 credits, account 1 only** (account 2 never used). That is 53% of the 4M cap.
- Default ensemble size for v3.5 was 8 (server metadata, factor A), so both 1 and 4 were run.
- The server billed every call as v3.5 and reported the requested ensemble size (1, 4, or 8 for factor C).

**90% interval score at +2 s** (lower is better; mean over 3 context seeds):

| Model | ETH | Hotel | Zara1 | Zara2 | Univ | Pooled |
|---|---|---|---|---|---|---|
| Reference (v3.5, 8 est., 1,500 rows) | 1.500 | 1.062 | 1.283 | 1.226 | 1.720 | 1.358 |
| v3.5, 1 estimator | 1.506 | 1.059 | 1.295 | 1.236 | 1.733 | 1.366 |
| v3.5, 4 estimators | 1.501 | 1.061 | 1.287 | 1.226 | 1.721 | 1.359 |
| v3.5, 500 context rows | 1.543 | 1.110 | 1.333 | 1.263 | 1.742 | 1.398 |
| v3.5, 5,000 context rows | 1.488 | 1.068 | 1.251 | 1.189 | 1.743 | 1.348 |
| LightGBM all rows (stored) | 1.521 | 1.035 | 1.252 | 1.251 | 1.770 | 1.366 |

**Pooled coverage / median error / width:**

| Model | Joint 5–95% coverage | Median error | Width |
|---|---|---|---|
| Reference | 82.8% | 0.333 m | 0.923 m |
| 1 estimator | 82.2% | 0.334 m | 0.914 m |
| 4 estimators | 82.8% | 0.333 m | 0.923 m |
| 500 rows | 83.2% | 0.340 m | 0.960 m |
| 5,000 rows | 82.7% | 0.335 m | 0.916 m |

**Paired differences in interval score** (person bootstrap, 95% interval; \* = excludes 0):

| Comparison | ETH | Hotel | Zara1 | Zara2 | Univ | Pooled |
|---|---|---|---|---|---|---|
| 1 est. − reference | +0.006 | −0.002 | +0.012 \* | +0.010 \* | +0.013 \* | **+0.007 [+0.004, +0.011]** |
| 4 est. − reference | +0.001 | −0.001 | +0.003 \* | −0.000 | +0.001 | **+0.001 [−0.000, +0.002]** |
| 500 rows − reference | +0.043 \* | +0.048 \* | +0.050 \* | +0.037 \* | +0.022 | **+0.040 [+0.031, +0.049]** |
| 5,000 rows − reference | −0.011 | +0.006 | −0.032 \* | −0.037 \* | +0.023 | **−0.010 [−0.021, +0.001]** |
| 1 est. − LightGBM all | −0.015 | +0.025 | +0.043 \* | −0.016 | −0.037 | −0.000 [−0.016, +0.016] |
| 4 est. − LightGBM all | −0.020 | +0.026 \* | +0.035 \* | −0.025 | −0.049 \* | −0.007 [−0.023, +0.010] |
| 500 rows − LightGBM all | +0.022 | +0.075 \* | +0.081 \* | +0.012 | −0.028 | +0.032 [+0.016, +0.049] |
| 5,000 rows − LightGBM all | −0.033 | +0.033 \* | −0.001 | −0.062 \* | −0.027 | −0.018 [−0.035, −0.001] |

Other pooled differences against the reference:
- 1 estimator: coverage −0.6 pt [−0.9, −0.4], error +0.001 m [+0.001, +0.002].
- 4 estimators: coverage −0.1 pt [−0.2, +0.1], error +0.000 m.
- 500 rows: coverage +0.3 pt [−0.1, +0.8], error +0.008 m [+0.006, +0.009].
- 5,000 rows: coverage −0.1 pt [−0.6, +0.3], error +0.002 m [+0.001, +0.004].

**API round trip per regressor call** (fit upload + server + predict download, seconds, median [IQR]; not model latency):

| Variant | Median | IQR |
|---|---|---|
| reference rerun (2 calls) | 3.02 | 2.96–3.08 |
| v3.5 | 3.36 | 3.05–3.74 |
| v3 | 3.54 | 3.35–3.95 |
| v3.5-fast | 3.02 | 2.82–3.70 |
| v3.5, 1 est. | 2.98 | 2.85–3.33 |
| v3.5, 4 est. | 3.07 | 2.95–3.59 |
| v3.5, 500 rows | 3.93 | 3.50–4.96 |
| v3.5, 5,000 rows | 5.17 | 4.55–6.30 (one call 28.6 s) |

The round trip is dominated by network and queueing. Fewer estimators save about 0.3–0.4 s per call, which is within run-to-run spread.

### Verdict by the rule (all factors)

| Variant | Pooled interval score vs reference | Wording by the rule |
|---|---|---|
| v3.5 (= "default") | 0.000 [0.000, 0.000] | **gives the same result on this test** (it is the reference) |
| v3 | +0.012 [+0.004, +0.022] | **worse** |
| v3.5-fast (4 est.) | +0.009 [+0.004, +0.014] | **worse** |
| v3.5, 1 estimator | +0.007 [+0.004, +0.011] | **worse** |
| v3.5, 4 estimators | +0.001 [−0.000, +0.002] | **gives the same result on this test** |
| v3.5, 500 context rows | +0.040 [+0.031, +0.049] | **worse** |
| v3.5, 5,000 context rows | −0.010 [−0.021, +0.001] | **gives the same result on this test** |
| v2, v2.5, v2.6 | not run (legacy price, on hold) | no statement on the open-licence weights |

Seven variants were tested against one reference. The three "worse" small effects (v3.5-fast, 1 estimator, v3) all exclude 0 by a clear margin, not just barely; 500 rows is unambiguous.

### What it means

- **The "default model" was v3.5 with 8 estimators.** It reproduces bit for bit, so every offline result that reused the LOSO5 TabPFN rows is a v3.5 result.
- **The version matters a little.**
  - v3 under-covers (79.4% against 82.8%) with narrower intervals, and loses about 1% of interval score. It wins on Hotel and loses clearly on Univ.
  - v3.5-fast is 0.7% worse, with the same coverage.
  - None of them changes the LOSO5 conclusion: every version ties LightGBM on all rows, pooled.
- **Ensemble size matters only at the extreme.**
  - 4 estimators match 8.
  - 1 estimator, what the robot loop uses with 3.5-Fast, costs 0.5% of interval score and 0.6 pt of coverage.
  - The loop's setting (3.5-Fast, 1 estimator) was not itself tested. Its two pieces are each slightly worse here (+0.009 and +0.007), so a combined cost on the order of 1% is plausible, but that is not a result.
- **Context size matters most.**
  - 500 rows cost 3% (+0.040), and are worse in four of five scenes.
  - 5,000 rows are 0.7% better pooled, but the interval reaches +0.001, so by the rule this is the same result. It is better on Zara1 and Zara2, and worse (not significantly) on Univ.
  - Post-hoc, not under the rule: with 5,000 rows, TabPFN beats LightGBM on all rows pooled, −0.018 [−0.035, −0.001]. That only just excludes 0, among many comparisons, so it is a hint for a future pre-registered test, not a finding.
- **Price.** On `quota_v3` (v3 and later) a call costs 10,000 whatever the ensemble size (1–8) or context size (500–5,000). So on the hosted API, 8 estimators and more context are free, and only the legacy v2 family is priced per cell.

### Caveats

- The open-licence question is **not answered**. v2, v2.5 and v2.6 are priced `legacy_v2`, about 936,000 per call at default settings. The arm needs a separate decision:
  - full v2 at 8 estimators, ~28.1M;
  - full v2 at 1 estimator, ~3.5M, which also changes two things at once against the reference;
  - 1.88M of the 4M cap is left.
  - Whether legacy credits count one-for-one on the same counter is unconfirmed.
- Server defaults "may change with server releases" (`estimator.py:1727`). Today's v3.5 equals 22 Nov's on this test, but a later default may not.
- Factors B and C were run only for v3.5. Their effects on v3 or v3.5-fast are untested.
- Zara1 and Zara2 share a camera (LOSO5 caveat). Two of the five folds are not fully unseen places.
- Round-trip seconds depend on the network and server load at run time (23 Nov). They say nothing about on-device latency.

## Addendum: open-weights v2, run locally on a rented GPU (written Mon 23 Nov, before any v2 prediction is scored)

**Why.** The legacy arm stayed on hold because the hosted API prices v2 at about 936,000 credits per call. The same weights can run with the local `tabpfn` package at no credit cost. A timing pilot on the laptop CPU (one fit and predict, ETH, seed 0, x axis, no score read) took 782 s on a crowded machine, which projects to 6.5 hours for the arm, so the run moves to a rented GPU pod (RunPod, one RTX 4090 class GPU). Script: `tools/model_sweep_local_v2.py` (`--pilot`, `--run`, `--report`, `--device`).

**What runs.**
- `TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cuda")`, `tabpfn` 10.2.0, weights `tabpfn-v2-regressor.ckpt` (44,390,977 bytes, sha256 `2ab5a07d…c10736`) from Hugging Face `Prior-Labs/TabPFN-v2-reg`, copied from the laptop or downloaded anonymously. No hosted-API call; the script removes the API token variable.
- Ensemble size: the local default, 8 estimators (`n_estimators_` printed by the pilot).
- The same 1,500 context rows per seed 0, 1, 2, the same test rows, the same quantiles (0.05, 0.1, 0.5, 0.9, 0.95) and the same scoring as factor A, through `setup()` and `context()` imported from `tools/model_sweep.py`. 5 scenes × 3 seeds × 2 axes = 30 fits.

**What differs from the hosted arms, and is not measured here.**
- The local package's preprocessing may differ from the server's, and whether the server's `v2_default` serves this same file is not verified. So the comparison is "local v2 on a GPU against hosted v3.5", two differences at once (version, and local against hosted).
- A hosted-against-local check on v3.5 itself would separate the two. It is not part of this addendum.

**Comparison and rule (fixed now, the rule of the "Rule" section above).**
- Local v2 minus the stored v3.5 reference rows (`tabpfn_ref`), paired person bootstrap, 2,000 draws, interval ends rounded to 1e-9, per scene and pooled; primary: pooled 90% interval score.
  - interval includes 0 → "the open-weights v2 model matches on this test";
  - entirely above 0 → "v2 is worse on this test by X";
  - entirely below 0 → "v2 is better on this test".
- Descriptive only: local v2 minus `lgbm_all` (stored rows), same bootstrap.
- All 30 fits must finish for the verdict. If the pod session ends first, the arm is reported as not run; cached fits are kept and the run resumes later.

**Licence wording (corrects "Apache-licensed weights" above).** The code package is Apache-2.0. The v2 weights are under the Prior Labs License 1.1: Apache 2.0 plus an attribution clause ("Built with PriorLabs-TabPFN" when the weights are distributed or made available). Read on the model card on 23 Nov. So a tie would mean "open weights with an attribution duty match", not "Apache weights match".

### Addendum results: open-weights v2 on a rented GPU (Tue 24 Nov; `results/model_sweep_v2_local.csv`, `results/model_sweep_v2_local_rows.csv`, `results/model_sweep_v2_local_calls.csv`, `results/model_sweep_v2_local_report.log`)

**Run facts.**
- RunPod pod, one RTX 4090 (24 GB), torch 2.8.0 with CUDA 12.9, `tabpfn` 10.2.0, script at commit 982a4d5 (`tools/model_sweep_local_v2.py --run --device cuda`, then `--report`).
- Weights `tabpfn-v2-regressor.ckpt`, sha256 `2ab5a07d…c10736`, copied from the laptop. 8 estimators. No hosted-API call.
- All 30 fits finished: median 0.89 s per fit and predict (0.86 to 1.71 s), about half a minute in total. The laptop CPU pilot had taken 782 s for one fit.
- The row and person identity check against `results/loso5_rows.csv` passed on the pod (`setup()`).
- The report's line "seconds per fit (CPU, 4 threads)" is a stale label; the calls file records device `cuda`.

**90% interval score at +2 s** (lower is better; mean over 3 context seeds):

| Model | ETH | Hotel | Zara1 | Zara2 | Univ | Pooled | Coverage (target 81%) |
|---|---|---|---|---|---|---|---|
| TabPFN v3.5, hosted (reference) | 1.500 | 1.062 | 1.283 | 1.226 | 1.720 | 1.358 | 82.8% |
| TabPFN v2, open weights, local GPU | 1.509 | 1.087 | 1.313 | 1.237 | 1.798 | 1.389 | 81.3% |
| LightGBM pre-set, all rows | 1.521 | 1.035 | 1.252 | 1.251 | 1.770 | 1.366 | 80.7% |

**Paired differences in interval score** (person bootstrap, 2,000 draws, 95% interval):

| Comparison | ETH | Hotel | Zara1 | Zara2 | Univ | Pooled |
|---|---|---|---|---|---|---|
| v2 − v3.5 reference | +0.009 [−0.017, +0.037] | +0.026 [+0.004, +0.047] | +0.030 [+0.005, +0.051] | +0.011 [−0.006, +0.027] | +0.078 [+0.049, +0.110] | **+0.031 [+0.020, +0.041]** |
| v2 − LightGBM all rows (descriptive) | −0.012 [−0.039, +0.016] | +0.053 [+0.032, +0.073] | +0.061 [+0.040, +0.085] | −0.014 [−0.045, +0.020] | +0.028 [−0.013, +0.069] | +0.023 [+0.010, +0.037] |

- Coverage: v2 covers 1.6 points less than v3.5 pooled (−0.016 [−0.020, −0.011]); it falls to 73.1% on Univ and 78.3% on ETH.
- Median error is level: +0.002 m [+0.000, +0.003] against v3.5.

**Verdict by the rule: "v2 is worse on this test by 0.031"** (pooled interval score, interval entirely above 0).
- The gap is 2.3% of the reference score. It is larger than any gap between the newer versions (v3 +0.012, v3.5-Fast +0.009, one estimator +0.007).
- With 1,500 rows, v2 is also behind the pre-set LightGBM trained on all rows by 0.023 [+0.010, +0.037], so the "ties gradient boosting on 12 to 22 times more rows" sentence holds for v3.5, **not** for the open v2 weights.
- So the non-commercial caveat on the newer weights stays: on this test the open weights are not a free substitute.

**Limits.** Two things differ at once (version, and local package against hosted service), as fixed in the addendum; a hosted-against-local check on v3.5 itself was not run. One GPU, one run per fit (the model is deterministic given the context; seeds vary the context rows only).
