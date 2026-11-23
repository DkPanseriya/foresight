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
