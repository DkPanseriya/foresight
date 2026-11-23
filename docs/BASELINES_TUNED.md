# Exploratory: tuned gradient boosting against TabPFN on the five-scene leave-one-out test (written before any tuned model was scored on a test row, Mon 23 Nov)

**Why.** On the five-scene leave-one-out test (`docs/LOSO5.md`) TabPFN with 1,500 context rows tied LightGBM trained on all rows of the four training scenes (pooled interval score −0.008 [−0.023, +0.007]) and beat LightGBM on the same 1,500 rows (−0.130 [−0.154, −0.107]). But that LightGBM had one pre-set setting (`lgbm:m50:n100`: min_child_samples 50, 100 trees, 31 leaves, learning rate 0.05) and was never tuned. A public post will lean on these two sentences, so this test asks whether they survive against **properly tuned** gradient boosting: LightGBM and CatBoost, each tuned by inner leave-one-scene-out on the training scenes only.

**No TabPFN call.** TabPFN's per-row scores are the stored LOSO5 rows (`results/loso5_rows.csv`, model `tabpfn`, hosted default model, 3 context seeds). The script makes no TabPFN call of any kind.

## Design: identical to LOSO5

- Five held-out scenes (ETH, Hotel, Zara1, Zara2, Univ), each in turn.
- Test rows: the same up to 1,500 random rows at h = 2.0 s from the held-out scene (`random_state 0`), drawn by `load()` and the same `sample()` call as `tools/loso5.py` (imported, not copied).
- Features f4 (`F.X_of`, 39 columns); targets ddx, ddy (residual to constant velocity); quantiles (0.05, 0.1, 0.5, 0.9, 0.95), sorted per row so they never cross.
- Metrics at +2 s, from `scores()` in `tools/loso5.py`:
  - **primary: pooled 90% interval score** (5–95% interval, Gneiting & Raftery);
  - joint 5–95% coverage (target 81%), median error, 5–95% width.
- Row counts at h = 2.0 s: ETH 5,252, Hotel 2,870, Zara1 3,370, Zara2 7,036, Univ 16,806. The training pool without each held-out scene has 30,082 (ETH out) / 32,464 (Hotel) / 31,964 (Zara1) / 28,298 (Zara2) / 18,528 (Univ) rows: **12 to 22 times the 1,500-row context (median 20×)**. The rule below keeps LOSO5's wording "about 15 times"; a public sentence should say "12 to 22 times".

## Arms

| Arm | Trained on | Tuned on |
|---|---|---|
| `lgbm_tuned_all`, `cat_tuned_all` | all rows of the four training scenes | inner leave-one-training-scene-out on those four scenes (all their rows) |
| `lgbm_tuned_same`, `cat_tuned_same` | the same 1,500 context rows as TabPFN (375 per training scene), per seed 0, 1, 2 | inner leave-one-training-scene-out inside those 1,500 rows |
| `lgbm_tuned_all_cqr`, `cat_tuned_all_cqr` (**secondary**) | the tuned `all` model, 5–95% interval widened by split conformal | correction from the inner out-of-fold predictions only |
| `lgbm_all` (reference) | the pre-set `lgbm:m50:n100` on all rows, rerun with `M.make` unchanged | not tuned (LOSO5) |

- **LightGBM**: one `LGBMRegressor(objective="quantile")` per (axis, quantile), 10 models, as in `foresight/core/models.py`, but through a wrapper in the script that exposes the tuned settings (`LGBMQuantile` fixes the learning rate and has no subsampling). `subsample_freq=1`, `random_state=0`, `n_jobs=4`.
- **CatBoost**: one `MultiQuantile` model per axis (all five quantiles in one model, 2 models), `random_seed=0`, `thread_count=4`, `allow_writing_files=False`.

## Tuning (training scenes only, never the held-out scene)

- For held-out scene T, the four training scenes take turns as the inner validation scene V: train on the other three, predict **all rows of V** at h = 2.0.
- **Objective** = the mean over the four inner folds of each fold's mean 90% interval score on V (each training scene weighs the same, as in the 375-per-scene context). Lowest wins; a tie goes to the lower candidate number.
- **The configuration is chosen separately for each held-out scene** (five choices per model and arm; per (held-out scene, seed) for the `same` arms), then refit on all four training scenes (or on the 1,500 context rows) and scored once on the test rows.
- Cost sharing (no leakage): the inner model trained on the five scenes minus {T, V} is the same model for "held out T, validate on V" and "held out V, validate on T", so it is fitted once per unordered pair and predicts both. Held-out fold T reads only its predictions on V. 10 fits per candidate instead of 20.
- `same` arms: the 375 context rows of a scene for seed k are the same rows in every fold (`sample(375, random_state=k)`), so the same pair sharing holds: inner models train on 1,125 rows and validate on 375. Refit on the 1,500 rows in the LOSO5 order.
- **Random search** over a fixed candidate sequence (numpy `default_rng(0)`; candidate k does not depend on how many are drawn). **Candidate 0 is the fixed setting**, so tuning can never do worse than it on validation:
  - **LightGBM** candidate 0 = `lgbm:m50:n100` exactly: n_estimators 100, num_leaves 31, min_child_samples 50, learning_rate 0.05, subsample 1.0, colsample_bytree 1.0, reg_lambda 0.
    Space: n_estimators {100, 200, 400, 800}; num_leaves {7, 15, 31, 63}; min_child_samples {10, 20, 50, 100, 200}; learning_rate log-uniform [0.01, 0.2]; subsample {0.6, 0.8, 1.0}; colsample_bytree {0.6, 0.8, 1.0}; reg_lambda {0, 0.1, 1, 10}.
  - **CatBoost** has no pre-set in this repo. Candidate 0 = CatBoost's defaults (depth 6, l2_leaf_reg 3) with 500 iterations at learning rate 0.05.
    Space: iterations {200, 400, 600}; depth {4, 5, 6, 7}; learning_rate log-uniform [0.02, 0.2]; l2_leaf_reg log-uniform [1, 10].
    Depth ≤ 7 and iterations ≤ 600 are a budget limit: the pilot below measured 53 s per axis for depth 8 × 1,000 iterations on 30k rows.
- **Number of candidates** (from the timing pilot, below):
  - `all` arms: **16 candidates** for LightGBM (c00–c15) and **16** for CatBoost (c00–c15);
  - `same` arms: **the first 8** of the same sequences (c00–c07), for both models.

**Timing pilot** (`python tools/baselines_tuned.py --pilot`, `results/baselines_tuned_pilot.log`, not tracked):
- It fitted each candidate once on the largest pair-removed pool (ETH + Zara2 + Univ, 29,094 rows) and once on the matching 1,125 context rows (seed 0), predicting Hotel and Zara1 rows but **scoring nothing**; it printed fit times only.
- The machine was shared with another CPU-heavy job during the pilot (load 100%), so times are noisy: the same LightGBM 800-tree, 63-leaf setting took 14 s to 291 s.
- LightGBM, 32 candidates timed. Sum over the first N, times 10 pair fits (`all`) and 30 pair fits (`same`, 10 pairs × 3 seeds):
  - N = 8: `all` 21 min; N = 12: 41 min; **N = 16: 99 min**; N = 24: 160 min;
  - `same`: N = 8: 11 min, N = 16: 56 min.
- CatBoost, the pilot was stopped after 16 candidates (enough to price N = 16):
  - `all`, N = 16: about 58 min (c00–c15 sum 347 s × 10);
  - `same`: N = 8: about 35 min (71 s × 30), N = 16: about 105 min, because CatBoost has a high per-iteration overhead even on 1,125 rows (2–57 s per fit).
- The two model jobs run side by side (4 threads each). With 16 / 16 candidates for the `all` arms and 8 for the `same` arms, each job is projected at about 1.5–2 hours, inside the 2–3 hour budget even if the contention returns. 16 candidates for the `same` arms would have pushed CatBoost past 2.5 hours, so the `same` arms get the minimum of 8. Candidate 0 (the fixed setting) is in every list.

## Secondary arm: split-conformal widening (CQR)

- Only for the tuned `all` models. Per axis, conformity score E = max(lo − y, y − hi) for the 5–95% interval, on the **inner out-of-fold predictions of the chosen configuration** (the four inner validation scenes; each scene weighted equally).
- Correction q = the weighted quantile of E at level 0.9·(1 + 1/n) (n = number of out-of-fold rows; per-axis 90% target, so about 81% joint if the axes were independent). **Negative q (narrowing) is allowed**, as in standard CQR. Lower bound − q, upper bound + q; the median is unchanged; quantiles re-sorted.
- Caveat fixed now: the calibration is cross-scene and comes from models trained on three scenes, while the scored model is trained on four.
- TabPFN's stored rows had no such step, so this arm is a harder rival, reported **separately and not under the verdict rule**.

## Checks (stop on failure; do not "fix" by changing the sampling)

- The test rows and persons must match `results/loso5_rows.csv` exactly in all five scenes and all three seeds, and the stored constant-velocity error must equal |Y| of these test rows row by row (max |diff| < 1e-9).
- The pre-set `lgbm_all` (`M.make("lgbm:m50:n100")` unchanged) is rerun and must reproduce the stored interval scores: **max |diff| ≤ 1e-9 per scene**.
- Both checks run at the start of each model job (before any tuned model is fitted) and again in the report.

## Comparison

- Paired person bootstrap, 2,000 draws, persons resampled within scene, `boot()` and `scores()` from `tools/loso5.py`. TabPFN (stored rows) minus each arm, per scene and pooled. The `all` arms do not depend on the seed and are repeated over seeds 0–2, as `lgbm_all` was in LOSO5.
- One rng (`default_rng(0)`), comparisons in this fixed order: TabPFN − lgbm_tuned_all, cat_tuned_all, lgbm_tuned_same, cat_tuned_same, lgbm_tuned_all_cqr, cat_tuned_all_cqr, lgbm_all; then, descriptive only, lgbm_tuned_all − lgbm_all and cat_tuned_all − lgbm_all.

## Rule (fixed now)

**A. TabPFN (1,500 rows) against the tuned `all` models**, pooled 95% interval of TabPFN − tuned_all for LightGBM (L) and CatBoost (C):
1. If the interval is **entirely above 0 for either** model: "**a tuned model with 15 times more data is better**" (naming which); the tie claim is withdrawn. This case takes precedence over the others.
2. Else, if it is **entirely below 0 for both**: "**with 1,500 rows TabPFN beats tuned gradient boosting trained on about 15 times more**".
3. Else (no interval above 0, at most one below 0): "**with 1,500 rows TabPFN ties tuned gradient boosting trained on about 15 times more**". If one interval is below 0, add that TabPFN is significantly better than that one model only; "beats" is not claimed.

**B. TabPFN against the tuned `same` models** (pooled TabPFN − tuned_same):
1. Below 0 for **both**: "**TabPFN beats tuned gradient boosting on the same 1,500 rows**".
2. Below 0 for one, interval including 0 for the other: **narrowed** to "TabPFN beats tuned [that model] on the same 1,500 rows and ties tuned [the other]".
3. Both intervals include 0: **withdrawn**, replaced by "TabPFN ties tuned gradient boosting on the same 1,500 rows".
4. Above 0 for either: **withdrawn**, replaced by "tuned [that model] on the same 1,500 rows is better than TabPFN" (and, if the other is below 0, both facts are stated).

- Per-scene intervals are reported but do not change the verdict.
- **Two models are tested against one.** A pooled interval that only just excludes 0 should be read with that in mind.

**Script:** `tools/baselines_tuned.py` (`--pilot`, `--model lgbm`, `--model cat`, `--report`).
**Outputs:**
- `results/baselines_tuned.csv`: comparisons per scene and pooled;
- `results/baselines_tuned_rows.csv`: per-row scores of the six tuned arms (TabPFN and `lgbm_all` rows stay in `results/loso5_rows.csv`);
- `results/baselines_tuned_cache/`: inner fits, inner validation scores (`*_inner.csv`) and chosen configurations (`*_chosen.csv`), not tracked;
- `results/baselines_tuned_{pilot,lgbm,cat,report}.log`.

**Disclosure.** Before this doc was committed, only the timing pilot ran: it fitted candidates on training rows (the pool without Hotel and Zara1, and the seed-0 context of the same three scenes) and printed fit times only, no score. A plumbing smoke test (outside the repo) ran `run()` end to end with ddx, ddy replaced by random noise on 800-row subsamples, so no real score was produced. No tuned model has been scored on any test row or on any inner validation scene.
