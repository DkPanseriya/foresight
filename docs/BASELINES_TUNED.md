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

## Results (plan commit 3e681d5, 17:34 Berlin; jobs 17:35–19:39, report 20:21; `results/baselines_tuned.csv`, `results/baselines_tuned_rows.csv`, logs `results/baselines_tuned_{lgbm,cat,report}.log`; no TabPFN call)

**Run facts:**
- Both checks passed, in each model job before any tuned fit and again in the report:
  - the test rows and persons match `results/loso5_rows.csv` in all five scenes and all three seeds; the stored constant-velocity error equals |Y| of these rows to ≤ 4e-16;
  - the pre-set `lgbm_all` rerun reproduces the stored interval scores to ≤ 4e-15 (tolerance 1e-9).
- Wall time: LightGBM job 46 min, CatBoost job 125 min (side by side), report 40 min; the timing pilot before the plan commit about 1 hour. The machine was shared with another CPU-heavy job throughout.
- No amendment to the rule: candidates, spaces, objective, arms and wording are as committed in 3e681d5.

**90% interval score at +2 s** (lower is better; mean over 3 context seeds; the `all` arms do not depend on the seed):

| Model | ETH | Hotel | Zara1 | Zara2 | Univ | Pooled |
|---|---|---|---|---|---|---|
| TabPFN (1,500 rows, stored LOSO5 rows) | **1.500** | 1.062 | 1.284 | 1.226 | 1.720 | 1.358 |
| LightGBM tuned, all rows | 1.530 | 1.043 | 1.255 | 1.217 | **1.712** | **1.351** |
| CatBoost tuned, all rows | 1.548 | 1.053 | 1.269 | **1.198** | 1.771 | 1.368 |
| LightGBM pre-set `lgbm_all` (LOSO5) | 1.521 | **1.035** | **1.252** | 1.251 | 1.770 | 1.366 |
| LightGBM tuned, same 1,500 rows | 1.638 | 1.084 | 1.336 | 1.334 | 1.945 | 1.467 |
| CatBoost tuned, same 1,500 rows | 1.864 | 1.111 | 1.424 | 1.378 | 2.263 | 1.608 |
| *Secondary:* LightGBM tuned all + CQR | 1.515 | 1.046 | 1.258 | 1.226 | 1.694 | 1.348 |
| *Secondary:* CatBoost tuned all + CQR | 1.534 | 1.060 | 1.270 | 1.206 | 1.751 | 1.364 |

**Pooled joint 5–95% coverage** (target 81%), **median error** and **width**:

| Model | Coverage | Error | Width |
|---|---|---|---|
| TabPFN | 82.8% | 0.333 m | 0.923 m |
| LightGBM tuned, all | 81.7% | 0.335 m | 0.908 m |
| CatBoost tuned, all | 81.3% | 0.333 m | 0.917 m |
| LightGBM pre-set, all | 80.7% | 0.332 m | 0.876 m |
| LightGBM tuned, same | 74.7% | 0.341 m | 0.791 m |
| CatBoost tuned, same | 66.3% | 0.344 m | 0.700 m |
| LightGBM tuned all + CQR | 83.6% | 0.335 m | 0.946 m |
| CatBoost tuned all + CQR | 83.4% | 0.333 m | 0.946 m |

Per-scene coverage, TabPFN / LightGBM tuned all / CatBoost tuned all: ETH 82.0 / 74.2 / 75.1%, Hotel 87.0 / 86.5 / 85.6%, Zara1 85.6 / 88.7 / 87.9%, Zara2 82.1 / 83.3 / 85.6%, Univ 77.5 / 75.7 / 72.4%.

**Paired differences in interval score, TabPFN minus rival** (person bootstrap, 2,000 draws, 95% interval; \* = excludes 0):

| Rival | ETH | Hotel | Zara1 | Zara2 | Univ | Pooled |
|---|---|---|---|---|---|---|
| LightGBM tuned, all | −0.030 | +0.019 | +0.028 | +0.009 | +0.008 | **+0.007 [−0.009, +0.023]** |
| CatBoost tuned, all | −0.048 \* | +0.009 | +0.014 | +0.028 | −0.051 \* | **−0.010 [−0.027, +0.007]** |
| LightGBM tuned, same | −0.138 \* | −0.022 | −0.053 \* | −0.108 \* | −0.225 \* | **−0.109 [−0.130, −0.088]** |
| CatBoost tuned, same | −0.364 \* | −0.050 \* | −0.140 \* | −0.152 \* | −0.543 \* | **−0.250 [−0.285, −0.218]** |
| *Secondary:* LightGBM tuned all + CQR | −0.015 | +0.016 | +0.026 | −0.000 | +0.026 | +0.011 [−0.005, +0.028] |
| *Secondary:* CatBoost tuned all + CQR | −0.034 | +0.002 | +0.014 | +0.021 | −0.031 | −0.006 [−0.024, +0.012] |
| LightGBM pre-set `lgbm_all` (reproduces LOSO5) | −0.021 | +0.027 \* | +0.032 | −0.025 | −0.050 \* | −0.008 [−0.024, +0.008] |

Per-scene intervals are in `results/baselines_tuned.csv`. In the last row the Zara1 interval is [−0.000, +0.068], just short of the LOSO5 "significant" mark; only the bootstrap draw order differs.

**Pooled paired differences in coverage and error** (TabPFN minus rival):
- LightGBM tuned all: coverage +1.2 pts [+0.5, +1.8], error −0.002 m [−0.005, −0.000].
- CatBoost tuned all: coverage +1.5 pts [+0.8, +2.2], error −0.001 m [−0.003, +0.001].
- LightGBM tuned same: coverage +8.1 pts [+7.5, +8.8], error −0.008 m [−0.010, −0.006].
- CatBoost tuned same: coverage +16.5 pts [+15.5, +17.5], error −0.011 m [−0.013, −0.009].
- With CQR the tuned `all` models cover slightly more than TabPFN: LightGBM −0.8 pts [−1.4, −0.1], CatBoost −0.5 pts [−1.1, +0.1].

**Tuning, descriptive:** tuned LightGBM on all rows beats the pre-set by −0.014 [−0.024, −0.006] pooled (Zara2 −0.034 and Univ −0.058 significant; no scene significantly worse). Tuned CatBoost on all rows is level with the pre-set LightGBM (+0.002 [−0.010, +0.014]).

### Chosen configurations (`results/baselines_tuned_cache/*_chosen.csv`)

| Arm | Held-out scene → candidate | Settings | Inner objective, chosen vs candidate 0 |
|---|---|---|---|
| LightGBM all | ETH → c09 | 800 trees, 7 leaves, min child 50, lr 0.048, colsample 0.8, λ 0.1 | 1.330 vs 1.344 |
| | Hotel, Zara1, Univ → c06 | 200 trees, 7 leaves, min child 10, lr 0.075, subsample 0.6, colsample 0.8, λ 1 | 1.445 vs 1.465; 1.394 vs 1.406; 1.301 vs 1.325 |
| | Zara2 → c15 | 800 trees, 15 leaves, min child 200, lr 0.020 | 1.421 vs 1.440 |
| LightGBM same | c02 in all 15 (scene, seed) cells | 100 trees, 63 leaves, min child 100, lr 0.062, λ 1 | e.g. ETH seed 0: 1.452 vs 1.461 |
| CatBoost all | ETH → c02 | 200 iterations, depth 4, lr 0.130, l2 8.2 | 1.345 vs 1.412 |
| | Hotel, Zara1, Zara2, Univ → c07 | 200 iterations, depth 5, lr 0.053, l2 1.07 | 1.452 vs 1.524; 1.391 vs 1.438; 1.440 vs 1.552; 1.296 vs 1.375 |
| CatBoost same | c07 in all 15 cells | 200 iterations, depth 5, lr 0.053, l2 1.07 | e.g. ETH seed 0: 1.686 vs 2.354 |

The CQR corrections (secondary arm) were small: 0.00 to +0.04 m per axis, largest on Zara2 and Univ, never meaningfully negative.

### Verdict by the rule

- **A (tuned, all rows): "with 1,500 rows TabPFN ties tuned gradient boosting trained on about 15 times more."**
  - Neither pooled interval excludes 0: LightGBM +0.007 [−0.009, +0.023], CatBoost −0.010 [−0.027, +0.007].
  - The tie claim survives tuning. "About 15 times" is 12 to 22 times in fact (median 20×, see Design).
- **B (tuned, same rows): "TabPFN beats tuned gradient boosting on the same 1,500 rows."**
  - Both pooled intervals are below 0: LightGBM −0.109 [−0.130, −0.088], CatBoost −0.250 [−0.285, −0.218].
  - Against LightGBM it is better in 4 of 5 scenes (Hotel −0.022 [−0.051, +0.007], level), against CatBoost in all 5.
- Two models are tested against one. Both pooled intervals in B are far from 0. In A, CatBoost's lower bound is −0.027, but LightGBM's is −0.009: a LightGBM gain of about 0.009 would flip it (see Caveats).
- **Secondary (CQR), not under the rule:** conformal widening helps the tuned models slightly (LightGBM 1.351 → 1.348, CatBoost 1.368 → 1.364), and TabPFN still ties both (+0.011 [−0.005, +0.028]; −0.006 [−0.024, +0.012]).

### What it means

- **Tuning moved the rival but not the conclusion.** Tuned LightGBM on all rows is the best tree model (pooled 1.351, 0.014 better than the pre-set). Its point estimate now sits slightly *ahead* of TabPFN (+0.007), where the pre-set sat slightly behind (−0.008). Both are inside the noise, so the honest sentence is a tie, not a lead for either side.
- **The scene pattern stays direction-dependent.** TabPFN does better on ETH (and on Univ against CatBoost), the trees on Hotel and Zara1, the Zara camera sharing a site with training data (LOSO5 caveat). Against the tuned `all` models, only TabPFN's wins over CatBoost on ETH and Univ are significant per scene.
- **TabPFN keeps the most even ranges.** It covers 82.8% against 81.3–81.7% for the tuned trees on all rows (+1.2 to +1.5 pts, significant) at about the same width; the trees fall to 72–76% on ETH and Univ. A conformal step on the trees closes that pooled gap, as expected.
- **Data efficiency holds against tuned rivals.** On the same 1,500 rows the best tuned tree model (LightGBM, 1.467) is 0.109 worse than TabPFN and covers 74.7%. Tuning inside 1,500 rows bought LightGBM only about 0.02 over the pre-set (LOSO5 same-rows LightGBM, pooled about 1.489).
- **Validation preferred small models.** Under scene shift, inner leave-one-scene-out picked shallow LightGBM (7 leaves in 4 of 5 folds) and the smallest CatBoost (200 iterations). More capacity fits the training scenes but transfers worse.

### Caveats

- **CatBoost's choices sit on the edge of its search space**: 200 iterations, the minimum, in every fold and every `same` cell, depth 4–5. A wider space with fewer iterations or shallower trees might do better, so "tuned CatBoost" means tuned within the space written before the run.
  - This weighs most on the `same` arm: CatBoost on 1,125–1,500 rows was far worse than LightGBM (1.608 against 1.467), and its candidate 0 (500 iterations) scored 2.2–2.6 on inner validation.
  - The B verdict does not depend on it: TabPFN beats tuned LightGBM on the same rows by itself (−0.109 [−0.130, −0.088]).
- LightGBM `all` also chose the smallest leaf count (7) in 4 of 5 folds, one edge of its space; its other chosen settings are interior.
- The `same` arms had 8 candidates (the minimum), the `all` arms 16, set by the pilot's budget on a shared CPU.
- Each choice rests on four inner folds, two of which (Zara1, Zara2) share a camera.
- TabPFN's rows are the LOSO5 hosted run (an earlier session of the hosted default model), not rerun here.
- The pre-set `lgbm_all` reruns in the checks used `M.make` unchanged, so they ran with LightGBM's default thread count, not the 4-thread cap.
- The most fragile cell is TabPFN − tuned LightGBM all, +0.007 [−0.009, +0.023]: a further gain of about 0.009 for LightGBM would put the interval wholly above 0 and flip verdict A. The post-hoc check below tests exactly that.

## Post-hoc check: search-space edges (written Mon 23 Nov, after the results above and before this check ran; not under the rule)

**Why.** LightGBM `all` chose the smallest leaf count (7) in 4 of 5 folds, and CatBoost chose the minimum 200 iterations everywhere. The committed verdict A is closest to flipping against LightGBM. So this check extends both `all` searches below those edges.

**What (`tools/baselines_tuned_sens.py`):**
- 8 extra LightGBM candidates (numpy `default_rng(1)`): num_leaves {3, 4, 5, 7}; the other settings drawn from the committed space.
- 8 extra CatBoost candidates (`default_rng(1)`): iterations {50, 100, 150}, depth {2, 3, 4}, learning_rate log-uniform [0.02, 0.3], l2_leaf_reg log-uniform [1, 10].
- Per held-out scene, the choice is made on the committed inner objective over the **union** of the original 16 and the 8 extra. The original inner predictions are read from the cache; the extension has its own cache prefix (`sens_`).
- The chosen model is refit on the four training scenes and scored once on the test rows. Arms `lgbm_tuned_all_ext`, `cat_tuned_all_ext`.
- Paired person bootstrap (fresh `default_rng(0)`): TabPFN minus each extended arm, and extended minus committed tuned arm, per scene and pooled.
- **Reading, fixed now:** the committed verdict stays as written. If TabPFN − `lgbm_tuned_all_ext` or − `cat_tuned_all_ext` is wholly above 0 pooled, this section will say plainly that a wider search beats TabPFN, and the tie sentence should then not be used without that qualification.
- **Context identity (also post-hoc):** the committed checks covered the test rows and `lgbm_all` only. The script also refits the pre-set LightGBM on the 1,500 context rows per (scene, seed), as `tools/loso5.py` did, and compares with the stored `lgbm` rows. A match confirms the `same` arms trained on TabPFN's context rows.
- Output: `results/baselines_tuned_sens.csv`, log `results/baselines_tuned_sens.log`.

### Post-hoc results (plan commit 9ef5f5b; run 35 min; `results/baselines_tuned_sens.csv`)

- **Context identity confirmed.** The pre-set LightGBM refit on the context rows reproduces the stored LOSO5 `lgbm` interval scores to ≤ 4e-15 in all 15 (scene, seed) cells. So the `same` arms trained on exactly TabPFN's 1,500 context rows.
- **CatBoost:** no extension candidate (50–150 iterations, depth 2–4) beat the committed choice in any fold. The 200-iteration edge is not binding from below, and the arm is unchanged (pooled 1.368; TabPFN − CatBoost −0.010 [−0.027, +0.007]).
- **LightGBM:** two folds switched to 4-leaf candidates with slightly better inner scores:
  - Zara2: e01 (100 trees, 4 leaves, min child 200, lr 0.119), inner 1.4199 against 1.4209;
  - Univ: e03 (800 trees, 4 leaves, min child 50, lr 0.025), inner 1.2957 against 1.3014.
  - Test interval score: pooled 1.351 → 1.350 (extended − committed −0.001 [−0.007, +0.005]).
  - **TabPFN − extended LightGBM: +0.008 [−0.008, +0.024]**, still a tie.
  - Coverage of the extended LightGBM: 82.3%, against 81.7% for the committed arm and 82.8% for TabPFN.
- **Reading:** widening the search below the edges did not move either model meaningfully. Verdict A stands, and so does its fragility: the LightGBM interval's lower bound is −0.008.
