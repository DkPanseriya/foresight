# Exploratory: rows from the new place, and similar rows from the bank, on five real scenes (written before any prediction of this study is scored, Mon 23 Nov)

**Why.** The core story is: "a robot arrives in a new place, grabs the most recent rows from there, pulls similar rows from the bank, and the forecast adapts without training". So far the adaptation result is simulated only (STORY P1, P1-fair), and on real scenes "better on arrival" was not supported (STORY 2b, claim A; `docs/LOSO5.md`). This study tests the two halves of the story on the five real pedestrian scenes (ETH, Hotel, Zara1, Zara2, Univ), each held out in turn:

1. **Few rows from the new place.** If the first part of the held-out scene's recording gives k labelled rows (k = 0, 50, 100, 250, 500), how much do TabPFN's ranges improve on the later part of that scene? Does LightGBM, refitted with the same rows, gain as much?
2. **Pull similar rows.** With no labelled rows from the new place, does choosing the context rows by similarity to the new scene's unlabelled feature rows beat the current rule (375 random rows per training scene)?

**Related protocol.** Ivanovic, Harrison and Pavone, "Expanding the deployment envelope of behavior prediction via adaptive meta-learning", ICRA 2023 (arXiv 2209.11820). Per its abstract, they add an adaptive Bayesian-regression layer (from meta-learning) to existing behaviour prediction models, adapt it offline or online with data from an unseen environment, and test on several real-world datasets. This study mirrors the spirit: train elsewhere, deploy in an unseen place, give the predictor a growing amount of labelled data from that place, measure prediction on later data from the same place, against a rival that adapts by refitting. **Differences:**
- no model is trained or updated for TabPFN: the place's rows only enter the context (in-context adaptation, not a Bayesian last layer);
- pedestrians from fixed cameras (ETH/UCY), not road agents;
- a 2 s horizon and interval scores of quantile boxes, not their trajectory metrics;
- the rival adapts by refitting gradient boosting on the extra rows, not by fine-tuning a neural network;
- one fixed split per scene (early part gives the rows, later part is tested), not an online stream.

## Data and split

- Rows exactly as LOSO5: `load()` from `tools/loso5.py` (OpenTraj, f4 features, noise 0, Kalman q 0.1, r 0.1, rows at h = 2.0 s). The recording is cut into 60 s windows (episodes); recording time of a row is `a = 60 · episode + t`.
- **Split point**, the same rule for all scenes: T_s = 0.3 × D, where D is the largest `a` among the scene's rows. 30% leaves at least 700 early rows (Hotel) for k ≤ 500 and over 2,000 later rows in every scene.
- **Early part (source of the k rows):** rows whose label is known by the split, `a + 2.0 ≤ T_s`.
- **Later part (test):** rows with `a ≥ T_s + 4.0 s`. The gap is the 2.0 s horizon plus the 2.0 s feature history (five samples at k = 1 step of 0.4 s; `round(0.2 / 0.4) = 0`, raised to 1 in `features.py`). So no test row's input overlaps any early label, and no test label is earlier than T_s + 6 s. Features never cross a 60 s window.
- **Persons on both sides.** `person` in LOSO5 embeds the window, so the same walker gets a new key in each window. Here a person is matched by raw `agent_id` (the OpenTraj id, kept by `foresight/domains/eth_ucy.py`). Any `agent_id` with a row in the early part is **dropped from the test side**, so the test set is the same for every arm, and a k row never comes from a person who is then tested. This drops 0 ids in ETH, Hotel and Zara1, 3 in Zara2 and 27 in Univ.
- **Test rows:** up to 1,500 random rows from the later part (`sample(..., random_state=0)`), standing people included. Every scene has more than 1,500, so each scene has 1,500 test rows.
- **These test rows differ from LOSO5** (later part only), so every arm, k = 0 included, is rerun on this test set. No stored LOSO5 row is reused as a reference.

| Scene | D (s) | T_s (s) | Early rows | Later rows kept | Ids dropped | Span / people of the 50, 100, 250, 500 most recent rows |
|---|---|---|---|---|---|---|
| ETH | 771 | 231 | 814 | 4,344 | 0 | 69 s / 8, 74 s / 9, 88 s / 15, 183 s / 38 |
| Hotel | 718 | 215 | 700 | 2,170 | 0 | 17 s / 9, 22 s / 10, 48 s / 16, 164 s / 44 |
| Zara1 | 358 | 107 | 1,044 | 2,303 | 0 | 16 s / 5, 21 s / 8, 36 s / 13, 66 s / 23 |
| Zara2 | 418 | 125 | 1,322 | 5,435 | 3 | 11 s / 8, 18 s / 8, 27 s / 15, 45 s / 21 |
| Univ | 214 | 64 | 5,937 | 8,430 | 27 | 4 s / 38, 5 s / 40, 7 s / 42, 9 s / 48 |

So "500 rows" means 9 s of a dense crowd on Univ and nearly 3 minutes on ETH and Hotel. Rows come every 0.4 s per person, so k rows hold far fewer independent people than k.

## Design decisions (fixed now)

- **The k rows are added on top of the 1,500 bank rows** (context 1,500 + k). On the hosted API the price is flat per call (`docs/MODEL_SWEEP.md`), and replacing bank rows would mix "gaining rows from here" with "losing bank rows". The cost of this choice: the context also grows (up to 2,000). A **control arm** adds 500 more bank rows instead (125 per training scene, not in the base context), so "rows from here" can be told apart from "more rows".
- **The k rows are the most recent before the split** (the story says "most recent"): the early rows sorted by label time `a + 2` descending, ties by `agent_id` then `t`, and the first k taken. They are nested (the 50 are inside the 100, and so on). Random rows within the early part were left out for cost (below).
- **Base context** per seed 0, 1, 2: 375 random rows from each training scene, the same call as LOSO5 (`data[s].sample(375, random_state=seed)`); the k rows are appended to this seed's base, so k is the only change between arms of one seed.
- **Model:** hosted TabPFN pinned to `v3.5_default` (the LOSO5 "default", 8 estimators, `docs/MODEL_SWEEP.md`), one regressor call per axis, quantiles (0.05, 0.1, 0.5, 0.9, 0.95). The script stops if a call is billed as another version.

## Arms

**Question 1 (k rows from the new place), k ∈ {0, 50, 100, 250, 500}, seeds 0, 1, 2:**

| Arm | Trained on / context | Calls |
|---|---|---|
| `tab_k{k}` | TabPFN, base 1,500 + k most recent early rows | 5 scenes × 5 k × 3 seeds × 2 axes = 150 |
| `tab_bank500` (control) | TabPFN, base 1,500 + 500 more bank rows (`random_state = 100 + seed`, rows not in the base) | 30 |
| `lgbm_same_k{k}` | LightGBM on exactly the same rows as `tab_k{k}`, settings of the tuned "same rows" arm (`docs/BASELINES_TUNED.md`, candidate c02: 100 trees, 63 leaves, min child 100, lr 0.06155, λ 1) | local |
| `lgbm_all_k{k}` | LightGBM on all rows of the four training scenes plus the k rows, unweighted, with the tuned "all rows" setting chosen for that held-out scene (ETH c09, Hotel c06, Zara1 c06, Zara2 c15, Univ c06; committed table in `docs/BASELINES_TUNED.md`) | local |

- LightGBM through `fit_predict` and `candidates` imported from `tools/baselines_tuned.py` (4 threads, quantiles sorted). The committed candidate indices are used, not the original-search extension (the post-hoc `e01`, `e03` choices are not under a rule).
- `lgbm_all_k{k}` does not depend on the seed: one fit per (scene, k), repeated over seeds 0–2 for pairing, as in BASELINES_TUNED.
- In `lgbm_all_k{k}` the k rows are under 3% of 18,500–32,500 training rows, unweighted, so its gain is expected to be small by construction. The rule therefore also states the level comparison at k = 500, not only gains.

**Question 2 (similar rows, no labels from the new place):**

| Arm | Context | Calls |
|---|---|---|
| `tab_k0` (= the random rule) | 375 random rows per training scene, seeds 0–2 (shared with question 1) | (above) |
| `tab_knn` | 1,500 bank rows chosen by similarity to the new scene's early unlabelled feature rows | 5 × 2 = 10 |
| `tab_knn_k500` (descriptive, the whole story) | the `tab_knn` rows + the 500 most recent early rows | 10 |

- **Similarity:** `Bank` from `foresight/core/context.py` on all rows of the four training scenes (`max_rows` set above the pool size, so no subsampling). It standardises the 11 columns of `KNN_FEATS` (speed, a_lon, turn_rate, n0_dist, n0_x, n0_y, robot_dist, robot_closing, obst_dist, density_3m, h_f) with the bank's mean and spread. **This is a subset of f4, not the full 39-column space**: four of the 11 columns (robot_dist, robot_closing, obst_dist, h_f) are constant here and contribute nothing, so similarity rests on 7 columns of motion and nearest-neighbour geometry. `select()` is not used (its batch mix and recency logic is for the robot loop).
- **Queries:** 500 rows drawn at random from the early part (`random_state 0`), features only (labels unused). Using a fixed number of queries keeps the five scenes comparable; drawing them at random avoids the bias of `Bank.knn`'s cut, which keeps the earlier queries' neighbours first at the last rank. The neighbour count per query starts at ceil(1,500 / 500) = 3 and is raised by one until at least 1,500 unique rows come back; the first 1,500 are taken (asserted exactly 1,500).
- Similarity does not keep 375 rows per scene; the scene mix of the chosen rows is recorded.
- `tab_knn` and `tab_knn_k500` are deterministic: one call pair per scene, repeated over seeds 0–2 for pairing.

## Metrics and bootstrap

- `scores()` from `tools/loso5.py`: **primary, pooled 90% interval score at +2 s** on the later-part test rows; joint 5–95% coverage (target 81%), median error, 5–95% width.
- Paired person bootstrap, `boot()` from `tools/loso5.py` (2,000 draws, persons resampled within scene, 95% interval), one `default_rng(0)` in the fixed order of the contrasts below. Interval ends are rounded to 1e-9 before the rule (as MODEL_SWEEP).
- **Difference in gains** without new bootstrap code: per (scene, seed, row) the pseudo-arm `gain_tab_k{k}` = is90(`tab_k{k}`) − is90(`tab_k0`), and likewise `gain_lgbm_same_k{k}`, `gain_lgbm_all_k{k}`. `boot()` on the pair gives the difference in gains with the person bootstrap.

**Primary contrasts (one per verdict sentence):**
- **P1 (gain):** `tab_k500` − `tab_k0`.
- **P2 (difference in gains):** (`tab_k500` − `tab_k0`) − (`lgbm_same_k500` − `lgbm_same_k0`).
- **P3 (similarity):** `tab_knn` − `tab_k0`.

**Secondary, reported without a verdict:** the gain at each k (50, 100, 250) for TabPFN and both LightGBM arms; difference in gains against `lgbm_all` at each k; level `tab_k500` − `lgbm_all_k500` and `tab_k0` − `lgbm_all_k0`; `tab_k500` − `tab_bank500` (rows from here against more bank rows); `tab_knn_k500` − `tab_k500` and − `tab_k0`; coverage and error differences; per-scene intervals.

**Multiple comparisons.** Three primary contrasts, each answering its own question with its own sentence, at 95% each with no family correction. Everything else is descriptive and changes no sentence. A primary interval whose nearer end is within 0.005 of 0 will be reported as "only just" excluding 0.

## Rule (fixed now)

**Question 1, gain (P1), pooled 95% interval of `tab_k500` − `tab_k0`:**
- entirely below 0: "**With 500 labelled rows from the first part of a new scene, TabPFN's ranges on the later part improve by X, without training.**"
- includes 0: "**500 labelled rows from the new scene did not measurably improve TabPFN's ranges on the later part.**"
- entirely above 0: "**Adding 500 rows from the new scene made TabPFN's ranges worse on the later part.**"

**Question 1, against LightGBM on the same rows (P2):**
- entirely below 0: "**TabPFN gains more from the same rows than LightGBM refitted on them**" (by X).
- includes 0: "**TabPFN and LightGBM refitted on the same rows gain about the same; no measurable difference.**"
- entirely above 0: "**LightGBM refitted on the same rows gains more than TabPFN.**"
- Always stated with it, descriptive: the level at k = 500 against the tuned all-rows LightGBM refit with the same rows ("refit, unweighted"), `tab_k500` − `lgbm_all_k500`, worded tie / better / worse by its interval.

**Question 2 (P3), pooled 95% interval of `tab_knn` − `tab_k0`:**
- entirely below 0: "**With no labelled rows from the new place, choosing the 1,500 context rows by similarity to the new scene beats the random rule by X.**"
- includes 0: "**Choosing context rows by similarity made no measurable difference against the random rule.**"
- entirely above 0: "**Choosing context rows by similarity was worse than the random rule.**"

Per-scene intervals are reported, one line per scene, and do not change a sentence. The control `tab_bank500` decides only how a P1 gain is worded in the discussion: if `tab_k500` − `tab_bank500` includes 0, the gain cannot be credited to the rows being from the new place rather than to more rows.

## Budget

- Hosted calls: 150 (question 1) + 30 (control) + 10 (`tab_knn`) + 10 (`tab_knn_k500`) = **200 calls, 2,000,000 credits** at 10,000 per call (`quota_v3`), plus 2 pilot calls. **Hard cap 3,000,000 credits (300 calls) for the whole study.** The script counts its own calls (the account is shared with other sessions, so the server delta may include their calls) and refuses to start a call that would pass 300; it also records the server delta.
- Account 1 (`TABPFN_TOKEN`) serves; account 2 (`TABPFN_TOKEN_2`) only after a quota or limit error on account 1. The account index is stored with every call. Tokens are read from `.env` and never printed. At least 1.5 s between calls (60 predictions per minute).
- Every quantile array is cached in `results/context_study_cache/` under a hash of the context, targets and test arrays and the model path, so a rerun or a crash costs nothing, and a changed design cannot reuse a stale array. `--dry` prints the call count and credit estimate without calling.
- Usage goes to `results/api_usage.csv` in its column format.
- **Local CPU** (no job over about 10 minutes, 4 threads): `lgbm_same` is 75 small fits; `lgbm_all` is 25 fits on 18,500–32,500 rows, run per held-out scene. The pilot times one `lgbm_all` fit per setting; if a scene's job would pass 10 minutes, it is split further by k.
- **Left out for cost or time:** random (not most recent) k rows within the early part (30 calls); transductive similarity on the test rows' own features (10 calls); similarity balanced per training scene; more seeds; k above 500; a weighted LightGBM refit that up-weights the k rows; CatBoost; LightGBM on the similarity context.

## Pilot (scores nothing)

`python tools/context_study.py --pilot`: two hosted calls (one context, both axes) on training-scene rows only (ETH-out fold: context of seed 0 from Hotel, Zara1, Zara2, Univ plus 500 extra Hotel rows standing in for k rows, predicting 1,500 Univ rows), checking the pinned version, the round trip and the cache; and one timed `lgbm_all` fit per tuned setting on the largest pool. No score is computed or printed.

**Disclosure.** Before this doc was committed, only row counts were computed: per scene, the split times, the early and later row counts, the dropped ids, and the span and person count of the most recent k rows (the table above). No prediction was made and no label was summarised.

**Script:** `tools/context_study.py` (`--dry`, `--pilot`, `--run`, `--lgbm SCENE`, `--report`).
**Outputs:** `results/context_study.csv` (contrasts per scene and pooled), `results/context_study_rows.csv` (per-row scores), `results/context_study_calls.csv` (per call: arm, scene, seed, axis, account, billed version, round trip, server delta), `results/context_study_*.log`.

## Results (plan commit 9b63cab; pilot, run and report after it; `results/context_study.csv`, `results/context_study_rows.csv`, `results/context_study_calls.csv`, logs `results/context_study_{pilot,run,lgbm,report}.log`)

**Run facts:**
- 202 hosted regressor calls (2 pilot + 200 study), **all served by account 1** (account 2 never used), every one billed as v3.5 with 8 estimators. 2,020,000 credits by server delta (10,790,000 → 12,810,000), exactly 10,000 per call: 67% of the 3,000,000 cap. Logged in `results/api_usage.csv`.
- The pilot (two calls on training-scene rows, plus LightGBM timing) found nothing that needed an amendment: one tuned all-rows LightGBM fit took 2–10 s of wall time on 30,000 rows. No rule or design point was changed after the plan commit.
- Local CPU: about 10 CPU-minutes for all LightGBM fits (4 threads, five per-scene jobs of 1–4 CPU-minutes each), about 1.5 for the pilot, and about 8 wall-minutes on one core for the report's bootstrap (not timed directly; from file times).
- The hosted-call cache (`results/context_study_cache/`) is not tracked, so "a rerun costs nothing" holds on this machine only; the per-row scores are in `results/context_study_rows.csv`.
- Median API round trip 3.8 s per call.

**90% interval score at +2 s on the later-part test rows** (lower is better; mean over seeds 0–2; 1,500 test rows per scene):

| Arm | ETH | Hotel | Zara1 | Zara2 | Univ | Pooled |
|---|---|---|---|---|---|---|
| TabPFN, k = 0 (random rule, 1,500 rows) | 1.560 | 1.095 | 1.209 | 1.145 | 1.849 | 1.371 |
| TabPFN, k = 50 | 1.548 | 1.075 | 1.209 | 1.145 | 1.821 | 1.360 |
| TabPFN, k = 100 | 1.548 | 1.073 | 1.204 | 1.143 | 1.811 | **1.356** |
| TabPFN, k = 250 | 1.548 | 1.070 | 1.207 | 1.155 | 1.808 | 1.358 |
| TabPFN, k = 500 | 1.547 | **1.054** | 1.201 | 1.152 | 1.855 | 1.362 |
| TabPFN, 500 more bank rows (control) | **1.543** | 1.079 | **1.196** | **1.122** | 1.851 | 1.358 |
| TabPFN, similarity context | 1.563 | 1.164 | 1.230 | 1.150 | 1.926 | 1.407 |
| TabPFN, similarity + k = 500 | 1.564 | 1.102 | 1.216 | 1.126 | 1.858 | 1.373 |
| LightGBM same rows, k = 0 | 1.715 | 1.138 | 1.271 | 1.291 | 2.089 | 1.501 |
| LightGBM same rows, k = 500 | 1.695 | 1.087 | 1.254 | 1.272 | 2.059 | 1.473 |
| LightGBM tuned all rows, k = 0 | 1.591 | 1.101 | 1.215 | 1.145 | 1.893 | 1.389 |
| LightGBM tuned all rows + k = 500 | 1.586 | 1.105 | 1.213 | 1.140 | 1.869 | 1.382 |

The LightGBM arms at k = 50, 100, 250 are in `results/context_study_report.log`.

**Pooled joint 5–95% coverage** (target 81%) / **median error** / **width**:

| Arm | Coverage | Error | Width |
|---|---|---|---|
| TabPFN, k = 0 | 82.9% | 0.344 m | 0.946 m |
| TabPFN, k = 100 | 82.8% | 0.341 m | 0.930 m |
| TabPFN, k = 500 | 82.5% | 0.340 m | 0.935 m |
| TabPFN, 500 more bank rows | 83.2% | 0.342 m | 0.943 m |
| TabPFN, similarity context | 84.9% | 0.354 m | 1.038 m |
| LightGBM same rows, k = 0 / 500 | 73.5% / 72.2% | 0.351 / 0.344 m | 0.807 / 0.774 m |
| LightGBM tuned all rows, k = 0 / 500 | 80.8% / 81.3% | 0.345 / 0.342 m | 0.925 / 0.923 m |

**Gain from k rows** (score at k minus score at k = 0, pooled interval score, person bootstrap, 95% interval; \* = excludes 0):

| k | TabPFN | LightGBM same rows | LightGBM tuned all rows + k | TabPFN gain − LightGBM-same gain | TabPFN gain − LightGBM-all gain |
|---|---|---|---|---|---|
| 50 | −0.012 [−0.016, −0.008] \* | −0.005 [−0.010, −0.000] \* | −0.002 [−0.006, +0.003] | −0.007 [−0.012, −0.001] \* | −0.010 [−0.016, −0.004] \* |
| 100 | −0.016 [−0.022, −0.010] \* | −0.011 [−0.017, −0.005] \* | −0.002 [−0.006, +0.004] | −0.004 [−0.011, +0.002] | −0.014 [−0.021, −0.007] \* |
| 250 | −0.014 [−0.024, −0.004] \* | −0.007 [−0.017, +0.001] | −0.001 [−0.006, +0.005] | −0.006 [−0.016, +0.002] | −0.013 [−0.024, −0.003] \* |
| **500** | **−0.010 [−0.023, +0.004]** | −0.028 [−0.040, −0.015] \* | −0.006 [−0.012, −0.001] \* | **+0.018 [+0.006, +0.030]** \* | −0.003 [−0.017, +0.011] |

**Other pooled contrasts (descriptive):**
- Level at k = 500, TabPFN − tuned all-rows LightGBM refit with the same 500 rows (unweighted): −0.021 [−0.037, −0.004]; at k = 0: −0.017 [−0.032, −0.003]. TabPFN − LightGBM on the same rows at k = 500: −0.112 [−0.132, −0.090].
- Rows from here against more bank rows: TabPFN k = 500 − TabPFN + 500 bank rows +0.004 [−0.010, +0.016]; the 500 extra bank rows alone against k = 0: −0.013 [−0.018, −0.008].
- Similarity + k = 500: against k = 500 +0.011 [−0.003, +0.025]; against k = 0 +0.002 [−0.016, +0.020].
- Coverage and error, pooled: TabPFN k = 500 − k = 0, coverage −0.5 pts [−1.0, −0.1], error −0.004 m [−0.006, −0.002]. Similarity − random, coverage +1.9 pts [+1.2, +2.6], error +0.010 m [+0.008, +0.013].

**Per scene (primaries; interval score):**
- P1, TabPFN k = 500 − k = 0: ETH −0.013 [−0.034, +0.013]; **Hotel −0.041 [−0.061, −0.020]**; Zara1 −0.008 [−0.046, +0.021]; Zara2 +0.007 [−0.019, +0.032]; Univ +0.007 [−0.037, +0.052]. Better in one scene, level in four.
- P2, TabPFN gain − LightGBM-same gain at k = 500: positive in all five (ETH +0.007, Hotel +0.010, Zara1 +0.009, Zara2 +0.026, Univ +0.036), none significant alone (Univ [−0.001, +0.077], Zara2 [−0.003, +0.054]).
- P3, similarity − random: positive in all five; significant in **Hotel +0.069 [+0.044, +0.096]** and **Univ +0.077 [+0.026, +0.126]**; ETH +0.004, Zara1 +0.021, Zara2 +0.005, level.

**Similarity context, scene mix** (of 1,500 rows; neighbours per query 4–8): ETH held out: Zara2 424, Hotel 411, Zara1 409, Univ 256. Hotel: ETH 455, Zara2 430, Zara1 308, Univ 307. Zara1: Zara2 578, ETH 362, Univ 308, Hotel 252. Zara2: Zara1 494, ETH 453, Univ 321, Hotel 232. Univ: Zara2 729, ETH 411, Zara1 211, Hotel 149.

### Verdict by the rule

- **Question 1, gain (P1): "500 labelled rows from the new scene did not measurably improve TabPFN's ranges on the later part."** Pooled −0.010 [−0.023, +0.004].
- **Question 1, against LightGBM (P2): "LightGBM refitted on the same rows gains more than TabPFN."** Difference in gains +0.018 [+0.006, +0.030] at k = 500: LightGBM on the same rows gained −0.028, TabPFN −0.010. Stated with it, by the rule: at k = 500 TabPFN is still **better in level** than the tuned all-rows LightGBM refit with the same 500 rows (refit, unweighted), −0.021 [−0.037, −0.004]. That lead was already there at k = 0 (−0.017), so it is not adaptation.
- **Question 2 (P3): "Choosing context rows by similarity was worse than the random rule."** Pooled +0.035 [+0.019, +0.052].

None of the three primary intervals is within 0.005 of 0 at its nearer end.

### What it means

- **The "grab the most recent rows" half of the story is not supported at the size the rule named.** 500 rows from the first 30% of each recording did not measurably improve TabPFN's ranges on the rest of that recording. The secondary rows show small, significant gains at 50, 100 and 250 rows (−0.012 to −0.016, about 1% of the score), and the best pooled TabPFN arm is k = 100 (1.356 against 1.371). At 500 rows the gain fades, driven by Univ and Zara2, where the 500 rows are 9 s and 45 s of one crowd. This is a pattern seen after the run, not a finding: no rule was written for "small k".
- **At 500 rows, the scene rows were worth no more than bank rows.** Adding 500 random rows from the four training scenes instead helped TabPFN as much (−0.013 [−0.018, −0.008]), and TabPFN with the 500 scene rows was level with TabPFN with 500 more bank rows (+0.004 [−0.010, +0.016]). The control exists only at 500, so the small gains at 50–250 rows have no matched "more bank rows" arm and cannot be credited either way.
- **LightGBM on 1,500 + k rows gains more from the same 500 rows than TabPFN does**, but from a much worse start (1.501 → 1.473, still 0.112 behind TabPFN). The fair reading: the rows close part of LightGBM's gap, and TabPFN's lead in level stays.
- **Against the tuned all-rows LightGBM, TabPFN is ahead on this later-part test set at k = 0 and k = 500**, the two values bootstrapped (−0.017 and −0.021; the point estimates at 50–250 point the same way), unlike the full-scene LOSO5 test, where the two tied. This is a different test set (later part of each scene, crossers dropped), so it does not overturn LOSO5; it is descriptive here.
- **The "pull similar rows" half fails on this test.** Choosing the 1,500 rows nearest to the new scene's early feature rows made TabPFN's boxes 10% wider (1.038 against 0.946 m) and over-covering (84.9%), with a larger median error (+0.010 m). Its point estimate was worse in all five scenes; the per-scene interval excludes 0 only in Hotel and Univ. Similarity on 7 motion and neighbour columns draws a lopsided mix of scenes (for Univ, half the rows from Zara2) and many rows of the same few people, which appears to widen the predictive spread rather than sharpen it; that explanation is not tested. Adding the 500 recent rows on top brought it back to the random rule's level (+0.002 [−0.016, +0.020]), not past it.
- **Coverage stays close to target for every TabPFN arm (82.5–84.9%)**, as with the random-context TabPFN in LOSO5.

### Caveats

- One split rule (30% of recording time) and one gap. The later part of a scene can differ from the early part in crowd density. A different fraction could move the k results.
- "k rows" are not k independent examples: rows come every 0.4 s per person, so 500 rows are 21–48 people (table in Data and split). On Univ they are 9 s of one moment.
- The k rows are added on top of the bank rows, so context size grows with k (up to 2,000). The control arm shows this growth alone is worth about as much as the scene rows.
- Similarity used `KNN_FEATS` (11 columns, 4 constant here), not the full 39 f4 columns, with 500 random early rows as queries; one similarity rule was tested. Balanced per-scene similarity, transductive similarity on the test rows' own features, and removal of near-duplicate rows were not tried. "Similarity is worse" holds for this rule only.
- The tuned LightGBM settings were reused from `docs/BASELINES_TUNED.md` (tuned in the full-scene LOSO5 setting), not retuned with the k rows. The all-rows refit is unweighted, so its gain is small by construction (the k rows are under 3% of its training rows).
- Three primary contrasts at 95% each, no family correction. All three are clear of 0 by more than 0.005, so the wording does not depend on it.
- Zara1 and Zara2 share a camera (LOSO5 caveat).
- The P2 sentence holds at k = 500 only. At k = 50 the sign is the other way (TabPFN gained more than LightGBM on the same rows, −0.007 [−0.012, −0.001]); at 100 and 250 the difference includes 0.
- **Correction to the "Related protocol" paragraph (added Mon 23 Nov, after the run).** Before the plan commit only the abstract was read. A later search (paper listing, NVIDIA project page and the NVlabs `adaptive-prediction` repository) shows the paper also uses ETH/UCY pedestrian data, besides nuScenes and Lyft Level 5 (nuScenes → Lyft transfer, compared with whole-model fine-tuning). So the difference "pedestrians from fixed cameras, not road agents" is wrong for ETH/UCY: the domains overlap in part. The differences on metrics and horizon were not checked against the full text; the in-context (no update) and one-fixed-split (not online) differences stand.
- The small-k gains are post-hoc readings of descriptive rows. A claim that "50–250 recent rows help" would need its own pre-registered test, ideally with several split points.
