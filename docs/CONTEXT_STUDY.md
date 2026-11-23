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
