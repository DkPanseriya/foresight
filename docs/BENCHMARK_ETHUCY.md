# TabPFN on the standard ETH/UCY benchmark (pre-registration, Sat 28 Nov)

**Why.** Every pedestrian result so far (`docs/LOSO5.md`, `docs/BASELINES_NEURAL.md`) used our own episodes, our own row filter, 6 observed points and one horizon, scored by interval score. None of it can sit next to a published ETH/UCY table. This study puts the project's forecaster (hosted TabPFN on f4 table rows, no training) on the standard protocol: leave-one-scene-out over ETH, Hotel, Univ, Zara1 and Zara2, 8 observed steps (3.2 s), 12 predicted steps (4.8 s) at 0.4 s, ADE and FDE in metres, deterministic (K = 1) and best of 20 (minADE_20, minFDE_20).

The expected outcome is "mid-field with 1,500 rows and no training", not a top score. The wording rule below gives every outcome a fixed, modest sentence.

This document is written in stages. Each stage is committed before the work it governs:
1. Data and anchors (this commit): the data source, the window count check and the two anchors with their tolerances, before either anchor is computed.
2. Design, adapter, metric convention, published list, wording rule and budget: before any model is scored on a test scene.
3. Results: after the run.

## 1. Data

**Source.** The Social-GAN split files (Gupta et al. 2018): per held-out scene, `train/`, `val/` and `test/` text files (frame, person, x, y in metres, tab separated, every 10 frames = 0.4 s).
- Social-GAN itself only links a Dropbox zip (`scripts/download_data.sh` at sgan commit `691231e1adb6a344c7bcea9ebf2534518b226ead`).
- So the files are taken from a pinned git copy: the Trajectron++ repository, github.com/StanfordASL/Trajectron-plus-plus, commit `1031c7bd1a444273af378c1ec1dcca907ba59830`, folder `experiments/pedestrians/raw/<fold>/{train,val,test}/`. This is the same commit the neural baselines used.
- Cross-check: five of the files (`eth/test/biwi_eth.txt`, `univ/test/students001.txt`, `univ/test/students003.txt`, `zara1/train/crowds_zara02_train.txt`, `hotel/val/biwi_eth_val.txt`) are byte-identical to the copies in github.com/abduallahmohamed/Social-STGCNN at commit `333d3a5`.
- The test files also match, detection for detection, the data in Schöller et al.'s repository (github.com/cschoeller/constant_velocity_pedestrian_motion, commit `7fe0716`), whose README says it is the Social-GAN data converted to JSON: ETH 5,492 detections, 360 people; Hotel 6,543, 389; Zara1 5,153, 148; Zara2 9,722, 204; Univ (students001 + students003) 39,766 = 21,813 + 17,953, 849 = 415 + 434 people.
- **Licence.** The Trajectron++ code is MIT licensed. The data files carry no licence of their own: ETH is Pellegrini et al. 2009, UCY is Lerner et al. 2007, distributed for research.
- **Layout.** 74 files (22 distinct contents), 14 MB, in `data/eth_ucy_std/<fold>/<split>/` (untracked, `data/` is ignored). `python -m tools.benchmark_ethucy.fetch` downloads them; `--check` verifies them against the committed SHA-256 list `tools/benchmark_ethucy/hashes.sha256`.
- **Univ.** The Univ test set is students001 + students003. The canonical Univ fold trains on `uni_examples_train`, a recording from the same university scene; that is part of the published protocol and is kept.

**Windows (the published protocol).** Social-GAN's loader (`sgan/data/trajectories.py`, `TrajectoryDataset`, commit `691231e`, MIT licence), read and run, not recalled:
- per file, the sorted list of distinct frame numbers; windows of 20 consecutive entries of that list, sliding by one (`skip = 1`);
- a person counts in a window only if present in all 20 frames (first frame at the window start and last frame at the window end);
- a window is kept only if **more than** `min_ped = 1` people count (`if num_peds_considered > min_ped`), so windows with a single complete person are dropped;
- positions rounded to 4 decimals (no effect: the files have 2).
- Every (kept window, complete person) pair is one test case: obs = frames 1–8, truth = frames 9–20.

**Count check.** `TrajectoryDataset(obs_len=8, pred_len=12, skip=1, min_ped=1, delim="\t")` was run on the fetched files in a scratch folder (not vendored, `python -I`). Windows / test cases:

| Fold | test | train | val |
|---|---|---|---|
| ETH | 70 / 181 | 2,785 / 29,809 | 660 / 5,349 |
| Hotel | 301 / 1,053 | 2,594 / 29,152 | 621 / 5,136 |
| Univ | 947 / 24,334 | 2,076 / 9,231 | 530 / 2,708 |
| Zara1 | 602 / 2,253 | 2,322 / 28,010 | 605 / 5,118 |
| Zara2 | 921 / 5,833 | 2,112 / 25,507 | 501 / 4,173 |

Our loader (`tools/benchmark_ethucy/data.py`) must give the same windows, the same people in the same order and the same coordinates (max |diff| = 0) in all 15 folders. If it does not, nothing else runs.

## 2. Anchors (fixed before either is computed)

**(a) Round trip.** For every test case of every fold, the true future positions are pushed through the whole pipeline: f4 features at the last observed frame, residual targets in the agent frame for the 12 steps, reconstruction to world metres, ADE and FDE. Pass: ADE = FDE = 0 to within 1e-9 m in every scene.

**(b) Published constant velocity.** No constant-velocity number published under the strict Social-GAN window rule was found (a search of papers and repositories turned up none). The anchor therefore uses the constant-velocity model of Schöller et al. 2020 (RA-L, arXiv 1903.07933v3, Table I, row "OUR"), whose evaluation code is public:
- **Their definition, reproduced in numpy on our fetched test files:** per person, the positions in frame order; windows of up to 20 positions sliding by one; windows shorter than 10 are dropped (8 observed plus at least 2 future); prediction = the last observed displacement repeated for 12 steps; ADE = mean error over the future steps that exist; FDE = error at the last future step that exists; scene value = mean over windows; average = mean of the five scenes (their `evaluate.py`, `ped_dataset.py`, `dataset_utils.py`, `metrics.py`).
- **Published values (ADE / FDE, m):** ETH 0.58 / 1.15, Hotel 0.27 / 0.51, Zara1 0.34 / 0.76, Zara2 0.31 / 0.69, Univ 0.46 / 1.02, average 0.39 / 0.83.
- **Tolerance (fixed now):** every one of the 12 numbers within 0.01 m. They are printed to 2 decimals, so rounding alone allows 0.005 m.
- **What it proves:** that our test files, our constant-velocity definition and our metric agree with a published number. The Social-GAN window rule is checked separately by the count check above.
- **On failure:** stop. No model is scored, and the doc says why.
- **Also reported, not an anchor:** the same last-two-point constant velocity on the Social-GAN windows (our own number; no published value to compare it with).

### Count check and anchor results (Sat 28 Nov; `results/benchmark_ethucy_anchors.log`, `results/benchmark_ethucy_anchors.csv`)

No model other than the two constant-velocity predictors had been run when these numbers were produced.

- **Count check: passed.** `python -m tools.benchmark_ethucy.anchors` compared our windows with arrays exported from Social-GAN's own loader. All 15 folders have the same windows, the same people in the same order and identical coordinates (max |diff| 0). The table in section 1 is therefore also our count.
- **Anchor (a): passed.** Max ADE 1.5e-15 m and max FDE 3.6e-15 m over all 33,654 test cases of the five scenes.
- **Anchor (b): passed.** Schöller's constant velocity on our files:

| Scene | Windows | Ours ADE / FDE (m) | Published | Difference |
|---|---|---|---|---|
| ETH | 2,398 | 0.5848 / 1.1586 | 0.58 / 1.15 | +0.0048 / +0.0086 |
| Hotel | 3,376 | 0.2779 / 0.5115 | 0.27 / 0.51 | +0.0079 / +0.0015 |
| Zara1 | 3,821 | 0.3461 / 0.7641 | 0.34 / 0.76 | +0.0061 / +0.0041 |
| Zara2 | 7,888 | 0.3136 / 0.6947 | 0.31 / 0.69 | +0.0036 / +0.0047 |
| Univ | 32,183 | 0.4659 / 1.0259 | 0.46 / 1.02 | +0.0059 / +0.0059 |
| Average | | 0.3977 / 0.8310 | 0.39 / 0.83 | +0.0077 / +0.0010 |

  - All 12 numbers are inside the 0.01 m tolerance.
  - Four differences exceed the 0.005 m that rounding allows, and every difference is positive. All 12 published values equal ours **truncated** to 2 decimals, so the table probably truncates rather than rounds. That is an inference, not something the paper states.
- **Constant velocity on the Social-GAN windows** (our own numbers, no published value to compare with):

| Scene | Cases | Last-two-point CV, ADE / FDE (m) | Kalman CV (our pipeline's zero residual), ADE / FDE (m) |
|---|---|---|---|
| ETH | 181 | 0.995 / 2.234 | 0.953 / 2.154 |
| Hotel | 1,053 | 0.323 / 0.617 | 0.248 / 0.477 |
| Univ | 24,334 | 0.524 / 1.165 | 0.580 / 1.232 |
| Zara1 | 2,253 | 0.431 / 0.960 | 0.476 / 1.015 |
| Zara2 | 5,833 | 0.326 / 0.729 | 0.361 / 0.771 |
| Average | | 0.520 / 1.141 | 0.524 / 1.130 |

  - The full-presence windows are harder than Schöller's in ETH (0.995 against 0.585 ADE): ETH keeps only 181 cases in 70 windows, so its scene value rests on few people.
  - This shows how much the published numbers depend on the window rule. Schöller's 0.39 / 0.83 cannot be compared with any number on the Social-GAN windows.

## 3. Design (fixed before any model is scored on a test scene)

### Data per fold

- **Test:** every Social-GAN test case of the held-out scene (ETH 181, Hotel 1,053, Univ 24,334, Zara1 2,253, Zara2 5,833). No subsample.
- **Training pool:** the fold's `train/` files only. `val/` is not used by any scored arm, since nothing is tuned; the pilot uses it (below).
- **Features:** f4 (`foresight/core/features.py`), 39 columns, built by `build_rows(query_only=True, noise=0)` from the window's **8 observed frames only** (section 4). The `h_f` column is the constant 0.4 in every row, and the robot and obstacle columns are constant padding. Constant columns carry no information and are kept so that the forecaster is the project's unchanged one.
- **Targets:** the residual to the row's Kalman constant velocity in the agent's own frame at each future step j = 1 … 12: dd_j = R(θ) · (x_{t+j} − p − v · 0.4 j s). Reconstruction: x = p + v · 0.4 j s + R(θ)ᵀ dd_j (`tools/benchmark_ethucy/data.py`, checked by anchor (a)).

### TabPFN arm (headline)

- Hosted TabPFN, model `v3.5_default` (8 estimators, the server default), pinned by `model_path` as in `tools/model_sweep.py`. No training, no tuning.
- **One regression per axis and future step:** 24 targets per fold, each one hosted call (fit on the context, predict all test cases).
- **Context: 1,500 rows**, 375 random rows from each of the four training scenes of the fold. Context seeds 0, 1, 2 (pandas `sample(random_state=seed)` per scene).
  - A scene means the files that define its test set: ETH = `biwi_eth`, Hotel = `biwi_hotel`, Zara1 = `crowds_zara01`, Zara2 = `crowds_zara02`, Univ = `students001` + `students003` (their `_train` files).
  - `crowds_zara03` and `uni_examples` are in the training split but belong to no benchmark scene. They enter only the "all training rows" arm (LightGBM).
  - **Shortfall rule:** a scene with fewer than 375 rows gives all of them, and the missing rows are shared as equally as possible among the other three (the earlier scenes in the order eth, hotel, univ, zara1, zara2 take the extra row). It applies to every fold except ETH, because `biwi_eth_train` has only 101 cases (40 windows). For example, the Hotel fold takes ETH 101, Univ 467, Zara1 466, Zara2 466, and the Univ fold takes ETH 101, Hotel 467, Zara1 466, Zara2 466. Every other training scene has at least 758 cases.
- **Output per call:** quantiles at the fixed grid G = {0.001, 0.005, 0.01, 0.02, …, 0.98, 0.99, 0.995, 0.999} (103 levels; one call returns them all), sorted per row so that they never cross.

### Adapter from marginals to trajectories (fixed now, never tuned on a test scene)

TabPFN gives, for each test case, a marginal distribution per axis and per step. It gives no joint trajectory. The adapter:
- **K = 1:** the per-step, per-axis median (level 0.5). It does not depend on any sampling scheme.
- **K = 20, primary:** independent draws with a fixed seed.
  - For each case and sample k = 1 … 20, one uniform level u_lon and one u_lat, each drawn independently and shared by all 12 steps.
  - The residual at step j is Q_{j,axis}(u), the model's quantile function at level u: linear interpolation in G, clamped at 0.001 and 0.999.
  - Generator: `numpy.random.default_rng([fold index, context seed])`, fold index 0–4 in the order eth, hotel, univ, zara1, zara2; one array [cases, 20, 2].
  - **Why rank-persistent:** a pedestrian's deviation from constant velocity is strongly correlated in time; someone drifting left at 2 s is usually further left at 4.8 s. Sharing one level across steps keeps each sample a smooth path at a consistent quantile. Drawing a fresh level per step would give jagged paths that no person walks.
  - **Why the two axes are independent:** the marginals carry no information about the dependence between the axes, so none is invented.
- **K = 20, secondary (labelled as such):** a deterministic 20-point design with u_lon,k = (k − 0.5)/20 and u_lat,k = (((7(k − 1)) mod 20) + 0.5)/20, k = 1 … 20, shared across steps. This is a lattice that fills the unit square evenly, and it is the same for every case.
- Both K = 20 variants are reported. The primary is the headline.

### Reference arms through the same pipeline

- **Constant velocity, K = 1, two versions:**
  - last-two-point velocity (Schöller's definition, the anchor);
  - the Kalman velocity of the f4 row (our pipeline's zero residual).
- **LightGBM median, K = 1:** one model per target (24 per fold), objective quantile at α = 0.5, the pre-set `lgbm:m50:n100` settings of `lgbm_all` (100 trees, `min_child_samples` 50, learning rate 0.05, 31 leaves), trained on **all** rows of the fold's `train/` files (9,231 to 29,809). 4 threads.
- **Not run:** many-quantile LightGBM (24 targets × 103 levels × 5 folds is about 12,000 fits, above the laptop limit; it would need a GPU or CPU pod). LightGBM therefore has no K = 20 number.
- **Secondary TabPFN arm with 5,000 context rows: not run,** by the budget rule below.

### Metric convention

- **Per case:** ADE = mean Euclidean error over the 12 future steps; FDE = error at step 12. In metres, world coordinates of the files.
- **K = 20:** per pedestrian (per case), minADE_20 = min over the 20 samples of that sample's ADE, and minFDE_20 = min over the 20 samples of that sample's FDE, each taken separately. This is what Schöller's `evaluate.py` does, and how the later papers define best of N (Trajectron++ v5: "minimum ADE and FDE from N randomly-sampled trajectories").
- **Also reported, not the headline:** the Social-GAN code's convention. Its `evaluate_helper` (`scripts/evaluate_model.py`, commit `691231e`) sums the errors of all people in a window for each sample and takes the minimum of that sum. That is one joint choice per window, which is stricter than a per-person minimum. The Social-GAN paper's text does not describe this.
- **Scene value:** mean over all test cases of the scene. **Average:** mean of the five scene values, as the tables do.
- **Seeds:** each number is the mean of the three context seeds, with the seed range shown.
- **Extra (no benchmark has it):** joint coverage of the 5–95% box (both axes inside their 5–95% range) at each of the 12 horizons, per scene and averaged, target 81% (0.9²).

### Published comparison list (fixed now; numbers from the papers as opened, ADE / FDE in m)

The list was fixed before any TabPFN number exists. The values were read from PDF text by a helper and checked against the source text files (in the session scratch folder; not committed).

**K = 1 (deterministic)**

| Entry | ETH | Hotel | Univ | Zara1 | Zara2 | Average | Source |
|---|---|---|---|---|---|---|---|
| Linear | 1.33/2.94 | 0.39/0.72 | 0.82/1.59 | 0.62/1.21 | 0.77/1.48 | 0.79/1.59 | Gupta et al. 2018, Table 1 |
| LSTM | 1.09/2.41 | 0.86/1.91 | 0.61/1.31 | 0.41/0.88 | 0.52/1.11 | 0.70/1.52 | Gupta et al. 2018, Table 1 |
| Social-LSTM (as run by Gupta) | 1.09/2.35 | 0.79/1.76 | 0.67/1.40 | 0.47/1.00 | 0.56/1.17 | 0.72/1.54 | Gupta et al. 2018, Table 1 |
| Social-GAN 1V-1 | 1.13/2.21 | 1.01/2.18 | 0.60/1.28 | 0.42/0.91 | 0.52/1.11 | 0.74/1.54 | Gupta et al. 2018, Table 1 |
| Trajectron++ (as given in EqMotion's table) | 1.02/2.00 | 0.33/0.62 | 0.53/1.19 | 0.44/0.99 | 0.32/0.73 | 0.53/1.11 | Xu et al. 2023 (EqMotion), Table 5 |
| Transformer-TF (as given there) | 1.03/2.10 | 0.36/0.71 | 0.53/1.32 | 0.44/1.00 | 0.34/0.76 | 0.54/1.17 | Xu et al. 2023, Table 5 |
| MemoNet (as given there) | 1.00/2.08 | 0.35/0.67 | 0.55/1.19 | 0.46/1.00 | 0.37/0.82 | 0.55/1.15 | Xu et al. 2023, Table 5 |
| EqMotion | 0.96/1.92 | 0.30/0.58 | 0.50/1.10 | 0.39/0.86 | 0.30/0.68 | 0.49/1.03 | Xu et al. 2023, Table 5 |

Shown but **not in the ladder**:
- Trajectron++ "Ours+R (ML)", 0.37 / 0.91 (Salzmann et al. 2020, arXiv v5, Table 2a). Its derivative features used future positions (below).
- Schöller's CVM, 0.39 / 0.83 (other windows: section 2).

**K = 20 (best of 20)**

| Entry | ETH | Hotel | Univ | Zara1 | Zara2 | Average | Source |
|---|---|---|---|---|---|---|---|
| Social-GAN 20V-20 | 0.81/1.52 | 0.72/1.61 | 0.60/1.26 | 0.34/0.69 | 0.42/0.84 | 0.58/1.18 | Gupta et al. 2018, Table 1 |
| Social-GAN 20VP-20 | 0.87/1.62 | 0.67/1.37 | 0.76/1.52 | 0.35/0.68 | 0.42/0.84 | 0.61/1.21 | Gupta et al. 2018, Table 1 |
| Trajectron++, corrected | 0.61/1.03 | 0.20/0.28 | 0.30/0.55 | 0.24/0.41 | 0.18/0.32 | 0.31/0.52 | Chen et al. 2024 (MGF), Table 1 |
| AgentFormer | 0.45/0.75 | 0.14/0.22 | 0.25/0.45 | 0.18/0.30 | 0.14/0.24 | 0.23/0.39 | Yuan et al. 2021, Table 1 |
| EqMotion | 0.40/0.61 | 0.12/0.18 | 0.23/0.43 | 0.18/0.32 | 0.13/0.23 | 0.21/0.35 | Xu et al. 2023, Table 5 |

Shown but **not in the ladder**:
- Trajectron++ as originally published, 0.19 / 0.41 (v5, Table 2b, "Ours (Full)");
- Schöller's CVM with angular noise, 0.28 / 0.56 (other windows).

**Conventions and caveats per source:**
- **Gupta et al. 2018** (arXiv 1803.10892v1): "8 / 12 in meters".
  - The best of 20 is taken in the released code as a per-window minimum of the summed error (above); the paper's text does not say.
  - The data are the split files used here.
- **Salzmann et al. 2020** (Trajectron++, arXiv 2001.03093v5): best of N is defined per trajectory (minimum ADE and FDE from N samples).
  - **Evaluation issue, from sources opened:** GitHub issues #26 (Oct 2020) and #40 (Apr 2021) on StanfordASL/Trajectron-plus-plus describe the bug. `np.gradient` was applied to whole trajectories before they were cut into windows, so the velocity at the last observed step used the next, future position, and the acceleration used two. An author agreed and posted a fix.
  - Issue #53 (Nov 2021, still open) reports retrained best-of-20 numbers on the `eccv2020` branch with the fixed derivative: ETH 0.67/1.18, Hotel 0.18/0.28, Univ 0.30/0.54, Zara1 0.25/0.41, Zara2 0.18/0.32. An author replied that they seem reasonable.
  - Chen et al. 2024 (MGF, arXiv 2402.12238v2, Appendix A.3 and Table 1) say the same, citing issue #53, and print the corrected row used above. Its ETH value (0.61/1.03) differs from the issue's (0.67/1.18); neither source explains why.
  - The arXiv v5 tables still show the original numbers.
- **Yuan et al. 2021** (AgentFormer, arXiv 2103.14023v3): best of 20.
  - The paper does not name its split files; the MGF appendix says AgentFormer follows the Social-GAN benchmark.
  - Its Trajectron++ row is the original, uncorrected one.
- **Xu et al. 2023** (EqMotion, arXiv 2303.10876v2, Table 5): K = 20 means 20 output heads, scored by the best one.
  - It gives no units for ETH/UCY and names no split files.
  - Its Trajectron++ rows are not the Trajectron++ paper's numbers and their origin is not stated. Its Social-GAN row is 20VP-20, and its Univ cell is printed "0.76/0.52", most likely a typo for 1.52.
- **No source states** that its best of 20 is a per-window joint minimum, except the Social-GAN code. If any listed paper used the joint minimum, its numbers are stricter than ours.

### Rule and wording (no pass or fail)

**Ladders.** The K = 1 ladder is the eight K = 1 entries above. The K = 20 ladder is the five K = 20 entries. Each is ranked separately by average ADE and by average FDE.

**Placement.**
- TabPFN's headline value is the mean of its three seeds.
- A published entry counts as **level** with TabPFN when its printed average lies within [lowest seed value − 0.005 m, highest seed value + 0.005 m]. The 0.005 m is the printing precision.
- Otherwise TabPFN sits between the nearest entry above and the nearest entry below.

**Sentence templates.** Each one always carries "1,500 example rows, no training, standard ETH/UCY protocol".
- **K = 1:** "On the standard ETH/UCY protocol (leave one scene out, 3.2 s observed, 4.8 s predicted), TabPFN with 1,500 example rows and no training has an average ADE / FDE of a / b m for one prediction per person (K = 1): between [entry above] and [entry below] on this table [, level with X]." If the ADE and FDE placements differ, both are stated ("by ADE between A and B, by FDE between C and D").
  - Lower than every entry: "lower than every deterministic entry on this table". Higher than every entry: "above every deterministic entry on this table".
- **K = 20:** the same template with "best of 20 samples drawn from its per-step quantiles (K = 20)" in place of "one prediction per person (K = 1)".
- **Constant velocity, always stated next to the K = 1 sentence:**
  - If TabPFN's K = 1 average ADE is below both constant-velocity arms on these windows: "... and below constant velocity (a vs c m)".
  - Otherwise: "**On this protocol TabPFN with 1,500 rows and no training does not beat constant velocity** (a vs c m, K = 1)". This sentence comes first, before any ladder placement.
- **LightGBM on all training rows (K = 1)** is stated as "[lower / higher / level] than LightGBM trained on all [n] training rows of the fold". Level means within the seed range ± 0.005 m.

**Forbidden whatever happens:**
- "state of the art", "SOTA", "leaderboard";
- "beats <model>" without "on K = 1" or "on best of 20" and "on the standard ETH/UCY protocol";
- "beats Trajectron++" based on the original (uncorrected) numbers;
- any claim beyond this table: other datasets, other horizons, robots, crowds, or "deep learning" in general;
- comparing the primary adapter's K = 20 number with a generative model without saying that our 20 samples come from per-step marginals joined by a fixed rule, not from a learned joint model.

### Budget (dry count; quotes from the server, no credits spent)

- **Price:** `estimate_cost` gives 10,000 credits per regressor call for v3.5 at 1,500 or 5,000 context rows and up to 24,334 test rows (13,178 at 50,000 test rows). Server limits for v3.5 allow 1.1M test rows per call, so the full Univ test set fits in one call.
- **Headline:** 5 folds × 3 seeds × 24 targets = 360 calls = 3,600,000 credits.
- **Pilot:** 24 calls = 240,000 credits.
- **Secondary 5,000-row arm:** at least 120 calls (one seed) = 1,200,000 credits. 3,600,000 + 240,000 + 1,200,000 = 5,040,000 is above the **hard cap of 5,000,000**, so by this rule the arm is **not run**.
- **Cut order if the headline itself does not fit** (for example, if the pilot shows a call costs more than quoted): seeds are dropped from the last (2, then 1) for all folds alike. The full test sets are kept; no Univ subsample is planned.
- The run script quotes before starting, checks before every call that the logged credits plus the next call stay under the cap, and stops otherwise.
- **Token:** `TABPFN_TOKEN` from `.env`, never printed; a backup token only after a quota or limit error. Which token served is logged per call.
- Every call is cached (`results/benchmark_ethucy_cache/`), and calls are spaced at least 1.5 s apart (60 predictions per minute).
- Credits are logged in `results/api_usage.csv` as the server's usage delta.

### Pilot (training scenes only, before the run)

- **Fold:** ETH, context seed 0, with context from the ETH fold's training files.
- **Stand-in test:** the ETH fold's `val/` files (5,349 cases from training scenes; no test scene).
- **Measures:** 24 calls, the time per call, the credits per call (server delta), the quantile shape and monotonicity, and LightGBM's local time.
- **Plumbing gate:** the K = 1 average ADE on these rows must be at most 2 × the Kalman constant velocity's on the same rows. The pilot's ADE is printed but is not a result.
- If a rule above turns out unanswerable after the pilot, this section is amended and committed before any test number is read.

## 4. Information parity and leaks

- **Frames seen.** Published models see the 8 observed frames of the people in the window. For each window, `build_rows` receives only those 8 frames (`data.features_for_window`), so:
  - the forward Kalman filter starts at the window's first frame;
  - every feature at the last observed frame uses only those 8 frames;
  - no later frame is passed in.
- **Settings.** q 0.1, r 0.1. ETH's value was tuned on Hotel, Hotel's on ETH (`data/eth/kalman.json`, `data/hotel/kalman.json`: "tuned_on"), both on the OpenTraj copies of the same recordings. The UCY scenes carry the ETH/Hotel value unchanged. So in every fold the setting comes from other scenes; it was never tuned on the held-out one.
- **History.** f4 summarises the last 6 of the 8 points (t − 2.0 s … t). The Kalman state at t uses all 8.
- **Neighbours.** People seen at the last observed frame, whether or not they are complete in the window. Their Kalman state comes from their observed frames inside the window, and f4 takes the 3 nearest.
  - Social-GAN's loader passes models only the people present in all 20 frames, which uses presence in future frames to choose the neighbour set. We do not.
- **Targets and truth** are computed outside `build_rows`, from the window's frames 9–20.
- **Context rows** come from training-scene files only. The test file never enters a context, and nothing is tuned.

## 5. Results (run Sat 28 Nov, 19:02 to 19:54 UTC)

**Provenance.**
- The rules were fixed at commit b0d0cd3. Sections 1 to 4 have been append-only since then: `git diff b0d0cd3 9afcc14 -- docs/BENCHMARK_ETHUCY.md` removes no line.
- The run script `tools/benchmark_ethucy/run.py` (context rule, hosted calls, adapter, scorer) was written after b0d0cd3, run as written, and first committed together with the results in 9afcc14.
- The post-hoc band reference below was added to it afterwards.

**Errata (where the run or the doc differs from sections 1 to 4).** Each is stated here; sections 1 to 4 are left as they were.
1. **`h_f` column.** Section 3 says `h_f` is the constant 0.4 in every row. `run.py` sets it to the step's own horizon (0.4 j s) in both the context and the test rows of each call, for TabPFN and for LightGBM. It is still constant within every fit, so it carries no information either way.
2. **Quotes.** Section 3 says the script "quotes before starting". It projects at the fixed 10,000 credits per call (the server quote from the dry count), refuses to start above the cap, and checks the server delta before every call. It does not call `estimate_cost` itself.
3. **Non-crossing.** The pilot's "non-crossing" holds because `run.py` sorts each row's quantiles before caching. Whether the raw server quantiles ever crossed was not checked; only the sorted ones were stored. All 360 cached files are non-crossing after the sort.
4. **"Checked against the source text files"** (section 3, published list). When section 3 was committed, that check had not been done; the values came from a helper's reading of the PDF text. After the run, the rows that decide the sentences were found verbatim in the extracted text:
   - EqMotion K = 1, 0.49/1.03, and the Trajectron++, Transformer-TF and MemoNet rows of its Table 5 (0.53/1.11, 0.54/1.17, 0.55/1.15);
   - EqMotion K = 20, 0.21/0.35;
   - AgentFormer, 0.23/0.39 (its Table 1, row "Ours (AgentFormer)");
   - MGF's corrected Trajectron++, 0.31/0.52.
   The Gupta rows were not re-checked this way.
5. **Schöller cross-check** (section 1). "Detection for detection" overstates it: the number of detections and of people per scene was compared, not the coordinates.


Files (force-added):
- `results/benchmark_ethucy.csv`: per scene, arm and seed.
- `results/benchmark_ethucy_coverage.csv`.
- `results/benchmark_ethucy_report.log`: the tables and the rule's sentences, printed by `python -m tools.benchmark_ethucy.run --report`.
- `results/benchmark_ethucy_run.log`, `results/benchmark_ethucy_pilot.log`, `results/benchmark_ethucy_lgbm.log`.
- `results/benchmark_ethucy_anchors.*`.
- The 1 GB quantile cache `results/benchmark_ethucy_cache/` stays local (not in git), so the tables can be regenerated.

### Run facts

- **Pilot** (ETH fold, seed 0, the fold's `val/` files, training scenes only):
  - 24 calls, all billed v3.5, 8 estimators, 10,000 credits each, 5 to 31 s per call;
  - quantiles finite and non-crossing;
  - the gate passed (K = 1 ADE 0.425 m against Kalman constant velocity 0.487 m on those rows; not a result).
  - No rule needed amending.
- **Run:** 360 calls, all served by the main token, all billed v3.5 with 8 estimators, server delta exactly 10,000 each.
  - Median time per call: 2.3 s (ETH), 2.7 s (Hotel), 11.5 s (Univ, 24,334 test rows), 4.3 s (Zara1 and Zara2). 52 minutes of wall time.
- **Credits:** 3,840,000 (pilot 240,000 + run 3,600,000) of the 5,000,000 cap, by server delta, logged in `results/api_usage.csv`.
- **Local CPU:** about 3 minutes in total, every step at 1 to 4 threads:
  - window and feature building for all 22 files, 68 s;
  - count check and anchors, under 1 min;
  - LightGBM, 120 fits, 32 s;
  - report, 10 s;
  - the Social-GAN loader runs, 37 s and about 40 s.
- **Not run, as fixed in the design:** the 5,000-row arm (budget) and many-quantile LightGBM. At the 0.25 s per fit measured here, that would be about 12,000 fits, or 50 minutes of laptop CPU, above the 10-minute limit.

### Deterministic, K = 1 (ADE / FDE in m; TabPFN: mean of 3 context seeds)

| Arm | ETH | Hotel | Univ | Zara1 | Zara2 | Average |
|---|---|---|---|---|---|---|
| **TabPFN, 1,500 rows, no training** | 0.889 / 1.978 | 0.280 / 0.511 | 0.556 / 1.226 | 0.454 / 1.009 | 0.327 / 0.735 | **0.501 / 1.092** |
| LightGBM median, all training rows (9,231 to 29,809) | 0.915 / 2.046 | 0.292 / 0.542 | 0.524 / 1.152 | 0.422 / 0.941 | 0.318 / 0.715 | 0.494 / 1.079 |
| Constant velocity, last two points | 0.995 / 2.234 | 0.323 / 0.617 | 0.524 / 1.165 | 0.431 / 0.960 | 0.326 / 0.729 | 0.520 / 1.141 |
| Constant velocity, Kalman (zero residual) | 0.953 / 2.154 | 0.248 / 0.477 | 0.580 / 1.232 | 0.476 / 1.015 | 0.361 / 0.771 | 0.524 / 1.130 |

**Seed spread.**
- Five-scene average per seed: ADE 0.4950, 0.5083, 0.4999; FDE 1.0814, 1.1067, 1.0869.
- Per scene, the ADE range over seeds is 0.877–0.906 (ETH), 0.275–0.282 (Hotel), 0.546–0.568 (Univ), 0.451–0.456 (Zara1) and 0.325–0.329 (Zara2).

**What the table shows.**
- TabPFN is below last-two-point constant velocity in ETH, Hotel and Zara1, about level in Zara2, and **above it in Univ** (0.556 against 0.524). Univ is the densest scene and has the most test cases.
- The Kalman constant velocity, the base TabPFN's residual is measured from, is the best arm of all on Hotel (0.248).

### Best of 20 (minADE_20 / minFDE_20 in m, minimum per pedestrian; TabPFN: mean of 3 seeds)

| Adapter | ETH | Hotel | Univ | Zara1 | Zara2 | Average |
|---|---|---|---|---|---|---|
| **Primary: random levels, rank-persistent** | 0.481 / 0.930 | 0.142 / 0.217 | 0.275 / 0.531 | 0.228 / 0.435 | 0.165 / 0.323 | **0.258 / 0.487** |
| Secondary: deterministic 20-point lattice | 0.484 / 0.897 | 0.131 / 0.185 | 0.259 / 0.491 | 0.211 / 0.387 | 0.160 / 0.305 | 0.249 / 0.453 |

- Five-scene average per seed, primary: minADE 0.2556, 0.2647, 0.2548; minFDE 0.4843, 0.5027, 0.4742.
- **Social-GAN code convention** (one sample per window, chosen by the summed error of everyone in it): primary 0.445 / 0.941; secondary 0.391 / 0.801.
  - Per scene, primary: ETH 0.636 / 1.338, Hotel 0.237 / 0.444, Univ 0.649 / 1.408, Zara1 0.407 / 0.870, Zara2 0.297 / 0.646.
  - The joint choice costs a lot in Univ, where windows hold many people (0.275 → 0.649 ADE).

### Interval coverage (extra: joint 5–95% box, target 81%; mean of 3 seeds)

| Horizon | 0.4 s | 1.2 s | 2.0 s | 2.8 s | 3.6 s | 4.8 s |
|---|---|---|---|---|---|---|
| ETH | 65.0% | 59.1% | 56.9% | 57.3% | 56.0% | 52.3% |
| Hotel | 59.5% | 71.1% | 81.4% | 85.6% | 87.8% | 90.4% |
| Univ | 84.1% | 81.4% | 77.9% | 76.5% | 76.6% | 76.3% |
| Zara1 | 91.6% | 87.5% | 85.4% | 83.8% | 82.2% | 81.3% |
| Zara2 | 90.9% | 88.4% | 86.5% | 84.9% | 83.5% | 81.9% |
| Average | 78.2% | 77.5% | 77.6% | 77.6% | 77.2% | 76.4% |

- On average the boxes cover 76 to 78% against 81%, close to target at every horizon.
- Per scene they are uneven:
  - ETH is under-covered at every horizon (52 to 65%);
  - Hotel is under-covered early and over-covered late;
  - the UCY scenes are near target or above.
- So the K = 20 numbers do not come from boxes that are too wide on average. In ETH they come from boxes that are too narrow.

### Next to the published lists (averages; per-scene published values in section 3)

| K = 1 entry | Average ADE / FDE | | K = 20 entry | Average |
|---|---|---|---|---|
| EqMotion | 0.49 / 1.03 | | EqMotion | 0.21 / 0.35 |
| **TabPFN (ours)** | **0.50 / 1.09** | | AgentFormer | 0.23 / 0.39 |
| Trajectron++ (EqMotion's table) | 0.53 / 1.11 | | **TabPFN, primary (ours)** | **0.26 / 0.49** |
| Transformer-TF | 0.54 / 1.17 | | Trajectron++, corrected (MGF) | 0.31 / 0.52 |
| MemoNet | 0.55 / 1.15 | | Social-GAN 20V-20 | 0.58 / 1.18 |
| LSTM (Gupta) | 0.70 / 1.52 | | Social-GAN 20VP-20 | 0.61 / 1.21 |
| Social-LSTM (Gupta) | 0.72 / 1.54 | | | |
| Social-GAN 1V-1 | 0.74 / 1.54 | | | |
| Linear (Gupta) | 0.79 / 1.59 | | | |

### The sentence the rule yields (printed by the report, then written out per the templates)

**K = 1:** "On the standard ETH/UCY protocol (leave one scene out, 3.2 s observed, 4.8 s predicted), TabPFN with 1,500 example rows and no training has an average ADE / FDE of 0.50 / 1.09 m for one prediction per person (K = 1). By ADE it sits between EqMotion (0.49) and Trajectron++ as given in EqMotion's table (0.53); by FDE it sits between EqMotion (1.03) and MemoNet (1.15), level with Trajectron++ as given there (1.11). It is below constant velocity (0.501 against 0.520 m)."
- The EqMotion ADE (0.49) misses the "level" band [0.490018, 0.513312] by 0.00002 m, so by the rule it is "between", not "level". The two are effectively at the same value.
- Constant velocity here is the last-two-point version. The Kalman version is 0.524.

**K = 20:** "... TabPFN with 1,500 example rows and no training has an average minADE_20 / minFDE_20 of 0.26 / 0.49 m for the best of 20 samples drawn from its per-step quantiles (K = 20): between AgentFormer (0.23 / 0.39) and Trajectron++ corrected (0.31 / 0.52), on both ADE and FDE."

**LightGBM:** "TabPFN is level with LightGBM trained on all training rows of the fold (0.501 against 0.494 m ADE, K = 1)." 0.494 lies inside the seed range ± 0.005 m.

### What it means

- **Mid-field, as expected, with no training.**
  - **K = 1:** TabPFN on 1,500 example rows lands between EqMotion (CVPR 2023, 0.49), the best deterministic entry on this list, and Trajectron++ as listed by EqMotion (0.53). The 2018 recurrent models are about 0.2 m ADE higher, but constant velocity on these windows (0.52) is ahead of them too, so that gap says more about those entries than about TabPFN.
  - **K = 20:** it lands between AgentFormer and corrected Trajectron++.
- **The margin over the simplest rival is small.** It beats last-two-point constant velocity by 0.019 m ADE and 0.049 m FDE on average, it is worse than it on Univ, and it is level with LightGBM trained on 6 to 20 times more rows. The P3 picture holds here too: TabPFN with few rows matches a tree model with many, and neither is far from constant velocity at K = 1.
- **Why the K = 1 placement needs care.** The deterministic entries for Trajectron++, Transformer-TF and MemoNet come from EqMotion's table, which does not say where they came from. EqMotion's own deterministic setting is defined as a model that outputs a single prediction per input (its Sec. 5.4).
- **Why the K = 20 placement needs more care:**
  - Our 20 samples are draws from per-step marginals joined by a fixed rule, not trajectories from a learned joint model.
  - Best of 20 rewards spread, and a broad, well-placed marginal can score well. Schöller's constant velocity with angular noise reaches 0.28 / 0.56 on its own windows.
  - The deterministic lattice (secondary, 0.249 / 0.453) does even better than random draws, which shows how much the adapter, not the forecaster, moves this number.
  - Under the Social-GAN code's joint per-window minimum, the primary gives 0.445 / 0.941. That is still below Social-GAN 20V-20's 0.58 / 1.18, if that row was computed with the joint minimum, as its released code does.

### Post hoc: a no-model band through the same adapter (added after the results; not under the rule)

**What it is.** For each fold and context seed, the per-step, per-axis quantiles of the 1,500 context rows' residuals are taken at the grid G. Every test case gets the same quantiles, with no model and no features. They go through the same adapter, the same seeds and the same scorer.
- Run with `python -m tools.benchmark_ethucy.run --band`: no credits, seconds of CPU.
- Output in `results/benchmark_ethucy_band_posthoc.csv` and `.log`.

| ADE / FDE (m), mean of 3 seeds | ETH | Hotel | Univ | Zara1 | Zara2 | Average |
|---|---|---|---|---|---|---|
| Band, K = 1 (median offset on Kalman constant velocity) | 0.953 / 2.153 | 0.249 / 0.481 | 0.580 / 1.232 | 0.476 / 1.015 | 0.366 / 0.787 | 0.525 / 1.134 |
| Band, best of 20, primary adapter | 0.584 / 1.196 | 0.140 / 0.240 | 0.319 / 0.608 | 0.256 / 0.494 | 0.203 / 0.386 | **0.300 / 0.585** |
| Band, best of 20, secondary adapter | 0.578 / 1.195 | 0.124 / 0.199 | 0.304 / 0.569 | 0.238 / 0.441 | 0.186 / 0.350 | 0.286 / 0.551 |
| TabPFN, best of 20, primary (from above) | 0.481 / 0.930 | 0.142 / 0.217 | 0.275 / 0.531 | 0.228 / 0.435 | 0.165 / 0.323 | 0.258 / 0.487 |

- The band's joint 5–95% coverage is 77 to 78% at every horizon on average, about the same as TabPFN's.
- **Reading.** Most of the K = 20 placement comes from the adapter and the spread, not from the forecaster:
  - a band that knows nothing about the person already reaches 0.30 / 0.59. That is level with corrected Trajectron++ by ADE (0.31) and below Social-GAN 20V-20 (0.58 / 1.18);
  - TabPFN improves on it by 0.04 m minADE and 0.10 m minFDE on average, and is lower in every scene except Hotel ADE (0.142 against the band's 0.140).
  - At K = 1, the band is level with Kalman constant velocity (0.525 against 0.524). TabPFN's 0.501 is the forecaster's own contribution there.
- So the K = 20 sentence must never be read as "TabPFN generates good multimodal trajectories". What it shows is that TabPFN's per-step ranges, joined by a fixed rule, beat the same rule on a fixed band, and land between AgentFormer and corrected Trajectron++.

### Caveats that matter most

0. **Best of 20 is mostly adapter and spread here** (post hoc, above). A no-model band through the same adapter scores 0.30 / 0.59, against TabPFN's 0.26 / 0.49.
1. **The published numbers are not all on identical data or conventions.** None of the four main papers names its split files (the MGF appendix says Trajectron++, AgentFormer and EqMotion follow the Social-GAN benchmark). Several K = 1 entries are relayed by EqMotion without provenance. Trajectron++'s published numbers carry the derivative leak, and the corrected row is a third party's. Placement is "on this table", nothing more.
2. **The adapter is ours.** The K = 20 numbers depend on the rank-persistent, independent-axes rule fixed before the run (section 3). A different fixed rule moves them by 0.01 to 0.03 m (secondary).
3. **Univ dominates the test cases** (24,334 of 33,654) but counts one fifth in the average. TabPFN is weakest there. ETH has only 181 cases in 70 windows, so its value is noisy: the seed range alone is 0.03 m ADE.
4. **One run per seed; no person bootstrap.** The seed range is the only uncertainty shown, and the bootstrap of earlier studies was not part of this rule.
5. **Information parity.** Our neighbour set (people seen at the last observed frame) is not the Social-GAN loader's (people present in all 20 frames). Our f4 history summarises 6 of the 8 points. Both are stated in section 4. The Kalman settings were tuned on ETH and Hotel (each on the other), before this study.
6. **Canonical split oddities kept as published:** the Univ fold trains on `uni_examples` (same university scene), and Zara1 and Zara2 share a camera.

### Unverified

- That every listed paper used exactly these split files and the full-presence window rule. Only the Social-GAN code was read and run.
- Whether any listed best-of-20 figure used the joint per-window minimum.
- Why MGF's corrected Trajectron++ ETH value (0.61 / 1.03) differs from issue #53's (0.67 / 1.18). The MGF row was used because it is the one printed in a paper.
- The truncation reading of Schöller's table: an inference from 12 of 12 numbers, not stated by the paper.
- That the hosted v3.5 model was identical across all 384 calls: the server reported the same billed version and ensemble size for every call.

### Wording for a post (in the style of `docs/STORY.md`)

- **Say:**
  - "On the standard ETH/UCY pedestrian benchmark (leave one scene out, 3.2 s observed, 4.8 s predicted), TabPFN with 1,500 example rows and no training scores 0.50 / 1.09 m ADE / FDE with one prediction per person (K = 1). On the published table that is, by ADE, between EqMotion (0.49) and Trajectron++ as listed by EqMotion (0.53); by FDE, between EqMotion (1.03) and MemoNet (1.15), level with that Trajectron++ entry (1.11). It is only slightly better than constant velocity (0.52 m) and level with LightGBM trained on all the training data."
  - "With 20 samples drawn from its per-step ranges and joined by a fixed rule (not a learned joint model), it scores 0.26 / 0.49 m best of 20, between AgentFormer and corrected Trajectron++. The same rule on a fixed band with no model already gets 0.30 / 0.59."
- **Never say:** "state of the art", "SOTA", "beats the leaderboard"; "beats Trajectron++" or "beats Social-GAN" without "on best of 20, on the standard ETH/UCY protocol" and the adapter caveat; "beats EqMotion" or "matches EqMotion" without K = 1; anything about other datasets, horizons or robots; "learned multimodal trajectories" (the samples come from marginals and a fixed rule).
