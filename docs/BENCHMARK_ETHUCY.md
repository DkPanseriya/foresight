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
