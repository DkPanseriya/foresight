# Exploratory: standard neural trajectory predictors against TabPFN on the five-scene leave-one-out test (written before any neural model was scored on a test row, Mon 23 Nov)

**Why.** Claim P3 (`docs/STORY.md`, section 2a) says that on five real pedestrian scenes TabPFN with 1,500 rows beats LightGBM on the same rows and ties one trained on all rows of the other four scenes. The tie survived tuning (`docs/BASELINES_TUNED.md`). But every rival so far was a tree model or constant velocity. A robotics or autonomous-driving reader will ask about the predictors that are standard in that field: recurrent encoder-decoders and the uncertainty-aware pedestrian models built on them. This test puts three of them on exactly the same test rows, under rules fixed here, before any of them is scored.

**No TabPFN call.** TabPFN's per-row scores are the stored LOSO5 rows (`results/loso5_rows.csv`, model `tabpfn`, hosted default model, 3 context seeds). Tuned LightGBM is read from `results/baselines_tuned_rows.csv`. Nothing stored is refitted.

**Where it runs.** On one rented RunPod GPU (RTX 4090, Linux, PyTorch template), from `tools/neural_baselines/pod.sh`, in a time-boxed session. The laptop has no GPU; tonight only a CPU smoke on training scenes ran (Disclosure, below).

## Design: identical to LOSO5

- Five held-out scenes (ETH, Hotel, Zara1, Zara2, Univ), each in turn. Zara1 and Zara2 share a camera (LOSO5 caveat).
- **Test rows:** the same up to 1,500 random rows at h = 2.0 s per held-out scene (`random_state 0`), drawn by `load()` and the same `sample()` call as `tools/loso5.py` (imported, not copied). Same persons, same order.
- **Target:** ddx, ddy, the residual to constant velocity in the agent's own frame at +2.0 s.
- **Quantiles** (0.05, 0.1, 0.5, 0.9, 0.95) per axis.
- **Metrics** from `scores()` in `tools/loso5.py`:
  - primary: pooled 90% interval score (5–95% interval, Gneiting & Raftery);
  - joint 5–95% coverage (target 81%), median error, 5–95% width.
- **Comparison:** paired person bootstrap, 2,000 draws, persons resampled within scene, `boot()` from `tools/loso5.py`.

## Data protocol (the fairness decisions)

1. **Same rows, same people.** Every neural arm is scored on the 1,500 test rows per scene and nowhere else. Each row carries (episode, t, person), and the sequence window is cut for exactly that row.
2. **Grid, no resampling.** ETH/UCY is annotated at 2.5 frames per second, a step of 0.4 s. That is the project grid: `data/<scene>/tracks.csv` is on it, and the f4 rows are built on it. No arm resamples anything.
3. **History: the same 2.0 s window as f4.** The f4 history features sample every 0.4 s at dt 0.4 s (`OBS_STEP` 0.2 s rounds to one step; the code comment "1 s" does not hold for this data, checked numerically). So f4 summarises **6 observed points, t − 2.0 s … t**, and a row exists only where the person is seen at all six. Every neural arm gets those 6 points:
   - raw annotated positions, noise 0, cut inside the same 60 s episode;
   - nothing from before the episode start or from the held-out scene's future.
4. **What f4 has beyond the window.** TabPFN's position, velocity and heading come from a forward Kalman filter (q 0.1, r 0.1) that runs from the person's first appearance in the episode, so its velocity carries some memory older than 2.0 s.
   - The neural arms see raw positions instead, and can estimate velocity from them, but have no memory before t − 2.0 s.
   - To bound the effect, a secondary arm runs Trajectron++ with the authors' own history of 8 points (3.2 s, or as many as the episode has).
5. **Output mapping, identical for every arm.**
   - A model's world position for t + 2.0 s (future step 5) becomes the target through `to_residual()`: dd = R(θ) · (x − p − v · 2.0 s), with the row's own Kalman p, v and heading θ.
   - This is the same formula that built ddx, ddy. Applied to the true position it reproduces ddx, ddy to at most 2e-15 m in every scene (checked tonight).
   - The LSTM predicts dd directly in that frame.
6. **Quantiles from samples or a point.**
   - Samples (Trajectron++): every sample is mapped first, then per-axis empirical quantiles are taken. Quantiles are never rotated.
   - Sample count: **2,000 per row** (the authors' evaluation uses 2,000 for its density metric). The 20 of best-of-20 is far too few for 5% tails.
   - The LSTM outputs the five quantiles directly (pinball loss).
   - The deterministic model gets split-conformal ranges (arm c).
   - No arm uses a Gaussian. A Gaussian helper (`quantiles_from_gaussian`: mean through `to_residual`, covariance rotated R Σ Rᵀ, then marginals) is unit-tested but unused.
7. **Neighbours: each model's own mechanism.**
   - LSTM: the 3 nearest people at t, as f4's n0–n2, with their 6-point windows.
   - Trajectron++: everyone within its 3 m attention radius (authors' setting).
   - EqMotion: up to 3 nearest people within 5 m with a complete window.
8. **Hyperparameters never see the held-out scene.**
   - Our LSTM is tuned by inner leave-one-training-scene-out with pair sharing, as in `docs/BASELINES_TUNED.md`.
   - Trajectron++ and EqMotion use the authors' ETH/UCY settings unchanged, except the changes listed under each arm.
   - No checkpoint is chosen on the test scene: the final epoch is used.
   - Conformal calibration uses training scenes only.
9. **Training data, "all".**
   - LSTM and EqMotion: every row at h = 2.0 s of the four training scenes, as each a window. Per held-out scene that is 30,082 (ETH out), 32,464 (Hotel), 31,964 (Zara1), 28,298 (Zara2) and 18,528 (Univ) windows, the same rows `lgbm_all` trained on.
   - Steps 1–5 (LSTM) or 1–12 (EqMotion) are supervised where the person is still seen. Missing steps are masked out of the loss.
   - Trajectron++ keeps its own windowing: every (person, step) with at least 1 past step and all 12 future steps inside an episode. That gives 26,734 / 28,889 / 28,086 / 24,637 / 15,578 windows per held-out scene (10 to 19 times 1,500).
10. **Training data, "same 1,500 rows" (data efficiency).** "Same data" for a sequence model means the track segments of TabPFN's 1,500 context rows (per context seed 0, 1, 2; 375 per training scene, the same `sample()` calls).
    - LSTM: exactly those 1,500 windows (6 past points, steps 1–5).
    - EqMotion: exactly those 1,500 windows (6 past points of the person and up to 3 neighbours, steps 1–12 of the person, masked where missing).
    - Trajectron++: one snippet [t − 2.0 s, t + 4.8 s] per context row. It holds that person's segment and the other people's positions up to t only; their futures are cut, so they are context and are never supervised.
      - Trajectron++ then draws up to 5 supervised windows per snippet (t − 1.6 s … t), all inside the same segment, and none when the person leaves within 4.8 s.
      - Counted tonight for seed 0: 5,807 / 6,026 / 5,700 / 5,582 / 5,493 windows (3.7–4.0 per row), with 172–242 rows per fold giving none.
      - So Trajectron++ "same" sees the same tracks but more, overlapping windows. The ratio is printed by the export and reported with the result.

## Arms

| Arm | What | Why this one (one line) |
|---|---|---|
| a. `lstm_all`, `lstm_same` | Our LSTM encoder-decoder with a quantile output (below) | The plain neural sequence baseline every field starts from; quantile output gives it the same objective as the trees |
| b. `trajectron_all`, `trajectron_same` | Trajectron++ from its public repository, pinned and patched | The most used uncertainty-aware pedestrian predictor (CVAE with Gaussian-mixture output); samples give quantiles |
| c. `eqmotion_cp_all`, `eqmotion_cp_same` | EqMotion (CVPR 2023), one head, final epoch, plus Mondrian split-conformal ranges | A recent strong deterministic model; conformal is the standard way to give a point model calibrated ranges |
| d. references (stored) | TabPFN (1,500 rows), tuned LightGBM all rows (`lgbm_tuned_all`) and same rows (`lgbm_tuned_same`), pre-set `lgbm_all`, constant velocity plus band (`cv_band`) | Already scored under their own rules; read, not refitted |
| secondary | `trajectron_all_h7` (8-point history), `eqmotion_cpplain_all` (one-bin conformal) | Sensitivity of b to the history window and of c to the binning; not under the rule |

### a. LSTM encoder-decoder (ours, `tools/neural_baselines/lstm.py`)

- Input per observed step (6 steps), in the agent frame of the row, metres divided by a fixed 3 m:
  - the person's position and step displacement;
  - for the 3 nearest people at t: relative position and a present flag.
- **Model:** encoder LSTM; decoder LSTM unrolled over future steps 1–5 (+0.4 … +2.0 s) from a learned step embedding, starting from the encoder state.
  - Head: the median plus softplus gaps, so the five quantiles never cross.
  - Loss: pinball over the five levels on every step whose truth exists.
  - Scored: step 5.
- **Training:** Adam, learning rate 1e-3, batch 256, gradient clip 1.0, seed 0.
- **Tuning grid** (inner leave-one-training-scene-out; objective = mean over the four inner folds of the fold's mean 90% interval score; ties go to the earlier candidate):
  - `all`: hidden {32, 64, 128} × Adam steps {1,000, 2,000, 4,000}, 9 candidates;
  - `same`: hidden {32, 64} × steps {500, 1,000, 2,000}, 6 candidates.
- **Pair sharing:** one model per unordered scene pair {A, B}, trained on the other three scenes, predicts A and B. Held-out fold T reads only its predictions on its inner validation scene. 10 pair models per hidden size, each evaluated at the step checkpoints.
- The chosen setting is refitted on the four training scenes (or the 1,500 context rows) and predicts the test rows once.
- **Unit-tested tonight** (`tools/neural_baselines/test_neural.py`, 9 tests pass):
  - shapes, quantiles never cross, pinball value and masking;
  - it learns a known shift;
  - `to_residual` matches `build_rows`, and rotate-then-quantile is correct;
  - Gaussian quantiles match samples, and Mondrian conformal reaches 90% per axis.

### b. Trajectron++ (`tools/neural_baselines/trajectron_arm.py`)

- **Repository:** github.com/StanfordASL/Trajectron-plus-plus, commit `1031c7bd1a444273af378c1ec1dcca907ba59830` (master, 11 Mar 2023), MIT licence.
  - Cloned on the pod into `../third_party`, never vendored.
  - Master differs from the `eccv2020` branch (the paper's code); master is used because it is the maintained branch.
- **Config:** the authors' `experiments/pedestrians/models/<fold>_attention_radius_3/config.json` (dynamics integration, attention radius 3 m, prediction horizon 12, 25 latent samples in training), with `maximum_history_length` 5 (6 points, protocol item 3) instead of 7.
  - The authors' batch size is used (`train.py` default 256; the ETH config file says 257, which `train.py` overrides).
  - Their `--augment` rotations of 0°, 15°, … 345° are rebuilt from our tracks, as their `process_data.py` does.
- **Data:** one Trajectron++ scene per 60 s episode, world metres. Positions are not mean-centred: the model works relative to the current position.
  - One pedestrian node per track. One track (Univ, episode 3, person 207) misses one step and is split in two, as `build_rows` restarts its filter there.
- **Epochs:** the authors train 100. The pod rule below picks 100, 50 or 25 from the measured speed. A count below 100 is named in every sentence about this arm.
- **Prediction:** 2,000 samples per test row from the full distribution (`full_dist=True`, latent and mixture both sampled), position at step 5.
- **Compatibility:** the pinned code asks for Python 3.6 and torch 1.4, which do not run on a current template. `patches/trajectron.patch` makes it run on the template's torch:
  - `collections.abc.Sequence` (Python ≥ 3.10);
  - `np.float` → `float` (numpy ≥ 1.24);
  - `torch.load(..., weights_only=False)` for its whole-module checkpoints (torch ≥ 2.6);
  - lazy import of `ncls`, needed only for nuScenes and without a wheel for every platform;
  - no `torch.cuda.set_device` on CPU (for the smoke).

### c. EqMotion plus split conformal (`tools/neural_baselines/eqmotion_arm.py`)

- **Repository:** github.com/MediaBrain-SJTU/EqMotion, commit `5aec2e0b61c511fa93a24138dd90da59a089084b` (21 Jun 2023), MIT licence.
  - Its model class `eth_ucy.model_t.EqMotion` is imported. `patches/eqmotion.patch` only makes the head count a setting.
  - The README recommends Python 3.7, PyTorch 1.8 and CUDA 11.1. Its model code ran unchanged on torch 2.15 (CPU) tonight; the template's torch is used.
- **What the released ETH/UCY code does, and why it cannot be used as is:**
  - it has 20 heads trained with a best-of-20 loss, so it is not a point forecast;
  - it keeps the checkpoint with the best **test** loss each epoch;
  - it sets the learning rate (Hotel 5e-4), channels (Zara1 128), a test-time scale (ETH 1.6) and the number of agents per sample (1 for ETH, Hotel and Zara2; 2 for Univ; 3 for Zara1) per test scene;
  - it hard-codes a cluster data path and `.cuda()`.
- **Staged instead:**
  - one head (`EQMOTION_HEADS=1`) trained on the person's average displacement error over steps 1–12 (missing steps masked), so the model is deterministic;
  - one setting for every fold, the script's defaults: learning rate 1e-3, 64 hidden, 64 channels, 4 layers, batch 100, Adam with weight decay 1e-12, no decay, no test scale;
  - the person plus up to 3 nearest people within 5 m with a complete window;
  - 6 past points, 12 future steps;
  - the **final** epoch. The authors' 60 epochs, or 30 or 15 by the pod rule; the count is named in every sentence.
  - Our own training loop, written from theirs.
- **Ranges:** Mondrian (group-conditional) split conformal on the agent-frame residual of the +2.0 s point (`tools/neural_baselines/conformal.py`).
  - Four speed bins, fixed now (Kalman speed at t: < 0.2, 0.2–0.8, 0.8–1.4, ≥ 1.4 m/s).
  - Per bin and axis, the five offsets are weighted residual quantiles at levels pushed outward by the factor (1 + 1/n). Each training scene weighs the same. A bin with fewer than 50 rows uses the pooled offsets.
  - **Calibration is cross-scene and out-of-fold, training scenes only:** the pair models (trained on three scenes) predict the fourth, and fold T calibrates on its four inner validation scenes.
  - This costs 10 extra trainings per arm but matches the test's scene shift. A within-scene held-out split would be cheaper but optimistic under shift.
  - Caveat fixed now: calibration models train on three scenes, the scored model on four.
  - One-bin (plain) split conformal is reported as a secondary arm.

## Checks (stop on failure; do not "fix" by changing the sampling)

1. The test rows and persons equal `results/loso5_rows.csv` in all five scenes and all three seeds, and the stored constant-velocity error equals |Y| of these rows (max |diff| < 1e-9). Run by every arm before training and again by the scorer.
2. `to_residual` of the true position reproduces ddx, ddy (< 1e-9 m).
3. Every row's window has all 6 observed points, and future step 5 equals the row's true position (< 1e-9 m).
4. Each saved quantile file has the test rows' persons in order, shape [1,500, 2, 5], finite values, and the training length it was made with. The scorer refuses an arm whose folds differ in training length.
5. **Plumbing gate (third-party arms), before any test row is read.** The round trip in check 2 tests the mapping on the truth only, so a wrapper bug (wrong frame, wrong future step) would otherwise reach the test rows unnoticed. The gate:
   - **Rows:** the arm's +2.0 s point on training-scene rows that are not LOSO5 test rows.
     - Trajectron++: 150 rows from each of the first two training scenes of the fold, with the sample median as the point.
     - EqMotion: the out-of-fold pair-model points on the fold's four training scenes, the same predictions that calibrate it.
   - **Pass:** the median error is at most 2.0 × constant velocity's median error on the same rows.
   - **Fail:** the arm is recorded in `skipped.txt` as failed and is not scored for that fold, so it cannot complete.
   - **Frame check:** the median distance from the current position to the predicted step 1 is printed next to the last observed step.
   - Our LSTM predicts the residual directly and is checked by its own inner validation, so it has no gate.

Checks 1–3 passed tonight on all five scenes (`python -m tools.neural_baselines.common`): mapping round trip ≤ 2.0e-15 m, step 5 = truth exactly. One track with a hole (Univ) was found and is handled (protocol item 10 and arm b).

The gate and the frame check ran tonight on CPU smoke models, using Zara2 rows that are not test rows:
- **EqMotion**, 20 epochs on 300 windows: step 1 at 0.349 m against a last observed step of 0.376 m; error 0.203 m against constant velocity 0.203 m; pass.
- **Trajectron++**, 1 epoch: step 1 at 0.119 m against 0.277 m; error 1.27 m against 0.20 m; **fail**.
  - Direction was right (median cosine 0.70 between the predicted and the last observed step), but the displacement was too short: an under-trained model.
  - The same smoke at 12 epochs: step 1 at 0.278 m against 0.277 m; error 0.227 m against 0.203 m; pass.
  - So the frame and the step are right, and the gate stops a badly trained arm as intended.

## Comparison

- TabPFN (stored rows) minus each arm, per scene and pooled, one rng (`default_rng(0)`), in this fixed order:
  1. the `all` arms (lstm, trajectron, eqmotion_cp);
  2. the `same` arms (lstm, trajectron, eqmotion_cp);
  3. the secondary arms;
  4. the references (lgbm_tuned_all, lgbm_all, cv_band).
- Then, descriptive only: each `all` arm minus tuned LightGBM, pooled.
- The `all` arms do not depend on the context seed and are repeated over seeds 0–2, as `lgbm_all` was in LOSO5.
- **Only complete arms count:** an arm enters the rule only with all five held-out scenes (and all three seeds for `same` arms). A partly finished arm is listed as not run, with the folds it finished, and no number from it is quoted.

## Rule (fixed now)

**A. TabPFN (1,500 rows) against each complete `all` arm** (pooled 95% interval of TabPFN − arm):
- entirely above 0: "[arm] trained on all rows of the four training scenes (12 to 22 times more rows) has a better interval score than TabPFN with 1,500 rows";
- entirely below 0: "TabPFN with 1,500 rows beats [arm] trained on 12 to 22 times more rows";
- otherwise: "TabPFN with 1,500 rows ties [arm]".

**A, summary sentence for claim P3**, in this order of precedence:
1. If **any** complete `all` arm is better than TabPFN: "**A standard neural predictor ([name]) trained on 12 to 22 times more rows beats TabPFN on five real scenes.**" The P3 "ties one trained on fifteen times more" sentence must then name LightGBM and be followed by this result.
2. Else, if **every** complete `all` arm is below 0: "**On five real scenes, TabPFN with 1,500 rows beats the standard neural predictors we ran ([names]), trained on 12 to 22 times more rows.**"
3. Else: "**On five real scenes, TabPFN with 1,500 rows is level with or better than the standard neural predictors we ran ([names])**", naming any it beats.

Qualifiers that bind every sentence:
- **Epochs.** A third-party arm trained for fewer epochs than its authors' (Trajectron++ 100, EqMotion 60) is named with its count ("Trajectron++ at 50 of the authors' 100 epochs"). A TabPFN win over such an arm counts as a **tie** in summary sentences 2 and 3: an under-trained rival cannot carry "beats".
- **Names.** If Trajectron++ is not complete, no sentence may say "Trajectron++" or "the standard uncertainty-aware predictor". Then "standard neural predictors" means only the arms that completed.
- **Multiplicity.** Three arms are tested against one. An interval that only just excludes 0 is read with that in mind.

**B. TabPFN against each complete `same` arm** (data efficiency, pooled TabPFN − arm):
- below 0 for every complete arm: "**TabPFN learns more per example than the standard neural predictors too: on the same 1,500 rows' worth of tracks it beats [names].**";
- below 0 for some, including 0 for others: narrowed to "beats [these] and ties [those] on the same data";
- all intervals including 0: "TabPFN ties [names] on the same data";
- above 0 for any: "[name] on the same data is better than TabPFN", stated plainly.
- Trajectron++ "same" saw 3.7 to 4.0 overlapping windows per context row (protocol item 10); that ratio is written next to any B sentence about it.

Not under the rule: per-scene intervals, coverage, error and width (reported); the secondary arms; the comparison of neural arms with tuned LightGBM.

## Compute plan and fixed priority order (pod session)

**All GPU minutes below are estimates, not measurements.** The laptop has no GPU. They are scaled from CPU timings measured tonight plus assumptions, which are listed under Unverified assumptions. `pod.sh smoke` measures the real speeds on the 4090 (training scenes only), and the epoch rule turns them into a plan before any arm starts.

CPU facts measured tonight (4 threads, laptop):
- Trajectron++: one epoch of the Hotel fold (28,889 windows, 113 batches of 256) took 81 s;
- the export of one fold took 39 s and wrote a 63 MB training file;
- the LSTM: 46 ms per step at batch 256;
- EqMotion: 0.2 s per step at batch 100 (tiny smoke).

| Priority | Arm | Work | Estimated GPU wall time |
|---|---|---|---|
| 0 | setup + smoke | pip, two clones (about 140 MB and 530 MB of git history), patches, tests, checks, timings (5 parallel 3-epoch Trajectron++ runs, one EqMotion epoch, 300 LSTM steps) | 15–20 min |
| 1 | `lstm_all` | 30 pair trainings up to 4,000 steps, 5 refits (about 140,000 steps) | 10 min |
| 2 | `trajectron_all` | 5 folds in parallel, 100 epochs, then 2,000 samples × 1,500 rows per fold | 30–45 min |
| 3 | `eqmotion_cp_all` | 10 pair models in 5 parallel shards, then 5 refits in parallel, 60 epochs | 35–75 min (30 epochs: half) |
| 4 | `lstm_same` | 30 pairs × 2 hidden × 3 seeds up to 2,000 steps, 15 refits | 10 min |
| 5 | `trajectron_same` | 3 seeds × 5 folds in parallel, about 6,000 windows each | 3 × 10–15 min |
| 6 | `eqmotion_cp_same` | 30 tiny pair models and 15 refits on 1,125–1,500 windows | 10 min |
| 7 | `trajectron_all_h7` (secondary) | as priority 2 with 8-point history | 30–45 min |
| 8 | ETH/UCY benchmark numbers (below) | not staged in code | after the above |
| last | score | bootstrap on CPU (also possible on the laptop after download) | 5 min |

**Lanes.** Priority 2 runs in lane 1 (five Trajectron++ processes). Priorities 1 and 3 run one after the other in lane 2 at the same time. Priorities 4 and 6 follow in lane 2, then 5 and 7 once lane 1 is free.

**Epoch rule (fixed now; `tools/neural_baselines/budget.py`).** With budget B minutes for `run`:
- 10 minutes are kept for scoring and packing, and each lane may plan at most 0.6 × (B − 10) minutes.
- **Trajectron++:** the largest of 100, 50, 25 epochs such that epochs × (measured seconds per epoch with five folds in parallel) + 5 min ≤ the lane limit; none fits → skipped.
- **EqMotion:** the largest of 60, 30, 15 epochs such that the LSTM's projected minutes + 2.0 × (pair and refit windows × epochs × measured seconds per epoch per 1,000 windows) ≤ the lane limit. The 2.0 is an assumed slowdown of five concurrent processes.
- The `same` arms use the same epoch counts as their `all` arms.
- No new arm starts after B − 10 minutes. An arm still running then is stopped by `timeout`, and counts as not run (complete arms only). Its finished pair models and folds stay on disk, so a later session resumes it.
  - All files are written to a temporary name and then renamed, so a stopped run never leaves half a file.
- **The first plan is kept.** The epoch counts of the first `run` are stored in `results/neural_baselines/plan.json`, and every later `run` reuses them whatever budget it is given. So an arm is never resumed with a different epoch count.
  - `NB_REPLAN=1` overrides this; `plan.json` then records `replanned: true` and the result section must say so.
  - Each quantile file stores its training length, and the scorer refuses an arm with mixed lengths.
- If a third-party model was skipped at setup, or its timing fails in `smoke`, its timing is recorded as null and its arms are planned at 0 epochs (skipped). The other arms still run.
- **Threads:** every process runs with 2 threads (`OMP_NUM_THREADS`), because about eleven processes share the pod's CPUs.

**Session length.**
- One hour (`run 45` after about 15 min of setup and smoke): priorities 1 and 2 are realistic **if** the pod measures ≤ about 15 s per Trajectron++ epoch with five folds in parallel. EqMotion at 15–30 epochs only if it is fast.
- Two hours (`run 100`): priorities 1–4 and probably 6 at the authors' epoch counts.
- Priorities 5 and 7 need about 2.5–3 hours in total.

## Lower priority: ETH/UCY benchmark numbers for TabPFN on rows

So a reader can place TabPFN next to published tables (minADE and minFDE at 12 future steps, 4.8 s, best of 20), plan only. No code is written until priorities 1–7 are done, and this section is not under the rule.

- **Model:** TabPFN on f4 rows with the horizon as a feature, at the 12 horizons 0.4 … 4.8 s (rows built by `build_rows` with those horizons), one fit per held-out scene on 1,500 context rows. It runs on the pod with the open v2 weights (`docs/MODEL_SWEEP.md` addendum) or the hosted API; either one is named in the result.
- **Joint samples from marginals:** TabPFN gives per-horizon, per-axis quantiles, not trajectories. Twenty trajectories are built by a comonotone scheme fixed now:
  - sample k uses the same quantile level u_k = (k − 0.5) / 20 at every horizon on the longitudinal axis;
  - the lateral axis gets an independent level from a fixed permutation of the same grid;
  - residuals map back to world positions through `to_world()`.
- **What differs from the published protocol**, to be printed with any number:
  1. 6 observed points (2.0 s), not 8 (3.2 s);
  2. our 60 s episodes and f4 row filter, not the Social-GAN split files, so the test windows are not the published ones;
  3. people who leave within 4.8 s are dropped (no 12-step truth);
  4. world coordinates from OpenTraj `obsmat.txt` (`docs/LOSO5.md`), not the Social-GAN text files;
  5. "best of 20" from comonotone marginal samples, not from a generative model;
  6. TabPFN sees 1,500 context rows, not the full training split.

## Unverified assumptions (most dangerous first)

1. **GPU speeds.** Every GPU minute above is an estimate; Trajectron++'s speed with five folds in parallel decides whether it gets 100 epochs in a short session. Mitigation: `pod.sh smoke` measures it, and the epoch rule above is fixed now.
2. **Trajectron++ on the template's torch.** The patched code trained one epoch and predicted on CPU with torch 2.15 and numpy 2.5 tonight. CUDA paths (pinned memory, `torch.cuda.set_device`, the DataLoader with workers > 0 on Linux) were not exercised.
3. **Master vs the paper.** The `master` commit differs from the `eccv2020` paper branch. Its pedestrian results may not match the paper's table, and nobody re-checked that against the authors' own data here.
4. **EqMotion with one head and our loop** is our staging, not the authors' released model. Its quality with one head, masked futures and fixed epochs is unknown. A weak result may reflect the staging and must say so.
5. **History window.** Six points may handicap models built for eight (Trajectron++, EqMotion). The `trajectron_all_h7` arm measures this for one model only.
6. **Conformal calibration across scenes** comes from three-scene models and assumes the shift to a new scene resembles the shift between training scenes.
7. **Trajectron++ sampling.** It is assumed that 2,000 full-distribution samples per row (`full_dist=True`, `z_mode=False`, `gmm_mode=False`) represent its predictive distribution. In this code `full_dist` with sampling draws the latent and the mixture component per sample. Not checked against the paper's KDE evaluation.
8. **Prediction time and memory.** Trajectron++ prediction of 1,500 rows × 2,000 samples per fold is assumed to take 3–8 min on the GPU. On the laptop CPU, 20 rows × 600 samples took 128 s.
   - A first unchunked attempt (50 rows × 2,000 samples in one call per episode) grew past 12 GB of memory and was stopped.
   - Prediction now runs in chunks of 4 timesteps and 500 samples. That changes memory only, not the model: the samples are independent draws.
9. **Pod CPU count.** Five Trajectron++ processes with 2 data workers each plus lane 2 assume at least 12 vCPUs. Fewer cores slow both lanes, and the smoke timing then captures it.
10. **Dependencies.** `dill`, `orjson`, `tensorboardX`, `seaborn` install from PyPI on the template; `ncls` is not needed. The authors' own `requirements.txt` (TensorFlow 1.14 and others) is deliberately not installed.
    - The scoring and LSTM modules import without LightGBM, CatBoost or TabPFN (checked tonight).
    - Both patches apply to pristine checkouts of the pinned commits with LF line endings (checked tonight with `git apply --check`).
11. **The gate's factor 2.0** is a judgement, not a measurement. An honestly weak but correct arm, for example Trajectron++ "same" with about 6,000 windows, could fail it; it would then be reported as failed, not as beaten.

## Disclosure

Before this doc was first committed (`c1fda61`), and in the amendment that followed it the same evening (before any pod session; no neural model has been scored), only the following ran:
- **Data checks** (no model): test rows, persons, mapping round trip and windows, all five scenes.
- **Unit tests** with synthetic data.
- **CPU smokes on training scenes only**, printing shapes, times, the frame check and the gate. Their evaluation rows are rows of a training scene that are not LOSO5 test rows (Zara2 rows outside its 1,500 test rows).
  - LSTM: 400 Hotel and Zara1 windows, 1 epoch, predicting 200 Zara2 windows.
  - EqMotion: 300 windows, 1 and 20 epochs.
  - Trajectron++: 6 Hotel and Zara1 episodes, 1 epoch at batch 64 (and once 12 epochs), predicting 200 Zara2 rows × 50 samples.
- **Plumbing dry runs** (`NB_DRY`, output in a scratch folder, deleted afterwards). Every scene was cut to 300 random rows, and 50 stand-in rows per scene were drawn with `random_state 99` (not the LOSO5 test rows).
  - The LSTM and EqMotion arms end to end, with 2–4 Adam steps or 1 epoch.
  - Trajectron++: one fold exported and trained 1 epoch on CPU. One unchunked prediction of 50 rows × 2,000 samples grew past 12 GB and was stopped. The chunked prediction then ran on 20 rows × 600 samples.
  - Trajectron++ "same" and the 8-point history: export, 1 epoch and the gate (which failed, as expected for 1 epoch) on 200 snippets.
  - The timing and planning code (`budget time --quick`, `plan`) on CPU.
  - The LSTM dry run printed its inner-validation objective on the 300-row subsamples (values around 2.8, from a model trained for 4 Adam steps).
- **Scorer with no neural arm.** `score.py` ran once with an empty quantile folder. It recomputed only TabPFN minus the stored references and reproduced the published pooled values:
  - `lgbm_tuned_all` +0.007 [−0.009, +0.023];
  - `lgbm_all` −0.008 [−0.024, +0.008];
  - `cv_band` −0.365 [−0.405, −0.328].
- No quantile from any neural model has been compared with any LOSO5 test row.
- **Timing pilot:** none on a GPU.

## Pod runbook

**Before the pod (laptop, after this doc is committed):** `bash tools/neural_baselines/pod.sh upload` writes `../foresight_pod.tgz`, about 25 MB, containing:
- the committed code: `foresight/`, `tools/loso5.py`, `tools/neural_baselines/`, `run_offline.py` (about 0.2 MB);
- `data/<scene>/` for the five scenes: tracks, meta, Kalman settings, obstacles and f4 row caches (21 MB);
- `results/loso5_rows.csv` and `results/baselines_tuned_rows.csv` (20 MB);
- `COMMIT` with the commit hash.

**On the pod** (RunPod PyTorch template, one RTX 4090; keep the template's torch):
1. Upload and unpack: `mkdir -p /workspace/Foresight && tar xzf foresight_pod.tgz -C /workspace/Foresight && cd /workspace/Foresight`.
2. `bash tools/neural_baselines/pod.sh setup`, expected 5–10 min:
   - pip installs `tools/neural_baselines/requirements-pod.txt`;
   - clones both repositories into `/workspace/third_party` at the pinned commits, applies the patches and checks the imports.
3. `bash tools/neural_baselines/pod.sh smoke`, expected 10 min:
   - unit tests, data checks, CPU/GPU smokes on training scenes;
   - timings into `results/neural_baselines/smoke.json`.
4. `bash tools/neural_baselines/pod.sh run <minutes left − 15>`:
   - prints the epoch plan, runs the priorities and scores the complete arms;
   - after a disconnect, run the same command again and finished work is skipped.
5. `bash tools/neural_baselines/pod.sh pack` writes `/workspace/neural_results.tgz`: quantile files, logs, `minutes.csv`, choices, rows and comparisons. Download it, then stop the pod.

**If a third-party model does not install within 10 minutes:** `setup` stops it by `timeout 600`, writes it to `results/neural_baselines/skipped.txt` and continues. `run` skips every arm of that model. Do not debug it on the clock. The result section records it as not run and why, and the rule's "Names" qualifier applies.

**Every step logs wall minutes** to `results/neural_baselines/minutes.csv` (arm, start, end, minutes, status), which the result section will quote.
