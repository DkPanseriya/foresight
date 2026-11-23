# Planner v2: a risk-weighted planner, and does a learned forecast help it? (rule written before any confirmatory run)

**Status: rule, not result.** This page fixes the design, the seeds, the dials and the pass rule before any confirmatory seed has run. It is committed first; the confirmatory runs start only after the rule is approved. Nothing here changes T5, the dial sweep or the generalisation results (`RESULTS.md`, `docs/EXPLORATORY_DIALS.md`, `docs/GENERALISATION.md`).

**Why.**
- The old planner (`planner.choose`) turns each predicted range into a box and vetoes moves that enter it at +1 s or +2 s. A yes/no test throws the range's shape away.
- In three crowds it was 3–4 s slower than standard planners at equal safety (claim C failed: `RESULTS.md` "Closed loop T5", `docs/GENERALISATION.md`).
- The planner, not the forecaster, was the bottleneck:
  - at the same caution dial it drove the same with split TabPFN, frozen TabPFN or LightGBM (split − frozen −0.12 s [−1.35, +1.25], `RESULTS.md` T5);
  - with true futures (the open-loop oracle) the same planner had 0% moving-collision crowds at every dial (`docs/EXPLORATORY_DIALS.md`).
- Question here: once the planner uses the range's shape, does a learned forecast beat a non-learned one?

## Design (code commits e4a3e83 and the commit of this page; final values after the pilot)

**Planner** (`foresight/core/planner.py::choose_risk`). `choose()` and `choose_vo()` are unchanged.
- **Candidates:** `choose_vo`'s sampler. Stop, 5 speeds (0.2–1.0 m/s) × 16 directions round the full circle, plus the preferred velocity v_pref (top speed towards the goal, slowing inside 0.4 s of it). 82 candidates.
- **Risk of a candidate:** the robot holds the candidate velocity. At each step t in 0.5, 1.0, 1.5, 2.0, 2.5, 3.0 s, for each person n:
  - P(n, t) = [F_a(a_hi) − F_a(a_lo)] · [F_c(c_hi) − F_c(c_lo)];
  - a is along the person's heading and c across it, both in the person's frame, relative to the constant-velocity point p + v·t (the residual the models predict);
  - the box is the square, aligned with that frame and centred on the robot's position, that contains the disc of radius R = 0.4 (robot) + 0.3 (person) + 0.1 (margin) = 0.8 m. Half-side 0.8 m (`--risk-box outer`);
  - the two axes are treated as independent.
- **Aggregation: the sum form.** risk = Σ over people and steps of P(n, t): the expected number of (person, step) overlaps (`--risk-form sum`).
- **Cost:** |v − v_pref| + λ · risk. The lowest cost wins. **λ is the caution dial.**
- **Changed in the pilot, before this rule** (section "Pilot" has the numbers): the first version used the union form 1 − Π(1 − P) and a square of the disc's area (half-side 0.709 m). The union form saturated: once every move looks certain to touch someone, the cost no longer ranks moves. The equal-area square left almost no buffer along the axes (0.709 m against a 0.7 m contact distance), and with true futures the robot touched people in 2 of 5 dense-crossing crowds. Both were changed on pilot seeds only.
- **Hard checks, as in the old planners:**
  - 0.4 s short-range check: a candidate that would touch anyone at +0.4 s (gap < 0.05 m) is vetoed. People's positions at +0.4 s come from constant velocity (filtered state), except for the oracle arm, which uses true positions, as the old oracle did;
  - bounds and obstacles at +1 s, as in `choose_vo`.
- **If every candidate is vetoed:** among the candidates inside the bounds and clear of obstacles, take the one with the largest gap at +0.4 s (stop if none). Counted as `fallback_rate`.
- No smoothing, no latency, replan every 0.4 s, top speed 1.0 m/s, as T5.

**CDF from quantiles** (`planner.quantile_knots`, `quantile_cdf`).
- Quantile levels: 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95 (11 levels, `P.RISK_QS`).
- F is piecewise linear between the predicted quantiles.
- **Tails:** beyond 0.05 and 0.95, F continues with the slope of the outermost segment until it reaches 0 or 1.
- **Ties:** tied quantiles (the fixed band is clamped at 0; the oracle is a delta) are spread by 1e-6 m per level, so every segment has positive width. A tie is then a near-step.

**Predictor arms** (`run_closed.py`, planner names `risk_cvband`, `risk_lgbm`, `risk_oracle`). Everything above is shared; the arms differ only in the quantiles.
1. **Control, `risk_cvband`:** constant velocity plus a fixed band. Per horizon, the residual quantiles of every bank row (`models.ConstantBand`, unchanged), straddling 0. No learned forecast.
2. **`risk_lgbm`:** LightGBM quantile regression, one model per axis and level (22 models), trained on every bank row (`lgbm_all` style, `models.LGBMQuantile` defaults: 300 trees, learning rate 0.05, 31 leaves, min 10 rows per leaf). Fitted once per bank and cached (`results/planner_v2/models/`).
3. **Oracle, `risk_oracle`:** the open-loop oracle of `run_closed.oracle_rows` (a twin of the simulator rolled forward holding the current command). Each person's true residual at each horizon, at every level: a near-delta. It is an upper bound on the forecast only in the open-loop sense, as before.

**Horizons: what is predicted and what is interpolated.**
- The simulator steps every 0.2 s, and `features.build_rows` snaps every horizon to that grid. 0.5, 1.5 and 2.5 s would snap to 0.4/0.6, 1.6 and 2.4/2.6 s.
- **Predicted:** +1, +2 and +3 s. The horizon is a feature column, so the bank is rebuilt with rows at these three horizons in new folders (below). No extrapolation.
- **Interpolated:** +0.5, +1.5 and +2.5 s, linearly in h between the predicted residual quantiles. At h = 0 the residual is exactly 0 (constant velocity from the filtered state is the reference), so +0.5 s is half the +1 s quantiles.
- The oracle's residuals go through the same interpolation.
- People are the agents in the query rows (seen for the last 1 s), for every arm.

**Banks** (new folders under `data/`, copies of `tracks.csv`, `obstacles.csv`, `meta.json` and `kalman.json`; the old folders are untouched):

| Crowd | Old bank | New bank | Rows at 1/2/3 s | Without erratic |
|---|---|---|---|---|
| T5 cell, G2 | `data/crowd_cross_t2` | `data/crowd_cross_t2_h123` | 668,816 (120 episodes) | 351,513 (62 episodes) |
| G1 | `data/crowd` | `data/crowd_h123` | 358,400 (80 episodes) | 188,160 (42 episodes) |

- Check: at +1 and +2 s the new rows are identical to the old cache (`data/crowd`: 241,920 of 241,920 rows match, max residual difference 0.0).
- `docs/GENERALISATION.md` lists `data/crowd` as 120 episodes; the files hold 80. Noted, not changed here.

## Crowds and configuration

The three crowds used before. Every seed starts calm or hurried and switches the whole crowd into erratic at 5 s; every bank excludes erratic episodes, so erratic is new to every model.

| Id | Crowd | Flags (`tools/planner_v2_run.py`) |
|---|---|---|
| T5 | crossing crowd, chosen cell: repulsion 2, 20% ignore the robot, 24 people (`RESULTS.md` amendment 2) | `--goal-mode cross --people 24 --robot-repulsion 2.0 --ignore-robot 0.2 --bank data/crowd_cross_t2` |
| G1 | open plaza, goals anywhere, 16 people, nobody ignores the robot | `--goal-mode anywhere --people 16 --robot-repulsion 2.0 --ignore-robot 0.0 --bank data/crowd` |
| G2 | dense crossing, 32 people, half ignore the robot | `--goal-mode cross --people 32 --robot-repulsion 2.0 --ignore-robot 0.5 --bank data/crowd_cross_t2` |

Common to all: `--sim crowd --bank-exclude-regime erratic --switch --switch-all --switch-to erratic --switch-t 5 --frozen-ctx fill --context 2000 --max-speed 1.0 --replan 0.4 --duration 40`. The v2 arms add `--risk-bank <new bank> --risk-lambda λ`. The baselines run with exactly their T5 flags.

## Seeds

- Checked: no file under `results/closed/` uses any seed from 8000 to 8399. Used ranges there: 1000–1099, 3000–3039, 3100–3119, 3200–3219, 3300–3339, 3400–3419, 4000–4019, 4100–4119, 5100–5105, 5110–5119 (a parse of every result CSV, plus a text check of the two T5 files that do not parse). 6001 is the walkthrough seed and 7000+ appear in `tools/live_variants.py`, so both are avoided.
- **Pilot** (λ choice and bug hunting only, never reused): 8000–8004 (T5), 8010–8014 (G1), 8020–8024 (G2).
- **Confirmatory:** 8100–8119 (T5), 8200–8219 (G1), 8300–8319 (G2). Fresh, paired: every arm and baseline runs on the same seeds.
- Smoke runs used seed 8099 only (`*pv2-smoke*`), outside both blocks.
- The blocks are also written in the shared notes folder for the parallel work streams.

**Straight-line time floor** (start-goal distance minus the 0.5 m arrive radius, at 1.0 m/s; `tools/planner_v2_run.py --floors`, simulator start and goal only):

| Crowd | Pilot seeds | Confirmatory seeds |
|---|---|---|
| T5 | 17.97 s (17.58–18.43) | 18.00 s (17.50–19.47) |
| G1 | 17.79 s (17.50–18.01) | 18.01 s (17.51–19.43) |
| G2 | 17.72 s (17.50–18.18) | 17.92 s (17.50–19.44) |

## Dials

**λ = 0.1, 0.25, 0.5, 1, 2**, the same list for every arm and every crowd.
- Fixed from the pilot (pilot seeds only), so that the control arm's mean time spans roughly the baselines' time range:

| Crowd | Control (risk_cvband) mean time at λ 0.1 → 2 (pilot) | Baselines' range (pilot) |
|---|---|---|
| T5 | 20.4 → 30.8 s | 20.6 (vo w0.5) → 31.5 s (stop_go) |
| G1 | 17.9 → 30.8 s | 18.5 (vo w0.5) → 26.4 s (stop_go) |
| G2 | 20.0 → 35.8 s | 21.6 (vo w0.5) → 39.0 s (stop_go) |

- Above λ 2 the control often fails to reach the goal in 40 s (λ 4: 80% / 80% / 20% reached in T5 / G1 / G2), so its times there measure timeouts, not caution.
- Below λ 0.1 the cost hardly sees the risk; the 0.4 s hard check alone steers.
- Source: `results/planner_v2/pilot_outer_points.csv`, `results/planner_v2/pilot_points.csv` (baselines).

## Measures

Per arm and λ, on the seeds every arm finished:
- mean capped time to goal (`time_capped`: failures count as 40 s);
- share of crowds with a moving collision (≥ 1 step in contact while the robot moves);
- mean closest gap (`min_gap`, m);
- goal-reached rate.

Also logged, no claim: seconds stopped, fallback rate, ms per plan, `risk_mean` (risk of the chosen move), `risk_sat_rate` (share of replans whose median allowed candidate has risk > 0.95; a saturation check for the union form, read as "busy" under the sum form).

## Tests

**Primary comparison: each arm against the control arm inside planner v2, paired by seed.** The old baselines are secondary curves on the same seeds, for context only.

**Rule: `tools/curve_compare.py`, unchanged, as written for T5** (`RESULTS.md` amendment 1 and 2). `tools/planner_v2_compare.py` only maps each v2 arm's dial to λ.
- **Curves:** each arm's five λ points give mean time_capped against (a) mean min_gap and (b) moving-collision rate. Each curve is read on its Pareto front (safer never faster).
- **A beats one point b of B, on one axis,** when:
  - b's safety level lies inside A's front: A's time, interpolated at that level, is lower than b's by **more than 2 s** (D-14), and the 95% paired-seed bootstrap interval (2,000 resamples) of the difference excludes 0;
  - outside A's front: by dominance only (no extrapolation). Some point of A is at least as safe as b on both axes and more than 2 s faster, with the paired interval excluding 0. Otherwise "not comparable", which counts as not beaten.
- **A beats B** when it beats every point of B on both axes.
- **p-value:** one-sided bootstrap p of the worst point and worst axis (a resample with no comparison counts against A), as `curve_compare.py --holm`.
- **The time floor limits this rule.** `RESULTS.md` amendment 2 found the 2 s margin hardly passable: a point of B already within 2 s of the floor cannot be beaten. The floors are in the table above. Section "Passability" below says what this means for the λ list.

**Gates, in order.**
1. **Sanity: `risk_oracle` against `risk_cvband`,** per crowd, by the rule above. If perfect information does not beat the control inside v2 in a crowd, the planner does not use information there. Then we stop and report; gate 2 is not read as evidence in that crowd.
2. **Deciding: `risk_lgbm` against `risk_cvband`,** per crowd, by the rule above.
   - **Holm family:** the three crowds (T5, G1, G2), Holm–Bonferroni at 5% on the one-sided p-values. Gate 1 is outside the family.
   - A crowd passes when LightGBM beats every control point on both axes and its p survives Holm.

**What each outcome lets us say** (planner v2, simulated crowds, CPU only):
- Gate 2 passes in all three crowds (and gate 1 passed there): "Inside a planner that uses the range's shape, a learned forecast (LightGBM) beats a fixed band, in all three simulated crowds."
- It passes in some crowds: the same sentence, naming those crowds only, plus "not in <the others>".
- It passes in none: "Inside a planner that uses the range's shape, a learned forecast did not beat a fixed band by the pre-set rule." Then the secondary measure is reported as a description, not a win.
- Gate 1 fails in a crowd: "Planner v2 does not turn perfect information into speed at matched safety in <crowd>; the comparison of forecasts there is not informative."
- A pass says nothing about TabPFN (no TabPFN arm runs here) and nothing about beating the old baselines (secondary).

**Pre-declared secondary: safety at matched time.**
- Per crowd, take the (λ_lgbm, λ_control) pair whose mean times are closest, on the full confirmatory sample. If they are within 1 s, report the paired difference (lgbm − control) in moving-collision crowd rate and in mean closest gap, with 95% paired-seed bootstrap intervals and one-sided p (lgbm safer), Holm across the three crowds per measure.
- If no pair is within 1 s in a crowd, the secondary is "not computable" there. No other pair is substituted.
- For scale: `RESULTS.md` amendment 2's detectable differences at 40 seeds were 0.158 m (gap) and 0.244 (collision rate). At 20 seeds the detectable differences are larger (about 0.22 m and 0.35), so a null secondary is weak evidence.

**Context (secondary, no claim):** each v2 arm against each old baseline curve (stop_go; cv m 0.2/0.4/0.6/0.8; reactive m 0.2/0.4/0.6/0.8; vo w 0.5/1/2), by the same rule, Holm across the four baselines as in T5. Reported for every arm and crowd. A v2 win over a baseline here is exploratory.

**Passability (read before approving; the rule above is not softened here).**
- The control's fastest dial sits at or near the floor in the pilot:
  - λ 0.1: 20.4 s in T5 (floor 17.97 s), 17.9 s in G1 (floor 17.79 s), 20.0 s in G2 (floor 17.72 s);
  - the oracle's fastest pilot points are 19.3 / 17.9 / 19.9 s.
- So no arm can be more than 2 s faster than that control point, and "beats every point" fails there in every crowd, by construction. In G1 the control's λ 0.1 and 0.25 points are at the floor itself.
- In the pilot, gate 1 failed in all three crowds for this reason (worst point: control λ 0.1, oracle 1.16 s faster in T5 [0.68, 1.64]; 0.04 s in G1), although the oracle was 3.7–10.8 s faster at matched safety at control λ 0.5–2 (T5, `results/planner_v2/pilot_outer_compare.txt`).
- A second limit: the oracle's dial collapses. Above λ 0.5–1 every λ gives the same run (P is 0 or 1 for a delta), so its curve is one or two points, and control points safer than that point are "not comparable".
- **As written, gates 1 and 2 are expected to fail in every crowd whatever the forecasts do.** The approver may keep the rule (then the result is the curves and the secondary, descriptive), or change it before any confirmatory seed runs. Options, none adopted here:
  - (a) judge both gates only at control points whose λ is 0.5, 1 or 2;
  - (b) make the deciding test safety at matched time: `curve_compare.py --matched safety` with `RESULTS.md`'s margins (0.158 m, 0.244), which does not hit the time floor;
  - (c) promote the pre-declared secondary to the deciding test.

**Wording** follows `docs/STORY.md` section 2: say what passed by its rule; never "safer" without the matched-time caveat; failed results stay in the record.

## Compute

- Every arm runs on this one machine: Windows on ARM (Snapdragon X2 Elite, 18 cores), the project's x64 Python under emulation, CPU only, no GPU. numpy and LightGBM only; no TabPFN call of any kind.
- Runs are processes of `run_closed.py` in a pool (`tools/planner_v2_run.py`, at most 15 at a time, LightGBM 1 thread each, `OMP_NUM_THREADS=1`).
- All arms and baselines share the device, so the pairs are within one device (`docs/DEPLOYMENT.md` section 4).

## Pilot (seeds 8000–8004, 8010–8014, 8020–8024 only)

Five seeds per crowd: every number here is noisy (one crowd = 20 points of collision rate). Pilot seeds were used only to fix λ and find bugs. Three rounds, all on the same pilot seeds; the baselines ran once (round 1) and are shared.

**Round 1: union form, equal-area square** (`*pv2p-*`, λ 0.1–64; `results/planner_v2/pilot_compare.txt`).
- The dial worked in T5 and G1, but the oracle touched people while moving in 2 of 5 G2 crowds at every λ ≥ 2 (21.7 s, 40%).
- Saturation: in G2 the median allowed candidate had risk > 0.95 in up to 46% of the oracle's replans (`risk_sat_rate`). When every move looks certain to collide, λ · risk is the same for all of them and the robot drives v_pref.

**Round 2: sum form, equal-area square** (`*pv2s-*`, λ 0.1–16).
- The dial became smoother (T5 control 20.6 → 31.7 s over λ 0.25–4), but the G2 oracle still had 40% collision crowds.
- Diagnosis on G2, oracle and control only, λ 1 and 4 (`*pv2x-g2-*`): the containing square (half-side 0.8 m) gives the oracle 0% (21.9 s, gap +0.22 m); the equal-area square gives 40% (21.2 s, +0.09 m). Steps every 0.25 s instead of 0.5 s did not help (25.5 s, 40%). A margin of 0.2 m with 0.25 s steps also reached 0% but took 25.0 s.

**Round 3, the design above: sum form, containing square** (`*pv2o-*`, λ 0.1–16; `results/planner_v2/pilot_outer_points.csv`, `pilot_outer_compare.txt`).

Mean time_capped s / moving-collision crowds / mean min_gap m / reached, at the chosen λ:

| Crowd | Arm | λ 0.1 | λ 0.25 | λ 0.5 | λ 1 | λ 2 |
|---|---|---|---|---|---|---|
| T5 | risk_cvband | 20.4 / 80% / −0.16 / 100% | 21.2 / 60% / −0.07 / 100% | 23.8 / 20% / +0.20 / 100% | 24.8 / 20% / +0.12 / 100% | 30.8 / 20% / +0.18 / 80% |
| T5 | risk_lgbm | 19.8 / 80% / −0.14 / 100% | 20.7 / 20% / +0.03 / 100% | 23.7 / 20% / +0.16 / 100% | 26.9 / 20% / +0.20 / 100% | 29.6 / 20% / +0.21 / 100% |
| T5 | risk_oracle | 19.3 / 40% / −0.02 / 100% | 20.1 / 20% / +0.10 / 100% | 20.4 / 0% / +0.20 / 100% | 21.5 / 20% / +0.15 / 100% | 21.5 / 20% / +0.15 / 100% |
| G1 | risk_cvband | 17.9 / 0% / +0.28 / 100% | 17.9 / 0% / +0.29 / 100% | 19.1 / 0% / +0.35 / 100% | 23.3 / 0% / +0.39 / 100% | 30.8 / 0% / +0.52 / 80% |
| G1 | risk_lgbm | 17.9 / 0% / +0.28 / 100% | 18.5 / 0% / +0.30 / 100% | 19.4 / 0% / +0.37 / 100% | 24.2 / 0% / +0.47 / 100% | 26.2 / 0% / +0.50 / 100% |
| G1 | risk_oracle | 17.9 / 0% / +0.29 / 100% | 18.5 / 0% / +0.30 / 100% | 18.5 / 0% / +0.30 / 100% | 18.5 / 0% / +0.30 / 100% | 18.5 / 0% / +0.30 / 100% |
| G2 | risk_cvband | 20.0 / 60% / −0.10 / 100% | 22.0 / 60% / −0.14 / 100% | 26.1 / 20% / +0.08 / 100% | 30.3 / 60% / +0.12 / 100% | 35.8 / 20% / +0.23 / 60% |
| G2 | risk_lgbm | 20.2 / 60% / −0.09 / 100% | 22.0 / 60% / −0.13 / 100% | 25.1 / 80% / −0.06 / 100% | 30.5 / 80% / +0.07 / 100% | 37.0 / 20% / +0.11 / 80% |
| G2 | risk_oracle | 19.9 / 60% / −0.03 / 100% | 21.2 / 20% / +0.09 / 100% | 21.3 / 20% / +0.11 / 100% | 21.9 / 0% / +0.22 / 100% | 21.9 / 0% / +0.22 / 100% |

Baselines on the same pilot seeds (round 1; time / collision crowds / gap):

| Crowd | Points |
|---|---|
| T5 | cv m0.2–0.8: 23.1 / 40% / +0.06 · 24.0 / 20% / +0.16 · 29.4 / 20% / +0.11 · 29.9 / 0% / +0.34; reactive m0.2–0.8: 23.4 / 40% / −0.14 · 25.9 / 20% / +0.07 · 29.9 / 40% / −0.02 · 31.2 / 40% / +0.01; vo w0.5–2: 20.6 / 80% / −0.04 · 21.0 / 20% / +0.11 · 22.9 / 20% / +0.10; stop_go 31.5 / 0% / −0.36 |
| G1 | cv: 20.7 / 0% / +0.31 · 21.1 / 0% / +0.43 · 24.4 / 0% / +0.26 · 25.9 / 0% / +0.51; reactive: 20.8 / 0% / +0.24 · 21.8 / 0% / +0.39 · 23.8 / 0% / +0.31 · 24.8 / 0% / +0.39; vo: 18.5 / 20% / +0.27 · 18.8 / 0% / +0.26 · 19.7 / 40% / +0.15; stop_go 26.4 / 0% / +0.26 |
| G2 | cv: 23.1 / 40% / −0.06 · 26.4 / 40% / −0.02 · 29.6 / 60% / −0.08 · 34.6 / 60% / −0.07; reactive: 24.0 / 60% / −0.10 · 27.3 / 60% / −0.23 · 34.2 / 20% / −0.08 · 37.2 / 80% / −0.20; vo: 21.6 / 80% / −0.20 · 23.1 / 60% / −0.06 · 27.2 / 60% / −0.01; stop_go 39.0 / 0% / −0.43 |

**What the pilot shows (5 seeds, no claim):**
- With true futures, planner v2 is fast and mostly clean: the oracle reaches near the floor (21.5 / 18.5 / 21.9 s) with 20% / 0% / 0% collision crowds. So the planner can use information.
- With the fixed band or LightGBM, it buys safety with time, like the old planner. LightGBM and the band are close at every λ; the sign of their difference changes from λ to λ.
- **Offline diagnostic** (no seeds; erratic rows of `data/crowd_cross_t2_h123`, which neither model saw; 20,000 rows; scratch script, not in the repo): at +2 s the band and LightGBM have the same pinball loss (0.297 vs 0.297). LightGBM is 18% narrower (1.48 vs 1.80 m) and covers less (42% vs 46% joint 5–95). At +1 and +3 s it is the same picture. After the switch, then, the learned forecast carries little extra information over the band. This is a prior for gate 2, not a result.

**Runtime per episode** (round 3 plus baselines, 15 processes at once on this CPU; `wall_s` in the result CSVs): risk_cvband 10.4 s, risk_lgbm 17.2 s (100 ms per plan, 22 LightGBM models), risk_oracle 6.7 s; cv 13.0 s, reactive 11.5 s, vo 6.7 s, stop_go 0.3 s. LightGBM fit once per bank: 171 s (G1 bank) and 273 s (crossing bank), 7 threads. Confirmatory estimate: 3 crowds × 20 seeds × (5 λ × 3 arms + 12 baselines) = 1,620 episodes, about 25–35 minutes on 15 processes.

## Commands

```
python run_closed.py --sim crowd --planners risk_lgbm --seeds --risk-bank data/crowd_cross_t2_h123 --bank-exclude-regime erratic --lgbm-jobs 7   # fit + cache
python run_closed.py --sim crowd --planners risk_lgbm --seeds --risk-bank data/crowd_h123 --bank-exclude-regime erratic --lgbm-jobs 7
python tools/planner_v2_run.py --phase confirm --lambdas 0.1 0.25 0.5 1 2          # v2 arms (sum, outer, step 0.5, margin 0.1) + baselines
python tools/planner_v2_compare.py --phase confirm --risk-form sum --out results/planner_v2/confirm
```
