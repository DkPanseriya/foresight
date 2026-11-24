# Planner v2: a risk-weighted planner, and does a learned forecast help it? (rule written before any confirmatory run)

**Status: rule, then result.** The results of Amendments 1 and 2 are at the end of this page. This page fixes the design, the seeds, the dials and the pass rule before any confirmatory seed has run. It is committed first; the confirmatory runs start only after the rule is approved.

**The pass rule in section "Tests" is withdrawn by Amendment 1 (end of this page)**, written after the pilot and before any confirmatory seed. The design, crowds and λ list stay; the seeds, arms and test are those of Amendment 1. Nothing here changes T5, the dial sweep or the generalisation results (`RESULTS.md`, `docs/EXPLORATORY_DIALS.md`, `docs/GENERALISATION.md`).

**Why.**
- The old planner (`planner.choose`) turns each predicted range into a box and vetoes moves that enter it at +1 s or +2 s. A yes/no test throws the range's shape away.
- In three crowds it was 3–4 s slower than standard planners at equal safety (claim C failed: `RESULTS.md` "Closed loop T5", `docs/GENERALISATION.md`).
- The planner, not the forecaster, was the bottleneck:
  - at the same caution dial it drove the same with split TabPFN, frozen TabPFN or LightGBM (split − frozen −0.12 s [−1.35, +1.25], `RESULTS.md` T5);
  - with true futures (the open-loop oracle) the same planner had 0% moving-collision crowds at every dial (`docs/EXPLORATORY_DIALS.md`).
- Question here: once the planner uses the range's shape, does a learned forecast beat a non-learned one?

## Design (code: e4a3e83, then 44bf96f for the sum form and the containing square chosen in the pilot)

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

## Tests (withdrawn by Amendment 1; kept as written)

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

**Passability (read before approving; the rule above is not softened here).** Checked on the pilot in the rule's own shape (five λ; `results/planner_v2/pilot_rule_compare.txt`).
- **The time floor.** Headroom from the control's fastest dial (λ 0.1) to the floor: 2.43 s in T5 (20.4 against 17.97 s), 0.11 s in G1 (17.9 against 17.79 s), 2.28 s in G2 (20.0 against 17.72 s). The oracle's fastest pilot points are 19.3 / 17.9 / 19.9 s. So no arm can beat that control point by more than 2 s: impossible in G1, practically impossible in T5 and G2. In G1 the control's λ 0.1 and 0.25 points sit at the floor itself.
- **The oracle's dial collapses.** Once P is 0 or 1 (a delta), every λ above 0.5–1 gives the same run, so the oracle's curve is one or two points. On the gap axis, the cautious control points (λ 0.5–2), which keep more clearance than that point, come out "not comparable" or have bootstrap resamples with no comparison, so they are not beaten even where the oracle is 3.7–10.8 s faster at matched collision rate (T5).
- **Pilot result under the rule: gate 1 fails in all three crowds** (worst point control λ 0.1: oracle 1.16 s faster in T5 [0.68, 1.64], 0.04 s in G1). Gate 2 fails too (worst p 0.71 / 1.0 / 1.0).
- **As written, gates 1 and 2 are expected to fail in every crowd whatever the forecasts do.** Three changes were checked on the same pilot data; **each also fails gate 1 in all three crowds**:
  - (a) judge the gates only at control λ 0.5, 1 and 2 (`--gate-lambdas 0.5 1 2`, `pilot_opt_a_compare.txt`): G1 headroom at λ 0.5 is 1.3 s (19.1 against 17.79 s); in T5 and G2 the gap axis fails as above;
  - (b) safety at matched time, `curve_compare.py --matched safety` with `RESULTS.md`'s margins 0.158 m and 0.244 (`--matched safety`, `pilot_opt_b_compare.txt`): the 0.244 collision margin cannot be met where the control is already below 24.4% (every G1 point at 0%; T5 at λ 0.5–2 at 20%), and the gap differences at the cautious points are small (−0.01 to +0.15 m);
  - (c) promote the secondary: it picks the pair where the arms coincide, for example G1 λ 0.1 against λ 0.1 (dt 0.00 s, difference exactly 0).
- **G1 separates nothing under any of these:** every arm has 0% collision crowds at the useful dials and the fastest points sit at the floor.
- So this rule, and the three nearby variants, cannot answer the question on these crowds and dials. A decision is needed before any confirmatory seed runs: keep the rule and report the curves as description, or redesign the test (for example give the oracle a clearance dial, judge on the collision axis only, or drop G1). Nothing is changed here.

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

**Round 2: sum form, equal-area square** (`*pv2s-*`, λ 0.1–16; `results/planner_v2/pilot_sum_points.csv`).
- The dial became smoother (T5 control 20.6 → 31.7 s over λ 0.25–4), but the G2 oracle still had 40% collision crowds.
- Diagnosis on G2, oracle and control only, λ 1 and 4 (`*pv2x-g2-*`, `results/planner_v2/pilot_g2_box_diagnosis.csv`): the containing square (half-side 0.8 m) gives the oracle 0% (21.9 s, gap +0.22 m); the equal-area square gives 40% (21.2 s, +0.09 m). Steps every 0.25 s instead of 0.5 s did not help (25.5 s, 40%). A margin of 0.2 m with 0.25 s steps also reached 0% but took 25.0 s.

**Round 3, the design above: sum form, containing square** (`*pv2o-*`, λ 0.1–16; `results/planner_v2/pilot_outer_points.csv`, `pilot_outer_compare.txt`; the rule's five λ only: `pilot_rule_compare.txt`).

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
- **Offline diagnostic** (no seeds; erratic rows of `data/crowd_cross_t2_h123`, which neither model saw; 20,000 rows; `tools/planner_v2_calib.py`): at +2 s the band and LightGBM have the same pinball loss (0.297 vs 0.297). LightGBM is 18% narrower (1.48 vs 1.80 m) and covers less (42% vs 46% joint 5–95). At +1 and +3 s it is the same picture. After the switch, then, the learned forecast carries little extra information over the band. This is a prior for gate 2, not a result.

**Runtime per episode** (round 3 plus baselines, 15 processes at once on this CPU; `wall_s` in the result CSVs): risk_cvband 10.4 s, risk_lgbm 17.2 s (100 ms per plan, 22 LightGBM models), risk_oracle 6.7 s; cv 13.0 s, reactive 11.5 s, vo 6.7 s, stop_go 0.3 s. LightGBM fit once per bank: 171 s (G1 bank) and 273 s (crossing bank), 7 threads. Confirmatory estimate: 3 crowds × 20 seeds × (5 λ × 3 arms + 12 baselines) = 1,620 episodes, about 25–35 minutes on 15 processes.

## Commands

```
python run_closed.py --sim crowd --planners risk_lgbm --seeds --risk-bank data/crowd_cross_t2_h123 --bank-exclude-regime erratic --lgbm-jobs 7   # fit + cache
python run_closed.py --sim crowd --planners risk_lgbm --seeds --risk-bank data/crowd_h123 --bank-exclude-regime erratic --lgbm-jobs 7
python tools/planner_v2_run.py --phase confirm --lambdas 0.1 0.25 0.5 1 2          # v2 arms (sum, outer, step 0.5, margin 0.1) + baselines
python tools/planner_v2_compare.py --phase confirm --risk-form sum --out results/planner_v2/confirm
# Amendment 1 (replaces the two lines above for the confirmatory run):
python tools/planner_v2_run.py --phase confirm  --lambdas 0.1 0.25 0.5 1 2 --arms amend                 # 5 arms + baselines, 3 crowds, 40 seeds
python tools/planner_v2_run.py --phase noswitch --lambdas 0.1 0.25 0.5 1 2 --arms amend --crowds t5 g2  # second condition, 20 seeds
python run_closed.py --sim crowd --planners risk_lgbm --seeds --risk-bank data/crowd_cross_t2_h123 --lgbm-jobs 6   # full-bank LightGBM (no-switch)
python tools/planner_v2_amend.py --cond switch   --out results/planner_v2/confirm  --fig
python tools/planner_v2_amend.py --cond noswitch --out results/planner_v2/noswitch --fig
python tools/planner_v2_calib.py                                                     # offline table A1.7
```

## Amendment 1: the test redesigned (written after the pilot, pilot seeds only, before any confirmatory seed)

**When and who.** Written after the three pilot rounds above, which used pilot seeds 8000–8004, 8010–8014 and 8020–8024 only. No confirmatory seed (8100 and above) had run when this was committed. The change was decided by the parent session, which owns this project's pass rules (delegated by the owner), after reading the pilot.

**What the pilot showed.**
- The old rule (`curve_compare.py`, matched safety, 2 s, both axes, every point) cannot pass here, even with perfect information. On the pilot, the oracle failed gate 1 in all three crowds, and so did the three nearby variants (section "Passability").
- Two things block it: the control's fastest dial sits 0.11–2.43 s above the time floor, and the oracle's curve collapses to one point on the gap axis.
- Yet the per-point picture is large: in T5 the oracle ran 21.5 s with 20% collision crowds where the control, interpolated to the same time, has about 55%; in G2, 0% at 21.9 s against about 60% (`results/planner_v2/pilot_outer_points.csv`).
- A rule that cannot pass with perfect forecasts measures nothing. **The old rule is withdrawn.** Changing it now is legitimate because no confirmatory seed has run.

### A1.1 Primary statistic: collision-crowd rate at matched time

Per crowd, arm A against the fixed-band control C, both inside planner v2 with the same five λ (0.1, 0.25, 0.5, 1, 2).
- **Points:** for each λ, (mean capped time, share of crowds with a moving collision) over the seeds.
- **Control curve:** C's points sorted by time and joined by straight lines (no Pareto step; tied times averaged).
- **D:** for every point of A whose mean time lies inside C's time range, d = C's interpolated collision rate at that time − A's collision rate. D = the mean of d over those points.
  - Points of A outside C's time range are dropped and counted in the table. If none remain, the comparison is "not comparable" in that crowd.
  - **Positive D = fewer collision crowds than the control at the same speed.**
- **Uncertainty:** paired-seed bootstrap, 2,000 draws. Each draw resamples the seeds and recomputes both curves and D. 95% percentile interval. A draw in which no point of A is comparable counts as D = −∞ (against A); the count is reported.
- **Pass for a crowd:** the lower bound is above 0. No extra margin.
- **Holm:** the test family is T5 and G2, per arm. Holm–Bonferroni on the one-sided bootstrap p (share of draws with D ≤ 0) at a family level of 0.025, the one-sided level of a 95% interval: the smaller p must be ≤ 0.0125, the larger ≤ 0.025. A crowd passes when its lower bound is above 0 and it survives Holm.
- Implementation: `tools/planner_v2_amend.py` (reads the result rows through `tools/curve_compare.load`, unchanged).

### A1.2 Secondary (reported with intervals, no verdict)
- **D_gap:** the same construction on mean closest gap (A − C at matched time; positive = more clearance).
- **T_mc:** time at matched collision rate, where the curve allows it. C's points are sorted by collision rate and joined; T_mc is C's time at A's rate minus A's time, over A's points inside C's rate range (positive = faster at the same collision rate).
- Goal-reached rate per point.
- The earlier secondary: the closest-time (λ_A, λ_C) pair within 1 s, paired bootstrap of the collision-rate and gap differences (LightGBM frozen against control).

### A1.3 Crowds and seeds
- **Test family: T5 crossing and G2 dense crossing.**
- **G1 open plaza** runs and is reported, but it is outside the family. This exclusion was decided from pilot data: every arm had 0% collision crowds at every chosen λ in G1, so this statistic cannot separate anything there.
- **Seeds: each confirmatory block extended to 40:** 8100–8139 (T5), 8200–8239 (G1), 8300–8339 (G2). Re-checked: none appear in any file under `results/closed/` (main checkout and this worktree).
- The old baselines run on the same 40 seeds per crowd for context (no verdict).

### A1.4 Arms (all inside planner v2, the same λ list)
1. **Control `risk_cvband`:** the fixed band (unchanged).
2. **Adaptive band `risk_cvband_adapt`:** the same band with the online conformal offset of T5. Batch rule: every 2 s, d ← d + 0.05 (batch miss rate − 0.2), scored as in T5 on the raw 5–95% box against observed (filtered) positions; d starts at 0 each episode. The whole quantile grid is widened by d: levels below 0.5 move down by d, levels above 0.5 up by d, the median stays. A non-learned forecast that adapts.
3. **LightGBM frozen `risk_lgbm`:** as piloted.
4. **LightGBM with scene rows `risk_lgbm_split`:** the frozen model averaged per axis with a LightGBM scene model (model defaults: 300 trees, 1 thread). The scene model is refitted every 2 s on this episode's ≤ 250 most recent completed rows, labelled from observed positions; the frozen model runs alone below 20 rows.
   - This is the `tabpfn_split` construction with LightGBM in both places. It was chosen over `lgbm_live`'s mixed context (`context.select`) so that it matches the TabPFN arm it will later be compared with.
   - Cost: 64 s per episode on an idle CPU (5 s per refit), against 17 s for the frozen arm. Tolerable, so it is in.
5. **Oracle `risk_oracle`:** as piloted.
- **Prepared, not run:** `risk_tabpfn` (frozen TabPFN-3.5-Fast, 1 estimator, on `context.frozen(bank, 2000)`) and `risk_tabpfn_split` (the same plus a TabPFN scene model, as `tabpfn_split`). One smoke episode of the frozen arm ran on this CPU with local weights (A1.8).

### A1.5 Gates and the sentences each outcome allows (planner v2, simulated crowds)
1. **Oracle against control** (sanity).
   - Passes in T5 and G2: "Inside a planner that uses the range's shape, perfect forecasts buy safety at the same speed."
   - Fails in either: "The planner is not using the forecast there." We stop and do not read the other arms as evidence in that crowd.
2. **LightGBM frozen against control.**
   - **Predicted before the run: a tie.** The offline check found equal pinball loss on unseen erratic rows (table A1.7).
   - A tie (no pass in T5 or G2): "A frozen learned forecast does not beat a fixed band when behaviour is new."
   - A pass: "A frozen learned forecast beat a fixed band at the same speed in <crowds>," against the offline prediction.
3. **Adaptive band, and LightGBM with scene rows, against control:** whether adapting to the scene, learned or not, turns into safety.
   - Pass: "Adapting the forecast to the scene (<arm>) bought safety at the same speed in <crowds>."
   - No pass: "Adapting the forecast to the scene (<arm>) did not turn into safety at the same speed."
   - This is the comparison the TabPFN arm will later join.
- Every arm is reported in every crowd, G1 included. A pass says nothing about TabPFN, and nothing about the old baselines (context only).

### A1.6 Second condition (secondary): behaviour the bank has seen
- The same five arms and λ list in T5 and G2, **without the regime switch**, with a bank that **keeps every regime** (no `--bank-exclude-regime`). Seeds start calm, hurried or erratic in turn (by seed), and the bank contains that regime.
- **20 fresh seeds each: 8400–8419 (T5), 8500–8519 (G2).** None appear in `results/closed/`.
- LightGBM is refitted on the full bank (668,816 rows) and cached; the band uses every bank row.
- Purpose: to see whether a learned forecast helps planning when it is actually better than a band. Same statistic, intervals and Holm rule, reported as a secondary condition (no gate).
- Not piloted: the λ list is carried over from the switch condition. No old baselines run here.

### A1.7 Offline table: which arms can differ at all?

`tools/planner_v2_calib.py`, `results/planner_v2/offline_table.csv`. Bank `data/crowd_cross_t2_h123`; the band and the frozen LightGBM are fitted on 47 non-erratic training episodes (264,799 rows). (i) In-distribution: every row of 15 held-out non-erratic episodes. (ii) Post-switch erratic: rows after the switch in the 17 episodes that switch into erratic, which no model saw. The adaptive band and the scene model are emulated causally per episode in 2 s refreshes. Labels are truth here; the loop's offset and scene model use observed positions.

Pinball loss (mean over the 11 levels and both axes; lower is better) / 90% interval score (5–95%, mean of both axes; lower is better):

| Rows | h | Fixed band | Adaptive band | LightGBM frozen | LightGBM + scene rows |
|---|---|---|---|---|---|
| in-distribution | 1 s | 0.0688 / 1.21 | 0.0689 / 1.20 | **0.0533 / 0.90** | 0.0608 / 1.06 |
| in-distribution | 2 s | 0.1375 / 2.42 | 0.1375 / 2.41 | **0.1063 / 1.79** | 0.1209 / 2.23 |
| in-distribution | 3 s | 0.2093 / 3.62 | 0.2092 / 3.62 | **0.1673 / 2.76** | 0.1899 / 3.58 |
| post-switch erratic | 1 s | 0.1426 / 3.17 | 0.1409 / 3.00 | 0.1423 / 3.26 | **0.1369 / 2.76** |
| post-switch erratic | 2 s | 0.3027 / 6.56 | 0.2997 / **6.36** | 0.3068 / 7.26 | **0.2931** / 6.87 |
| post-switch erratic | 3 s | 0.4757 / 10.21 | 0.4722 / **10.00** | 0.4855 / 11.54 | **0.4592** / 11.27 |

**What it says in advance:**
- **After the switch (the test family's condition), the four sources are within about 4% on pinball loss.** LightGBM frozen is no better than the band (0.307 against 0.303 at +2 s) and has a worse interval score (7.26 against 6.56). Scene rows help LightGBM a little on pinball loss; the offset helps the band a little on interval score. Large differences in the loop are not expected from any of them.
- **On behaviour the bank has seen, LightGBM frozen is clearly better:** about 23% lower pinball loss at +2 s (0.106 against 0.138) and a 26% lower interval score. This is why the second condition (A1.6) exists. Averaging in a scene model costs some of that edge (0.121).
- The adaptive band equals the band in-distribution (the offset stays near 0).

### A1.8 TabPFN smoke (prepared arm, not part of the set)

- `run_closed.py --planners risk_tabpfn --risk-lambda 1 --seeds 8099` (T5 config, smoke seed outside every block, idle CPU, `--tabpfn-fast 1 --tabpfn-est 1`, `fit_mode="fit_with_cache"`, `TABPFN_DISABLE_TELEMETRY=1`, the hosted-API token unset in that shell).
- The TabPFN-3.5-Fast weights were already on disk (`%APPDATA%\tabpfn\tabpfn-v3.5-fast-20260909.safetensors`). The library only downloads, and only asks for a licence acceptance, when the file is missing (`tabpfn/model_loading.py`), so no download, login or licence step happened. No hosted-API call.
- **Timing:** fit on 2,000 frozen-context rows 12.6 s; **38 s per episode**, 411 ms per plan (72 query rows, 11 quantile levels); 28.2 s to goal, 2 moving-collision steps (one episode, no meaning).
- 411 ms per plan is above the 0.4 s replan period. The simulation runs in virtual time, so this does not change behaviour here, but a deployment on this CPU would be too slow (as `RESULTS.md` found for the old planner).
- The split arm (`risk_tabpfn_split`) also refits a TabPFN scene model every 2 s; it was not smoke-tested. A full TabPFN set (2 arms × 5 λ × 3 crowds × 40 seeds) would take about 600 episodes × 40–80 s of CPU, roughly 1–2 hours on 15 processes if TabPFN's own threads are capped; not run here.

### A1.8b Dry run before launch (bug check only, pilot seeds)
- The two new arms ran on the three pilot blocks at the five λ (`*pv2oa-*`), and every v2 arm ran one no-switch smoke episode on seed 8099 in the T5 and G2 configs (`*pv2-smoke-ns-*`). No crash.
- `tools/planner_v2_amend.py --cond pilot` produced all four comparisons, the Holm column, the secondary and the figures (`results/planner_v2/amend_pilot_D.csv`; pilot figures not kept).
- The scene model was active: 10.8 refits per episode on 237 rows on average (`scene_refits`, `scene_rows_mean`, now in every result row), and `risk_lgbm_split` differs from `risk_lgbm` on 83% of (seed, λ) pairs. The adaptive band's offset updated in every crowd (at least 1,712 scored rows per episode).
- Runtime (14 processes): adaptive band 15.5 s, LightGBM with scene rows 78.6 s per episode.
- Nothing was changed by the dry run except logging. Pilot numbers carry no weight.

### A1.9 Deviations from the parent session's brief

- **Holm level.** The brief says "lower bound above 0" and "Holm over the two crowds". Combined here as: lower bound above 0, and the one-sided p survives Holm at 0.025 (A1.1).
- **Empty bootstrap draws** count against the arm (D = −∞), as `curve_compare.py` does; the brief did not say.
- **Control curve** joined in time order without a Pareto step, as the brief describes; tied times are averaged.
- **LightGBM with scene rows** follows `tabpfn_split` (frozen model averaged with a scene model on ≤ 250 recent rows), not `lgbm_live`'s mixed context (A1.4).
- **The adaptive band's offset** widens the whole quantile grid by d around the median (A1.4); the brief named the offset but not how it applies to a grid.
- **Second condition:** not piloted (λ carried over), no old baselines, and seeds start in each regime in turn (including erratic, which the bank now contains).
- **Offline table:** truth labels and causal 2 s refreshes; one bank only (the crossing bank, used by T5 and G2). G1's bank is not in the table, since G1 is outside the family.
- **TabPFN:** wired and smoke-tested (frozen arm only); the set is not run.


## Results, Amendment 1 (confirmatory; analysed by the amended rule)

**Order of events.** Amendment 1 committed at e0a7402; the pre-launch dry run and its doc note at 6fa95b6 (2026-11-23 18:24:10 +0100). The confirmatory and no-switch runs launched from 6fa95b6: the first run ids are `20261123-182420-pv2c-t5-risk-l0.1-a` and `20261123-182420-pv2n-t5-risk-l0.1-a` (laptop clock, Berlin time), 10 s after that commit. The results were committed at d5457be (21:10:36 +0100). The per-episode result CSVs (`results/closed/*pv2*`, without `robotfeat_*`) are committed with this section.

**Run.**
- **Switch condition:** seeds 8100–8139 (T5), 8200–8239 (G1), 8300–8339 (G2), 40 paired seeds per crowd. Five v2 arms × five λ, plus the 12 old baseline arms. Every seed switches into erratic at 5 s; the banks exclude erratic.
- **No-switch condition (secondary):** seeds 8400–8419 (T5), 8500–8519 (G2); the five v2 arms × five λ; banks keep every regime.
- 5,440 episodes, all finished; no crash; all on this one CPU (17 processes; 2 h 44 min wall for the switch set, run alongside the no-switch set).
- **Runtime per episode under that load:** control 9.3 s, adaptive band 22.1 s, LightGBM frozen 17.9 s, LightGBM with scene rows 119.3 s (1.9 s per plan; 10.7 scene refits per episode on 237 rows), oracle 8.9 s.
- **Files:** `results/planner_v2/confirm_D.csv`, `confirm_points.csv`, `confirm_baselines.csv`, `noswitch_D.csv`, `noswitch_points.csv`; analysis text `confirm_amend.txt`, `noswitch_amend.txt`; script `tools/planner_v2_amend.py`; figures `media/fig_planner_v2_switch_{t5,g1,g2}.png`, `media/fig_planner_v2_noswitch_{t5,g2}.png`.

### Switch condition: points

**T5** (mean time_capped s / moving-collision crowds / mean min_gap m / reached):

| Arm | λ 0.1 | λ 0.25 | λ 0.5 | λ 1 | λ 2 |
|---|---|---|---|---|---|
| fixed band (control) | 18.9 / 50% / -0.02 / 100% | 20.0 / 38% / +0.00 / 100% | 22.1 / 38% / +0.06 / 100% | 26.0 / 25% / +0.14 / 100% | 30.0 / 20% / +0.21 / 95% |
| adaptive band | 19.0 / 52% / -0.03 / 100% | 20.0 / 40% / -0.01 / 100% | 22.0 / 40% / +0.07 / 100% | 26.3 / 20% / +0.15 / 100% | 31.2 / 22% / +0.28 / 85% |
| LightGBM frozen | 19.3 / 62% / -0.03 / 100% | 20.2 / 38% / +0.01 / 100% | 22.3 / 28% / +0.05 / 100% | 25.7 / 20% / +0.18 / 100% | 29.7 / 25% / +0.21 / 95% |
| LightGBM + scene rows | 19.1 / 55% / -0.03 / 100% | 20.4 / 48% / -0.01 / 100% | 22.5 / 22% / +0.09 / 100% | 25.5 / 15% / +0.23 / 100% | 28.6 / 12% / +0.30 / 92% |
| oracle | 19.4 / 28% / +0.04 / 100% | 19.9 / 12% / +0.12 / 100% | 20.4 / 2% / +0.18 / 100% | 20.9 / 8% / +0.19 / 100% | 21.0 / 8% / +0.19 / 100% |

**G1** (mean time_capped s / moving-collision crowds / mean min_gap m / reached):

| Arm | λ 0.1 | λ 0.25 | λ 0.5 | λ 1 | λ 2 |
|---|---|---|---|---|---|
| fixed band (control) | 18.2 / 18% / +0.14 / 100% | 18.2 / 18% / +0.15 / 100% | 19.1 / 2% / +0.22 / 100% | 22.8 / 8% / +0.39 / 98% | 27.6 / 5% / +0.58 / 95% |
| adaptive band | 18.2 / 18% / +0.14 / 100% | 18.3 / 18% / +0.15 / 100% | 19.1 / 2% / +0.23 / 100% | 22.9 / 5% / +0.39 / 100% | 27.9 / 8% / +0.56 / 95% |
| LightGBM frozen | 18.2 / 18% / +0.14 / 100% | 18.4 / 5% / +0.20 / 100% | 19.8 / 5% / +0.30 / 100% | 23.3 / 0% / +0.41 / 100% | 27.4 / 5% / +0.47 / 100% |
| LightGBM + scene rows | 18.2 / 18% / +0.13 / 100% | 18.6 / 5% / +0.21 / 100% | 19.8 / 2% / +0.31 / 100% | 23.2 / 2% / +0.41 / 100% | 25.9 / 8% / +0.53 / 100% |
| oracle | 18.1 / 8% / +0.16 / 100% | 18.4 / 0% / +0.23 / 100% | 18.6 / 0% / +0.27 / 100% | 18.7 / 0% / +0.27 / 100% | 18.7 / 0% / +0.27 / 100% |

**G2** (mean time_capped s / moving-collision crowds / mean min_gap m / reached):

| Arm | λ 0.1 | λ 0.25 | λ 0.5 | λ 1 | λ 2 |
|---|---|---|---|---|---|
| fixed band (control) | 20.7 / 98% / -0.26 / 100% | 22.6 / 78% / -0.19 / 100% | 25.4 / 50% / -0.04 / 100% | 29.3 / 48% / +0.05 / 100% | 35.3 / 50% / +0.05 / 72% |
| adaptive band | 20.8 / 95% / -0.27 / 100% | 22.4 / 80% / -0.20 / 100% | 25.6 / 57% / -0.07 / 100% | 30.3 / 40% / +0.06 / 98% | 36.0 / 45% / +0.09 / 57% |
| LightGBM frozen | 21.0 / 98% / -0.26 / 100% | 22.2 / 80% / -0.15 / 100% | 25.5 / 57% / -0.09 / 100% | 29.4 / 38% / +0.01 / 95% | 34.5 / 25% / +0.15 / 72% |
| LightGBM + scene rows | 20.7 / 95% / -0.24 / 100% | 22.2 / 78% / -0.13 / 100% | 25.4 / 48% / +0.01 / 100% | 29.6 / 50% / -0.01 / 95% | 33.3 / 35% / +0.07 / 75% |
| oracle | 20.9 / 55% / -0.03 / 100% | 22.2 / 48% / -0.03 / 100% | 23.4 / 25% / +0.04 / 100% | 24.5 / 20% / +0.08 / 100% | 25.0 / 18% / +0.08 / 100% |

### Switch condition: D, collision crowds at matched time (family T5 and G2; Holm at 0.025 one-sided)

| Crowd | Arm | Points used (dropped) | D [95%] | p | Holm | PASS | D_gap [95%] | T_mc s [95%] |
|---|---|---|---|---|---|---|---|---|
| T5 | adaptive band | 4 (1) | -0.008 [-0.046, +0.032] | 0.619 | no | no | -0.001 [-0.019, +0.017] | -0.09 [-3.50, +1.45] |
| T5 | LightGBM frozen | 5 (0) | -0.012 [-0.087, +0.074] | 0.555 | no | no | +0.001 [-0.037, +0.043] | +1.04 [-3.55, +4.41] |
| T5 | LightGBM + scene rows | 5 (0) | +0.036 [-0.027, +0.110] | 0.147 | no | no | +0.039 [+0.002, +0.080] | +2.25 [-1.71, +5.97] |
| T5 | oracle | 5 (0) | +0.278 [+0.186, +0.389] | 0.000 | yes | **yes** | +0.128 [+0.092, +0.172] | +5.64 [+0.56, +10.95] |
| G1 (outside family) | adaptive band | 4 (1) | +0.006 [-0.014, +0.025] | 0.334 | no | no | +0.004 [-0.008, +0.014] | -0.06 [-2.86, +1.72] |
| G1 (outside family) | LightGBM frozen | 5 (0) | +0.029 [-0.022, +0.090] | 0.120 | no | no | -0.003 [-0.025, +0.044] | +4.35 [-2.82, +3.91] |
| G1 (outside family) | LightGBM + scene rows | 5 (0) | +0.019 [-0.039, +0.072] | 0.276 | no | no | +0.020 [-0.011, +0.051] | +0.20 [-2.66, +4.08] |
| G1 (outside family) | oracle | 4 (1) | +0.108 [+0.032, +0.211] | 0.000 | no | no | +0.082 [+0.045, +0.120] | +4.77 [+0.14, +9.70] |
| G2 | adaptive band | 4 (1) | +0.002 [-0.045, +0.048] | 0.506 | no | no | -0.011 [-0.035, +0.013] | +0.89 [-2.77, +2.78] |
| G2 | LightGBM frozen | 5 (0) | +0.052 [-0.051, +0.133] | 0.179 | no | no | +0.010 [-0.043, +0.057] | +0.87 [-1.31, +3.79] |
| G2 | LightGBM + scene rows | 4 (1) | +0.045 [-0.037, +0.124] | 0.150 | no | no | +0.022 [-0.022, +0.072] | +1.30 [-1.79, +3.61] |
| G2 | oracle | 5 (0) | +0.387 [+0.249, +0.517] | 0.000 | yes | **yes** | +0.176 [+0.097, +0.240] | +7.59 [+2.56, +13.90] |

D and T_mc are against the control, in collision-crowd share (0.278 = 27.8 points) and seconds. "Points used" counts A's λ points inside the control's time range.

**Old baselines on the same seeds (context, no verdict):**

| Crowd | Baseline points (time s / collision crowds / gap m) |
|---|---|
| T5 | cv:0.2 22.3 / 32% / +0.02 · cv:0.4 23.9 / 15% / +0.15 · cv:0.6 28.2 / 12% / +0.20 · cv:0.8 28.8 / 12% / +0.22 · reactive:0.2 23.1 / 32% / -0.04 · reactive:0.4 25.0 / 28% / +0.04 · reactive:0.6 27.8 / 15% / +0.11 · reactive:0.8 31.2 / 18% / +0.09 · stop_go:- 32.3 / 2% / -0.14 · vo:0.5 19.9 / 45% / +0.00 · vo:1 21.4 / 40% / +0.02 · vo:2 22.6 / 32% / +0.03 |
| G1 | cv:0.2 20.4 / 5% / +0.28 · cv:0.4 21.6 / 0% / +0.36 · cv:0.6 23.7 / 0% / +0.43 · cv:0.8 25.6 / 0% / +0.49 · reactive:0.2 20.4 / 2% / +0.29 · reactive:0.4 21.6 / 0% / +0.34 · reactive:0.6 23.7 / 0% / +0.38 · reactive:0.8 26.2 / 0% / +0.40 · stop_go:- 29.5 / 0% / +0.22 · vo:0.5 18.8 / 8% / +0.19 · vo:1 19.7 / 8% / +0.25 · vo:2 20.8 / 15% / +0.22 |
| G2 | cv:0.2 25.5 / 75% / -0.30 · cv:0.4 27.0 / 48% / -0.10 · cv:0.6 30.2 / 52% / -0.09 · cv:0.8 32.7 / 45% / +0.02 · reactive:0.2 25.6 / 72% / -0.31 · reactive:0.4 29.2 / 65% / -0.23 · reactive:0.6 32.6 / 57% / -0.19 · reactive:0.8 35.7 / 48% / -0.15 · stop_go:- 38.0 / 12% / -0.44 · vo:0.5 21.8 / 82% / -0.23 · vo:1 23.7 / 75% / -0.19 · vo:2 25.9 / 60% / -0.10 |

### Verdicts (switch condition, by the rule fixed in A1.5)

1. **Gate 1 passes in T5 and G2.** Oracle against control: D = +0.278 [+0.186, +0.389] in T5 and +0.387 [+0.249, +0.517] in G2; both survive Holm. **"Inside a planner that uses the range's shape, perfect forecasts buy safety at the same speed."** It also has more clearance at matched time (D_gap +0.13 m and +0.18 m, intervals above 0). In G1, outside the family, D = +0.108 [+0.032, +0.211].
2. **Gate 2: no pass, as predicted offline.** LightGBM frozen against control: D = −0.012 [−0.087, +0.074] in T5 and +0.052 [−0.051, +0.133] in G2. **"A frozen learned forecast does not beat a fixed band when behaviour is new."** This is a failure to pass, not a proof of equality: the intervals still allow up to 7 (T5) and 13 (G2) points fewer collision crowds.
3. **The two adaptive forecasts did not pass:**
   - adaptive band (this offset rule): D = −0.008 [−0.046, +0.032] (T5), +0.002 [−0.045, +0.048] (G2); the intervals allow up to 3 and 5 points;
   - LightGBM with scene rows: D = +0.036 [−0.027, +0.110] (T5), +0.045 [−0.037, +0.124] (G2); the intervals allow up to 11 and 12 points.
   - **"Adapting the forecast to the scene, with this offset rule or with LightGBM scene rows, did not turn into safety at the same speed."**
   - **How much the offset moved** (switch condition, true values; see "Logging bug" below): final d 0.11 m in T5 (episode mean 0.05 m, range 0.05–0.25 m) and 0.13 m in G2 (mean 0.06 m), with 43% of 5–95% boxes missed against the 20% target. The band's 5–95% box at +2 s is 1.6 m along and 2.0 m across, so the offset widened it by at most about 10–25%. In G1 d stayed at −0.02 m. This tests this slow batch rule, not adaptation in general.
- **Secondary, no verdict:** LightGBM with scene rows has slightly more clearance at matched time in T5 (D_gap +0.039 m [+0.002, +0.080]); nowhere else does a realistic arm's secondary interval exclude 0. The closest-time λ pair (LightGBM frozen against control) differs by 0 points in collision crowds in T5 and G1 (λ 0.25 and 0.1) and by +7.5 points [−10, +25] in G2 (λ 0.5).

### No-switch condition (secondary): behaviour the bank has seen

**T5** (mean time_capped s / moving-collision crowds / mean min_gap m / reached):

| Arm | λ 0.1 | λ 0.25 | λ 0.5 | λ 1 | λ 2 |
|---|---|---|---|---|---|
| fixed band (control) | 18.4 / 25% / +0.08 / 100% | 19.1 / 25% / +0.08 / 100% | 20.7 / 25% / +0.13 / 100% | 25.0 / 20% / +0.26 / 100% | 27.6 / 15% / +0.41 / 95% |
| adaptive band | 18.4 / 30% / +0.08 / 100% | 19.0 / 25% / +0.09 / 100% | 21.3 / 25% / +0.11 / 100% | 24.7 / 10% / +0.23 / 100% | 27.9 / 5% / +0.44 / 100% |
| LightGBM frozen | 18.4 / 25% / +0.09 / 100% | 19.2 / 30% / +0.10 / 100% | 21.0 / 35% / +0.05 / 100% | 25.1 / 15% / +0.24 / 100% | 27.4 / 5% / +0.35 / 95% |
| LightGBM + scene rows | 18.4 / 25% / +0.09 / 100% | 19.5 / 30% / +0.12 / 100% | 21.1 / 20% / +0.18 / 100% | 24.4 / 0% / +0.26 / 100% | 26.9 / 5% / +0.31 / 100% |
| oracle | 18.4 / 25% / +0.11 / 100% | 18.8 / 0% / +0.17 / 100% | 19.1 / 0% / +0.26 / 100% | 19.4 / 0% / +0.25 / 100% | 19.6 / 0% / +0.25 / 100% |

**G2** (mean time_capped s / moving-collision crowds / mean min_gap m / reached):

| Arm | λ 0.1 | λ 0.25 | λ 0.5 | λ 1 | λ 2 |
|---|---|---|---|---|---|
| fixed band (control) | 20.7 / 85% / -0.17 / 100% | 22.0 / 80% / -0.17 / 100% | 24.1 / 65% / -0.02 / 100% | 28.8 / 25% / +0.18 / 90% | 34.7 / 30% / +0.12 / 60% |
| adaptive band | 20.7 / 85% / -0.16 / 100% | 21.9 / 80% / -0.17 / 100% | 25.0 / 70% / -0.07 / 90% | 28.7 / 40% / +0.11 / 90% | 34.5 / 10% / +0.22 / 65% |
| LightGBM frozen | 20.8 / 85% / -0.19 / 100% | 22.7 / 80% / -0.15 / 100% | 25.2 / 60% / -0.05 / 95% | 28.4 / 20% / +0.16 / 95% | 32.6 / 25% / +0.16 / 70% |
| LightGBM + scene rows | 20.5 / 80% / -0.19 / 100% | 22.3 / 90% / -0.11 / 100% | 24.3 / 40% / -0.00 / 100% | 29.0 / 35% / +0.15 / 95% | 32.8 / 25% / +0.13 / 75% |
| oracle | 20.5 / 55% / -0.04 / 100% | 21.2 / 30% / +0.05 / 100% | 21.8 / 0% / +0.15 / 100% | 22.9 / 20% / +0.12 / 100% | 22.6 / 15% / +0.12 / 100% |

| Crowd | Arm | Points used (dropped) | D [95%] | p | Holm | PASS | D_gap [95%] | T_mc s [95%] |
|---|---|---|---|---|---|---|---|---|
| T5 | adaptive band | 4 (1) | +0.012 [-0.050, +0.083] | 0.315 | no | no | -0.012 [-0.042, +0.005] | -0.76 [-1.86, +3.42] |
| T5 | LightGBM frozen | 5 (0) | +0.000 [-0.106, +0.091] | 0.549 | no | no | -0.026 [-0.080, +0.027] | +1.76 [-2.95, +4.02] |
| T5 | LightGBM + scene rows | 5 (0) | +0.063 [-0.020, +0.169] | 0.079 | no | no | +0.007 [-0.037, +0.061] | +2.43 [-1.52, +4.66] |
| T5 | oracle | 4 (1) | +0.250 [+0.088, +0.386] | 0.000 | yes | **yes** | +0.148 [+0.065, +0.201] | +1.02 [-0.05, +9.13] |
| G2 | adaptive band | 5 (0) | -0.016 [-0.101, +0.029] | 0.793 | no | no | -0.013 [-0.058, +0.022] | +0.32 [-1.92, +1.60] |
| G2 | LightGBM frozen | 5 (0) | +0.001 [-0.070, +0.085] | 0.501 | no | no | -0.024 [-0.072, +0.025] | -1.09 [-2.11, +2.63] |
| G2 | LightGBM + scene rows | 4 (1) | +0.010 [-0.098, +0.117] | 0.406 | no | no | +0.002 [-0.063, +0.058] | +2.25 [-1.48, +5.29] |
| G2 | oracle | 4 (1) | +0.617 [+0.450, +0.745] | 0.000 | yes | **yes** | +0.251 [+0.150, +0.338] | +10.03 [+2.85, +13.18] |

**Reading (secondary condition):**
- The oracle again buys safety at the same speed: D = +0.250 [+0.088, +0.386] (T5), +0.617 [+0.450, +0.745] (G2).
- **LightGBM frozen does not pass either:** D = +0.000 [−0.106, +0.091] (T5) and +0.001 [−0.070, +0.085] (G2); the intervals allow up to 9 points.
- What this does and does not show: offline, a LightGBM trained on a training split forecasts held-out calm and hurried rows 23% better than the band (pinball loss at +2 s, table A1.7). The loop used the full-bank model (668,816 rows, confirmed loaded in every `pv2n` LightGBM process), a third of its seeds start erratic, and the risk arms log no in-loop forecast scores. So the loop forecast was very likely better than the band here, but by how much was not measured in the loop.
- The adaptive band and LightGBM with scene rows did not pass either (intervals up to 8 and 17 points).

### What this says, and its limits
- **The planner uses information:** with perfect forecasts it has fewer collision crowds than the band at the same speed in both test crowds and both conditions: 28 and 39 points with the switch (T5, G2), 25 and 62 points without it. The withdrawn rule could not see this; the amended one can.
- **The realistic forecasts we tested sit near the band, not near the oracle.** Their D are all within ±0.07, with intervals covering 0 (upper ends up to +0.17). Offline, after the switch, they are within about 4% of the band on pinball loss. The gap between any of them and perfect information is far larger than the gap between them.
- **Even a clearly better forecast (no-switch, 23% lower pinball loss) did not show up as safety here.** Possible reasons, not tested: the planner reads per-axis quantiles as independent and sums person-step overlaps, so sharper ranges change few choices; the 95% intervals of D span roughly ±0.04 to ±0.1 around each estimate at 20–40 seeds, which may be wider than what a 20% better range buys.
- **Caveats:**
  - Simulated crowds only; open-loop oracle (the twin holds the current command); one CPU.
  - At λ 2 the robot often fails to reach the goal in G2 (control 72% reached), so those points measure time-outs.
  - The adaptive band's offset moves slowly (final d 0.11–0.13 m after the switch, 43% misses against a 20% target), so this arm stays close to the band.
  - **Logging bug (found while writing this, outcome columns unaffected):** `run_closed.py`'s `offset_stats()` returned its ten keys in a different order with the offset on than off, and result rows are appended to the CSV by position. In files where a non-offset arm wrote the header (all `pv2c`/`pv2n` group-a files), the adaptive arm's ten offset columns are shuffled: its real final d sits under `offset_miss`, its episode mean under `offset_eta`, its update count under `offset_miss_after_switch` and its miss rate under `offset_rule`. The block keeps its length and position, so time, collisions, gap, reached and λ are correct. The key order is fixed for future runs; the numbers above are read from the shifted columns. Earlier project runs that mixed offset and non-offset planners in one process could carry the same shuffle; T5's learned arms all carried the offset, so they were consistent.
  - For T_mc the bootstrap's set of comparable points varies from draw to draw, so a point estimate can sit outside its percentile interval (LightGBM frozen, G1); T_mc is secondary.
  - G1 was excluded from the family on pilot data (0% collisions for every arm). On the 40 confirmatory seeds the control does have some collision crowds there (2–18%).
- **TabPFN:** not run (A1.8). This result says nothing about it. The TabPFN arms are wired for the same test; the question they would answer is whether a forecast that adapts better than these changes the matched-time collision rate at all, given that LightGBM's better in-distribution forecast did not.
- **Wording** (`docs/STORY.md` section 2 style). Say: "With perfect forecasts, the new planner has 28–39 points fewer collision crowds at the same speed after behaviour changes. None of the learned or adaptive forecasts we tested passed against a fixed band; the intervals still allow gains of up to about 13 points." Never say: "LightGBM is useless", "forecasting does not matter", "no effect", or anything about TabPFN.

## Amendment 2: TabPFN arms on a rented GPU (written before any TabPFN confirmatory episode exists)

**When and why.** Written after Amendment 1's results, at the parent session's request. No `risk_tabpfn` or `risk_tabpfn_split` episode exists on any confirmatory seed (the only TabPFN episode in planner v2 is the smoke on seed 8099, A1.8). The owner asked that heavy compute leave the laptop, so these arms run on one rented GPU pod (RunPod, one RTX 4090-class GPU, about 12 vCPU), in a session of at most 60 minutes including setup. Because the session is time-boxed, the run order and the reporting rule for an early stop are fixed here, before any result exists.

**What stays as in Amendment 1.**
- **Arms:** `risk_tabpfn` (frozen TabPFN on `context.frozen(bank, 2000)`, natural move frequency, fitted once per process) and `risk_tabpfn_split` (the same frozen model averaged per axis with a TabPFN scene model refitted every 2 s on ≤ 250 recent completed rows, observed labels; frozen alone below 20 rows). The planner is unchanged: sum form, containing square, steps 0.5–3 s, margin 0.1 m, the same 11 quantile levels.
- **Seeds:** the same confirmatory blocks, 8100–8139 (T5) and 8300–8339 (G2). G1 and the no-switch condition are not run (time).
- **λ list:** 0.1, 0.25, 0.5, 1, 2.
- **Statistic:** D against the same control (`risk_cvband`) rows already stored from the laptop run (A1.1), with the same 2,000-draw paired-seed bootstrap.
- **Holm:** family T5 and G2, per arm, one-sided p at 0.025. A pass needs the lower bound above 0 and survival under Holm.
- Implementation: `tools/planner_v2_amend.py --cond switch --gpu [--control pod]`.

**Device and model.**
- TabPFN-3.5-Fast, 1 estimator, `fit_mode="fit_with_cache"`, `tabpfn==10.2.0`, CUDA.
- Local weights `tabpfn-v3.5-fast-20260909.safetensors` (334 MB) copied from this laptop into `$TABPFN_MODEL_CACHE_DIR`. No download, no login, no licence step, no hosted API (the script unsets the API token variables).
- Up to N worker processes share the GPU (default 6), each with vCPU / N torch threads.

**Are laptop control rows and pod TabPFN rows comparable?**
- The simulator runs in virtual time and is seeded per seed. Observation noise is seeded per (seed, agent). Planning time never enters the simulation, so a slow or fast device changes wall time, not behaviour.
- **Verified on the laptop:**
  - two stored control episodes (T5, λ 0.5, seeds 8100 and 8101) rerun with identical time, collision steps, closest gap and path length;
  - this includes running the control arm alone, where the stored rows came from a process running four arms, so arms in one process do not affect each other;
  - the pilot oracle rerun (G2, five seeds) was also identical.
- **Not verified:** that the pod (Linux, native x86, possibly a different numpy build) reproduces the laptop's control rows bit for bit. Small floating-point differences could grow in the crowd simulation.
- **So the pod checks parity first.** It reruns `risk_cvband`, T5, λ 0.5, seeds 8100–8104, and compares with the stored rows.
  - **Identical:** D uses the laptop control rows.
  - **Any difference:** the pod reruns the control arm for T5 and G2 (five λ, 40 seeds; cheap, no TabPFN) before any TabPFN block, and D uses the pod control rows (`--control pod`). The parity outcome is reported either way (`results/planner_v2/pod_parity.txt`).
- TabPFN's own numbers differ between CPU and GPU (`docs/DEPLOYMENT.md`). No CPU TabPFN rows exist in planner v2, so nothing is mixed across devices within an arm.

**Priority order (fixed).** A block is (arm, crowd, λ) over that crowd's 40 seeds, run as four chunks of 10 seeds. Workers take chunks in this order:
0. Smoke (seed 8099, both arms; speed only, not used) and the parity check above.
1. `risk_tabpfn_split`: T5 λ 0.5, G2 λ 0.5, T5 λ 1, G2 λ 1, T5 λ 0.25, G2 λ 0.25, T5 λ 2, G2 λ 2, T5 λ 0.1, G2 λ 0.1.
2. `risk_tabpfn` (frozen): the same order.
- **Why this order:**
  - the scene-reading arm is the project's main TabPFN design (`tabpfn_split` was T5's primary planner), and it is the arm that joins the "adapting to the scene" comparison;
  - alternating crowds gives both family crowds usable curves as early as possible;
  - the middle λ come first because they most often fall inside the control's time range, which the matched-time rule needs.
- **Stopping:** no new chunk starts after the budget (default 40 minutes of the 60); running chunks finish. A rerun of the same command resumes, and partial chunk files are moved aside.

**Reporting rule if the hour ends early.**
- Only complete 40-seed blocks count. A partial block is listed, never analysed.
- A (crowd, arm) pair is analysed only if at least 3 of its 5 λ blocks are complete. Otherwise it is reported as "not run" in that crowd.
- In Holm, a family crowd that is "not run" counts as p = 1. So a missing crowd can only make a pass harder.
- D uses whichever complete λ points of the arm lie inside the control's time range, as in A1.1.
- The blocks that ran, the ones that did not, the device, N and the seconds per episode are reported (`results/planner_v2/pod_blocks.csv`).

**The sentences each outcome allows** (simulated crowds, planner v2, GPU device disclosed):
- `risk_tabpfn_split` passes in T5 and G2, or in one of them: "Inside a planner that uses the range's shape, TabPFN reading the scene's recent rows bought safety at the same speed over a fixed band in <crowds>." Add, always: "LightGBM with scene rows did not pass on the same seeds; the two were not tested against each other."
- `risk_tabpfn_split` does not pass: "TabPFN reading the scene's recent rows did not turn into safety at the same speed either."
- `risk_tabpfn` passes: "A frozen TabPFN forecast beat a fixed band at the same speed in <crowds>," against the offline prediction for frozen learned forecasts. No pass: "A frozen TabPFN forecast does not beat a fixed band when behaviour is new."
- A pair reported as "not run" carries no sentence.
- In every case: GPU device, laptop or pod control rows (parity outcome), and 40 seeds per complete block.

**Speed estimate (unverified; the smoke measures it in the first two minutes).**
- **Basis:**
  - laptop CPU smoke: 38 s per episode at 411 ms per plan;
  - an NVIDIA L4 earlier in this project: 71 ms per replan against 452 ms on the laptop CPU (`docs/DEPLOYMENT.md`);
  - the non-TabPFN part of an episode (features, simulation, planner) took about 5–9 s on the laptop's emulated x64 Python; on a native x86 pod it should be a few seconds.
- **Per process:** about 6–10 s per episode for the frozen arm and 12–25 s for the scene arm, plus about 10–20 s per chunk to load the bank and fit the frozen model.
- **With 6 processes on one GPU:** roughly 25–45 episodes per minute (frozen) and 12–25 (scene arm).
- **What fits:** the full priority list is 800 episodes (400 per arm). The scene arm needs about 16–33 minutes and the frozen arm 9–16, so a 40-minute budget probably completes the scene arm and part or all of the frozen arm.

**Commands on the pod** (`tools/pod_planner_tabpfn.sh`):
```
bash tools/pod_planner_tabpfn.sh setup          # once: venv on the template's CUDA torch + pinned packages
bash tools/pod_planner_tabpfn.sh smoke 6        # one episode per arm: s/episode, ms/plan
bash tools/pod_planner_tabpfn.sh run 6 40       # parity, then the priority list; no new chunk after 40 min
```
Back on the laptop (light): `python tools/planner_v2_amend.py --cond switch --gpu [--control pod] --out results/planner_v2/gpu`.

**Files the pod needs.**
- **The repository** at this commit, for example `git archive`. It includes `tools/`, `foresight/`, `run_closed.py`, `run_offline.py` and the committed laptop control rows `results/closed/*pv2c-t5-risk-l0.5-a.csv` used by the parity check.
- **`data/crowd_cross_t2_h123/`**, untracked, to be copied:
  - `rows_f4_noise0.1_h1_2_3_kq0.01_kr0.05.parquet` (158 MB);
  - `meta.json` (20 KB; erratic exclusion);
  - `kalman.json` (1 KB; filter settings).
  - `tracks.csv` is not needed while the cached parquet exists.
- **The weights:** `tabpfn-v3.5-fast-20260909.safetensors` (334 MB), into `$TABPFN_MODEL_CACHE_DIR` (default `/workspace/tabpfn-weights`).
- No LightGBM cache and no other bank are needed (the arms are TabPFN only; G1 and no-switch are not run).
- **Packages:**
  - torch from the RunPod CUDA template; the laptop has torch 2.15.0, CPU;
  - `tabpfn==10.2.0`, `pandas==2.3.3`, `pyarrow==25.0.1`, `scikit-learn==1.9.0`, `lightgbm==4.7.0`, `scipy==1.18.1`;
  - the template's numpy; the laptop has numpy 2.5.5. A numpy difference is one reason for the parity check.

## Results, Amendment 2 (TabPFN arms on a rented GPU; analysed by the rule fixed in Amendment 2)

**Run.**
- **Device:** one RunPod pod with an NVIDIA RTX 4090 (24 GB).
- **Software:** torch 2.8.0+cu129, numpy 2.5.4, pandas 2.3.3, tabpfn 10.2.0, TabPFN-3.5-Fast with 1 estimator. Weights were copied from the laptop; no hosted API was used.
- **Scale:** 6 worker processes, 80 chunks, 800 episodes. All 20 blocks (2 arms × 2 crowds × 5 λ) are complete with 40 seeds each. 41.0 min from parity to the last chunk.
- **Files:**
  - pod rows: `results/closed/*pv2c-{t5,g2}-gpu-*.csv`;
  - pod records: `results/planner_v2/pod/` (`pod_blocks.csv`, `pod_parity.txt`, `pod_env.txt`, `planner_run.log`, `planner_run_oom10.log`, `pod_logs/`);
  - analysis: `results/planner_v2/gpu_D.csv`, `gpu_points.csv`, `gpu_amend.txt` (`tools/planner_v2_amend.py --cond switch --gpu`);
  - figures: `media/fig_planner_v2_switch_gpu_{t5,g2}.png`.
- **Parity: identical.** The pod reran the control (T5, λ 0.5, seeds 8100–8104) with the same time, collision steps, closest gap and path length as the laptop rows, to the printed precision (`pod_parity.txt`). D therefore uses the stored laptop control rows, as Amendment 2 fixed.
- **Speed under 6 workers** (`wall_s`, `pred_ms_per_plan`): frozen TabPFN 9.9 s per episode at 90 ms per plan; TabPFN with scene rows 24.4 s per episode at 310 ms per plan (11.5 scene refits per episode on 240 rows). The smoke episodes alone ran at 9.2 s / 73 ms and 16.7 s / 216 ms.

**Run notes and deviations** (none changes which rows count):
1. **A first launch with 10 workers ran out of GPU memory** (about 2.5 GB per worker) right after the parity step. 18 chunks exited at start with no episode (`planner_run_oom10.log`: 18 "exit 1", 0 "exit 0"); the surviving processes were stopped.
   - The restart with 6 workers moved six partial chunk files aside, as the resume rule says (`planner_run.log`): T5 λ 0.5 c2 and c3, G2 λ 0.5 c2, T5 λ 1 c1, G2 λ 1 c1, G2 λ 1 c3. The parent session's note said two; the log says six.
   - Every one of the 80 counted chunk files was written by the restarted run: all 80 tags have "exit 0" in `planner_run.log`, each file holds 10 seeds, and there are no duplicate (arm, λ, seed) rows.
2. **The budget was 60 minutes, not the default 40.** It was set before the restart because the pod session was no longer limited to one hour. Every block finished in 41 min, so the budget never cut anything and the early-stop rule was not needed.
3. **Torch threads:** the scheduler set threads = CPU count / workers. The container reported 128 CPUs (`pod_env.txt`; the pod was described as 16 vCPU), so each process asked for 21 torch threads. This oversubscription can only change speed: the simulation runs in virtual time.

### Points (T5 and G2, 40 seeds; mean time_capped s / moving-collision crowds / mean min_gap m / reached; laptop arms repeated for reference)

**T5**

| Arm | λ 0.1 | λ 0.25 | λ 0.5 | λ 1 | λ 2 |
|---|---|---|---|---|---|
| fixed band (control) | 18.9 / 50% / -0.02 / 100% | 20.0 / 38% / +0.00 / 100% | 22.1 / 38% / +0.06 / 100% | 26.0 / 25% / +0.14 / 100% | 30.0 / 20% / +0.21 / 95% |
| adaptive band | 19.0 / 52% / -0.03 / 100% | 20.0 / 40% / -0.01 / 100% | 22.0 / 40% / +0.07 / 100% | 26.3 / 20% / +0.15 / 100% | 31.2 / 22% / +0.28 / 85% |
| LightGBM frozen | 19.3 / 62% / -0.03 / 100% | 20.2 / 38% / +0.01 / 100% | 22.3 / 28% / +0.05 / 100% | 25.7 / 20% / +0.18 / 100% | 29.7 / 25% / +0.21 / 95% |
| LightGBM + scene rows | 19.1 / 55% / -0.03 / 100% | 20.4 / 48% / -0.01 / 100% | 22.5 / 22% / +0.09 / 100% | 25.5 / 15% / +0.23 / 100% | 28.6 / 12% / +0.30 / 92% |
| TabPFN frozen | 19.1 / 48% / -0.04 / 100% | 20.2 / 42% / +0.00 / 100% | 22.4 / 25% / +0.06 / 100% | 26.1 / 15% / +0.25 / 100% | 30.4 / 22% / +0.25 / 90% |
| TabPFN + scene rows | 19.2 / 57% / -0.03 / 100% | 20.2 / 42% / -0.01 / 100% | 22.1 / 30% / +0.05 / 100% | 26.7 / 8% / +0.29 / 100% | 31.1 / 8% / +0.34 / 92% |
| oracle | 19.4 / 28% / +0.04 / 100% | 19.9 / 12% / +0.12 / 100% | 20.4 / 2% / +0.18 / 100% | 20.9 / 8% / +0.19 / 100% | 21.0 / 8% / +0.19 / 100% |

**G2**

| Arm | λ 0.1 | λ 0.25 | λ 0.5 | λ 1 | λ 2 |
|---|---|---|---|---|---|
| fixed band (control) | 20.7 / 98% / -0.26 / 100% | 22.6 / 78% / -0.19 / 100% | 25.4 / 50% / -0.04 / 100% | 29.3 / 48% / +0.05 / 100% | 35.3 / 50% / +0.05 / 72% |
| adaptive band | 20.8 / 95% / -0.27 / 100% | 22.4 / 80% / -0.20 / 100% | 25.6 / 57% / -0.07 / 100% | 30.3 / 40% / +0.06 / 98% | 36.0 / 45% / +0.09 / 57% |
| LightGBM frozen | 21.0 / 98% / -0.26 / 100% | 22.2 / 80% / -0.15 / 100% | 25.5 / 57% / -0.09 / 100% | 29.4 / 38% / +0.01 / 95% | 34.5 / 25% / +0.15 / 72% |
| LightGBM + scene rows | 20.7 / 95% / -0.24 / 100% | 22.2 / 78% / -0.13 / 100% | 25.4 / 48% / +0.01 / 100% | 29.6 / 50% / -0.01 / 95% | 33.3 / 35% / +0.07 / 75% |
| TabPFN frozen | 20.6 / 95% / -0.28 / 100% | 22.0 / 78% / -0.17 / 100% | 25.5 / 42% / -0.00 / 100% | 30.0 / 50% / +0.00 / 98% | 35.4 / 38% / +0.05 / 60% |
| TabPFN + scene rows | 20.8 / 95% / -0.27 / 100% | 22.1 / 72% / -0.13 / 100% | 25.2 / 57% / -0.06 / 100% | 30.5 / 35% / +0.08 / 90% | 35.1 / 40% / +0.11 / 62% |
| oracle | 20.9 / 55% / -0.03 / 100% | 22.2 / 48% / -0.03 / 100% | 23.4 / 25% / +0.04 / 100% | 24.5 / 20% / +0.08 / 100% | 25.0 / 18% / +0.08 / 100% |

### D, collision crowds at matched time (family T5 and G2; Holm at 0.025 one-sided, per arm)

| Crowd | Arm | Points used (dropped) | D [95%] | p | Holm | PASS | D_gap m [95%] | T_mc s [95%] |
|---|---|---|---|---|---|---|---|---|
| T5 | TabPFN frozen | 4 (1) | +0.044 [−0.029, +0.126] | 0.129 | no | no | +0.018 [−0.011, +0.052] | +0.37 [−2.59, +3.88] |
| T5 | TabPFN + scene rows | 4 (1) | +0.021 [−0.054, +0.098] | 0.298 | no | no | +0.022 [−0.006, +0.055] | +0.97 [−1.61, +5.96] |
| G2 | TabPFN frozen | 3 (2) | +0.038 [−0.064, +0.156] | 0.196 | no | no | +0.010 [−0.043, +0.060] | +0.39 [−2.42, +3.61] |
| G2 | TabPFN + scene rows | 5 (0) | +0.058 [−0.035, +0.155] | 0.117 | no | no | +0.029 [−0.023, +0.087] | +1.68 [−2.35, +5.02] |

For reference, from the same analysis run (unchanged from Amendment 1): oracle +0.278 [+0.186, +0.389] (T5) and +0.387 [+0.249, +0.517] (G2), both pass; LightGBM with scene rows +0.036 [−0.027, +0.110] and +0.045 [−0.037, +0.124]; LightGBM frozen −0.012 [−0.087, +0.074] and +0.052 [−0.051, +0.133].

- "Points used (dropped)": the TabPFN frozen arm in G2 has two λ points just outside the control's time range. λ 0.1 is at 20.6 s against the control's fastest, 20.7 s; λ 2 is at 35.4 s against its slowest, 35.3 s. So its D rests on three points.
- No bootstrap draw was empty.

### Verdicts (the sentences Amendment 2 allows)
- **TabPFN with scene rows: no pass in T5 or G2.** **"TabPFN reading the scene's recent rows did not turn into safety at the same speed either."** The intervals still allow up to 10 (T5) and 16 (G2) points fewer collision crowds.
- **Frozen TabPFN: no pass in T5 or G2.** **"A frozen TabPFN forecast does not beat a fixed band when behaviour is new."** The intervals allow up to 13 and 16 points.
- **Disclosure, with either sentence:** simulated crowds, planner v2, TabPFN-3.5-Fast on an RTX 4090; laptop control rows (parity identical); 40 seeds per block, all blocks complete.

### Secondary and observations (no verdict)
- **No secondary interval excludes 0 for the TabPFN arms.** D_gap is +0.010 to +0.029 m; T_mc is +0.4 to +1.7 s.
- **The cautious end looks different from the average (observation only).** In T5, TabPFN with scene rows had 8% collision crowds at λ 1 and 2 (26.7 and 31.1 s), where the control had 25% and 20% at 26.0 and 30.0 s; LightGBM with scene rows showed the same direction (15% and 12%).
  - D averages over all comparable points, and at the fast end the scene arms are no safer than the band (57% against 50% at λ 0.1). So the overall D stays small.
  - Whether the scene-reading arms help only when the planner is cautious was not a pre-registered question. It would need its own rule and fresh seeds.
- **Ordering of the realistic arms.** All five realistic quantile sources land within D = −0.012 to +0.058 in the family crowds, with intervals covering 0, against +0.28 and +0.39 for perfect forecasts. TabPFN's arms are not distinguishable from LightGBM's on these seeds; they were not tested against each other.

### Limits
- Simulated crowds only. The oracle is open-loop. TabPFN runs on a GPU while the control and LightGBM rows come from the laptop CPU: parity was shown for the control arm (5 episodes); TabPFN rows have no CPU counterpart in planner v2.
- G1 and the no-switch condition were not run with TabPFN (Amendment 2 scope).
- 40 seeds per block. The intervals are wide enough that gains of 10–16 points in collision share are not excluded for any TabPFN arm.
- **Wording.** Say: "In the new planner, perfect forecasts cut collision crowds by 28–39 points at the same speed; none of the realistic forecasts we tested (fixed band with an offset, LightGBM, TabPFN, each frozen or reading the scene) passed against a fixed band." Never say: "TabPFN does not help planning", "TabPFN equals LightGBM", or "safer" without "at the same speed" and the interval.
