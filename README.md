# Foresight

Foresight forecasts where each person (or car) near a robot will be one to two seconds ahead, and gives a range for each one rather than a single point. Every agent at every moment becomes one row of a table. [TabPFN](https://github.com/PriorLabs/TabPFN), a pretrained tabular model from Prior Labs, reads a set of example rows plus the rows being asked about and returns quantiles in one forward pass, with no training step. Moving to new data means changing the example rows, not retraining a network.

It started as a hackathon project (HackLab Berlin 2026, Prior Labs track) by Nooshin Pourkamali and Darshak Panseriya. Everything after 22 Nov 2026 is Darshak Panseriya's independent follow-up work in this fork: tuned and neural baselines, the standard ETH/UCY benchmark, a context study, a model-version sweep and a second planner.

**[Hackathon demo video (2:46)](https://youtu.be/ESSJaxRBox4).** The 3D street in the video is simulated; its robot follows a scripted route and does not read the ranges, which are TabPFN output drawn open loop ([`docs/STREET3D.md`](docs/STREET3D.md)).

<p align="center"><img src="media/fig_loso5.png" width="820" alt="Bar chart of 90% interval score at +2 s on five real pedestrian scenes for TabPFN on 1,500 rows, LightGBM on the same rows, LightGBM on all rows of four scenes, and constant velocity plus a fixed band"></p>
<p align="center"><sub>Five real pedestrian scenes, each held out once (<a href="docs/LOSO5.md">docs/LOSO5.md</a>). The chart title says "~15x"; the measured ratio is 12 to 22 times (<a href="docs/BASELINES_TUNED.md">docs/BASELINES_TUNED.md</a>).</sub></p>

## What holds, what does not

Each study's design and pass rule (where it has one) were written down before its scored run; each doc records the commit order and any exceptions. "Simulated" means our own crowd or highway simulator; "real" means the ETH/UCY pedestrian recordings. Interval score is the 90% interval score at +2 s (lower is better); differences are TabPFN minus the rival, with a 95% paired bootstrap interval. The claims ledger with the exact wording we allow ourselves is [`docs/STORY.md`](docs/STORY.md), section 2.

| Question | Result | Status | Doc |
|---|---|---|---|
| Are the ranges better than "walk straight plus a fixed margin" on real scenes? | Lower interval score in all five scenes; pooled −0.365 [−0.405, −0.328] | holds (real, offline, exploratory) | [LOSO5](docs/LOSO5.md), [STORY P3](docs/STORY.md) |
| Against tuned gradient boosting trained on 12 to 22 times more rows? | Tie: tuned LightGBM +0.007 [−0.009, +0.023], tuned CatBoost −0.010 [−0.027, +0.007] | tie (real, offline, exploratory) | [BASELINES_TUNED](docs/BASELINES_TUNED.md) |
| Against tuned gradient boosting on the same 1,500 rows? | Better: LightGBM −0.109 [−0.130, −0.088], CatBoost −0.250 [−0.285, −0.218] | holds (real, offline, exploratory) | [BASELINES_TUNED](docs/BASELINES_TUNED.md) |
| Against neural trajectory predictors trained on 10 to 22 times more data? | Level with or better than the three we ran, as we staged them: our LSTM −0.167 [−0.194, −0.140]; Trajectron++ (100 epochs, its ranges cover 65.9% against an 81% target) −0.350 [−0.393, −0.308]; EqMotion at 30 of its authors' 60 epochs −0.333 [−0.372, −0.295], counted as a tie | exploratory (real, offline, one horizon, our staging) | [BASELINES_NEURAL](docs/BASELINES_NEURAL.md) |
| Where does it sit on the published ETH/UCY table (3.2 s observed, 4.8 s predicted)? | K = 1: ADE / FDE 0.50 / 1.09 m, between EqMotion (0.49 / 1.03) and Trajectron++ as listed by EqMotion (0.53 / 1.11); constant velocity 0.52 / 1.14; LightGBM on all training rows level (0.49 / 1.08); worse than constant velocity on Univ. Best of 20: 0.26 / 0.49 m, but the 20 samples come from per-step ranges joined by a fixed rule, and a no-model band through the same rule already gets 0.30 / 0.59 | exploratory, no pass or fail | [BENCHMARK_ETHUCY](docs/BENCHMARK_ETHUCY.md) |
| Does it adapt when crowd behaviour changes, in the robot loop? | After the simulated crowd turns erratic: 59.3% of people inside their 2 s box against 41.3% for LightGBM, +18.0 points [+16.7, +19.3]; reading the scene's recent rows adds +10.0 [+8.4, +11.6] over the same TabPFN without them. Still short of the 81% target | holds, exploratory (simulated) | [STORY P1](docs/STORY.md), [GENERALISATION](docs/GENERALISATION.md) |
| Does the same core work for cars? | 1,500 rows match LightGBM trained on about 67 times more (100,440 rows): they cover 85.6% and score −0.49 [−0.66, −0.34] against its pre-set settings, −0.18 [−0.36, −0.01] and −0.18 [−0.37, +0.00] against two well-fitted settings; after traffic turns aggressive, scene rows add 14.2 points of coverage. An adapter was added; each body needs its own example bank | holds by its rule, narrowed in wording (simulated, offline, no closed loop) | [STORY P2](docs/STORY.md), [HIGHWAY](docs/HIGHWAY.md) |
| Do rows from a new real place help? | No measurable gain from 500 labelled rows of the new scene, −0.010 [−0.023, +0.004]; 500 extra bank rows help as much | not supported (real) | [CONTEXT_STUDY](docs/CONTEXT_STUDY.md) |
| Does picking context rows by similarity help? | Worse than random context, +0.035 [+0.019, +0.052] | not supported (real) | [CONTEXT_STUDY](docs/CONTEXT_STUDY.md) |
| Do the open TabPFN v2 weights match the newer non-commercial weights? | Worse by +0.031 [+0.020, +0.041], and behind LightGBM on all rows by +0.023 [+0.010, +0.037], so the tie above holds for v3.5, not for v2 | failed (real, offline) | [MODEL_SWEEP](docs/MODEL_SWEEP.md), addendum |
| Does the first planner beat standard planners? | No baseline beaten (Holm p = 1.0). 4.3 s slower than constant velocity at equal gap, 3.0 s at equal collision rate | failed (simulated, three crowds) | [STORY 2b](docs/STORY.md), [RESULTS T5](RESULTS.md) |
| Does a risk-weighted planner (v2) gain from better forecasts? | With perfect forecasts, 28 to 39 points fewer collision crowds at the same speed. None of the realistic forecasts tested (fixed band with an offset, LightGBM, TabPFN, each frozen or reading the scene) passed against a fixed band; the intervals still allow gains of up to about 16 points | mixed (simulated; branch `planner-v2`, not merged) | [PLANNER_V2](https://github.com/DkPanseriya/foresight/blob/planner-v2/docs/PLANNER_V2.md) |

In short: on these five real pedestrian scenes at +2 s, TabPFN with 1,500 example rows scores level with tuned gradient boosting trained on many more rows, and better than it on the same rows. In the simulated robot loop, the first planner lost to standard planners, and in planner v2 no realistic forecast we tested passed against a fixed band at the same speed, though perfect forecasts did.

## How it works

1. **Rows.** A tracker (a Kalman filter) turns positions into one row per person, moment and look-ahead, in the person's own frame: their speed and turn, the last 1 s of path, nearest neighbours, the robot and obstacles. A live query and an offline row give identical features (`tests/test_parity.py`).
2. **Target.** The model predicts the residual: where the person actually is after h seconds minus where constant velocity would put them.

   <p align="center"><img src="media/diagrams/03_row.png" width="480" alt="One person's recent motion in their own frame; the target is the gap between the straight-line position at +2 s and where they actually went"></p>

3. **TabPFN in context.** TabPFN receives the example rows (a frozen bank, plus, in the robot loop, the scene's recent completed rows) and the query rows, and returns quantiles per axis in one call. Its weights never change.
4. **Ranges.** A pair of quantiles per axis (5% and 95% for scoring; the planner's pair is a caution setting, `box_q`) forms a box for each agent at +1 s and +2 s; in the loop an online conformal offset widens or narrows the boxes.
5. **Planner.** The first planner rejects any candidate move that enters a predicted box or fails a 0.4 s constant-velocity check, then takes the one with most progress. It replans every 0.4 s; TabPFN answered in 71 ms per replan on an NVIDIA L4 ([`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)). Planner v2, on its own branch, instead adds up the predicted probability that each candidate move comes close to each person over the next 3 s and trades that risk against speed.

   <p align="center"><img src="media/diagrams/06_planner.png" width="640" alt="The first planner: candidate moves that enter a range, hit a wall or fail the straight-line check are rejected; the safe move with most progress is chosen"></p>

## How we test

- The design, the pass rule and the wording each outcome allows are written before the run and amendments before their results, with the commit hashes in each doc. Where the order cannot be proven from the repository, or a rule was replaced after a pilot, the doc says so.
- Comparisons are paired: the same test rows, people or simulated crowds for every arm, with a person-level (or crowd-level) bootstrap, and Holm correction where several arms are tested.
- Failed and narrowed results stay in the record. For two worked examples, read [`docs/BASELINES_TUNED.md`](docs/BASELINES_TUNED.md) (rule, then results, then a post-hoc check of the search-space edges) and [`docs/CONTEXT_STUDY.md`](docs/CONTEXT_STUDY.md) (a pre-registered idea that did not hold).
- Per-row results behind the tables are committed under `results/`.

## Quickstart

Python 3.11 or 3.12.

```bash
git clone https://github.com/DkPanseriya/foresight.git
cd foresight
git checkout darshak/core          # until this becomes the default branch
python -m venv .venv               # then activate it
pip install -r requirements.txt
python -m pytest -q
```

On a fresh clone the tests need no data, no token and no GPU. Expected: `134 passed, 1 skipped, 1 xfailed` (checked on 1 Dec 2026; the expected failure documents a known edge case in the conformal offset, and the skip concerns a feature difference with `nooshin/dev`).

**What a fresh clone does not have.** `data/` and `results/` are gitignored; the result tables are force-added, but the inputs are not. Raw trajectories are not redistributed. Any script that scores a model first needs the data built locally:

```bash
# Real pedestrians from OpenTraj (ETH, Hotel; UCY Zara01, Zara02, Students03 -> data/zara1, data/zara2, data/univ)
curl -fsSL --create-dirs https://raw.githubusercontent.com/crowdbotp/OpenTraj/master/datasets/ETH/seq_eth/obsmat.txt -o data/raw/eth/obsmat.txt
python -m foresight.domains.eth_ucy --raw data/raw/eth --out data/eth
# repeat for hotel (ETH/seq_hotel) and for UCY/zara01, UCY/zara02, UCY/students03

# Canonical ETH/UCY benchmark split files (hash-checked, into data/eth_ucy_std/)
python -m tools.benchmark_ethucy.fetch

# Simulated crowd bank (no download)
python -m foresight.domains.crowd --episodes 80 --seed 0 --switch-prob 0.5 --goal-mode cross --out data/crowd_cross
```

These data commands were not rerun for this page; the UCY paths follow `data/raw/*/info.txt`. For example, `python -m tools.neural_baselines.score` (which recomputes the neural table from committed files, with no TabPFN call) stops on a fresh clone with `data/eth/meta.json` missing until the five scenes are built.

**What needs more than a laptop:**
- **Hosted TabPFN** (most offline studies): `pip install tabpfn-client` and a token from Prior Labs in `TABPFN_TOKEN`. Never commit it.
- **Local TabPFN** (the robot loop, the open-weights v2 run): the `tabpfn` package downloads weights on first use; a GPU is strongly advised.
- **Neural baselines**: a GPU plus the third-party Trajectron++ and EqMotion code, as set out in [`docs/BASELINES_NEURAL.md`](docs/BASELINES_NEURAL.md).
- **Tuned baselines**: `catboost`, which is not in `requirements.txt`.

Each study doc lists its exact commands. The closed robot loop is launched by `tools/t5.ps1` (settings in [`RESULTS.md`](RESULTS.md)); on an Apple-silicon Mac, see [`docs/MAC_SETUP.md`](docs/MAC_SETUP.md).

## Repository map

| Path | What it holds |
|---|---|
| `foresight/core/` | Features, models (TabPFN, LightGBM, bands), conformal offset, planners |
| `foresight/domains/` | Data adapters and simulators: ETH/UCY, crowd, highway, 3D street |
| `tools/` | One script per study; `tools/benchmark_ethucy/` and `tools/neural_baselines/` are packages |
| `tests/` | The test suite |
| `results/` | Result tables and logs (force-added; the folder is otherwise ignored) |
| `media/` | Figures, diagrams and clips; `media/MANIFEST.csv` records which script made the main ones |
| `docs/` | One doc per study, plus the claims ledger |
| `deck/`, `docs/history/` | Hackathon material (22 Nov 2026): the slides, and the weekend's decision log, pass rules and internal review |

Read first: [`docs/STORY.md`](docs/STORY.md) (claims ledger, sections 2a and 2b), [`docs/LOSO5.md`](docs/LOSO5.md), [`docs/BASELINES_TUNED.md`](docs/BASELINES_TUNED.md), [`docs/BENCHMARK_ETHUCY.md`](docs/BENCHMARK_ETHUCY.md), and [`RESULTS.md`](RESULTS.md) for the hackathon-era runs in order.

## Limits

- Real data is five ETH/UCY pedestrian scenes, all from fixed cameras; Zara1 and Zara2 share a camera. The robot loop, the crowds and the cars are simulated. There are no real robot logs.
- Offline results are at one horizon (+2 s) unless a doc says otherwise. The benchmark numbers are a placement on a published table whose entries do not all use identical conventions.
- Most offline TabPFN numbers come from the hosted v3.5 model; the robot loop used TabPFN-3.5-Fast with one estimator, a setting not itself scored offline.
- Speed was measured on an NVIDIA L4 GPU, not on embedded hardware.

## Licences

- Code and documents in this repository: MIT ([`LICENSE`](LICENSE)).
- TabPFN and its weights are not covered; see [`NOTICE`](NOTICE). The TabPFN-3.5 weights are for non-commercial use. The TabPFN v2 weights are under the Prior Labs License 1.1 (Apache 2.0 plus an attribution clause), and on our test they were worse than v3.5.
- Datasets keep the terms of their sources (ETH: Pellegrini et al. 2009; UCY: Lerner et al. 2007).

## The hackathon

Foresight was built at HackLab Berlin 2026 (Prior Labs track) by Nooshin Pourkamali and Darshak Panseriya. The slides are kept as they were ([PDF](deck/Foresight_slides.pdf)). The weekend's decision log, pass rules and internal review are in [`docs/history/`](docs/history/), with their rules unchanged; only role labels, links and account details were edited for publication. Some numbers and wording there were narrowed by the later work above.

## Credits

- Nooshin Pourkamali co-built the hackathon base and wrote the 3D street simulator, page and recorder used for the video ([`docs/STREET3D.md`](docs/STREET3D.md); her files carry her name). Branch `nooshin/dev` holds her original version.
- Work after 22 Nov 2026 is by Darshak Panseriya.
- Thanks to Prior Labs for TabPFN and to the HackLab Berlin organisers. Papers and datasets are listed in [`docs/REFERENCES.md`](docs/REFERENCES.md).

## How to cite

See [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button once it is on the default branch).
