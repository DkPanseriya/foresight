# Street 3D: how the delivery-robot footage is made

The 3D street page and its recorder are the work of Nooshin Pourkamali (co-author, MIT licence),
written on `origin/nooshin/dev` for the hackathon: `foresight/domains/street.py`,
`tools/street3d.py`, `tools/street3d_template.html`, `tools/record_clip.py`, `tools/view_street.py`
and `tests/test_street.py`. They were ported unchanged to `darshak/core` in 7b928ac; the changes
after that (Windows recording, callouts from the tracks, robot-centred shots, the crowd episode)
are listed in each file's header.

## 1. How an episode becomes a page

```
foresight/domains/street.py        simulator: cars (IDM), people (social force), cyclists, robot
        |  tracks.csv, meta.json (scripted events with their times)
        v
core features (f4, foresight/core/features.py)
        |  one row per agent every 0.4 s: noisy positions + Kalman filter, neighbours, robot, obstacles
        v
TabPFN, h = 2 s, quantiles 5 / 50 / 95 per axis in the agent's frame
        |  a box per agent and time: its 4 corners in world coordinates, plus where the agent really was
        v
tools/street3d.py export()         one JSON: map, agents (x, y, heading, speed, activity per frame),
        |                          events, pred.rows, optional story (callouts + shots)
        v
tools/street3d_template.html       three.js page with the JSON inlined; interactive, or video mode (?video)
        v
tools/record_clip.py               Playwright drives Chrome, sets every frame through a page hook,
                                   screenshots it, ffmpeg joins the frames
```

### What is real model output and what is scripted

| On screen | Source |
|---|---|
| People, cars, cyclists moving | Simulator (social force, IDM). Not real data. |
| The scripted events (a person stops dead at 12 s, a car brakes for someone stepping onto the zebra at 22 s, a jaywalker at 32 s, rush hour at 40 s) | Forced by the simulator at fixed times (`StreetConfig.events`). |
| The delivery robot's route, its door wait, kerb wait and slowing down near people | Scripted in the simulator: a fixed Café to Station route, speed scaled by the distance to the nearest person, waits by fixed rules. **The robot does not read the ranges.** |
| The coloured range under each agent | TabPFN output, open loop: predicted from the noisy, filtered history of the recorded episode, never fed back to the robot. |
| The white dot | Where the agent really was 2 s later (simulator truth). |

The existing clip (`media/street3d_demo.html`, episode 0 of the held-out street set) was built on
`nooshin/dev` by `tools/street3d.py --data data/street_test --episode 0 --predict`, which calls
`experiments/evidence.py` (not on core): TabPFN with a 5,000-row context from the training
episodes, nooshin/dev's core features (with agent type as a feature), quantiles 5/50/95, and every
box stretched or shrunk by one factor per horizon so that 80% of 3,000 validation rows fall inside.
So those ranges are "5-95% quantile boxes rescaled to 80% validation coverage"; the page labels
them "80% range" and draws them as a rounded shape inside the same box. On this episode 76% of
truths land inside (2,771 boxes).

### How callouts are triggered

Before (Nooshin's page): a label appears over the agent named in the simulator's event log, for
3.5 s from the scripted time, wherever the camera is. That is why "A person stops suddenly" could
float over someone hidden behind a lamp post or a car, and why the jaywalker and the braking car
got callouts although they concern the cars, not the robot.

Now (`tools/street3d_story.py`, used when the page is built with `--story`): events are detected
in the tracks, per agent and time window, and each is classed by who it affects:

| Event | Detected when |
|---|---|
| A person stops | speed drops from at least 0.7 to under 0.25 m/s within 1 s and stays under 0.3 m/s for 1 s (kerb waits and the Café counter excluded; text says "stops suddenly" or "stops to check their phone" from the simulator's activity label) |
| A car brakes hard | deceleration of at least 3 m/s² from at least 2.5 m/s |
| Jaywalking | a person on the carriageway who stays more than 1 m clear of the zebra |
| Cyclist swerves | more than 0.6 m out of the bike lane |
| Robot waits (door, kerb), gives way, is in a crowd | the robot's own track: its wait modes; nearly stopped with someone's body within 0.5 m of its body; four or more people within 3 m for 2 s (reaching five) |
| Contact | someone's body overlaps the robot's (the simulator's own collision test for two circles); never dropped |

| Class | Rule | In the robot-centred cut |
|---|---|---|
| robot | the agent comes within 3 m of the robot during the event | shown, real time |
| route | during the event the agent's outline is within 2.5 m of where the robot drives in the next 20 s | shown, real time |
| scene | neither | kept in the JSON, not shown |

The callout text says who is affected ("A person stops suddenly, 2 m from the robot"; "A car brakes
hard where the robot is heading"). **Visibility rule:** the page shows a callout only while its
agent is inside the frame and not hidden behind a building, wall, tree, lamp post or car (three
rays from the camera to the agent's feet, middle and head; hidden only if all three are blocked).
`record_clip.py --log` saves, per frame, which callouts were active, in frame, occluded and shown.
The occlusion test was checked with a positive control (camera placed low behind a car or a shop
block, looking at a pedestrian, and the same distance from the open side): 10 of 12 placements
behind a car or block were reported hidden, all 12 open-side controls visible; the two misses were
low blocks (0.9 m) over which the person's head stays in view, which the rule counts as visible. In
the recorded clips no planned callout was ever occluded: the shops are deliberately low and the
shots frame the agent with the robot, so the gate has not had to fire there.

Example, episode 0 at 12 s. Before: "A person stops suddenly" over agent 7 for 12.0-15.5 s
because the simulator forced the stop then, in a close-up centred on that person, with no check
that they are visible and no word on what it means for the robot (which is 1.8 m away and held up
by the same knot of people). After: the stop is found in the track at 12.0 s (0.96 to
0.19 m/s in 0.8 s), classed robot (1.8 m away), shown as "A person stops suddenly, 2 m from the
robot" for 12.0-15.0 s in a shot that frames the person and the robot together; the log shows it
in frame, unoccluded and on screen in 69 of 69 active frames. At the same moment another person
brushes the robot (12.2-12.8 s, the simulator's collision flag), shown as "Contact: someone brushes
the robot" (33 of 35 frames; two hidden where the cards would collide).
The jaywalker (32 s, 12 m from the robot) is classed scene and has no callout or shot in the
robot cut; the car braking at 22 s is classed route (it stops at the zebra the robot crosses next)
and is shown framed together with the robot (60 of 60 frames).

### Shots (owner feedback: robot first, shorter holds)

`street3d_story.plan()` turns the callouts into a shot list stored in the JSON: robot and route
callouts get a real-time shot (2-3.5 s, 4 s when two overlap), framed on the other agent together
with the robot, viewed side-on; between shots the camera follows the robot at 2x (3x while it
stands at the kerb); crowd stretches get a close shot circling the robot slowly, in real time (1.5x
if the robot stands still), cut every ~5 s of video between the low view and a higher view from the
other side, with ranges within 4 m of the robot drawn stronger (same shape). No shot lasts more
than 6.3 s of video or less than 1 s. The old timeline (`SEG` in the template) is used unchanged
when the page has no story.

### The scripted robot touches people

The simulator flags contact when a person's body overlaps the robot's (radii 0.3 and 0.4 m). In
episode 0 that happens on 26 of 300 steps: 12.2-12.8 s (the knot of people at the sudden stop) and
48-52.6, 55.8-56.4 and 58.6-58.8 s (the commuters at the Station). In the crowd episode (seed 21) it
happens on 5 steps, 52-53.6 s at the Station, and never on the zebra. The robot only slows and stops
by a distance rule; people walking past still walk into it. The footage shows this as a "Contact"
callout instead of hiding it; it is also the clearest case for a robot that plans around the
ranges (section 4).

## 2. Commands

Windows, this laptop (Snapdragon X2, Adreno GPU, ANGLE on Direct3D 11; Chrome 157 from the system
install, Playwright 1.65 in `.venv`, no browser download):

```
# rebuild the existing episode's page without the simulator data or TabPFN (reads the inlined JSON)
.venv\Scripts\python.exe tools\street3d.py --from-page media\street3d_demo.html --out results\street3d_wip\legacy_ep0.html
# the same page with the robot-centred story
.venv\Scripts\python.exe tools\street3d.py --from-page media\street3d_demo.html --story --out results\street3d_wip\story_ep0.html
# print the callouts and shots it found
.venv\Scripts\python.exe tools\street3d_story.py media\street3d_demo.html
# record the street part only, 1080p, with the per-frame callout log (about 2-2.5 min for 44 s)
.venv\Scripts\python.exe tools\record_clip.py --page results\street3d_wip\story_ep0.html --video --scene-only --size 1920 1080 --log --out results\street3d_wip\story_ep0_robot_cut.mp4
# a short test clip (6 s at 1280x720, about 10 s)
.venv\Scripts\python.exe tools\record_clip.py --page results\street3d_wip\story_ep0.html --video --scene-only --start 30 --seconds 6 --size 1280 720 --out results\street3d_wip\test_windows_720p_a.mp4
# the full 2:46 video as on nooshin/dev (intro, street, proofs): about 7 min at 1080p; proof 1's
# frames (video_assets/gif) are not on core, so that panel stays empty
.venv\Scripts\python.exe tools\record_clip.py --page results\street3d_wip\legacy_ep0.html --video --size 1920 1080
```

Speed: 0.07-0.14 s per frame, so 1.7-3.5 s of rendering per second of video at 25 fps (720p at the
low end, busy 1080p crowd shots at the high end). SwiftShader (`--gl swiftshader`) works too at
about 0.5 s per frame. In video mode the same frames come out on every run (a 6 s clip recorded
twice gave identical frame hashes). `--start` draws the 5 s before the start first, unsaved, so
the camera smoothing is in the same state as in a full recording.

Rebuilding from scratch (needs nooshin/dev's `experiments/evidence.py` and `demo.py`, not ported):
`python -m foresight.domains.street --episodes 50 --out data/street`, the held-out set with
`--seed 1000 --out data/street_test` (episode 0's seed, 437485271, is the first draw of seed 1000),
then `tools/street3d.py --data data/street_test --episode 0 --predict`.

## 3. Robot meets a crowd

Two takes, both with TabPFN ranges, both under `results/street3d_wip/` (not published):

1. **Episode 0, 44-56 s** (in `story_ep0_robot_cut.mp4`): after crossing at rush hour the robot
   reaches the Station side as commuters pour out; up to 8 people within 3 m, the robot stops and
   starts. The old cut ended at 48 s on an overview and never showed it. Ranges: the original
   TabPFN boxes from nooshin/dev.
2. **Dedicated episode** (`tools/street3d_crowd.py`, seed 21): the opt-in simulator event
   `group_at_crossing` puts ten people at the south kerb of the zebra at 24 s; they wait for traffic
   like everyone else while the robot waits at the north kerb, so when the cars stop both sides
   cross and the robot meets the group head-on (9 of the 10 come within 2 m of it on the zebra; up
   to 11 people within 3 m; no contact on the zebra, 5 contact steps later at the Station). Seed
   chosen by `--search 24`: among seeds with no robot contact on the zebra, the most group members
   within 2 m. Config:

   ```
   StreetConfig(events=((12, "sudden_stop"), (22, "car_brake_crosswalk"), (24, "group_at_crossing"),
                        (40, "rush_hour")), group_size=10)
   ```

   Camera plan (from the story, video starts at 25 s): 25-29 s real time, the robot at the kerb
   with a person stopping on its way ahead ("Robot waits at the kerb", then the phone stop); 3x
   while it waits and the group gathers opposite; the crossing in real time from 38.4 s, close and
   circling the robot, "Robot in a crowd: up to 11 people within 3 m"; 2x to the Station; a second,
   looser crowd at the Station door in real time (48-56.5 s, low then high view), with "Contact:
   someone brushes the robot" at 52-54.8 s. The video stops at 56.5 s, where the queried ranges end.
   23.6 s of video. Every planned callout was in frame, unoccluded and shown in every active frame.

   Ranges: TabPFN on the hosted API (default model) with core f4 features: 2,000 context rows from
   12 default street episodes (seed 100), 600 validation rows from 3 more, 1,191 query rows (every
   0.4 s, agents within 12 m of the robot, 18-56 s). Two regressor calls (x and y), quoted at 10,000
   credits each, 20,000 spent (server delta), logged in `results/street3d_wip/api_calls.csv` and
   `results/api_usage.csv`. The box drawn is the raw per-axis 5-95% box, not rescaled: 84.8% of
   validation truths and 85.1% of this episode's fall inside; the page labels it "5-95% range". Core
   f4 features have no agent-type column (radius is the only hint), unlike the ranges of episode 0.

   ```
   .venv\Scripts\python.exe tools\street3d_crowd.py --search 24
   .venv\Scripts\python.exe tools\street3d_crowd.py --seed 21 --predict api          # 2 hosted calls
   .venv\Scripts\python.exe tools\street3d_crowd.py --seed 21 --predict placeholder  # no model, labelled on screen
   .venv\Scripts\python.exe tools\record_clip.py --page results\street3d_wip\crowd\crowd_21_tabpfn.html --video --scene-only --size 1920 1080 --log --out results\street3d_wip\crowd\crowd_21_tabpfn.mp4
   ```

## 4. Replaying a robot that really plans: the log the page needs

Everything above replays the scripted robot. To show a robot whose moves come from the planner
reading the ranges, the page needs a closed-loop episode log. `run_closed.py` has two logs today:

- `--log-cands FILE` appends, at every replan, one row per candidate move: the candidate features
  `foresight.core.policy.candidate_rows` builds (for the tabpfn_policy planner), with seed, t, cand,
  `chosen` (the rule planner's pick) and `picked` (the command actually used). It has no agent
  positions, no boxes and no map, so it cannot drive a replay alone; it is the planner's side of it.
- `--log` writes a trace per (sim, planner, seed) through `foresight/trace.py`
  (`results/trace/<sim>_<planner>_<seed>/`). Checked against `results/trace/crowd_cv_1001` (a
  constant-velocity planner run) only:

| Needed per time step | In the trace today |
|---|---|
| every agent's position and velocity | yes: `tracks.parquet` (t, agent_id, kind, x, y, vx, vy, radius, regime, goal, collided) |
| robot pose | yes (the is_ego row of `tracks.parquet`); heading only from velocity |
| predicted quantile boxes used for the plan | yes: `pred.parquet` per replan (t_plan, agent_id, h, px, py, vx, vy, theta, lo_a, hi_a, lo_c, hi_c, box centre), quantile level in `meta.json` (box_q) |
| candidate moves, veto reasons, the chosen one | yes: `plan.parquet` (vx, vy, worst_gap, progress, veto_reason, chosen, fallback); under tabpfn_policy, `chosen` is the rule planner's pick, not the command the policy applied (that is `picked` in `--log-cands`) |
| where each agent really was at t + h | yes: `outcome.parquet` (evaluation only) |
| the command actually applied each step | **no**: with `--latency` the applied command differs from the chosen one; only the resulting velocity is in the tracks |
| events | **no**: collisions are a per-row flag; near misses, stops, fallbacks and the regime switch time exist only as episode totals |
| scene the page can draw | **no**: `--sim` is crowd or toy (an open plaza); the page draws the street and the doorway |
| agent type, size, heading, activity | **no** for the street (the crowd sim has people only, so this matters once the street is a sim option) |
| whether the boxes are before or after the online conformal offset and margin | **not stated** |

Gap spec (for whoever owns `run_closed.py`; not edited here):

1. `--sim street` using `StreetSim.step(robot_cmd)` (it already accepts a velocity command), with a
   start and goal on the robot's Café to Station route, so the replay uses the same scene.
2. Per simulation step, one row in a new `steps.parquet`: t, robot x, y, heading, vx, vy,
   `cmd_chosen` (vx, vy at the last replan, the command actually used, so the policy's pick under
   tabpfn_policy), `cmd_applied` (after latency), `replan` (bool), `fallback` (bool), `min_gap`
   (surface to surface), `n_within_3m`.
3. A new `events.parquet`: t, kind (collision, near_miss under 0.2 m, robot_stop at least 0.6 s,
   fallback_stop, regime_switch, refit), agent_id (or -1), value. These become callouts directly,
   with the same visibility rule.
4. In `pred.parquet`, a column `stage` = `as_planned` for the boxes the planner checked (after any
   offset and margin), and the raw model boxes as `raw` if they differ; `meta.json` gets the
   quantiles behind lo/hi (for example 0.05, 0.95) and the offset rule.
5. For the street, the agent columns the page reads: agent_type, length, width, heading, activity.

A converter (`tools/trace_to_street3d.py`, not written yet) then maps a trace folder to the page
JSON: agents from `tracks`, `pred.rows` from `pred` (corners from lo/hi and theta at h = 2 s,
truth from `outcome`), the chosen move as an arrow and vetoed moves as faint ones from `plan`,
callouts from `events`.

## 5. Not verified

- Only checked by stills and by the per-frame log, not watched end to end by a person.
- The robot-in-crowd shots are close and busy; whether they read well at phone size is untested.
- The full 2:46 video was not re-recorded on Windows (about 7 minutes; its proof 1 frames are not on core).
- Scene mode (`?view=auto`, not video mode) was not frame-identical between runs before damping was
  turned off for recording, and was not re-tested after; use video mode.
- `tools/view_street.py` (Nooshin's 2D viewer) was ported but not run.
- The crowd episode's ranges come from core f4 features (no agent type) and are drawn as the raw
  5-95% box; episode 0's come from nooshin/dev's features and are rescaled to 80%. The two clips
  should not be cut together without saying so.
