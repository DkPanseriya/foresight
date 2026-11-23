"""Planner v2 launcher (docs/PLANNER_V2.md): every arm of one phase, a pool of run_closed.py processes on this CPU.

    python tools/planner_v2_run.py --phase pilot   --lambdas 0.1 0.25 0.5 1 2 4 8 16 32 64 --dry-run
    python tools/planner_v2_run.py --phase confirm --lambdas <five values fixed in docs/PLANNER_V2.md>

One process per (crowd, lambda) runs the three v2 arms (risk_cvband, risk_lgbm, risk_oracle) seed-outer,
planner-inner; one process per (crowd, baseline dial) runs the secondary baselines with their T5 flags.
Tags: pv2p-<crowd>-... (pilot) and pv2c-<crowd>-... (confirmatory); results/closed/<run_id>.csv as usual.
Logs: results/planner_v2/logs/. LightGBM models must already be cached (run_closed.py --planners risk_lgbm --seeds).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

COMMON = ("--sim crowd --robot-repulsion 2.0 --bank-exclude-regime erratic --switch --switch-all --switch-to erratic "
          "--switch-t 5 --frozen-ctx fill --context 2000 --max-speed 1.0 --replan 0.4 --duration 40")
CROWDS = {   # T5 cell (RESULTS.md amendment 2), G1 open plaza and G2 dense crossing (docs/GENERALISATION.md)
    "t5": dict(flags="--ignore-robot 0.2 --people 24 --goal-mode cross --bank data/crowd_cross_t2",
               risk_bank="data/crowd_cross_t2_h123"),
    "g1": dict(flags="--ignore-robot 0.0 --people 16 --goal-mode anywhere --bank data/crowd",
               risk_bank="data/crowd_h123"),
    "g2": dict(flags="--ignore-robot 0.5 --people 32 --goal-mode cross --bank data/crowd_cross_t2",
               risk_bank="data/crowd_cross_t2_h123"),
}
SEEDS = {   # docs/PLANNER_V2.md "Seeds"; pilot and confirmatory blocks never overlap
    "pilot": {"t5": range(8000, 8005), "g1": range(8010, 8015), "g2": range(8020, 8025)},
    "confirm": {"t5": range(8100, 8120), "g1": range(8200, 8220), "g2": range(8300, 8320)},
}
BASELINES = ([("stop_go", "", "stopgo")]
             + [("cv", f"--margin {m}", f"cvm{m:g}") for m in (0.2, 0.4, 0.6, 0.8)]
             + [("reactive", f"--margin {m}", f"rea{m:g}") for m in (0.2, 0.4, 0.6, 0.8)]
             + [("vo", f"--vo-w {w}", f"vo{w:g}") for w in (0.5, 1.0, 2.0)])
ARMS = "risk_cvband risk_lgbm risk_oracle"


def jobs(phase, lambdas, crowds, baselines=True, arms=ARMS, form="sum", tagp=None):
    tagp = tagp or {"pilot": "pv2p", "confirm": "pv2c"}[phase]
    out = []
    for c in crowds:
        cfg, seeds = CROWDS[c], " ".join(str(s) for s in SEEDS[phase][c])
        base = f"run_closed.py {COMMON} {cfg['flags']} --seeds {seeds}"
        for lam in lambdas:
            out.append((f"{tagp}-{c}-risk-l{lam:g}",
                        f"{base} --risk-bank {cfg['risk_bank']} --planners {arms} --risk-lambda {lam:g} --risk-form {form} --risk-box outer --risk-step 0.5 --risk-margin 0.1 --lgbm-jobs 1 "
                        f"--tag {tagp}-{c}-risk-l{lam:g}"))
        if baselines:
            for planner, dial, name in BASELINES:
                out.append((f"{tagp}-{c}-{name}", f"{base} --planners {planner} {dial} --tag {tagp}-{c}-{name}".replace("  ", " ")))
    return out


def floors():
    """Straight-line time floor per crowd and seed block: start-goal distance minus the 0.5 m arrive radius, at the
    1.0 m/s top speed. Reads only the simulator's start and goal (no planner runs)."""
    import argparse as _ap
    import re
    import numpy as np
    sys.path.insert(0, str(ROOT))
    from run_closed import make_sim
    for phase, blocks in SEEDS.items():
        for c, seeds in blocks.items():
            f = CROWDS[c]["flags"] + " " + COMMON
            get = lambda k, d=None: (re.search(rf"--{k} (\S+)", f) or [None, d])[1]
            ns = _ap.Namespace(people=int(get("people")), duration=40.0, robot_repulsion=float(get("robot-repulsion")),
                               ignore_robot=float(get("ignore-robot")), max_speed=1.0, goal_mode=get("goal-mode"),
                               switch=True, switch_all=True, switch_to="erratic", switch_t=5.0)
            fl = []
            for s in seeds:
                sim, _, _ = make_sim("crowd", s, ns)
                r = sim.reset()[0]
                fl.append(max(np.hypot(r["goal_x"] - r["x"], r["goal_y"] - r["y"]) - 0.5, 0.0) / 1.0)
            print(f"{phase:<8} {c}: seeds {seeds.start}-{seeds.stop - 1}  floor mean {np.mean(fl):.2f} s  "
                  f"range {min(fl):.2f}-{max(fl):.2f}")


def main():
    if "--floors" in sys.argv:
        return floors()
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["pilot", "confirm"])
    ap.add_argument("--lambdas", type=float, nargs="+", required=True)
    ap.add_argument("--crowds", nargs="*", default=list(CROWDS))
    ap.add_argument("--arms", default=ARMS)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--risk-form", default="sum", choices=["union", "sum"])
    ap.add_argument("--tag", default=None, help="tag prefix (default pv2p / pv2c)")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    todo = jobs(a.phase, a.lambdas, a.crowds, not a.no_baselines, a.arms, a.risk_form, a.tag)
    if a.dry_run:
        for name, cmd in todo:
            print(f"[{name}] python {cmd}")
        return
    logs = ROOT / "results/planner_v2/logs"; logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1")
    running, t0 = [], time.time()
    while todo or running:
        while todo and len(running) < a.workers:
            name, cmd = todo.pop(0)
            f = open(logs / f"{name}.log", "w")
            running.append((name, subprocess.Popen([PY, *cmd.split()], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env), f))
        for r in running[:]:
            if r[1].poll() is not None:
                r[2].close(); running.remove(r)
                print(f"{time.time() - t0:7.0f} s  done {r[0]} (exit {r[1].returncode}); {len(todo)} queued, "
                      f"{len(running)} running", flush=True)
        time.sleep(2)


if __name__ == "__main__":
    main()
