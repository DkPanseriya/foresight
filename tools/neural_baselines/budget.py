"""Pod timing (smoke) and the epoch rule fixed in docs/BASELINES_NEURAL.md (compute plan).

    python -m tools.neural_baselines.budget time [--quick]   # training-scene timings -> results/neural_baselines/smoke.json
    python -m tools.neural_baselines.budget plan <budget-minutes>   # prints shell variables for pod.sh

Timings use training scenes of fold ETH only (Hotel, Zara1, Zara2, Univ); nothing is predicted on a test row and
nothing is scored. A model whose setup was skipped, or whose timing fails, is recorded as null and planned at 0
epochs (skipped), so `run` still runs the other arms.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

from tools.neural_baselines import common as C

SMOKE = C.WORK / "smoke.json"
RESERVE = 10                                   # minutes kept for prediction, scoring and packing
LADDER = {"trajectron": (100, 50, 25), "eqmotion": (60, 30, 15)}
SHARE = 0.6                                    # each lane may plan at most this share of (budget - reserve)
CONTENTION = 2.0                               # assumed (unmeasured) slowdown of 5 concurrent EqMotion processes


def skipped(model):
    f = C.WORK / "skipped.txt"
    return f.exists() and any(line.startswith(model) for line in f.read_text().splitlines())


def time_all(quick=False):
    """quick=True (laptop check of this code path): 30 LSTM steps, 3,000 EqMotion windows, one Trajectron++ fold for
    one epoch on CPU. On the pod quick is False."""
    import torch
    from tools.neural_baselines import lstm as L
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = C.scene_rows()
    tracks = {s: C.Tracks(s) for s in C.SCENES}
    train = [s for s in C.SCENES if s != "eth"]
    res = {"device": dev, "torch": torch.__version__, "quick": quick,
           "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None}
    # LSTM: seconds per Adam step at batch 256, hidden 128 (the largest in the grid)
    built = [L.build(data[s], tracks[s]) for s in train]
    X, Y = np.concatenate([b[0] for b in built]), np.concatenate([b[1] for b in built])
    n = 30 if quick else 300
    _, sec = L.train_eval(X, Y, [], 128, {n}, dev)
    res["lstm_sec_per_step"] = sec / n
    # EqMotion: seconds per epoch per 1,000 windows (one epoch on the four training scenes of fold ETH)
    res["eqmotion_sec_per_epoch_per_1k"] = res["eqmotion_windows_fold_eth"] = None
    if not skipped("eqmotion"):
        try:
            from tools.neural_baselines import eqmotion_arm as EQ
            B = [EQ.build(data[s], tracks[s]) for s in train]
            Lw, Fw, Nw = (np.concatenate([b[i] for b in B]) for i in range(3))
            res["eqmotion_windows_fold_eth"] = int(len(Lw))
            if quick:
                Lw, Fw, Nw = Lw[:3000], Fw[:3000], Nw[:3000]
            _, sec = EQ.train_predict(Lw, Fw, Nw, [], 1, dev)
            res["eqmotion_sec_per_epoch_per_1k"] = sec / (len(Lw) / 1000)
        except Exception as e:                     # recorded; the arm is then planned at 0 epochs
            print(f"EqMotion timing failed: {e!r}")
    # Trajectron++: five concurrent 3-epoch trainings (one per fold, training scenes only), per-epoch seconds
    res["trajectron_parallel5_sec_per_epoch"] = None
    if not skipped("trajectron"):
        try:
            from tools.neural_baselines import trajectron_arm as TA
            folds, ep = (["eth"], 1) if quick else (list(C.SCENES), 3)
            for f in folds:
                TA.export(f, None, 5, tracks=tracks)
            procs, t0 = [], time.perf_counter()
            for f in folds:
                cmd = [sys.executable, "-m", "tools.neural_baselines.trajectron_arm", "train", "--fold", f,
                       "--epochs", str(ep), "--workers", "0" if quick else "2",
                       "--device", "cuda:0" if dev == "cuda" else "cpu"]
                procs.append(subprocess.Popen(cmd, cwd=C.ROOT, env=TA._env()))
            if any(p.wait() for p in procs):
                raise RuntimeError("a Trajectron++ timing run failed (results/neural_baselines/trajectron_train_*.log)")
            wall = time.perf_counter() - t0
            per_epoch = []
            for f in folds:
                log = (C.WORK / f"trajectron_train_{f}_h5.log").read_text(errors="ignore")
                el = [int(m) * 60 + int(s) for m, s in re.findall(r"100%.*?\[(\d+):(\d+)<", log)]
                per_epoch.append(float(np.mean(el[-2:])) if el else wall / ep)
            res["trajectron_parallel5_sec_per_epoch"] = float(max(per_epoch))
            res["trajectron_parallel5_wall"] = wall
            for f in folds:                        # timing models are deleted: `run` trains from scratch
                md = TA.model_dir(TA.tag_of(f, None, 5))
                if md:
                    shutil.rmtree(md)
        except Exception as e:
            print(f"Trajectron++ timing failed: {e!r}")
    C.WORK.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def plan(budget):
    """Epoch plan. The FIRST plan of a session is kept in plan.json and reused by every later `run`, whatever its
    budget, so an arm is never resumed with a different epoch count (NB_REPLAN=1 overrides; reported if used)."""
    pf = C.WORK / "plan.json"
    if pf.exists() and not os.environ.get("NB_REPLAN"):
        old = json.loads(pf.read_text())
        for k in ("TRAJ_EPOCHS", "EQ_EPOCHS", "LSTM_MIN"):
            print(f"{k}={old[k]}")
        print(f"# reusing plan.json from the first run (budget {old['budget_min']} min)", file=sys.stderr)
        return
    t = json.loads(SMOKE.read_text())
    lane = SHARE * (budget - RESERVE)
    out = {}
    # lane 1: Trajectron++ all, five folds in parallel; prediction about 5 min per fold (unmeasured)
    spe = t.get("trajectron_parallel5_sec_per_epoch")
    ep = [e for e in LADDER["trajectron"] if spe is not None and e * spe / 60 + 5 <= lane]
    out["TRAJ_EPOCHS"] = ep[0] if ep else 0
    # lane 2: LSTM all (140,000 steps), then EqMotion all: 10 pair trainings (about 3/4 of the 4-scene windows each)
    # in 5 parallel shards, then 5 refits in parallel; CONTENTION = assumed slowdown of 5 concurrent processes
    lstm_min = 140_000 * t["lstm_sec_per_step"] / 60
    se = t.get("eqmotion_sec_per_epoch_per_1k")
    w = (t.get("eqmotion_windows_fold_eth") or 0) / 1000
    eq = [e for e in LADDER["eqmotion"]
          if se is not None and lstm_min + CONTENTION * (2 * 0.75 * w + w) * e * se / 60 <= lane]
    out["EQ_EPOCHS"] = eq[0] if eq else 0
    out["LSTM_MIN"] = round(lstm_min, 1)
    for k, v in out.items():
        print(f"{k}={v}")
    pf.write_text(json.dumps({"budget_min": budget, "lane_min": lane, "replanned": bool(os.environ.get("NB_REPLAN")),
                              **out, "smoke": t}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "time":
        time_all(quick="--quick" in sys.argv)
    else:
        plan(float(sys.argv[2]))
