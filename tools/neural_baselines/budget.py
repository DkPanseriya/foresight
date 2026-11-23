"""Pod timing (smoke) and the epoch rule fixed in docs/BASELINES_NEURAL.md (compute plan).

    python -m tools.neural_baselines.budget time   # training-scene timings on the pod -> results/neural_baselines/smoke.json
    python -m tools.neural_baselines.budget plan <budget-minutes>   # prints shell variables for pod.sh

Timings use training scenes of fold ETH only (Hotel, Zara1, Zara2, Univ); nothing is predicted on a test row and
nothing is scored.
"""
from __future__ import annotations

import json
import re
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


def time_all():
    import torch
    from tools.neural_baselines import eqmotion_arm as EQ
    from tools.neural_baselines import lstm as L
    from tools.neural_baselines import trajectron_arm as TA
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = C.scene_rows()
    tracks = {s: C.Tracks(s) for s in C.SCENES}
    train = [s for s in C.SCENES if s != "eth"]
    res = {"device": dev, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None}
    # LSTM: seconds per Adam step at batch 256, hidden 128 (the largest in the grid)
    X = np.concatenate([L.build(data[s], tracks[s])[0] for s in train])
    Y = np.concatenate([L.build(data[s], tracks[s])[1] for s in train])
    _, sec = L.train_eval(X, Y, [], 128, {300}, dev)
    res["lstm_sec_per_step"] = sec / 300
    # EqMotion: seconds per epoch per 1,000 windows (one epoch on the four training scenes of fold ETH)
    B = [EQ.build(data[s], tracks[s]) for s in train]
    Lw, Fw, Nw = (np.concatenate([b[i] for b in B]) for i in range(3))
    _, sec = EQ.train_predict(Lw, Fw, Nw, [], 1, dev)
    res["eqmotion_sec_per_epoch_per_1k"] = sec / (len(Lw) / 1000)
    res["eqmotion_windows_fold_eth"] = int(len(Lw))
    # Trajectron++: five concurrent 3-epoch trainings (one per fold, training scenes only), per-epoch seconds
    procs, t0 = [], time.perf_counter()
    for f in C.SCENES:
        TA.export(f, None, 5, tracks=tracks)
    for f in C.SCENES:
        cmd = [sys.executable, "-m", "tools.neural_baselines.trajectron_arm", "train", "--fold", f, "--epochs", "3",
               "--workers", "2", "--device", "cuda:0" if dev == "cuda" else "cpu"]
        procs.append(subprocess.Popen(cmd, cwd=C.ROOT, env=dict(TA._env(), TRAJ_TIMING="1")))
    for p in procs:
        p.wait()
    wall = time.perf_counter() - t0
    per_epoch = []
    for f in C.SCENES:
        log = (C.WORK / f"trajectron_train_{f}_h5.log").read_text(errors="ignore")
        el = [int(m) * 60 + int(s) for m, s in re.findall(r"100%.*?\[(\d+):(\d+)<", log)]
        per_epoch.append(float(np.mean(el[-2:])) if el else wall / 3)
    res["trajectron_parallel5_sec_per_epoch"] = float(max(per_epoch))
    res["trajectron_parallel5_wall_3_epochs"] = wall
    # the timing models are deleted so that `run` trains from scratch with the planned epoch count
    import shutil
    for f in C.SCENES:
        md = TA.model_dir(TA.tag_of(f, None, 5))
        if md:
            shutil.rmtree(md)
    SMOKE.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def plan(budget):
    t = json.loads(SMOKE.read_text())
    lane = SHARE * (budget - RESERVE)
    out = {}
    # lane 1: Trajectron++ all, five folds in parallel; prediction about 1 min per fold (unmeasured)
    ep = [e for e in LADDER["trajectron"] if e * t["trajectron_parallel5_sec_per_epoch"] / 60 + 5 <= lane]
    out["TRAJ_EPOCHS"] = ep[0] if ep else 0
    # lane 2: LSTM all (140,000 steps), then EqMotion all: 10 pair trainings (about 3/4 of the 4-scene windows each)
    # in 5 parallel shards, then 5 refits in parallel; CONTENTION = assumed slowdown of 5 concurrent processes
    lstm_min = 140_000 * t["lstm_sec_per_step"] / 60
    w = t["eqmotion_windows_fold_eth"] / 1000
    eq = [e for e in LADDER["eqmotion"]
          if lstm_min + CONTENTION * (2 * 0.75 * w + w) * e * t["eqmotion_sec_per_epoch_per_1k"] / 60 <= lane]
    out["EQ_EPOCHS"] = eq[0] if eq else 0
    out["LSTM_MIN"] = round(lstm_min, 1)
    for k, v in out.items():
        print(f"{k}={v}")
    (C.WORK / "plan.json").write_text(json.dumps({"budget_min": budget, "lane_min": lane, **out, "smoke": t}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "time":
        time_all()
    else:
        plan(float(sys.argv[2]))
