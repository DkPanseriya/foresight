"""Arm c: EqMotion (MediaBrain-SJTU/EqMotion, CVPR 2023, pinned commit) as a deterministic model plus split-conformal
ranges (plan: docs/BASELINES_NEURAL.md).

Needs the cloned repository (EQMOTION_DIR, default ../third_party/EqMotion, outside this repo) with
patches/eqmotion.patch applied; its model class eth_ucy.model_t.EqMotion is imported, never copied.

    python -m tools.neural_baselines.eqmotion_arm smoke                       # CPU, training scenes only, no score
    python -m tools.neural_baselines.eqmotion_arm run --arm all  --epochs 60 --device cuda
    python -m tools.neural_baselines.eqmotion_arm run --arm same --epochs 60 --device cuda
    (pod.sh runs --stage pairs with --shard k --nshards 5 in parallel, then --stage folds the same way)

What differs from the authors' main_eth_diverse.py, and why (each is written into the plan):
- one prediction head (EQMOTION_HEADS=1) trained on the ego's average displacement error: a deterministic model.
  The released code has 20 heads trained with a best-of-20 loss, which is not a point forecast;
- the final epoch is used (the released loop keeps the checkpoint with the best TEST loss each epoch);
- one setting for every fold: lr 1e-3, 64 channels, 64 hidden, 4 layers, batch 100, Adam (weight decay 1e-12),
  no decay. The released script switches lr (Hotel), channels (Zara1) and a test-time scale 1.6 (ETH) per test
  scene; those were chosen per test scene and are not used;
- ego plus up to 3 nearest people within 5 m at t with a complete window (the released preprocessing sets the
  agent count per test scene: 1 for ETH, Hotel and Zara2, 2 for Univ, 3 for Zara1);
- past 6 points (t - 2.0 s ... t, as every arm), future 12 steps with missing steps masked out of the loss
  (the released preprocessing drops windows without 8 past and 12 future points).
Ranges: Mondrian split conformal (conformal.py) on residuals of the +2.0 s point in the agent frame, calibrated
on cross-scene out-of-fold predictions inside the training scenes (pair models on three scenes).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tools.neural_baselines import common as C
from tools.neural_baselines import conformal as CP

EDIR = Path(os.environ.get("EQMOTION_DIR", C.ROOT.parent / "third_party/EqMotion")).resolve()
N_AG, RADIUS = 4, 5.0
CFG = dict(lr=1e-3, weight_decay=1e-12, batch=100, nf=64, channels=64, n_layers=4)


def _model(device):
    os.environ["EQMOTION_HEADS"] = "1"
    sys.path.insert(0, str(EDIR))
    from eth_ucy.model_t import EqMotion
    m = EqMotion(in_node_nf=C.N_OBS, in_edge_nf=2, hidden_nf=CFG["nf"], in_channel=C.N_OBS,
                 hid_channel=CFG["channels"], out_channel=C.N_FUT, device=device, n_layers=CFG["n_layers"],
                 recurrent=True, norm_diff=False, tanh=False)
    assert m.n_heads == 1, "patches/eqmotion.patch not applied"
    return m


def build(rows, tracks):
    """loc [n, 4, 6, 2] (ego first, then nearest people with a complete window within 5 m, zero padded),
    fut [n, 12, 2] ego future (NaN = absent), num [n] valid agents. World coordinates (the model centres itself)."""
    w = C.windows(rows, tracks, n_nei=12)
    n = len(rows)
    loc = np.zeros((n, N_AG, C.N_OBS, 2), np.float32); num = np.ones(n, np.int64)
    loc[:, 0] = w["past"]
    for i in range(n):
        k = 1
        for j in range(w["nei"].shape[1]):
            nb = w["nei"][i, j]
            if k >= N_AG or np.isnan(nb[-1, 0]) or np.linalg.norm(nb[-1] - w["past"][i, -1]) >= RADIUS:
                break
            if not np.isnan(nb).any():
                loc[i, k] = nb; k += 1
        num[i] = k
    return loc, w["fut"].astype(np.float32), num


def _forward(model, loc, num):
    vel = torch.zeros_like(loc)
    vel[:, :, 1:] = loc[:, :, 1:] - loc[:, :, :-1]
    vel[:, :, 0] = vel[:, :, 1]
    nodes = torch.sqrt(torch.sum(vel ** 2, dim=-1)).detach()
    out, _ = model(nodes, loc, vel, num)
    return out[:, 0, 0]                            # ego, head 0: [b, 12, 2]


def train_predict(L, F, N, evals, epochs, device, seed=0):
    """Train on (L, F, N) for `epochs` epochs; return the ego's predicted world trajectory [n, 12, 2] for each eval
    (loc, num); step 5 (index 4) is +2.0 s."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = _model(device)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    Lt, Ft, Nt = torch.from_numpy(L).to(device), torch.from_numpy(F).to(device), torch.from_numpy(N).to(device)
    g = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter(); n = len(L)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n - CFG["batch"] + 1 if n >= CFG["batch"] else 1, CFG["batch"]):   # drop_last, as released
            idx = perm[i:i + CFG["batch"]].to(device)
            pred = _forward(model, Lt[idx], Nt[idx])
            y = Ft[idx]; m = ~torch.isnan(y[..., 0])
            err = torch.linalg.norm(pred - torch.nan_to_num(y), dim=-1)
            loss = (err * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
    sec = time.perf_counter() - t0
    model.eval(); outs = []
    with torch.no_grad():
        for Le, Ne in evals:
            ps = [_forward(model, torch.from_numpy(Le[i:i + 2048]).to(device),
                           torch.from_numpy(Ne[i:i + 2048]).to(device)).cpu().numpy()
                  for i in range(0, len(Le), 2048)]
            outs.append(np.concatenate(ps))
    return outs, sec


def run_arm(arm, epochs, device, folds, stage="both", shard=0, nshards=1):
    data = C.scene_rows(); C.check_rows(data, verbose=False)
    tracks = {s: C.Tracks(s) for s in C.SCENES}
    out = C.WORK / f"eqmotion_{arm}_e{epochs}"; out.mkdir(parents=True, exist_ok=True)
    logf = C.WORK / f"eqmotion_{arm}.log"

    def log(m):
        print(m, flush=True)
        with open(logf, "a", encoding="utf-8") as f:
            f.write(m + "\n")
    seeds = [None] if arm == "all" else list(C.SEEDS)
    t_arm = time.perf_counter()
    for seed in seeds:
        pool = {s: (data[s] if arm == "all" else data[s].sample(C.N_CTX // 4 if not C.DRY else 100, random_state=seed))
                for s in C.SCENES}
        B = {s: build(pool[s], tracks[s]) for s in C.SCENES}
        tag = "all" if seed is None else f"s{seed}"
        pairs = list(itertools.combinations(C.SCENES, 2))[shard::nshards] if stage != "folds" else []
        for A, Bs in pairs:                                          # calibration models, one per unordered pair
            f = out / f"pair_{A}_{Bs}_{tag}.npz"
            if f.exists():
                continue
            tr = [s for s in C.SCENES if s not in (A, Bs)]
            L = np.concatenate([B[s][0] for s in tr]); F = np.concatenate([B[s][1] for s in tr])
            N = np.concatenate([B[s][2] for s in tr])
            (pa, pb), sec = train_predict(L, F, N, [(B[A][0], B[A][2]), (B[Bs][0], B[Bs][2])], epochs, device)
            C.savez_atomic(f, **{A: pa[:, C.H_STEP - 1], Bs: pb[:, C.H_STEP - 1]})
            log(f"[eqmotion {arm} {tag}] pair {A},{Bs}: {len(L)} windows, {epochs} epochs, {sec:.0f} s")
        for T in (folds[shard::nshards] if stage != "pairs" else []):
            arm_names = (f"eqmotion_cp_{arm}", f"eqmotion_cpplain_{arm}")
            if all(C.has_q(a, T, s) for a in arm_names for s in (C.SEEDS if seed is None else [seed])):
                continue
            train = [s for s in C.SCENES if s != T]
            res, spd, lab = [], [], []
            for V in train:                                          # cross-scene out-of-fold residuals
                A, Bs = sorted((T, V), key=C.SCENES.index)
                pt = np.load(out / f"pair_{A}_{Bs}_{tag}.npz")[V]
                res.append(pool[V][["ddx", "ddy"]].to_numpy(float) - C.to_residual(pool[V], pt))
                spd.append(pool[V]["speed"].to_numpy(float)); lab += [V] * len(pt)
            res, spd = np.concatenate(res), np.concatenate(spd)
            # plumbing gate (plan, Checks 5): out-of-fold +2.0 s error on the training scenes vs constant velocity
            Yv = np.concatenate([pool[V][["ddx", "ddy"]].to_numpy(float) for V in train])
            vrows = pd.concat([pool[V] for V in train], ignore_index=True)
            if not C.gate(f"eqmotion {arm} {tag} fold {T}", vrows, Yv - res):
                with open(C.WORK / "skipped.txt", "a") as fh:
                    fh.write(f"eqmotion_{arm}: FAILED plumbing gate (fold {T}, {tag})\n")
                continue
            w = CP.scene_weights(lab)
            cal, cal_plain = CP.fit(res, spd, w), CP.fit(res, spd, w, edges=())
            L = np.concatenate([B[s][0] for s in train]); F = np.concatenate([B[s][1] for s in train])
            N = np.concatenate([B[s][2] for s in train])
            te = C.test_rows(data, T)
            Lte, _, Nte = build(te, tracks[T])                       # test futures are never passed to the model
            (pt,), sec = train_predict(L, F, N, [(Lte, Nte)], epochs, device)
            point = C.to_residual(te, pt[:, C.H_STEP - 1]); sp = te["speed"].to_numpy(float)
            for s in (C.SEEDS if seed is None else [seed]):
                C.save_q(f"eqmotion_cp_{arm}", T, s, CP.apply(point, sp, cal), te, epochs)
                C.save_q(f"eqmotion_cpplain_{arm}", T, s, CP.apply(point, sp, cal_plain), te, epochs)
            with open(C.WORK / f"eqmotion_{arm}_cal.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"test": T, "seed": tag, "epochs": epochs, "cal_rows": int(len(res)),
                                     "bins": np.round(cal["bins"], 4).tolist(), "train_windows": int(len(L)),
                                     "refit_seconds": round(sec, 1)}) + "\n")
            log(f"[eqmotion {arm} {tag}] held out {T}: {len(L)} windows, refit {sec:.0f} s, calibrated on {len(res)} rows")
    log(f"[eqmotion {arm}] done in {(time.perf_counter() - t_arm) / 60:.1f} min")


def smoke(epochs=1):
    """CPU, training scenes only: 300 Hotel + Zara1 windows, a few epochs, predict 200 Zara2 rows that are not
    LOSO5 test rows; shapes, times and the frame check only."""
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    data = C.scene_rows()
    tk = {s: C.Tracks(s) for s in ("hotel", "zara1", "zara2")}
    parts = [build(data[s].sample(150, random_state=0), tk[s]) for s in ("hotel", "zara1")]
    L, F, N = (np.concatenate([p[i] for p in parts]) for i in range(3))
    ev = C.non_test(data, "zara2", 200)
    Le, _, Ne = build(ev, tk["zara2"])
    print(f"smoke: export {time.perf_counter() - t0:.1f} s; loc {L.shape}, fut {F.shape} (NaN {np.isnan(F).mean():.3f}), "
          f"agents per window {np.bincount(N).tolist()}", flush=True)
    (pt,), sec = train_predict(L, F, N, [(Le, Ne)], epochs, "cpu")
    point = C.to_residual(ev, pt[:, C.H_STEP - 1])
    step1 = np.median(np.linalg.norm(pt[:, 0] - Le[:, 0, -1], axis=1))
    walk = np.median(np.linalg.norm(Le[:, 0, -1] - Le[:, 0, -2], axis=1))
    print(f"smoke: {epochs} epoch(s) ({len(L) // CFG['batch']} steps each) in {sec:.1f} s on CPU; point {point.shape}, "
          f"finite {bool(np.isfinite(point).all())}; frame check: median distance current -> predicted step 1 "
          f"{step1:.3f} m (last observed step {walk:.3f} m)")
    C.gate("eqmotion smoke (Zara2 rows outside the test set)", ev, point)
    print(f"smoke: total {time.perf_counter() - t0:.1f} s. No test row touched.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "smoke"])
    ap.add_argument("--arm", choices=["all", "same"], default="all")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--folds", nargs="*", default=C.SCENES)
    ap.add_argument("--stage", choices=["pairs", "folds", "both"], default="both")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "smoke":
        smoke(a.epochs if a.epochs != 60 else 1)
    else:
        run_arm(a.arm, a.epochs, a.device, a.folds, a.stage, a.shard, a.nshards)


if __name__ == "__main__":
    main()
