"""Arm a: LSTM encoder-decoder with a quantile output (our own small PyTorch model; plan: docs/BASELINES_NEURAL.md).

    python -m tools.neural_baselines.lstm --smoke                 # CPU, tiny, training scenes only, scores nothing
    python -m tools.neural_baselines.lstm --arm all  --device cuda   # inner-LOSO tuning, refit, test quantiles
    python -m tools.neural_baselines.lstm --arm same --device cuda   # the same, on the 1,500 context rows per seed

Input per observed step (6 steps, t - 2.0 s ... t, raw annotated positions, agent frame of the row):
  ego position (2), ego step displacement (2), and for the 3 nearest people at t: relative position (2) + present (1).
Output: 5 quantiles (0.05, 0.1, 0.5, 0.9, 0.95) per axis of the residual to constant velocity at each of the
future steps 1..5 (+0.4 ... +2.0 s), monotone by construction; pinball loss on every step whose truth exists.
Scored: step 5 (+2.0 s) only. No test row is touched until the configuration is fixed by inner validation.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from tools.neural_baselines import common as C

IN_DIM = 4 + 3 * C.N_NEI
GRID = {"all": {"hidden": (32, 64, 128), "steps": (1000, 2000, 4000)},
        "same": {"hidden": (32, 64), "steps": (500, 1000, 2000)}}
BATCH, LR, CLIP, SEED = 256, 1e-3, 1.0, 0
POS_SCALE = 3.0                                    # fixed input scale (metres), not fitted on any data


# --------------------------------------------------------------------------------------------- data
def features(rows, w):
    """[n, 6, IN_DIM] float32 inputs in the agent frame of each row (origin = Kalman position, x = heading)."""
    R = C.rot(rows["theta"].to_numpy(float))
    p = rows[["px", "py"]].to_numpy(float)
    ego = np.einsum("nij,ntj->nti", R, w["past"] - p[:, None, :])
    disp = np.concatenate([np.zeros_like(ego[:, :1]), np.diff(ego, axis=1)], axis=1)
    nei = np.einsum("nij,nktj->nkti", R, w["nei"] - p[:, None, None, :])
    present = (~np.isnan(nei[..., :1])).astype(float)
    nei = np.nan_to_num(nei, nan=0.0)
    parts = [ego / POS_SCALE, disp / POS_SCALE]
    for k in range(nei.shape[1]):
        parts += [nei[:, k] / POS_SCALE, present[:, k]]
    return np.concatenate(parts, axis=-1).astype(np.float32)


def targets(rows, w):
    """[n, 5, 2] residual to constant velocity at steps 1..5 (NaN = person gone); step 5 equals ddx, ddy."""
    return C.step_residuals(rows, w["fut"])[:, :C.H_STEP].astype(np.float32)


def build(rows, tracks):
    w = C.windows(rows, tracks)
    return features(rows, w), targets(rows, w)


# --------------------------------------------------------------------------------------------- model
class Seq2SeqQ(nn.Module):
    """Encoder LSTM over the observed window; decoder LSTM unrolled over the 5 future steps (input: a learned
    step embedding; initial state: the encoder's). Head: median + softplus gaps, so quantiles never cross."""

    def __init__(self, hidden=64, in_dim=IN_DIM, n_steps=C.H_STEP, n_q=len(C.QS)):
        super().__init__()
        self.n_steps, self.n_q = n_steps, n_q
        self.enc = nn.LSTM(in_dim, hidden, batch_first=True)
        self.step = nn.Embedding(n_steps, hidden)
        self.dec = nn.LSTM(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2 * n_q)
        self.mid = n_q // 2

    def forward(self, x):                           # x [b, T, in] -> [b, n_steps, 2, n_q]
        _, hc = self.enc(x)
        steps = self.step.weight.unsqueeze(0).expand(x.shape[0], -1, -1)
        out, _ = self.dec(steps, hc)
        raw = self.head(out).view(x.shape[0], self.n_steps, 2, self.n_q)
        med = raw[..., self.mid:self.mid + 1]
        up = torch.cumsum(nn.functional.softplus(raw[..., self.mid + 1:]), -1)
        dn = torch.cumsum(nn.functional.softplus(raw[..., :self.mid].flip(-1)), -1).flip(-1)
        return torch.cat([med - dn, med, med + up], -1)


def pinball(q, y, qs):
    """Mean pinball loss over present targets. q [b, s, 2, nq], y [b, s, 2] with NaN = absent."""
    m = ~torch.isnan(y)
    y0 = torch.nan_to_num(y)
    e = y0.unsqueeze(-1) - q
    l = torch.maximum(qs * e, (qs - 1) * e)
    return (l * m.unsqueeze(-1)).sum() / (m.sum() * q.shape[-1]).clamp(min=1)


def train_eval(X, Y, evals, hidden, checkpoints, device="cpu", seed=SEED, log=None):
    """Train one model for max(checkpoints) Adam steps (batch 256, lr 1e-3, clip 1.0); at each checkpoint predict
    every array in `evals`. Returns {ckpt: [Q [n, 2, 5] at +2.0 s for each eval]} and seconds."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = Seq2SeqQ(hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    qs = torch.tensor(C.QS, dtype=torch.float32, device=device)
    Xt, Yt = torch.from_numpy(X).to(device), torch.from_numpy(Y).to(device)
    n, out, t0, step = len(X), {}, time.perf_counter(), 0
    last = max(checkpoints)
    while step < last:
        perm = torch.randperm(n, generator=g).to(device)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            model.train()
            loss = pinball(model(Xt[idx]), Yt[idx], qs)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP); opt.step()
            step += 1
            if step in checkpoints:
                out[step] = [predict(model, E, device) for E in evals]
                if log:
                    log(f"    step {step}: train loss {loss.item():.4f} ({time.perf_counter() - t0:.0f} s)")
            if step >= last:
                break
    return out, time.perf_counter() - t0


@torch.no_grad()
def predict(model, X, device="cpu", bs=4096):
    model.eval()
    qs = [model(torch.from_numpy(X[i:i + bs]).to(device))[:, C.H_STEP - 1].cpu().numpy() for i in range(0, len(X), bs)]
    return np.concatenate(qs) if qs else np.zeros((0, 2, len(C.QS)))


def is90(Q, Y):
    return float(C.scores(Q, Y)["is90"].mean())


# --------------------------------------------------------------------------------------------- arms
def log_to(path):
    def log(msg):
        print(msg, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    return log


def run_arm(arm, device, folds):
    data = C.scene_rows()
    C.check_rows(data, verbose=False)
    tracks = {s: C.Tracks(s) for s in C.SCENES}
    out = C.WORK / f"lstm_{arm}"; out.mkdir(parents=True, exist_ok=True)
    log = log_to(C.WORK / f"lstm_{arm}.log")
    grid = GRID[arm] if not C.DRY else {"hidden": (8, 16), "steps": (2, 4)}
    cfgs = list(itertools.product(grid["hidden"], grid["steps"]))
    seeds = [None] if arm == "all" else list(C.SEEDS)
    t_arm = time.perf_counter()
    for seed in seeds:
        # rows per scene for this arm: all rows (arm all) or the 375 context rows of the seed (arm same)
        if arm == "all":
            pool = {s: data[s] for s in C.SCENES}
        else:
            pool = {s: data[s].sample(C.N_CTX // 4 if not C.DRY else 100, random_state=seed) for s in C.SCENES}
        XY = {s: build(pool[s], tracks[s]) for s in C.SCENES}
        tag = "all" if seed is None else f"s{seed}"
        # inner models, one per unordered pair {A, B}: train on the other three scenes, predict A and B
        for A, B in itertools.combinations(C.SCENES, 2):
            f = out / f"pair_{A}_{B}_{tag}.npz"
            if f.exists():
                continue
            tr = [s for s in C.SCENES if s not in (A, B)]
            X = np.concatenate([XY[s][0] for s in tr]); Y = np.concatenate([XY[s][1] for s in tr])
            res = {}
            for hdn in grid["hidden"]:
                pr, sec = train_eval(X, Y, [XY[A][0], XY[B][0]], hdn, set(grid["steps"]), device)
                for st, (qa, qb) in pr.items():
                    res[f"{hdn}_{st}_{A}"], res[f"{hdn}_{st}_{B}"] = qa, qb
                log(f"[lstm {arm} {tag}] pair {A},{B} hidden {hdn}: {len(X)} train windows, {sec:.0f} s")
            np.savez_compressed(f, **res)
        # per held-out scene: choose on the inner objective, refit on the four training scenes, predict test rows
        for T in folds:
            if all(C.has_q(f"lstm_{arm}", T, s) for s in (C.SEEDS if seed is None else [seed])):
                continue
            train = [s for s in C.SCENES if s != T]
            obj = []
            for hdn, st in cfgs:
                v = []
                for V in train:
                    A, B = sorted((T, V), key=C.SCENES.index)
                    Q = np.load(out / f"pair_{A}_{B}_{tag}.npz")[f"{hdn}_{st}_{V}"]
                    v.append(is90(Q, XY[V][1][:, -1]))
                obj.append(float(np.mean(v)))
            k = int(np.argmin(obj)); hdn, st = cfgs[k]
            X = np.concatenate([XY[s][0] for s in train]); Y = np.concatenate([XY[s][1] for s in train])
            te = C.test_rows(data, T)
            Xte, _ = build(te, tracks[T])                # the test targets are never passed to the model
            pr, sec = train_eval(X, Y, [Xte], hdn, {st}, device)
            for s in (C.SEEDS if seed is None else [seed]):
                C.save_q(f"lstm_{arm}", T, s, pr[st][0], te)
            rec = {"arm": f"lstm_{arm}", "test": T, "seed": tag, "hidden": hdn, "steps": st,
                   "inner_objective": obj[k], "candidates": {f"{a}_{b}": o for (a, b), o in zip(cfgs, obj)},
                   "train_windows": int(len(X)), "refit_seconds": round(sec, 1)}
            with open(C.WORK / f"lstm_{arm}_chosen.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            log(f"[lstm {arm} {tag}] held out {T}: chose hidden {hdn}, {st} steps (inner {obj[k]:.4f}); refit {sec:.0f} s")
    log(f"[lstm {arm}] done in {(time.perf_counter() - t_arm) / 60:.1f} min")


def smoke():
    """Tiny end-to-end run on TRAINING scenes only (Hotel, Zara1 -> predict Zara2 windows); prints shapes and
    times, never a score. CPU, 4 threads."""
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    data = C.scene_rows()
    tr_rows = pd.concat([data["hotel"].sample(200, random_state=0), data["zara1"].sample(200, random_state=0)])
    ev_rows = data["zara2"].sample(200, random_state=0)
    tk = {s: C.Tracks(s) for s in ("hotel", "zara1", "zara2")}
    Xa, Ya = build(data["hotel"].sample(200, random_state=0), tk["hotel"])
    Xb, Yb = build(data["zara1"].sample(200, random_state=0), tk["zara1"])
    X, Y = np.concatenate([Xa, Xb]), np.concatenate([Ya, Yb])
    Xe, _ = build(ev_rows, tk["zara2"])
    print(f"smoke: export {time.perf_counter() - t0:.1f} s; X {X.shape}, Y {Y.shape} (NaN targets {np.isnan(Y).mean():.3f}), "
          f"eval X {Xe.shape}; rows used {len(tr_rows)} train / {len(ev_rows)} eval")
    assert np.allclose(Y[:, -1], np.concatenate([data['hotel'].sample(200, random_state=0)[['ddx', 'ddy']].to_numpy(),
                                                 data['zara1'].sample(200, random_state=0)[['ddx', 'ddy']].to_numpy()]),
                       atol=1e-5), "step-5 target != ddx, ddy"
    steps = int(np.ceil(len(X) / BATCH))           # one epoch
    t1 = time.perf_counter()
    pr, sec = train_eval(X, Y, [Xe], 32, {steps}, "cpu", log=print)
    Q = pr[steps][0]
    print(f"smoke: one epoch = {steps} steps in {sec:.2f} s ({1000 * sec / steps:.0f} ms/step on CPU); "
          f"Q {Q.shape}, sorted {bool((np.diff(Q, axis=-1) >= 0).all())}, finite {bool(np.isfinite(Q).all())}; "
          f"total {time.perf_counter() - t0:.1f} s. No score computed.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--arm", choices=["all", "same"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--folds", nargs="*", default=C.SCENES)
    a = ap.parse_args()
    if a.smoke:
        smoke()
    else:
        run_arm(a.arm, a.device, a.folds)


if __name__ == "__main__":
    main()
