"""Arm b: Trajectron++ (StanfordASL/Trajectron-plus-plus, pinned commit, patched; plan: docs/BASELINES_NEURAL.md).

Needs the cloned repository (TRAJECTRON_DIR, default ../third_party/Trajectron-plus-plus, outside this repo) with
patches/trajectron.patch applied. Its code is imported or run as a subprocess, never copied here.

    python -m tools.neural_baselines.trajectron_arm export  --fold eth [--same 0] [--hist 5]
    python -m tools.neural_baselines.trajectron_arm train   --fold eth --epochs 100 [--same 0] [--hist 5] [--device cuda:0]
    python -m tools.neural_baselines.trajectron_arm predict --fold eth [--same 0] [--hist 5]
    python -m tools.neural_baselines.trajectron_arm smoke   # CPU, training scenes only: export, 1 tiny epoch, predict, no score

Data: one Trajectron++ Scene per 60 s episode of data/<scene>/tracks.csv (dt 0.4 s, world metres, not mean-centred:
the model works on positions relative to the current one), one PEDESTRIAN node per person track (a track with a
hole is split in two, as build_rows restarts its filter there). Training scenes carry the authors' 24 rotations
(0, 15, ..., 345 degrees) for --augment, as in experiments/pedestrians/process_data.py.
Config: the authors' experiments/pedestrians/models/<fold>_attention_radius_3/config.json, with
maximum_history_length = --hist (5 = the 6-point, 2.0 s window of every arm; 7 = the authors' 8 points).
Output: 2,000 samples per test row from the full distribution (z and GMM sampled, full_dist=True); position at
future step 5 (+2.0 s) -> to_residual -> per-axis quantiles.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tools.neural_baselines import common as C
from tools.neural_baselines import traj_aug

TDIR = Path(os.environ.get("TRAJECTRON_DIR", C.ROOT.parent / "third_party/Trajectron-plus-plus")).resolve()
N_SAMPLES = 2000 if not C.DRY else 100                 # NB_DRY plumbing runs only: fewer samples
# prediction batching (memory only; same model, but other chunk sizes draw other random samples).
# Defaults 4 and 500 as pre-registered; the Univ fold of trajectron_all was predicted with NB_TS_CHUNK=1 NB_S_CHUNK=250
# after two CUDA out-of-memory errors (docs/BASELINES_NEURAL.md, Results; results/neural_baselines/pod_patch_chunks.diff).
TS_CHUNK, S_CHUNK = int(os.environ.get("NB_TS_CHUNK", 4)), int(os.environ.get("NB_S_CHUNK", 500))
PH = 12
STD = {"PEDESTRIAN": {"position": {"x": {"mean": 0, "std": 1}, "y": {"mean": 0, "std": 1}},
                      "velocity": {"x": {"mean": 0, "std": 2}, "y": {"mean": 0, "std": 2}},
                      "acceleration": {"x": {"mean": 0, "std": 1}, "y": {"mean": 0, "std": 1}}}}


def _imports():
    sys.path.insert(0, str(TDIR / "trajectron"))
    from environment import Environment, Node, Scene, derivative_of  # noqa
    return Environment, Node, Scene, derivative_of


def tag_of(fold, same, hist):
    return f"{fold}_h{hist}" + ("" if same is None else f"_same{same}")


def arm_of(same, hist):
    return "trajectron_" + ("all" if same is None else "same") + ("" if hist == 5 else f"_h{hist}")


def data_dir():
    d = C.WORK / "trajectron_data"; d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------------------------- export
def segments(P, a):
    """Consecutive present runs of agent a in P [S, A, 2]: list of (first_step, positions [m, 2])."""
    ok = ~np.isnan(P[:, a, 0]); idx = np.flatnonzero(ok)
    if not len(idx):
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1) + 1
    return [(int(r[0]), P[r, a]) for r in np.split(idx, cuts) if len(r) >= 2]


def node_id(aid, k):
    return str(aid) if k == 0 else f"{aid}_{k + 1}"


def make_scene(P, agents, name, lo=0, hi=None, augment=False):
    Environment, Node, Scene, derivative_of = _imports()
    hi = P.shape[0] if hi is None else hi
    P = P[lo:hi]
    cols = pd.MultiIndex.from_product([["position", "velocity", "acceleration"], ["x", "y"]])

    def nodes_for(Pr, sc, env_type):
        for a, aid in enumerate(agents):
            for k, (first, xy) in enumerate(segments(Pr, a)):
                x, y = xy[:, 0], xy[:, 1]
                vx, vy = derivative_of(x, C.DT), derivative_of(y, C.DT)
                ax, ay = derivative_of(vx, C.DT), derivative_of(vy, C.DT)
                d = pd.DataFrame({("position", "x"): x, ("position", "y"): y, ("velocity", "x"): vx,
                                  ("velocity", "y"): vy, ("acceleration", "x"): ax, ("acceleration", "y"): ay},
                                 columns=cols)
                n = Node(node_type=env_type, node_id=node_id(aid, k), data=d)
                n.first_timestep = first
                sc.nodes.append(n)

    env = Environment(node_type_list=["PEDESTRIAN"], standardization=STD)
    sc = Scene(timesteps=P.shape[0], dt=C.DT, name=name, aug_func=traj_aug.augment if augment else None)
    nodes_for(P, sc, env.NodeType.PEDESTRIAN)
    if augment:
        sc.augmented = []
        for ang in np.arange(0, 360, 15):
            al = ang * np.pi / 180
            M = np.array([[np.cos(al), -np.sin(al)], [np.sin(al), np.cos(al)]])
            Pr = np.einsum("ij,saj->sai", M, P)
            sa = Scene(timesteps=P.shape[0], dt=C.DT, name=name)
            nodes_for(Pr, sa, env.NodeType.PEDESTRIAN)
            sc.augmented.append(sa)
    return sc, env


def build_env(scenes):
    Environment, *_ = _imports()
    env = Environment(node_type_list=["PEDESTRIAN"], standardization=STD)
    env.attention_radius = {(env.NodeType.PEDESTRIAN, env.NodeType.PEDESTRIAN): 3.0}
    env.scenes = scenes
    return env


def export(fold, same=None, hist=5, tracks=None, data=None, episodes_cap=None):
    """Write <tag>_train.pkl (training scenes, augmented), <tag>_eval.pkl (one training episode, unused by the
    schedule but required by train.py) and <tag>_test.pkl (held-out scene episodes, no augmentation; only the
    test rows' (episode, step, node) are ever read from its predictions). Returns counts."""
    import dill
    tracks = tracks or {s: C.Tracks(s) for s in C.SCENES}
    train = [s for s in C.SCENES if s != fold]
    scenes, n_win = [], 0
    if same is None:
        for s in train:
            for ep, P in list(tracks[s].P.items())[:episodes_cap]:
                sc, _ = make_scene(P, tracks[s].agents[ep], f"{s}_{ep}", augment=True)
                scenes.append(sc)
    else:
        # "same data" for a sequence model: the 1,500 context rows' track segments, i.e. per context row one
        # snippet [t - 2.0 s, t + 4.8 s] of that person, plus the other people's positions up to t only (their
        # futures are cut, so they are context, never supervised). Supervised windows are counted below: at most
        # 5 per row (t - 1.6 s ... t, all inside the same segment), none when the person has < 12 future steps.
        data = data or C.scene_rows()
        ctx = C.ctx_rows_by_scene(data, fold, same)
        for s in train:
            for i, r in enumerate(ctx[s].itertuples()):
                P = tracks[s].P[r.episode]; st = int(round(r.t / C.DT))
                lo, hi = st - C.N_OBS + 1, min(P.shape[0], st + PH + 1)
                Ps = P[lo:hi].copy()
                ego = tracks[s].aidx[r.episode][r.agent_id]
                others = np.ones(Ps.shape[1], bool); others[ego] = False
                Ps[st - lo + 1:, others] = np.nan
                sc, _ = make_scene(Ps, tracks[s].agents[r.episode], f"{s}_{r.episode}_ctx{i}", augment=True)
                scenes.append(sc)
    for sc in scenes:                              # supervised windows: >= 1 history step and all 12 future steps
        for n in sc.nodes:
            n_win += max(0, n.timesteps - 1 - PH)
    out = data_dir(); tag = tag_of(fold, same, hist)
    with open(out / f"{tag}_train.pkl", "wb") as f:
        dill.dump(build_env(scenes), f, protocol=dill.HIGHEST_PROTOCOL)
    ep0 = next(iter(tracks[train[0]].P))
    sc, _ = make_scene(tracks[train[0]].P[ep0], tracks[train[0]].agents[ep0], f"{train[0]}_{ep0}")
    with open(out / f"{tag}_eval.pkl", "wb") as f:
        dill.dump(build_env([sc]), f, protocol=dill.HIGHEST_PROTOCOL)
    test_scenes = [make_scene(P, tracks[fold].agents[ep], f"{fold}_{ep}")[0]
                   for ep, P in list(tracks[fold].P.items())[:episodes_cap]]
    with open(out / f"{tag}_test.pkl", "wb") as f:
        dill.dump(build_env(test_scenes), f, protocol=dill.HIGHEST_PROTOCOL)
    print(f"[trajectron export {tag}] {len(scenes)} training scenes, {n_win} supervised windows "
          f"(ratio to 1,500 context rows: {n_win / 1500:.1f}); {len(test_scenes)} test scenes", flush=True)
    return {"train_scenes": len(scenes), "supervised_windows": n_win}


# --------------------------------------------------------------------------------------------- train
def _env(**extra):
    """Subprocess environment: the repo root on PYTHONPATH so dill can import traj_aug.augment."""
    pp = os.pathsep.join([str(C.ROOT)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))
    return dict(os.environ, PYTHONPATH=pp, **extra)


def config_path(fold, hist):
    src = TDIR / f"experiments/pedestrians/models/{fold}_attention_radius_3/config.json"
    cfg = json.loads(src.read_text())
    cfg["maximum_history_length"] = hist
    p = data_dir() / f"config_{fold}_h{hist}.json"
    p.write_text(json.dumps(cfg))
    return p


def model_dir(tag):
    hits = sorted(glob.glob(str(C.WORK / "trajectron_models" / f"models_*_{tag}")))
    return Path(hits[-1]) if hits else None


def train(fold, epochs, same=None, hist=5, device="cuda:0", workers=4, batch=256):
    tag = tag_of(fold, same, hist)
    md = model_dir(tag)
    if md and (md / f"model_registrar-{epochs}.pt").exists():
        print(f"[trajectron train {tag}] already trained ({md})"); return md
    cmd = [sys.executable, "train.py", "--conf", str(config_path(fold, hist)),
           "--data_dir", str(data_dir()), "--train_data_dict", f"{tag}_train.pkl", "--eval_data_dict", f"{tag}_eval.pkl",
           "--offline_scene_graph", "yes", "--preprocess_workers", str(workers), "--batch_size", str(batch),
           "--log_dir", str(C.WORK / "trajectron_models"), "--log_tag", f"_{tag}", "--train_epochs", str(epochs),
           "--eval_every", "1000000", "--vis_every", "1000000", "--save_every", str(epochs),
           "--augment", "--device", device, "--seed", "123"]
    t0 = time.perf_counter()
    print(f"[trajectron train {tag}] {' '.join(cmd)}", flush=True)
    with open(C.WORK / f"trajectron_train_{tag}.log", "w") as lf:
        subprocess.run(cmd, cwd=TDIR / "trajectron", check=True, stdout=lf, stderr=subprocess.STDOUT, env=_env())
    print(f"[trajectron train {tag}] {epochs} epochs in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    return model_dir(tag)


# --------------------------------------------------------------------------------------------- predict
def load_model(md, epoch, env, device="cpu"):
    _imports()
    import torch  # noqa
    from model.model_registrar import ModelRegistrar
    from model.trajectron import Trajectron
    reg = ModelRegistrar(str(md), device); reg.load_models(epoch)
    hp = json.loads((md / "config.json").read_text())
    tr = Trajectron(reg, hp, None, device); tr.set_environment(env); tr.set_annealing_params()
    return tr, hp


def predict_rows(tr, hp, env, rows, scene_name, tracks, n_samples=N_SAMPLES, seed=0, steps=(C.H_STEP,)):
    """Samples of the world position at the given future steps (default step 5 = +2.0 s) for each row:
    [n, n_samples, 2] for one step, [n, n_samples, len(steps), 2] for several."""
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    by_name = {sc.name: sc for sc in env.scenes}
    out = np.full((len(rows), n_samples, len(steps), 2), np.nan)
    rows = rows.reset_index(drop=True)
    rows["_s"] = np.round(rows["t"] / C.DT).astype(int)
    for ep, g in rows.groupby("episode"):
        sc = by_name[f"{scene_name}_{ep}"]
        if sc.temporal_scene_graph is None:
            sc.calculate_scene_graph(env.attention_radius, hp["edge_addition_filter"], hp["edge_removal_filter"])
        P = tracks.P[ep]
        pred = {}
        ts_all = np.unique(g["_s"].to_numpy())
        # memory grows with (people at the timesteps) x samples: a few timesteps and 500 samples per call
        for c in range(0, len(ts_all), TS_CHUNK):
            parts = []
            for _ in range(0, n_samples, S_CHUNK):
                with torch.no_grad():
                    parts.append(tr.predict(sc, ts_all[c:c + TS_CHUNK], PH, num_samples=min(S_CHUNK, n_samples),
                                            min_history_timesteps=1, min_future_timesteps=0, z_mode=False,
                                            gmm_mode=False, full_dist=True))
            for ts in parts[0]:
                pred[ts] = {n: np.concatenate([p[ts][n] for p in parts], axis=1)[:, :n_samples] for n in parts[0][ts]}
        for i, r in g.iterrows():
            a = tracks.aidx[ep][r.agent_id]
            k = [j for j, (f, xy) in enumerate(segments(P, a)) if f <= r._s < f + len(xy)][0]
            nid = node_id(r.agent_id, k)
            node = [n for n in pred.get(r._s, {}) if n.id == nid]
            if not node:
                raise SystemExit(f"no Trajectron++ prediction for {scene_name} ep {ep} step {r._s} node {nid}")
            out[i] = pred[r._s][node[0]][0][:, [k - 1 for k in steps], :]
    return out[:, :, 0] if len(steps) == 1 else out


def gate_env(scenes_rows, tracks):
    """Non-augmented env holding the episodes of the given {scene: rows}."""
    scs = [make_scene(tracks[s].P[ep], tracks[s].agents[ep], f"{s}_{ep}")[0]
           for s, r in scenes_rows.items() for ep in sorted(r.episode.unique())]
    return build_env(scs)


def frame_and_gate(tr, hp, data, tracks, scenes, name, n=150, n_samples=200):
    """Plumbing gate (plan, Checks 5) on rows of training scenes that are not LOSO5 test rows: +2.0 s median error
    of the sample median vs constant velocity, and the frame check (current position -> predicted step 1)."""
    gr = {s: C.non_test(data, s, n) for s in scenes}
    env = gate_env(gr, tracks)
    tr.set_environment(env)
    pts, step1, walk = [], [], []
    for s, r in gr.items():
        S = predict_rows(tr, hp, env, r, s, tracks[s], n_samples=n_samples, steps=(1, C.H_STEP))
        cur = np.stack([tracks[s].P[e][int(round(t / C.DT)), tracks[s].aidx[e][a]]
                        for e, t, a in zip(r.episode, r.t, r.agent_id)])
        prev = np.stack([tracks[s].P[e][int(round(t / C.DT)) - 1, tracks[s].aidx[e][a]]
                         for e, t, a in zip(r.episode, r.t, r.agent_id)])
        step1.append(np.linalg.norm(np.median(S[:, :, 0], axis=1) - cur, axis=1))
        walk.append(np.linalg.norm(cur - prev, axis=1))
        pts.append(np.median(C.to_residual(r, S[:, :, 1]), axis=1))
    print(f"[frame {name}] median distance current -> predicted step 1: {np.median(np.concatenate(step1)):.3f} m "
          f"(last observed step {np.median(np.concatenate(walk)):.3f} m)", flush=True)
    rows = pd.concat(list(gr.values()), ignore_index=True)
    return C.gate(name, rows, np.concatenate(pts))


def predict(fold, epochs, same=None, hist=5, device="cpu"):
    import dill
    tag = tag_of(fold, same, hist); arm = arm_of(same, hist)
    seeds = list(C.SEEDS) if same is None else [same]
    if all(C.has_q(arm, fold, s) for s in seeds):
        return
    data = C.scene_rows(); C.check_rows(data, verbose=False)
    _imports()                                     # dill needs Trajectron++'s modules to unpickle the env
    with open(data_dir() / f"{tag}_test.pkl", "rb") as f:
        env = dill.load(f, encoding="latin1")
    tr, hp = load_model(model_dir(tag), epochs, env, device)
    tracks = {s: C.Tracks(s) for s in C.SCENES}
    train = [s for s in C.SCENES if s != fold]
    if not frame_and_gate(tr, hp, data, tracks, train[:2], f"trajectron {tag}", n=150 if not C.DRY else 15):   # before test rows
        with open(C.WORK / "skipped.txt", "a") as fh:
            fh.write(f"{arm}: FAILED plumbing gate (fold {fold})\n")
        return
    tr.set_environment(env)
    te = C.test_rows(data, fold)
    t0 = time.perf_counter()
    S = predict_rows(tr, hp, env, te, fold, tracks[fold])
    Q = C.quantiles_from_samples(C.to_residual(te, S))
    for s in seeds:
        C.save_q(arm, fold, s, Q, te, epochs)
    print(f"[trajectron predict {tag}] {len(te)} rows x {N_SAMPLES} samples in {time.perf_counter() - t0:.0f} s", flush=True)


# --------------------------------------------------------------------------------------------- smoke
def smoke():
    """CPU, training scenes only: export 3 Hotel + 3 Zara1 episodes as a training env (fold 'eth' layout, never
    reading ETH rows), train 1 epoch with a tiny batch cap, predict 200 Zara2 rows (a training scene of fold ETH)
    with 50 samples. Prints shapes and times; computes no score."""
    import dill
    t0 = time.perf_counter()
    tk = {s: C.Tracks(s) for s in ("hotel", "zara1", "zara2")}
    scenes = []
    for s in ("hotel", "zara1"):
        for ep, P in list(tk[s].P.items())[:3]:
            scenes.append(make_scene(P, tk[s].agents[ep], f"{s}_{ep}", augment=True)[0])
    out = data_dir()
    with open(out / "smoke_h5_train.pkl", "wb") as f:
        dill.dump(build_env(scenes), f, protocol=dill.HIGHEST_PROTOCOL)
    with open(out / "smoke_h5_eval.pkl", "wb") as f:
        dill.dump(build_env(scenes[:1]), f, protocol=dill.HIGHEST_PROTOCOL)
    data = C.scene_rows()
    rows = C.non_test(data, "zara2", 200)
    eps = sorted(rows.episode.unique())
    with open(out / "smoke_h5_test.pkl", "wb") as f:
        dill.dump(build_env([make_scene(tk["zara2"].P[e], tk["zara2"].agents[e], f"zara2_{e}")[0] for e in eps]), f,
                  protocol=dill.HIGHEST_PROTOCOL)
    print(f"smoke: export {time.perf_counter() - t0:.1f} s ({len(scenes)} training scenes, 24 rotations each)", flush=True)
    cfg = config_path("eth", 5)
    cmd = [sys.executable, "train.py", "--conf", str(cfg), "--data_dir", str(out), "--train_data_dict",
           "smoke_h5_train.pkl", "--eval_data_dict", "smoke_h5_eval.pkl", "--offline_scene_graph", "yes",
           "--preprocess_workers", "0", "--batch_size", "64", "--log_dir", str(C.WORK / "trajectron_models"),
           "--log_tag", "_smoke_h5", "--train_epochs", "1", "--eval_every", "1000000", "--vis_every", "1000000",
           "--save_every", "1", "--augment", "--device", "cpu", "--seed", "123"]
    t1 = time.perf_counter()
    r = subprocess.run(cmd, cwd=TDIR / "trajectron", capture_output=True, text=True,
                       env=_env(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4"))
    (C.WORK / "trajectron_smoke_train.log").write_text(r.stdout + r.stderr)
    if r.returncode:
        print((r.stdout + r.stderr)[-3000:]); raise SystemExit("smoke: Trajectron++ train.py failed")
    print(f"smoke: train.py 1 epoch on CPU in {time.perf_counter() - t1:.0f} s (log results/neural_baselines/"
          f"trajectron_smoke_train.log)", flush=True)
    with open(out / "smoke_h5_test.pkl", "rb") as f:
        env = dill.load(f, encoding="latin1")
    tr, hp = load_model(model_dir("smoke_h5"), 1, env, "cpu")
    t2 = time.perf_counter()
    S = predict_rows(tr, hp, env, rows, "zara2", tk["zara2"], n_samples=50)
    Q = C.quantiles_from_samples(C.to_residual(rows.reset_index(drop=True), S))
    print(f"smoke: predict {len(rows)} rows x 50 samples in {time.perf_counter() - t2:.1f} s; samples {S.shape}, "
          f"Q {Q.shape}, finite {bool(np.isfinite(Q).all())}; max_hl {hp['maximum_history_length']}", flush=True)
    frame_and_gate(tr, hp, data, tk, ["zara2"], "trajectron smoke (Zara2 rows outside the test set)", n=60, n_samples=50)
    print("smoke: no test row touched.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "train", "predict", "smoke"])
    ap.add_argument("--fold", choices=C.SCENES)
    ap.add_argument("--same", type=int, default=None)
    ap.add_argument("--hist", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "smoke":
        smoke()
    elif a.cmd == "export":
        export(a.fold, a.same, a.hist)
    elif a.cmd == "train":
        train(a.fold, a.epochs, a.same, a.hist, a.device, a.workers)
    else:
        predict(a.fold, a.epochs, a.same, a.hist, "cuda:0" if a.device.startswith("cuda") else "cpu")


if __name__ == "__main__":
    main()
