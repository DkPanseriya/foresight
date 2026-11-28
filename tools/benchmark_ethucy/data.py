"""Standard ETH/UCY windows, f4 features and residual targets (plan: docs/BENCHMARK_ETHUCY.md).

Windows replicate Social-GAN's TrajectoryDataset (sgan commit 691231e, sgan/data/trajectories.py) exactly:
per file, the sorted distinct frames; windows of 20 consecutive distinct frames sliding by one; a person counts only
when present in all 20 frames; a window is kept only when MORE than min_ped = 1 people count. Files of a folder are
taken in sorted order (as os.listdir returned them for the count check).

Features (information parity): for each kept window, only its first 8 frames (the observed 3.2 s) are handed to
foresight.core.features.build_rows(query_only=True). The forward Kalman filter therefore starts inside the window and
never sees a frame after the last observed one; neighbours are the people seen at the last observed frame, with their
filter state from the observed frames only. Targets (12 future steps) are computed here, outside build_rows.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from foresight.core import features as F  # noqa: E402

DATA = ROOT / "data/eth_ucy_std"
CACHE = DATA / "cache"
DT, OBS, PRED = 0.4, 8, 12
SEQ = OBS + PRED
MIN_PED = 1
FOLDS = ["eth", "hotel", "univ", "zara1", "zara2"]
KALMAN = {"kalman_q": 0.1, "kalman_r": 0.1}     # data/<scene>/kalman.json: ETH's from Hotel, Hotel's from ETH; others copied
HORIZONS = DT * np.arange(1, PRED + 1)          # 0.4 ... 4.8 s
# context groups: the files that define each benchmark scene's test set (zara03 and uni_examples: "all rows" arms only)
SCENE_OF = {"biwi_eth": "eth", "biwi_hotel": "hotel", "crowds_zara01": "zara1", "crowds_zara02": "zara2",
            "students001": "univ", "students003": "univ", "crowds_zara03": "extra", "uni_examples": "extra"}


def read_file(path):
    rows = [[float(v) for v in line.strip().split("\t")] for line in open(path) if line.strip()]
    return np.asarray(rows)


def windows(data, min_ped=MIN_PED):
    """Social-GAN windows of one file. Returns a list of (idx, frames[20], focal ids, obs [m,8,2], fut [m,12,2], obs_rows)
    where obs_rows holds every detection of the window's first 8 frames (frame position k, id, x, y)."""
    frames = np.unique(data[:, 0])
    fi = np.searchsorted(frames, data[:, 0])
    order = np.argsort(fi, kind="stable")             # Social-GAN concatenates per frame, file order within a frame
    data, fi = data[order], fi[order]
    starts = np.searchsorted(fi, np.arange(len(frames) + 1))
    out = []
    n_seq = int(np.ceil((len(frames) - SEQ + 1) / 1))
    for idx in range(0, n_seq + 1):
        if idx + SEQ > len(frames):
            continue                                  # Social-GAN's last idx: a short slice, nobody spans 20 frames
        sub, sfi = data[starts[idx]:starts[idx + SEQ]], fi[starts[idx]:starts[idx + SEQ]] - idx
        focal, obs, fut = [], [], []
        for pid in np.unique(sub[:, 1]):
            m = sub[:, 1] == pid
            k = sfi[m]
            if k[0] != 0 or k[-1] != SEQ - 1:
                continue
            if m.sum() != SEQ:
                raise SystemExit(f"person {pid} has a gap or a duplicate inside window {idx} (Social-GAN would crash)")
            xy = np.around(sub[m][:, 2:4], 4)
            focal.append(pid); obs.append(xy[:OBS]); fut.append(xy[OBS:])
        if len(focal) > min_ped:
            ob = sfi < OBS
            out.append((idx, frames[idx:idx + SEQ], np.array(focal), np.array(obs), np.array(fut),
                        np.column_stack([sfi[ob], sub[ob][:, 1:4]])))
    return out


def features_for_window(obs_rows, focal):
    """f4 rows at the last observed frame for the focal people, from the 8 observed frames only."""
    k, pid, x, y = obs_rows.T
    tr = pd.DataFrame({"episode": 0, "t": np.round(k * DT, 3), "agent_id": pid.astype(int), "kind": "person",
                       "is_ego": 0, "x": x, "y": y, "vx": 0.0, "vy": 0.0, "radius": 0.25, "regime": "std"})
    meta = {"dt": DT, "bounds": None, **KALMAN}
    rows = F.build_rows(tr, None, meta, horizons=(DT,), noise=0.0, query_only=True)
    rows = rows.set_index("agent_id").loc[focal.astype(int)].reset_index()
    if not np.isclose(rows["t"], (OBS - 1) * DT).all():
        raise SystemExit("feature row not at the last observed frame")
    return rows


def build_file(path, force=False):
    """All windows of one file with features, cached in data/eth_ucy_std/cache/<name>.npz (untracked)."""
    path = Path(path)
    c = CACHE / f"{path.stem}.npz"
    if c.exists() and not force:
        return dict(np.load(c, allow_pickle=False))
    t0 = time.perf_counter()
    W = windows(read_file(path))
    X, st, win, pid, obs, fut, nn = [], [], [], [], [], [], []
    for idx, _, focal, ob, fu, orows in W:
        r = features_for_window(orows, focal)
        X.append(F.X_of(r)); st.append(r[["px", "py", "vx", "vy", "theta"]].to_numpy(float))
        win += [idx] * len(focal); pid += list(focal); obs.append(ob); fut.append(fu)
        nn += [len(np.unique(orows[orows[:, 0] == OBS - 1, 1])) - 1] * len(focal)
    d = {"X": np.concatenate(X), "state": np.concatenate(st), "win": np.array(win), "pid": np.array(pid),
         "obs": np.concatenate(obs), "fut": np.concatenate(fut), "n_neigh": np.array(nn),
         "n_windows": np.array(len(W))}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(c, **d)
    print(f"  {path.name}: {len(W)} windows, {len(d['pid'])} cases, {time.perf_counter() - t0:.0f} s", flush=True)
    return d


def folder(fold, split):
    """Concatenate the files of data/eth_ucy_std/<fold>/<split>/ in sorted order. Adds 'file' and 'scene' per case."""
    parts = []
    for p in sorted((DATA / fold / split).glob("*.txt")):
        d = build_file(p)
        base = p.stem.replace("_train", "").replace("_val", "")
        d["file"] = np.array([p.stem] * len(d["pid"]))
        d["scene"] = np.array([SCENE_OF[base]] * len(d["pid"]))
        d["n_windows"] = np.array([int(d["n_windows"])])
        parts.append(d)
    keys = [k for k in parts[0] if k != "n_windows"]
    out = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    out["n_windows"] = int(sum(int(p["n_windows"][0]) for p in parts))
    return out


# ------------------------------------------------------------------------------------- targets and reconstruction
def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], -2)       # world -> agent, as features._rot


def residuals(state, fut):
    """True agent-frame residual to the row's Kalman constant velocity at each future step: [n, 12, 2]."""
    p, v, R = state[:, None, 0:2], state[:, None, 2:4], rot(state[:, 4])
    d = fut - p - v * HORIZONS[None, :, None]
    return np.einsum("nij,nkj->nki", R, d)


def to_world(state, dd):
    """Agent-frame residuals [n, ..., 12, 2] -> world positions, inverse of residuals()."""
    p, v, R = state[:, 0:2], state[:, 2:4], rot(state[:, 4])
    extra = dd.ndim - 3
    sh = (len(p),) + (1,) * extra
    base = p.reshape(sh + (1, 2)) + v.reshape(sh + (1, 2)) * HORIZONS.reshape((1,) * (extra + 1) + (PRED, 1))
    return base + np.einsum("nji,n...kj->n...ki", R, dd)                      # R^T dd


def ade_fde(pred, fut):
    """pred [n, ..., 12, 2], fut [n, 12, 2] -> ADE, FDE per case (and per sample if a sample axis is present)."""
    f = fut.reshape((len(fut),) + (1,) * (pred.ndim - 3) + fut.shape[1:])
    e = np.linalg.norm(pred - f, axis=-1)
    return e.mean(-1), e[..., -1]


if __name__ == "__main__":
    for fold in FOLDS:
        for split in ("test", "train", "val"):
            d = folder(fold, split)
            print(fold, split, d["n_windows"], len(d["pid"]), flush=True)
