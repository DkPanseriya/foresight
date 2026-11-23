"""Shared data protocol for the neural baselines (plan: docs/BASELINES_NEURAL.md).

Everything a neural arm sees or is scored on comes from here:
- the test rows and context rows are drawn by `load()` and the same `sample()` calls as tools/loso5.py
  (imported, not copied);
- each row (episode, t, agent_id) gets a sequence window cut from data/<scene>/tracks.csv inside the same
  60 s episode: the observed positions at t - 2.0 s ... t (6 points on the native 0.4 s grid, the window the
  f4 history features summarise) and the true positions at t + 0.4 s ... t + 4.8 s (12 steps, NaN where the
  person has left);
- every model output at +2 s goes through `to_residual()` (world position -> residual to constant velocity in
  the agent's own frame), and quantiles are taken per axis AFTER that mapping (`quantiles_from_samples`,
  `quantiles_from_gaussian`).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)                                    # load() reads data/<scene> relative to the repo root
from foresight.core import features as F  # noqa: E402
from tools.loso5 import H, N_CTX, N_TEST, QS, SCENES, SEEDS, load, scores  # noqa: E402,F401

DT = 0.4                                          # native ETH/UCY annotation step = project grid (no resampling)
K_OBS = max(1, round(F.OBS_STEP / DT))            # = 1 at dt 0.4 s: f4 history samples are 0.4 s apart
N_OBS = F.N_HIST * K_OBS + 1                      # = 6 observed points, t - 2.0 s ... t
H_STEP = round(H / DT)                            # = 5: +2.0 s is future step 5
N_FUT = 12                                        # 4.8 s, the ETH/UCY standard horizon (training targets)
N_NEI = 3                                         # nearest neighbours given to the LSTM (as f4's n0..n2)
WORK = ROOT / "results/neural_baselines"
# NB_DRY=<dir>: plumbing dry run (pods/laptop). Pools are cut to 300 rows per scene, "test rows" are 50 rows drawn
# with random_state 99 (not the LOSO5 test rows), outputs go to <dir>; nothing is ever scored in this mode.
DRY = os.environ.get("NB_DRY")
if DRY:
    WORK = Path(DRY)


def rot(theta):
    """World -> agent frame rotation matrices, [n, 2, 2] (same convention as features._rot)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], -2)


def to_residual(rows, xy, h=H):
    """World positions predicted for t + h -> residual to constant velocity in the agent frame.

    rows: DataFrame with px, py, vx, vy, theta (the row's Kalman state, as in build_rows).
    xy: [n, ..., 2] world positions (any number of sample axes between n and 2). Returns the same shape."""
    p = rows[["px", "py"]].to_numpy(float); v = rows[["vx", "vy"]].to_numpy(float)
    R = rot(rows["theta"].to_numpy(float))
    extra = xy.ndim - 2
    base = (p + v * h).reshape((len(p),) + (1,) * extra + (2,))
    d = xy - base
    return np.einsum("nij,n...j->n...i", R, d)


def quantiles_from_samples(dd, qs=QS):
    """dd: [n, S, 2] agent-frame residual samples -> [n, 2, len(qs)] per-axis quantiles (sorted)."""
    Q = np.quantile(dd, qs, axis=1)               # [len(qs), n, 2]
    return np.sort(np.transpose(Q, (1, 2, 0)), axis=-1)


def quantiles_from_gaussian(rows, mu_world, cov_world, qs=QS, h=H):
    """Bivariate Gaussian in world coordinates -> per-axis marginal quantiles of the agent-frame residual.
    The mean goes through to_residual; the covariance is rotated (R S R^T) before taking marginals."""
    from scipy.stats import norm
    m = to_residual(rows, mu_world, h)            # [n, 2]
    R = rot(rows["theta"].to_numpy(float))
    S = np.einsum("nij,njk,nlk->nil", R, cov_world, R)
    sd = np.sqrt(np.clip(np.stack([S[:, 0, 0], S[:, 1, 1]], -1), 0, None))
    z = norm.ppf(np.asarray(qs))
    return m[:, :, None] + sd[:, :, None] * z[None, None, :]


# ------------------------------------------------------------------------------------------- rows
def scene_rows():
    """{scene: rows at h = 2.0 s} exactly as tools/loso5.py builds them (person column included)."""
    d = {s: load(s) for s in SCENES}
    return {s: v.sample(300, random_state=1) for s, v in d.items()} if DRY else d


def test_rows(data, test):
    if DRY:
        return data[test].sample(50, random_state=99).reset_index(drop=True)
    return data[test].sample(min(N_TEST, len(data[test])), random_state=0).reset_index(drop=True)


def ctx_rows(data, test, seed):
    train = [s for s in SCENES if s != test]
    return pd.concat([data[s].sample(N_CTX // len(train), random_state=seed) for s in train], ignore_index=True)


def ctx_rows_by_scene(data, test, seed):
    """The same context rows, kept per training scene (for inner leave-one-training-scene-out)."""
    train = [s for s in SCENES if s != test]
    return {s: data[s].sample(N_CTX // len(train) if not DRY else 50, random_state=seed) for s in train}


# ------------------------------------------------------------------------------------------- tracks
class Tracks:
    """Raw annotated positions of one scene as arrays per episode: P[ep] is [S, A, 2] (NaN = absent)."""

    def __init__(self, scene):
        tr = pd.read_csv(ROOT / f"data/{scene}/tracks.csv")
        self.scene = scene
        self.P, self.aidx, self.agents = {}, {}, {}
        for ep, g in tr.groupby("episode"):
            steps = np.round(g["t"].to_numpy() / DT).astype(int)
            ag = np.sort(g["agent_id"].unique())
            ai = {a: i for i, a in enumerate(ag)}
            P = np.full((steps.max() + 1, len(ag), 2), np.nan)
            P[steps, g["agent_id"].map(ai).to_numpy()] = g[["x", "y"]].to_numpy(float)
            self.P[ep], self.aidx[ep], self.agents[ep] = P, ai, ag

    def gaps(self):
        """Number of (episode, agent) tracks with a hole inside them (should be 0)."""
        bad = 0
        for P in self.P.values():
            ok = ~np.isnan(P[:, :, 0])
            for a in range(P.shape[1]):
                idx = np.flatnonzero(ok[:, a])
                bad += int(len(idx) and (idx[-1] - idx[0] + 1 != len(idx)))
        return bad


def windows(rows, tracks, n_nei=N_NEI):
    """Sequence windows for rows (one scene). Returns dict of arrays, world coordinates:
    past [n, N_OBS, 2], fut [n, N_FUT, 2] (NaN where absent), nei [n, n_nei, N_OBS, 2] (NaN = absent),
    the n_nei nearest other people present at t (raw positions), ordered by distance at t."""
    n = len(rows)
    past = np.full((n, N_OBS, 2), np.nan); fut = np.full((n, N_FUT, 2), np.nan)
    nei = np.full((n, n_nei, N_OBS, 2), np.nan)
    eps, ts, ags = rows["episode"].to_numpy(), rows["t"].to_numpy(), rows["agent_id"].to_numpy()
    for i in range(n):
        P = tracks.P[eps[i]]; a = tracks.aidx[eps[i]][ags[i]]; s = int(round(ts[i] / DT))
        past[i] = P[s - N_OBS + 1:s + 1, a]
        hi = min(P.shape[0], s + N_FUT + 1)
        fut[i, :hi - s - 1] = P[s + 1:hi, a]
        here = np.flatnonzero(~np.isnan(P[s, :, 0]))
        here = here[here != a]
        if len(here):
            d = np.linalg.norm(P[s, here] - P[s, a], axis=1)
            for j, b in enumerate(here[np.argsort(d)][:n_nei]):
                nei[i, j] = P[s - N_OBS + 1:s + 1, b]
    return {"past": past, "fut": fut, "nei": nei}


def step_residuals(rows, fut):
    """True agent-frame residual to constant velocity at every future step: [n, N_FUT, 2] (NaN = absent)."""
    out = np.full(fut.shape, np.nan)
    for j in range(fut.shape[1]):
        out[:, j] = to_residual(rows, fut[:, j], h=(j + 1) * DT)
    return out


# ------------------------------------------------------------------------------------------- checks
def check_rows(data, verbose=True):
    """Stop (raise) unless the test rows and persons equal results/loso5_rows.csv and the stored constant-velocity
    error equals |Y| row by row (as the checks in tools/baselines_tuned.py)."""
    if DRY:
        print("  NB_DRY: row checks skipped (dry run, nothing is scored)"); return
    old = pd.read_csv(ROOT / "results/loso5_rows.csv")
    for s in SCENES:
        te = test_rows(data, s)
        Y = te[["ddx", "ddy"]].to_numpy(float)
        for seed in SEEDS:
            o = old[(old.scene == s) & (old.seed == seed) & (old.model == "cv")].sort_values("row")
            if len(o) != len(te) or (o.person.to_numpy() != te.person.to_numpy()).any():
                raise SystemExit(f"CHECK FAILED: test rows/persons differ from results/loso5_rows.csv ({s}, {seed})")
            dy = np.abs(o.err.to_numpy() - np.linalg.norm(Y, axis=1)).max()
            if dy > 1e-9:
                raise SystemExit(f"CHECK FAILED: stored cv err != |Y| ({s}, seed {seed}, max diff {dy:.1e})")
        if verbose:
            print(f"  rows {s}: {len(te)} test rows, persons match loso5_rows.csv (3 seeds), cv err = |Y|", flush=True)


def check_mapping(rows):
    """to_residual of the true position must reproduce ddx, ddy (the map every neural output goes through)."""
    dd = to_residual(rows, rows[["true_x", "true_y"]].to_numpy(float))
    d = np.abs(dd - rows[["ddx", "ddy"]].to_numpy(float)).max()
    if d > 1e-9:
        raise SystemExit(f"CHECK FAILED: to_residual round trip max diff {d:.1e}")
    return d


def check_windows(rows, w):
    """The window must hold 6 observed points, the true +2.0 s position must be future step 5, and the row's
    true position must equal the raw track (ties the export to the rows)."""
    if np.isnan(w["past"]).any():
        raise SystemExit("CHECK FAILED: a row has a missing point in its 2.0 s observed window")
    d = np.abs(w["fut"][:, H_STEP - 1] - rows[["true_x", "true_y"]].to_numpy(float)).max()
    if not d < 1e-9:
        raise SystemExit(f"CHECK FAILED: future step {H_STEP} != true_x/true_y (max diff {d})")
    return d


def run_checks(data=None, tracks=None):
    data = data or scene_rows()
    print(f"window: K_OBS={K_OBS}, N_OBS={N_OBS} points ({(N_OBS - 1) * DT:.1f} s), +{H:.1f} s = step {H_STEP}")
    check_rows(data)
    tracks = tracks or {s: Tracks(s) for s in SCENES}
    for s in SCENES:
        # holes are allowed (Univ episode 3, person 207 misses one step); build_rows restarts the Kalman filter
        # there and makes no row whose window crosses it, and check_windows() below enforces the same for the
        # neural windows. The Trajectron++ export splits such a track into two nodes.
        g = tracks[s].gaps()
        d1 = check_mapping(data[s])
        w = windows(data[s], tracks[s])
        d2 = check_windows(data[s], w)
        print(f"  tracks {s}: {len(data[s])} rows, {g} track(s) with a hole, mapping round trip {d1:.1e}, "
              f"step-5 = truth {d2:.1e}", flush=True)
    print("checks passed", flush=True)
    return data, tracks


# ------------------------------------------------------------------------------------------- outputs
def savez_atomic(path, **arrays):
    """np.savez_compressed to a temporary file, then rename: a run stopped by `timeout` never leaves half a file."""
    path = Path(path); tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def save_q(arm, test, seed, Q, rows, epochs=-1):
    """Raw quantile array of one arm for one (held-out scene, seed): results/neural_baselines/q/<arm>_<scene>_s<seed>.npz.
    `epochs` is the training length (-1 when the arm chooses it by inner validation, as the LSTM does); the scorer
    refuses an arm whose folds were trained for different lengths."""
    d = WORK / "q"; d.mkdir(parents=True, exist_ok=True)
    savez_atomic(d / f"{arm}_{test}_s{seed}.npz", Q=Q, person=rows["person"].to_numpy().astype(str),
                 episode=rows["episode"].to_numpy(), t=rows["t"].to_numpy(),
                 agent_id=rows["agent_id"].to_numpy(), epochs=np.array(epochs))


def non_test(data, scene, n, seed=0):
    """n rows of a scene that are NOT among its LOSO5 test rows (for smokes and plumbing gates)."""
    te = set(test_rows(data, scene).person + "@" + test_rows(data, scene).t.astype(str))
    d = data[scene]
    keep = ~(d.person + "@" + d.t.astype(str)).isin(te)
    return d[keep].sample(min(n, int(keep.sum())), random_state=seed).reset_index(drop=True)


def gate(name, rows, point_dd, factor=2.0):
    """Plumbing gate, fixed in the plan: on training-scene rows, the arm's +2.0 s median error must be within
    `factor` x constant velocity's median error (|ddx, ddy|). A frame or step bug gives errors of metres."""
    Y = rows[["ddx", "ddy"]].to_numpy(float)
    e_arm = float(np.median(np.linalg.norm(point_dd - Y, axis=1))); e_cv = float(np.median(np.linalg.norm(Y, axis=1)))
    ok = e_arm <= factor * e_cv
    msg = (f"[gate {name}] training rows {len(rows)}: median +2.0 s error {e_arm:.3f} m vs constant velocity "
           f"{e_cv:.3f} m -> {'pass' if ok else 'FAIL (arm recorded as failed, not scored)'}")
    print(msg, flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with open(WORK / "gates.log", "a", encoding="utf-8") as f:
        f.write(msg + "\n")
    return ok


def has_q(arm, test, seed):
    return (WORK / "q" / f"{arm}_{test}_s{seed}.npz").exists()


if __name__ == "__main__":
    run_checks()
