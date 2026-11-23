"""Tuned gradient-boosting baselines on the five-scene leave-one-out test (plan: docs/BASELINES_TUNED.md, fixed
before any tuned model was scored on a test row).

    python tools/baselines_tuned.py --pilot         # fit times on training rows only; prints no score
    python tools/baselines_tuned.py --model lgbm    # checks, then tune + score the LightGBM arms
    python tools/baselines_tuned.py --model cat     # same for CatBoost (can run beside the LightGBM job)
    python tools/baselines_tuned.py --report        # checks, paired bootstrap, verdict, results/baselines_tuned*.csv

No TabPFN call of any kind: TabPFN's per-row scores are read from results/loso5_rows.csv.
Design, metrics, test rows and context rows are those of tools/loso5.py (imported, not copied).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)                                   # load() reads data/<scene> relative to the repo root
from foresight.core import features as F  # noqa: E402
from foresight.core import models as M  # noqa: E402
from tools.loso5 import N_CTX, N_TEST, QS, SCENES, SEEDS, boot, load, scores  # noqa: E402

THREADS = 4
CACHE = ROOT / "results/baselines_tuned_cache"
# candidates per model and arm, fixed from the timing pilot before any test row was scored (the `same` list is
# the first N_SAME of the same sequence)
N_ALL = {"lgbm": 16, "cat": 16}
N_SAME = {"lgbm": 8, "cat": 8}
REPRO_TOL = 1e-9                                 # lgbm_all rerun vs stored is90, max |diff| per scene
METRICS = ("joint90", "is90", "err", "width90")


# ---------------------------------------------------------------- search spaces (candidate 0 = the fixed setting)
def candidates(kind, n):
    """The first n candidates of a fixed random sequence (seed 0); candidate k does not depend on n."""
    rng = np.random.default_rng(0)
    if kind == "lgbm":
        c = [dict(n_estimators=100, num_leaves=31, min_child_samples=50, learning_rate=0.05,
                  subsample=1.0, colsample_bytree=1.0, reg_lambda=0.0)]          # = M.make("lgbm:m50:n100")
        while len(c) < n:
            c.append(dict(n_estimators=int(rng.choice([100, 200, 400, 800])),
                          num_leaves=int(rng.choice([7, 15, 31, 63])),
                          min_child_samples=int(rng.choice([10, 20, 50, 100, 200])),
                          learning_rate=round(float(np.exp(rng.uniform(np.log(0.01), np.log(0.2)))), 5),
                          subsample=float(rng.choice([0.6, 0.8, 1.0])),
                          colsample_bytree=float(rng.choice([0.6, 0.8, 1.0])),
                          reg_lambda=float(rng.choice([0.0, 0.1, 1.0, 10.0]))))
    else:
        c = [dict(iterations=500, depth=6, learning_rate=0.05, l2_leaf_reg=3.0)]   # CatBoost defaults, 500 trees
        while len(c) < n:
            c.append(dict(iterations=int(rng.choice([200, 400, 600])),
                          depth=int(rng.choice([4, 5, 6, 7])),
                          learning_rate=round(float(np.exp(rng.uniform(np.log(0.02), np.log(0.2)))), 5),
                          l2_leaf_reg=round(float(np.exp(rng.uniform(np.log(1.0), np.log(10.0)))), 4)))
    return c[:n]


def fit_predict(kind, cfg, Xtr, Ytr, Xs):
    """Fit on (Xtr, Ytr[:, 0..1]) and return one [n, 2, 5] quantile array per X in Xs, quantiles sorted."""
    outs = [np.zeros((len(X), 2, len(QS))) for X in Xs]
    if kind == "lgbm":
        from lightgbm import LGBMRegressor
        for ax in range(2):
            for j, q in enumerate(QS):          # one model per (axis, quantile), as foresight/core/models.py
                m = LGBMRegressor(objective="quantile", alpha=q, subsample_freq=1, random_state=0,
                                  n_jobs=THREADS, verbose=-1, **cfg).fit(Xtr, Ytr[:, ax])
                for o, X in zip(outs, Xs):
                    o[:, ax, j] = m.predict(X)
    else:
        from catboost import CatBoostRegressor
        loss = "MultiQuantile:alpha=" + ",".join(str(q) for q in QS)
        for ax in range(2):                     # one MultiQuantile model per axis (all five quantiles)
            m = CatBoostRegressor(loss_function=loss, random_seed=0, thread_count=THREADS, verbose=0,
                                  allow_writing_files=False, **cfg).fit(Xtr, Ytr[:, ax])
            for o, X in zip(outs, Xs):
                o[:, ax, :] = m.predict(X)
    for o in outs:
        o.sort(axis=2)                          # no crossing quantiles
    return outs


def XY(d):
    return F.X_of(d), d[["ddx", "ddy"]].to_numpy(float)


def is90(Q, Y):
    return float(scores(Q, Y)["is90"].mean())


def wquantile(e, w, level):
    o = np.argsort(e); cw = np.cumsum(w[o]) / w.sum()
    return float(e[o][min(np.searchsorted(cw, level), len(e) - 1)])


def cqr_q(Qs, Ys):
    """Split-conformal correction per axis for the 5-95% interval: E = max(lo - y, y - hi) on out-of-fold rows,
    each training scene weighted equally; level 0.9 (1 + 1/n). Negative corrections (narrowing) are allowed."""
    n = sum(len(Y) for Y in Ys)
    w = np.concatenate([np.full(len(Y), 1.0 / len(Y)) for Y in Ys])
    out = []
    for ax in range(2):
        e = np.concatenate([np.maximum(Q[:, ax, 0] - Y[:, ax], Y[:, ax] - Q[:, ax, 4]) for Q, Y in zip(Qs, Ys)])
        out.append(wquantile(e, w, min(1.0, 0.9 * (1 + 1 / n))))
    return out


def apply_cqr(Q, qh):
    Q = Q.copy()
    for ax in range(2):
        Q[:, ax, 0] -= qh[ax]; Q[:, ax, 4] += qh[ax]
    Q.sort(axis=2)
    return Q


# ---------------------------------------------------------------- data and the two pre-registered checks
def setup():
    data = {s: load(s) for s in SCENES}
    tests = {s: data[s].sample(min(N_TEST, len(data[s])), random_state=0).reset_index(drop=True) for s in SCENES}
    return data, tests


def checks(data, tests):
    """Stop (raise) if the test rows or persons differ from results/loso5_rows.csv, or if the fixed lgbm_all
    does not reproduce the stored interval scores. Returns the rerun lgbm_all rows."""
    old = pd.read_csv(ROOT / "results/loso5_rows.csv")
    recs = []
    for s in SCENES:
        te = tests[s]; Yt = te[["ddx", "ddy"]].to_numpy(float)
        for seed in SEEDS:
            o = old[(old.scene == s) & (old.model == "tabpfn") & (old.seed == seed)].sort_values("row")
            assert len(o) == len(te) and (o.person.to_numpy() == te.person.to_numpy()).all(), f"{s}: persons differ"
        cv = old[(old.scene == s) & (old.model == "cv") & (old.seed == 0)].sort_values("row")
        dy = float(np.abs(cv.err.to_numpy() - np.linalg.norm(Yt, axis=1)).max())
        assert dy < 1e-9, f"{s}: stored cv error != |Y| of these test rows (max diff {dy})"
        train = [x for x in SCENES if x != s]
        Xp, Yp = XY(pd.concat([data[x] for x in train], ignore_index=True))
        sc = scores(M.make("lgbm:m50:n100").fit(Xp, Yp).predict_quantiles(F.X_of(te), QS), Yt)
        o = old[(old.scene == s) & (old.model == "lgbm_all") & (old.seed == 0)].sort_values("row")
        dmax = float(np.abs(o.is90.to_numpy() - sc["is90"]).max())
        print(f"  check {s}: {len(te)} test rows, persons match (3 seeds), max |cv err - |Y|| {dy:.1e}, "
              f"lgbm_all rerun vs stored is90 max |diff| {dmax:.1e}", flush=True)
        assert dmax <= REPRO_TOL, f"{s}: lgbm_all does not reproduce (max |diff| {dmax})"
        for seed in SEEDS:
            recs.append(pd.DataFrame({"scene": s, "seed": seed, "model": "lgbm_all", "row": np.arange(len(te)),
                                      "person": te.person, **sc}))
    print("checks passed: same test rows and persons as results/loso5_rows.csv; lgbm_all reproduces", flush=True)
    return pd.concat(recs, ignore_index=True)


def ctx_rows(data, seed):
    """375 rows per scene with random_state=seed: exactly the rows tools/loso5.py draws for every fold."""
    return {s: data[s].sample(N_CTX // (len(SCENES) - 1), random_state=seed) for s in SCENES}


# ---------------------------------------------------------------- pilot (training rows only, no score)
def pilot(data):
    T, V = "hotel", "zara1"                         # the largest pair-removed pool (eth + zara2 + univ)
    tr = pd.concat([data[s] for s in SCENES if s not in (T, V)], ignore_index=True)
    Xtr, Ytr = XY(tr); Xv = [F.X_of(data[T]), F.X_of(data[V])]
    c0 = ctx_rows(data, 0)
    trc = pd.concat([c0[s] for s in SCENES if s not in (T, V)], ignore_index=True)
    Xc, Yc = XY(trc); Xcv = [F.X_of(c0[T]), F.X_of(c0[V])]
    print(f"pilot pool {len(tr)} rows, same-arm pool {len(trc)} rows; times only, nothing is scored", flush=True)
    for kind in ("lgbm", "cat"):
        ta, ts = [], []
        for k, cfg in enumerate(candidates(kind, 32)):
            t = time.perf_counter(); fit_predict(kind, cfg, Xtr, Ytr, Xv); ta.append(time.perf_counter() - t)
            t = time.perf_counter(); fit_predict(kind, cfg, Xc, Yc, Xcv); ts.append(time.perf_counter() - t)
            print(f"  {kind} c{k:02d} all {ta[-1]:6.1f}s same {ts[-1]:5.2f}s  {cfg}", flush=True)
        for n in (8, 12, 16, 20, 24, 32):
            # 10 pair fits per candidate (all arm) + 5 refits; 30 pair fits (10 pairs x 3 seeds) + 15 refits (same)
            proj = 10 * sum(ta[:n]) + 5 * max(ta[:n]) + 30 * sum(ts[:n]) + 15 * max(ts[:n])
            print(f"  {kind}: N={n} projected upper bound {proj / 60:.0f} min", flush=True)


# ---------------------------------------------------------------- the tuned arms for one model family
def run(kind, data, tests):
    CACHE.mkdir(parents=True, exist_ok=True)
    cands = candidates(kind, N_ALL[kind])
    t0 = time.perf_counter()
    inner, chosen, recs = [], [], []
    # ---- all arm: one fit per unordered pair {T, V} of scenes, trained on the other three, predicting T and V.
    # Outer fold T reads only the predictions on V (a training scene of T), never on T.
    P = {}
    for T, V in combinations(SCENES, 2):
        tr = pd.concat([data[s] for s in SCENES if s not in (T, V)], ignore_index=True)
        Xtr, Ytr = XY(tr)
        for k, cfg in enumerate(cands):
            f = CACHE / f"{kind}_pair_{T}_{V}_c{k:02d}.npz"
            if f.exists():
                z = np.load(f); QT, QV = z["QT"], z["QV"]
            else:
                QT, QV = fit_predict(kind, cfg, Xtr, Ytr, [F.X_of(data[T]), F.X_of(data[V])])
                np.savez(f, QT=QT.astype(np.float32), QV=QV.astype(np.float32))
            P[(T, V, k)] = QT.astype(float); P[(V, T, k)] = QV.astype(float)   # P[(scene predicted, other, k)]
        print(f"  [{(time.perf_counter() - t0) / 60:5.1f} min] {kind} all: pair {T}/{V} done", flush=True)
    for T in SCENES:
        train = [s for s in SCENES if s != T]
        obj = []
        for k in range(len(cands)):
            vals = [is90(P[(V, T, k)], data[V][["ddx", "ddy"]].to_numpy(float)) for V in train]
            obj.append(np.mean(vals))
            inner += [{"model": kind, "arm": "all", "outer": T, "seed": -1, "cand": k, "val_scene": V, "is90": v}
                      for V, v in zip(train, vals)]
        kb = int(np.argmin(obj))
        qh = cqr_q([P[(V, T, kb)] for V in train], [data[V][["ddx", "ddy"]].to_numpy(float) for V in train])
        chosen.append({"model": kind, "arm": "all", "outer": T, "seed": -1, "cand": kb, "val_is90": obj[kb],
                       "val_is90_cand0": obj[0], "cqr_q_x": qh[0], "cqr_q_y": qh[1], "cfg": json.dumps(cands[kb])})
        Xp, Yp = XY(pd.concat([data[s] for s in train], ignore_index=True))
        te = tests[T]; Yt = te[["ddx", "ddy"]].to_numpy(float)
        (Q,) = fit_predict(kind, cands[kb], Xp, Yp, [F.X_of(te)])      # first and only touch of the test rows
        for name, QQ in ((f"{kind}_tuned_all", Q), (f"{kind}_tuned_all_cqr", apply_cqr(Q, qh))):
            sc = scores(QQ, Yt)
            for seed in SEEDS:
                recs.append(pd.DataFrame({"scene": T, "seed": seed, "model": name, "row": np.arange(len(te)),
                                          "person": te.person, **sc}))
        print(f"  [{(time.perf_counter() - t0) / 60:5.1f} min] {kind} all: outer {T} chose c{kb} "
              f"(inner {obj[kb]:.4f} vs c0 {obj[0]:.4f}), cqr q {qh[0]:+.3f}/{qh[1]:+.3f}", flush=True)
    # ---- same arm: inside the 1,500 context rows, per seed; the 375 rows per scene are the same in every fold
    cands = candidates(kind, N_SAME[kind])
    for seed in SEEDS:
        ctx = ctx_rows(data, seed)
        S = {}
        for T, V in combinations(SCENES, 2):
            Xtr, Ytr = XY(pd.concat([ctx[s] for s in SCENES if s not in (T, V)], ignore_index=True))
            for k, cfg in enumerate(cands):
                QT, QV = fit_predict(kind, cfg, Xtr, Ytr, [F.X_of(ctx[T]), F.X_of(ctx[V])])
                S[(T, V, k)] = QT; S[(V, T, k)] = QV
        for T in SCENES:
            train = [s for s in SCENES if s != T]
            obj = []
            for k in range(len(cands)):
                vals = [is90(S[(V, T, k)], ctx[V][["ddx", "ddy"]].to_numpy(float)) for V in train]
                obj.append(np.mean(vals))
                inner += [{"model": kind, "arm": "same", "outer": T, "seed": seed, "cand": k, "val_scene": V,
                           "is90": v} for V, v in zip(train, vals)]
            kb = int(np.argmin(obj))
            chosen.append({"model": kind, "arm": "same", "outer": T, "seed": seed, "cand": kb, "val_is90": obj[kb],
                           "val_is90_cand0": obj[0], "cqr_q_x": np.nan, "cqr_q_y": np.nan,
                           "cfg": json.dumps(cands[kb])})
            Xc, Yc = XY(pd.concat([ctx[s] for s in train], ignore_index=True))   # loso5 order: same 1,500 rows
            te = tests[T]; Yt = te[["ddx", "ddy"]].to_numpy(float)
            (Q,) = fit_predict(kind, cands[kb], Xc, Yc, [F.X_of(te)])
            recs.append(pd.DataFrame({"scene": T, "seed": seed, "model": f"{kind}_tuned_same",
                                      "row": np.arange(len(te)), "person": te.person, **scores(Q, Yt)}))
        print(f"  [{(time.perf_counter() - t0) / 60:5.1f} min] {kind} same: seed {seed} done", flush=True)
    pd.concat(recs, ignore_index=True).to_csv(CACHE / f"{kind}_rows.csv", index=False)
    pd.DataFrame(inner).to_csv(CACHE / f"{kind}_inner.csv", index=False)
    pd.DataFrame(chosen).to_csv(CACHE / f"{kind}_chosen.csv", index=False)
    print(f"{kind}: done in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- report: bootstrap and the verdict rule
ARMS = ["lgbm_tuned_all", "cat_tuned_all", "lgbm_tuned_same", "cat_tuned_same",
        "lgbm_tuned_all_cqr", "cat_tuned_all_cqr", "lgbm_all"]


def verdict(S):
    p = S[(S.scope == "pooled") & (S.metric == "is90")].set_index("comparison")
    iv = {a: (p.loc[f"tabpfn - {a}", "lo"], p.loc[f"tabpfn - {a}", "hi"]) for a in ARMS}
    above = [a for a in ("lgbm_tuned_all", "cat_tuned_all") if iv[a][0] > 0]
    below = [a for a in ("lgbm_tuned_all", "cat_tuned_all") if iv[a][1] < 0]
    if above:
        v1 = f"a tuned model with 15 times more data is better ({', '.join(above)}); the tie claim is withdrawn"
    elif len(below) == 2:
        v1 = "with 1,500 rows TabPFN beats tuned gradient boosting trained on about 15 times more"
    else:
        v1 = ("with 1,500 rows TabPFN ties tuned gradient boosting trained on about 15 times more"
              + (f" (significantly better than {below[0]} only; 'beats' is not claimed)" if below else ""))
    above = [a for a in ("lgbm_tuned_same", "cat_tuned_same") if iv[a][0] > 0]
    below = [a for a in ("lgbm_tuned_same", "cat_tuned_same") if iv[a][1] < 0]
    nm = {"lgbm_tuned_same": "tuned LightGBM", "cat_tuned_same": "tuned CatBoost"}
    if len(below) == 2:
        v2 = "TabPFN beats tuned gradient boosting on the same 1,500 rows"
    elif below and above:
        v2 = (f"claim withdrawn: TabPFN beats {nm[below[0]]} but {nm[above[0]]} on the same 1,500 rows is better")
    elif above:
        v2 = f"claim withdrawn: {' and '.join(nm[a] for a in above)} on the same 1,500 rows is better than TabPFN"
    elif below:
        other = [a for a in ("lgbm_tuned_same", "cat_tuned_same") if a not in below][0]
        v2 = (f"claim narrowed: TabPFN beats {nm[below[0]]} on the same 1,500 rows and ties {nm[other]}")
    else:
        v2 = "claim withdrawn: TabPFN ties tuned gradient boosting on the same 1,500 rows"
    return v1, v2


def report(data, tests):
    rerun = checks(data, tests)
    old = pd.read_csv(ROOT / "results/loso5_rows.csv")
    tab = old[old.model == "tabpfn"].copy()
    arms = pd.concat([pd.read_csv(CACHE / f"{k}_rows.csv") for k in ("lgbm", "cat")], ignore_index=True)
    for m in ARMS[:-1]:
        assert len(arms[arms.model == m]) == len(tab), f"{m}: {len(arms[arms.model == m])} rows, expected {len(tab)}"
    df = pd.concat([tab, rerun, arms], ignore_index=True)[["scene", "seed", "model", "row", "person", *METRICS]]
    lvl = df.groupby(["scene", "model"])[list(METRICS)].mean().reset_index()
    pooled = df.groupby("model")[list(METRICS)].mean()
    for met in METRICS:
        t = lvl.pivot(index="model", columns="scene", values=met)[SCENES]; t["pooled"] = pooled[met]
        print(f"\n{met} (mean over 3 seeds)\n{t.round(4).to_string()}")
    rng = np.random.default_rng(0)
    summ = []
    comps = [("tabpfn", a) for a in ARMS] + [("lgbm_tuned_all", "lgbm_all"), ("cat_tuned_all", "lgbm_all")]
    for A_, B_ in comps:                          # fixed order: the rng is consumed in sequence
        for scope in SCENES + ["pooled"]:
            sub = df if scope == "pooled" else df[df.scene == scope]
            for met in ("is90", "joint90", "err"):
                d, lo, hi = boot(sub, met, A_, B_, rng)
                summ.append({"comparison": f"{A_} - {B_}", "scope": scope, "metric": met, "diff": d, "lo": lo, "hi": hi})
    S = pd.DataFrame(summ)
    S.to_csv(ROOT / "results/baselines_tuned.csv", index=False)
    df[df.model.isin(ARMS[:-1])].to_csv(ROOT / "results/baselines_tuned_rows.csv", index=False, float_format="%.10g")
    print("\n" + S[S.metric == "is90"].round(4).to_string(index=False))
    for k in ("lgbm", "cat"):
        print(f"\n{k} chosen configurations\n" + pd.read_csv(CACHE / f"{k}_chosen.csv").to_string(index=False))
    v1, v2 = verdict(S)
    print(f"\nVERDICT all (docs/BASELINES_TUNED.md rule): {v1}\nVERDICT same: {v2}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--model", choices=["lgbm", "cat"])
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    data, tests = setup()
    for s in SCENES:
        print(f"{s}: {len(data[s])} rows at h=2.0, {data[s].person.nunique()} people; pool without it "
              f"{sum(len(data[x]) for x in SCENES if x != s)} rows", flush=True)
    if a.pilot:
        pilot(data)
    elif a.model:
        checks(data, tests)
        run(a.model, data, tests)
    elif a.report:
        report(data, tests)


if __name__ == "__main__":
    main()
