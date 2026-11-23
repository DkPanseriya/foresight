"""Post-hoc sensitivity for docs/BASELINES_TUNED.md (section "Post-hoc check: search-space edges", written before
this script was run). Not under the verdict rule.

    python tools/baselines_tuned_sens.py

1. Extends the `all`-arm searches below the edges the committed run hit: 8 LightGBM candidates with 3-7 leaves and
   8 CatBoost candidates with < 200 iterations and depth 2-4 (own rng, seed 1). The choice per held-out scene is
   made on the same inner leave-one-training-scene-out objective over the union with the original 16 (whose
   inner predictions are read from the cache). The chosen model is refit and scored once on the test rows.
2. Context identity: refits the pre-set LightGBM on the 1,500 context rows per (scene, seed), as tools/loso5.py
   did, and compares with the stored `lgbm` rows of results/loso5_rows.csv.
"""
from __future__ import annotations

import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foresight.core import features as F  # noqa: E402
from foresight.core import models as M  # noqa: E402
from tools import baselines_tuned as B  # noqa: E402  (chdir to the repo root on import)
from tools.loso5 import QS, SCENES, SEEDS, boot, scores  # noqa: E402

N_EXT = 8


def ext_candidates(kind):
    rng = np.random.default_rng(1)
    c = []
    while len(c) < N_EXT:
        if kind == "lgbm":
            c.append(dict(n_estimators=int(rng.choice([100, 200, 400, 800])), num_leaves=int(rng.choice([3, 4, 5, 7])),
                          min_child_samples=int(rng.choice([10, 20, 50, 100, 200])),
                          learning_rate=round(float(np.exp(rng.uniform(np.log(0.01), np.log(0.2)))), 5),
                          subsample=float(rng.choice([0.6, 0.8, 1.0])),
                          colsample_bytree=float(rng.choice([0.6, 0.8, 1.0])),
                          reg_lambda=float(rng.choice([0.0, 0.1, 1.0, 10.0]))))
        else:
            c.append(dict(iterations=int(rng.choice([50, 100, 150])), depth=int(rng.choice([2, 3, 4])),
                          learning_rate=round(float(np.exp(rng.uniform(np.log(0.02), np.log(0.3)))), 5),
                          l2_leaf_reg=round(float(np.exp(rng.uniform(np.log(1.0), np.log(10.0)))), 4)))
    return c


def main():
    t0 = time.perf_counter()
    data, tests = B.setup()
    old = pd.read_csv(ROOT / "results/loso5_rows.csv")
    # ---- 2. context identity (pre-set LightGBM on the 1,500 context rows)
    for seed in SEEDS:
        ctx = B.ctx_rows(data, seed)
        for T in SCENES:
            Xc, Yc = B.XY(pd.concat([ctx[s] for s in SCENES if s != T], ignore_index=True))
            te = tests[T]
            sc = scores(M.make("lgbm:m50:n100", n_jobs=B.THREADS).fit(Xc, Yc).predict_quantiles(F.X_of(te), QS),
                        te[["ddx", "ddy"]].to_numpy(float))
            o = old[(old.scene == T) & (old.model == "lgbm") & (old.seed == seed)].sort_values("row")
            print(f"  context check {T} seed {seed}: pre-set lgbm on context vs stored is90 max |diff| "
                  f"{np.abs(o.is90.to_numpy() - sc['is90']).max():.1e}", flush=True)
    # ---- 1. extended search, all arms
    recs, chosen = [], []
    for kind in ("lgbm", "cat"):
        base, ext = B.candidates(kind, B.N_ALL[kind]), ext_candidates(kind)
        allc = base + ext                                       # index 0-15 original, 16-23 extension
        P = {}
        for T, V in combinations(SCENES, 2):
            tr = pd.concat([data[s] for s in SCENES if s not in (T, V)], ignore_index=True)
            Xtr, Ytr = B.XY(tr)
            for k, cfg in enumerate(allc):
                f = B.CACHE / (f"{kind}_pair_{T}_{V}_c{k:02d}.npz" if k < len(base)
                               else f"sens_{kind}_pair_{T}_{V}_e{k - len(base):02d}.npz")
                if f.exists():
                    z = np.load(f); QT, QV = z["QT"], z["QV"]
                else:
                    QT, QV = B.fit_predict(kind, cfg, Xtr, Ytr, [F.X_of(data[T]), F.X_of(data[V])])
                    np.savez(f, QT=QT.astype(np.float32), QV=QV.astype(np.float32))
                P[(T, V, k)] = QT.astype(float); P[(V, T, k)] = QV.astype(float)
            print(f"  [{(time.perf_counter() - t0) / 60:5.1f} min] {kind}: pair {T}/{V} done", flush=True)
        for T in SCENES:
            train = [s for s in SCENES if s != T]
            obj = [np.mean([B.is90(P[(V, T, k)], data[V][["ddx", "ddy"]].to_numpy(float)) for V in train])
                   for k in range(len(allc))]
            kb = int(np.argmin(obj)); kb0 = int(np.argmin(obj[:len(base)]))
            chosen.append({"model": kind, "outer": T, "cand": kb if kb < len(base) else f"e{kb - len(base):02d}",
                           "val_is90": obj[kb], "val_is90_committed_choice": obj[kb0], "cfg": json.dumps(allc[kb])})
            Xp, Yp = B.XY(pd.concat([data[s] for s in train], ignore_index=True))
            te = tests[T]; Yt = te[["ddx", "ddy"]].to_numpy(float)
            (Q,) = B.fit_predict(kind, allc[kb], Xp, Yp, [F.X_of(te)])
            sc = scores(Q, Yt)
            for seed in SEEDS:
                recs.append(pd.DataFrame({"scene": T, "seed": seed, "model": f"{kind}_tuned_all_ext",
                                          "row": np.arange(len(te)), "person": te.person, **sc}))
            print(f"  {kind} outer {T}: chose {chosen[-1]['cand']} (inner {obj[kb]:.4f}; committed choice "
                  f"c{kb0} {obj[kb0]:.4f})", flush=True)
    tab = old[old.model == "tabpfn"]
    arms = pd.read_csv(ROOT / "results/baselines_tuned_rows.csv")
    arms = arms[arms.model.isin(["lgbm_tuned_all", "cat_tuned_all"])]
    df = pd.concat([tab, arms] + recs, ignore_index=True)
    lvl = df.groupby(["scene", "model"])[["is90", "joint90", "err"]].mean().reset_index()
    for met in ("is90", "joint90"):
        t = lvl.pivot(index="model", columns="scene", values=met)[SCENES]
        t["pooled"] = df.groupby("model")[met].mean()
        print(f"\n{met}\n{t.round(4).to_string()}")
    rng = np.random.default_rng(0)
    summ = []
    for A_, B_ in [("tabpfn", "lgbm_tuned_all_ext"), ("tabpfn", "cat_tuned_all_ext"),
                   ("lgbm_tuned_all_ext", "lgbm_tuned_all"), ("cat_tuned_all_ext", "cat_tuned_all")]:
        for scope in SCENES + ["pooled"]:
            sub = df if scope == "pooled" else df[df.scene == scope]
            for met in ("is90", "joint90", "err"):
                d, lo, hi = boot(sub, met, A_, B_, rng)
                summ.append({"comparison": f"{A_} - {B_}", "scope": scope, "metric": met, "diff": d, "lo": lo, "hi": hi})
    S = pd.DataFrame(summ)
    S.to_csv(ROOT / "results/baselines_tuned_sens.csv", index=False)
    pd.DataFrame(chosen).to_csv(B.CACHE / "sens_chosen.csv", index=False)
    print("\n" + S[S.metric == "is90"].round(4).to_string(index=False))
    print("\n" + pd.DataFrame(chosen).to_string(index=False))
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
