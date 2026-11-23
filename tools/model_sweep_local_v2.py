"""TabPFN v2 weights run LOCALLY on CPU on the five-scene leave-one-out test (addendum in docs/MODEL_SWEEP.md).

    python tools/model_sweep_local_v2.py --pilot     # one fit + predict (ETH, seed 0, dx), prints seconds only
    python tools/model_sweep_local_v2.py --run       # 5 scenes x 3 seeds x 2 axes = 30 fits, cached
    python tools/model_sweep_local_v2.py --report    # scores, paired bootstrap, CSVs, verdict (no model calls)

Uses the `tabpfn` package with `TabPFNRegressor.create_default_for_version(ModelVersion.V2)` (weights
`tabpfn-v2-regressor.ckpt` from Hugging Face `Prior-Labs/TabPFN-v2-reg`). No hosted API: TABPFN_TOKEN is removed
from the environment and tabpfn_client is never imported. Test rows and context sampling come from
tools/model_sweep.py; quantiles are cached in results/model_sweep_v2_local_cache/; at most 4 torch threads.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.pop("TABPFN_TOKEN", None)
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")   # anonymous download, no cached HF login used
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")  # lifts the package's >1,000-row CPU guard only

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foresight.core import features as F  # noqa: E402
from tools.loso5 import SCENES, SEEDS, boot, scores  # noqa: E402
from tools.model_sweep import QS, context, setup  # noqa: E402

V = "v2_local"
THREADS = 4
DEVICE = "cpu"          # set by --device; "cuda" on a rented GPU pod
N_CTX_ROWS = 1500
CACHE = ROOT / "results/model_sweep_v2_local_cache"   # separate, so model_sweep.py --report never reads it


def cpath(v, s, seed, ax):
    return CACHE / f"{v}_{s}_{seed}_ax{ax}.npy"


def regressor():
    import torch
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    torch.set_num_threads(THREADS)
    return TabPFNRegressor.create_default_for_version(ModelVersion.V2, device=DEVICE)


def one_axis(Xc, yc, Xt):
    reg = regressor()
    t0 = time.perf_counter()
    reg.fit(Xc, yc)
    q = reg.predict(Xt, output_type="quantiles", quantiles=list(QS))   # as TabPFNQuantile.predict_quantiles
    sec = time.perf_counter() - t0
    return np.stack(q, axis=1), reg, sec


def weight_info(reg):
    p = Path(str(reg.model_path))
    return {"model_path": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} if p.exists() else \
        {"model_path": str(reg.model_path), "sha256": None}


def pilot():
    data, tests, _ = setup()
    ctx = context(data, "eth", 0, N_CTX_ROWS)
    Q, reg, sec = one_axis(F.X_of(ctx), ctx["ddx"].to_numpy(float), F.X_of(tests["eth"]))
    import torch
    print(f"pilot fit+predict ETH seed 0 axis dx: {sec:.1f} s; torch threads {torch.get_num_threads()}; "
          f"n_estimators_ {reg.n_estimators_}; weights {weight_info(reg)['model_path']}", flush=True)
    print(f"projected full arm (30 fits): {30 * sec / 3600:.2f} h", flush=True)


def run():
    data, tests, _ = setup()
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [(s, seed, ax) for s in SCENES for seed in SEEDS for ax in range(2) if not cpath(V, s, seed, ax).exists()]
    print(f"{V}: {len(todo)} uncached fits", flush=True)
    winfo = None
    for s, seed, ax in todo:
        te, ctx = tests[s], context(data, s, seed, N_CTX_ROWS)
        Xc, yc, Xt = F.X_of(ctx), ctx[["ddx", "ddy"]].to_numpy(float)[:, ax], F.X_of(te)
        Q, reg, sec = one_axis(Xc, yc, Xt)
        winfo = winfo or weight_info(reg)
        import torch
        meta = dict(variant=V, scene=s, seed=seed, axis=ax, seconds_local_fit_predict=round(sec, 3),
                    n_estimators=int(reg.n_estimators_), torch_threads=torch.get_num_threads(), device=DEVICE,
                    ctx_rows=len(ctx), test_rows=len(te), **winfo,
                    utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
        np.save(cpath(V, s, seed, ax), Q)
        cpath(V, s, seed, ax).with_suffix(".json").write_text(json.dumps(meta))
        print(f"  {s} seed {seed} ax {ax}: {sec:.1f} s, n_estimators {meta['n_estimators']}", flush=True)
    print("done", flush=True)


def report():
    data, tests, old = setup()
    recs = []
    for s in SCENES:
        te = tests[s]; Yt = te[["ddx", "ddy"]].to_numpy(float)
        for seed in SEEDS:
            Q = np.stack([np.load(cpath(V, s, seed, ax)) for ax in range(2)], axis=1)
            recs.append(pd.DataFrame({"scene": s, "seed": seed, "model": V, "row": np.arange(len(te)),
                                      "person": te.person, **scores(Q, Yt)}))
    out = ROOT / "results"
    R = pd.concat(recs, ignore_index=True)
    R.round(6).to_csv(out / "model_sweep_v2_local_rows.csv", index=False)
    C = pd.DataFrame([json.loads(f.read_text()) for f in sorted(CACHE.glob(f"{V}_*_ax*.json"))])
    C.to_csv(out / "model_sweep_v2_local_calls.csv", index=False)
    stored = old[old.model.isin(["tabpfn", "lgbm_all"])].replace({"model": {"tabpfn": "tabpfn_ref"}})
    df = pd.concat([stored, R], ignore_index=True)
    order = ["tabpfn_ref", "lgbm_all", V]
    lvl = df.groupby(["scene", "model"])[["joint90", "is90", "err", "width90"]].mean().reset_index()
    pooled = df.groupby("model")[["joint90", "is90", "err", "width90"]].mean()
    for met in ("is90", "joint90", "err", "width90"):
        t = lvl.pivot(index="model", columns="scene", values=met).reindex(order)[SCENES]
        t["pooled"] = pooled[met].reindex(order)
        print(f"\n{met} (mean over 3 seeds)\n{t.round(3).to_string()}")
    rng = np.random.default_rng(0)            # same bootstrap and fixed order as factor A in tools/model_sweep.py
    summ = []
    for ref in ("tabpfn_ref", "lgbm_all"):
        for scope in SCENES + ["pooled"]:
            sub = df if scope == "pooled" else df[df.scene == scope]
            for met in ("is90", "joint90", "err"):
                d, lo, hi = boot(sub, met, V, ref, rng)
                summ.append({"comparison": f"{V} - {ref}", "scope": scope, "metric": met, "diff": d, "lo": lo, "hi": hi})
    S = pd.DataFrame(summ); S.to_csv(out / "model_sweep_v2_local.csv", index=False)
    print("\n" + S.round(4).to_string(index=False))
    print("\nlocal fit+predict seconds per fit (CPU, 4 threads):")
    print(C.seconds_local_fit_predict.describe()[["count", "50%", "25%", "75%", "min", "max"]].round(1).to_string())
    print("n_estimators used:", sorted(C.n_estimators.unique()), "; weights:", sorted(C.model_path.unique()),
          "; sha256:", sorted(C.sha256.unique()))
    p = S[(S.comparison == f"{V} - tabpfn_ref") & (S.metric == "is90") & (S.scope == "pooled")].iloc[0]
    lo, hi = round(p.lo, 9), round(p.hi, 9)
    if lo <= 0 <= hi:
        word = "the open-licence v2 weights match on this test"
    elif lo > 0:
        word = f"v2 is worse on this test by {p['diff']:.3f}"
    else:
        word = "v2 is better on this test"
    print(f"\nVERDICT (docs/MODEL_SWEEP.md addendum rule): {word}; pooled is90 v2 - reference "
          f"{p['diff']:+.3f} [{p.lo:+.3f}, {p.hi:+.3f}]")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--report", action="store_true")
    ap.add_argument("--device", default="cpu", help="torch device for the local v2 model: cpu or cuda")
    a = ap.parse_args()
    global DEVICE
    DEVICE = a.device
    pilot() if a.pilot else run() if a.run else report()


if __name__ == "__main__":
    main()
