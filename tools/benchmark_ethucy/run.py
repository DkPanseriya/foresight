"""TabPFN on the standard ETH/UCY benchmark (plan: docs/BENCHMARK_ETHUCY.md, fixed before any test score).

    python -m tools.benchmark_ethucy.run --count-only     # planned calls and a server quote (no credits)
    python -m tools.benchmark_ethucy.run --pilot          # ETH fold, seed 0, context from training files, predicts the
                                                          # fold's val/ files (training scenes only): 24 hosted calls
    python -m tools.benchmark_ethucy.run --lgbm           # LightGBM median on all training rows (local, 4 threads)
    python -m tools.benchmark_ethucy.run --run            # headline arm: 5 folds x 3 seeds x 24 targets (resumable)
    python -m tools.benchmark_ethucy.run --report         # tables, ladder placement and the rule's sentence (no API)

Tokens come from .env (TABPFN_TOKEN, TABPFN_TOKEN_2) and are never printed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time

import numpy as np
import pandas as pd

from tools.benchmark_ethucy import data as D

CAP = 5_000_000
MIN_GAP_S = 1.5
SEEDS = (0, 1, 2)
N_CTX = 1500
GRID = np.array([0.001, 0.005] + [round(0.01 * i, 2) for i in range(1, 100)] + [0.995, 0.999])
MODEL_PATH = "v3.5_default"
CACHE = D.ROOT / "results/benchmark_ethucy_cache"
USAGE = D.ROOT / "results/api_usage.csv"
OUT = D.ROOT / "results"
SCENE_ORDER = ["eth", "hotel", "univ", "zara1", "zara2"]


# ---------------------------------------------------------------------------------------------------- data
def context(train, fold, seed, n=N_CTX):
    """375 rows per training scene (shortfall shared equally, earlier scenes in SCENE_ORDER take the extra row)."""
    scenes = [s for s in SCENE_ORDER if s != fold]
    avail = {s: int((train["scene"] == s).sum()) for s in scenes}
    quota = {s: 0 for s in scenes}
    left, open_ = n, list(scenes)
    while left > 0 and open_:
        share, extra = divmod(left, len(open_))
        give = {s: share + (1 if i < extra else 0) for i, s in enumerate(open_)}
        left = 0
        for s in list(open_):
            take = min(give[s], avail[s] - quota[s])
            quota[s] += take
            left += give[s] - take
            if quota[s] >= avail[s]:
                open_.remove(s)
    idx = []
    for s in scenes:
        pos = np.flatnonzero(train["scene"] == s)
        idx.append(pd.Series(pos).sample(quota[s], random_state=seed).to_numpy())
    return np.concatenate(idx), quota


def targets(d):
    return D.residuals(d["state"], d["fut"])          # [n, 12, 2]


# ---------------------------------------------------------------------------------------------------- hosted calls
def cpath(tag, fold, seed, j, ax):
    return CACHE / f"{tag}_{fold}_s{seed}_j{j:02d}_ax{ax}.npy"


def logged_credits():
    U = pd.read_csv(USAGE)
    return float(pd.to_numeric(U.loc[U.run.astype(str).str.startswith("benchmark_ethucy"), "credits"],
                               errors="coerce").fillna(0).sum())


class Api:
    def __init__(self):
        import tabpfn_client
        from tools.model_sweep import _env
        self.tc, self.env, self.before, self.last, self.account = tabpfn_client, _env(), {}, 0.0, None
        self.use(1)

    def use(self, i):
        self.tc.set_access_token(self.env["TABPFN_TOKEN" if i == 1 else "TABPFN_TOKEN_2"])
        self.account = i
        if i not in self.before:
            self.before[i] = self.used()
            print(f"account {i}: server usage before {self.before[i]:,}", flush=True)

    def used(self):
        from tabpfn_client.client import ServiceClient
        return int(ServiceClient.get_api_usage(self.tc.config.get_access_token())["current_usage"])

    def spent(self):
        cur, tot = self.account, 0
        for i, b in self.before.items():
            if i != cur:
                self.use(i)
            tot += self.used() - b
        if self.account != cur:
            self.use(cur)
        return tot

    def call(self, Xc, yc, Xt):
        from tabpfn_client import TabPFNRegressor
        w = MIN_GAP_S - (time.monotonic() - self.last)
        if w > 0:
            time.sleep(w)
        t0 = time.perf_counter()
        reg = TabPFNRegressor(model_path=MODEL_PATH)
        reg.fit(Xc, yc)
        q = reg.predict(Xt, output_type="quantiles", quantiles=[float(g) for g in GRID])
        self.last = time.monotonic()
        md = getattr(reg, "_last_meta", None)
        g = (lambda k: md.get(k)) if isinstance(md, dict) else (lambda k: getattr(md, k, None))
        meta = {k: (None if md is None or g(k) is None else str(g(k)))
                for k in ("billing_model_version", "n_estimators", "execution_mode")}
        return np.sort(np.stack(q, axis=1), axis=1).astype(np.float32), meta, time.perf_counter() - t0


def is_quota(e):
    s = str(e).lower()
    return any(k in s for k in ("quota", "usage limit", "limit exceeded", "exceeded", "429", "too many"))


def hosted(jobs, label):
    """jobs: list of (tag, fold, seed, j, ax, Xc, yc, Xt). Runs the uncached ones under the cap; logs credits."""
    todo = [jb for jb in jobs if not cpath(*jb[:5]).exists()]
    prior = logged_credits()
    print(f"{label}: {len(jobs)} calls planned, {len(todo)} uncached; benchmark credits logged so far {prior:,.0f}; "
          f"projection {prior + 10_000 * len(todo):,.0f} of cap {CAP:,}", flush=True)
    if not todo:
        return
    if prior + 10_000 * len(todo) > CAP:
        raise SystemExit("projected credits above the cap; nothing run")
    CACHE.mkdir(parents=True, exist_ok=True)
    api = Api()
    n_acct, calls, err, per_call = {1: 0, 2: 0}, 0, None, 10_000
    try:
        for i, (tag, fold, seed, j, ax, Xc, yc, Xt) in enumerate(todo):
            if prior + api.spent() + per_call > CAP:
                raise RuntimeError(f"next call would pass the cap ({prior + api.spent():,.0f} spent)")
            u0 = api.used()
            try:
                Q, meta, sec = api.call(Xc, yc, Xt)
            except Exception as e:  # noqa: BLE001
                if api.account == 1 and is_quota(e):
                    print(f"account 1 quota/limit error ({type(e).__name__}); switching to account 2", flush=True)
                    api.use(2); u0 = api.used()
                    Q, meta, sec = api.call(Xc, yc, Xt)
                else:
                    raise
            u1 = api.used()
            calls += 1; n_acct[api.account] += 1; per_call = max(per_call, u1 - u0)
            np.save(cpath(tag, fold, seed, j, ax), Q)
            meta.update(tag=tag, fold=fold, seed=seed, step=j, axis=ax, ctx_rows=len(Xc), test_rows=len(Xt),
                        seconds=round(sec, 2), account=api.account, server_delta=u1 - u0, model_path=MODEL_PATH,
                        utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
            cpath(tag, fold, seed, j, ax).with_suffix(".json").write_text(json.dumps(meta))
            print(f"  [{i + 1}/{len(todo)}] {tag} {fold} s{seed} step {j + 1} ax {ax}: {sec:.1f} s, delta {u1 - u0:,}, "
                  f"billed {meta['billing_model_version']}, n_est {meta['n_estimators']}, account {api.account}",
                  flush=True)
            if meta["billing_model_version"] and "3.5" not in meta["billing_model_version"].replace("_", "."):
                raise RuntimeError(f"billed as {meta['billing_model_version']}, not v3.5; stopping")
    except Exception as e:  # noqa: BLE001
        err = repr(e)[:300]; print("stopped:", err, flush=True)
    cr = api.spent()
    after = {}
    for i in list(api.before):
        api.use(i); after[i] = api.used()
    day = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    U = pd.read_csv(USAGE)
    prev = pd.to_numeric(U.loc[U.date_utc == day, "credits"], errors="coerce").sum()
    usage = "; ".join(f"account {i} server usage {api.before[i]} -> {after[i]}" for i in api.before)
    note = (f"ETH/UCY standard benchmark (docs/BENCHMARK_ETHUCY.md) {label}; {MODEL_PATH} pinned; regressor calls served: "
            f"account 1 {n_acct[1]}; account 2 {n_acct[2]}; {usage} (account may be shared with other sessions); "
            f"credits column = server delta" + (f"; stopped: {err}" if err else "")
            + f"; running total {day}: {int(prev + cr)} credits")
    with open(USAGE, "a", newline="", encoding="utf-8") as fh:
        fh.write(f"{day},benchmark_ethucy {label} (tools/benchmark_ethucy/run.py),{calls},{cr},{note.replace(',', ';')}\n")
    print(f"{label}: hosted calls {calls}, credits {cr:,}, benchmark total {prior + cr:,.0f}", flush=True)
    if err:
        raise SystemExit(f"{label} stopped: {err}")


def tabpfn_jobs(tag, fold, seeds, test):
    train = D.folder(fold, "train")
    Y = targets(train)
    jobs = []
    for seed in seeds:
        idx, quota = context(train, fold, seed)
        if seed == seeds[0]:
            print(f"  {tag} {fold}: context per scene {quota}, test cases {len(test['pid'])}", flush=True)
        for j in range(D.PRED):
            Xc = train["X"][idx].copy(); Xc[:, 0] = D.HORIZONS[j]
            Xt = test["X"].copy(); Xt[:, 0] = D.HORIZONS[j]
            for ax in range(2):
                jobs.append((tag, fold, seed, j, ax, Xc, Y[idx, j, ax], Xt))
    return jobs


def load_q(tag, fold, seed):
    """[n, 12, 2, len(GRID)] quantiles, or None if any call is missing."""
    ps = [[cpath(tag, fold, seed, j, ax) for ax in range(2)] for j in range(D.PRED)]
    if not all(p.exists() for r in ps for p in r):
        return None
    return np.stack([np.stack([np.load(p) for p in r], axis=1) for r in ps], axis=1)


# ---------------------------------------------------------------------------------------------------- adapter
def qfun(Q, u):
    """Quantile function by linear interpolation in GRID, clamped at its ends. Q [n, 12, 2, G], u [n, K, 2]
    (one level per case, sample and axis, shared by all steps) -> residuals [n, K, 12, 2]."""
    u = np.clip(u, GRID[0], GRID[-1])
    hi = np.clip(np.searchsorted(GRID, u, side="right"), 1, len(GRID) - 1)
    lo = hi - 1
    w = (u - GRID[lo]) / (GRID[hi] - GRID[lo])                    # [n, K, 2]
    n, K = u.shape[:2]
    out = np.empty((n, K, D.PRED, 2))
    for ax in range(2):
        q = Q[:, :, ax, :]                                         # [n, 12, G]
        a = np.take_along_axis(q, np.broadcast_to(lo[:, :, ax][:, None, :], (n, D.PRED, K)), axis=2)
        b = np.take_along_axis(q, np.broadcast_to(hi[:, :, ax][:, None, :], (n, D.PRED, K)), axis=2)
        out[..., ax] = np.transpose(a + (b - a) * w[:, None, :, ax], (0, 2, 1))
    return out


def levels_primary(n, fold, seed):
    return np.random.default_rng([SCENE_ORDER.index(fold), seed]).random((n, 20, 2))


def levels_secondary(n):
    k = np.arange(20)
    u = np.stack([(k + 0.5) / 20, (((7 * k) % 20) + 0.5) / 20], -1)
    return np.broadcast_to(u, (n, 20, 2)).copy()


def evaluate(Q, d, fold, seed):
    """Scores per case for one fold and seed."""
    st, fut, win = d["state"], d["fut"], d["win"].astype(np.int64)
    med = Q[..., int(np.flatnonzero(np.isclose(GRID, 0.5))[0])]                # [n, 12, 2]
    a1, f1 = D.ade_fde(D.to_world(st, med), fut)
    res = {"ade_k1": a1, "fde_k1": f1}
    file_codes = pd.factorize(d["file"])[0].astype(np.int64)
    group = file_codes * 100000 + win                                             # window id within the folder
    for name, u in (("prim", levels_primary(len(fut), fold, seed)), ("sec", levels_secondary(len(fut)))):
        dd = qfun(Q, u)                                                           # [n, 20, 12, 2]
        A, Fd = D.ade_fde(D.to_world(st, dd), fut)                                # [n, 20]
        res[f"minade_{name}"], res[f"minfde_{name}"] = A.min(1), Fd.min(1)
        # Social-GAN code convention: per window, the sample with the lowest summed error (ADE and FDE separately)
        for m, E in (("ade", A), ("fde", Fd)):
            S = pd.DataFrame(E).groupby(group).transform("sum").to_numpy()
            res[f"seq{m}_{name}"] = E[np.arange(len(E)), S.argmin(1)]
    lo, hi = Q[..., int(np.flatnonzero(np.isclose(GRID, 0.05))[0])], Q[..., int(np.flatnonzero(np.isclose(GRID, 0.95))[0])]
    Y = D.residuals(st, fut)
    inside = ((Y >= lo) & (Y <= hi)).all(-1)                                       # [n, 12]
    for j in range(D.PRED):
        res[f"cov_{j + 1:02d}"] = inside[:, j].astype(float)
    return res


# ---------------------------------------------------------------------------------------------------- LightGBM
def lgbm(fold):
    p = CACHE / f"lgbm_{fold}.npy"
    if p.exists():
        return np.load(p)
    from lightgbm import LGBMRegressor
    train, test = D.folder(fold, "train"), D.folder(fold, "test")
    Y = targets(train)
    out = np.zeros(test["fut"].shape)
    t0 = time.perf_counter()
    for j in range(D.PRED):
        Xc = train["X"].copy(); Xc[:, 0] = D.HORIZONS[j]
        Xt = test["X"].copy(); Xt[:, 0] = D.HORIZONS[j]
        for ax in range(2):
            m = LGBMRegressor(objective="quantile", alpha=0.5, n_estimators=100, learning_rate=0.05, num_leaves=31,
                              min_child_samples=50, verbose=-1, n_jobs=4)
            out[:, j, ax] = m.fit(Xc, Y[:, j, ax]).predict(Xt)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(p, out)
    print(f"  lgbm {fold}: {len(train['pid'])} training rows, 24 fits, {time.perf_counter() - t0:.0f} s", flush=True)
    return out


# ---------------------------------------------------------------------------------------------------- report
K1 = {"Linear": (0.79, 1.59), "LSTM": (0.70, 1.52), "Social-LSTM": (0.72, 1.54), "Social-GAN 1V-1": (0.74, 1.54),
      "Trajectron++ (EqMotion's table)": (0.53, 1.11), "Transformer-TF": (0.54, 1.17), "MemoNet": (0.55, 1.15),
      "EqMotion": (0.49, 1.03)}
K20 = {"Social-GAN 20V-20": (0.58, 1.18), "Social-GAN 20VP-20": (0.61, 1.21),
       "Trajectron++ (corrected, MGF table)": (0.31, 0.52), "AgentFormer": (0.23, 0.39), "EqMotion": (0.21, 0.35)}


def place(vals, ladder, i):
    """Placement of TabPFN's three seed values (vals) on a ladder by metric i (0 ADE, 1 FDE)."""
    m, lo, hi = float(np.mean(vals)), min(vals) - 0.005, max(vals) + 0.005
    level = [k for k, v in ladder.items() if lo <= v[i] <= hi]
    above = sorted([(v[i], k) for k, v in ladder.items() if v[i] > hi])     # worse (higher error)
    below = sorted([(v[i], k) for k, v in ladder.items() if v[i] < lo])     # better
    if not below and not level:
        txt = "lower than every entry on this table"
    elif not above and not level:
        txt = "above every entry on this table"
    else:
        parts = []
        if below and above:
            parts.append(f"between {below[-1][1]} ({below[-1][0]:.2f}) and {above[0][1]} ({above[0][0]:.2f})")
        elif below:
            parts.append(f"above {below[-1][1]} ({below[-1][0]:.2f})")
        elif above:
            parts.append(f"below {above[0][1]} ({above[0][0]:.2f})")
        if level:
            parts.append("level with " + ", ".join(level))
        txt = ", ".join(parts)
    return m, txt


def report():
    rows, cov, missing = [], [], []
    for fold in D.FOLDS:
        test = D.folder(fold, "test")
        st, fut = test["state"], test["fut"]
        from tools.benchmark_ethucy.anchors import cv_last_two
        a, f = D.ade_fde(cv_last_two(test["obs"]), fut)
        rows.append({"scene": fold, "arm": "cv_last2", "seed": -1, "ade_k1": a.mean(), "fde_k1": f.mean()})
        a, f = D.ade_fde(D.to_world(st, np.zeros(fut.shape)), fut)
        rows.append({"scene": fold, "arm": "cv_kalman", "seed": -1, "ade_k1": a.mean(), "fde_k1": f.mean()})
        if (CACHE / f"lgbm_{fold}.npy").exists():
            a, f = D.ade_fde(D.to_world(st, np.load(CACHE / f"lgbm_{fold}.npy")), fut)
            rows.append({"scene": fold, "arm": "lgbm_all", "seed": -1, "ade_k1": a.mean(), "fde_k1": f.mean(),
                         "train_rows": len(D.folder(fold, "train")["pid"])})
        for seed in SEEDS:
            Q = load_q("tabpfn", fold, seed)
            if Q is None:
                missing.append((fold, seed)); continue
            r = evaluate(Q, test, fold, seed)
            rows.append({"scene": fold, "arm": "tabpfn", "seed": seed,
                         **{k: float(np.mean(v)) for k, v in r.items() if not k.startswith("cov_")}})
            cov.append({"scene": fold, "seed": seed, **{k: float(np.mean(v)) for k, v in r.items() if k.startswith("cov_")}})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "benchmark_ethucy.csv", index=False)
    if cov:
        pd.DataFrame(cov).to_csv(OUT / "benchmark_ethucy_coverage.csv", index=False)
    print(f"missing TabPFN folds/seeds: {missing}" if missing else "TabPFN complete: 5 folds x 3 seeds")
    mets = [c for c in ["ade_k1", "fde_k1", "minade_prim", "minfde_prim", "minade_sec", "minfde_sec",
                        "seqade_prim", "seqfde_prim", "seqade_sec", "seqfde_sec"] if c in R]
    per = R.groupby(["arm", "scene"])[mets].mean().reset_index()
    for m in mets:
        t = per.pivot(index="arm", columns="scene", values=m)[D.FOLDS]
        t["average"] = t.mean(axis=1)
        print(f"\n{m} (TabPFN: mean of 3 seeds)\n{t.dropna(how='all').round(3).to_string()}")
    if missing:
        print("\nincomplete: no ladder placement"); return
    T = R[R.arm == "tabpfn"]
    sv = T.groupby("seed")[mets].apply(lambda g: g.mean())        # five-scene average per seed
    print("\nfive-scene average per seed:\n" + sv.round(4).to_string())
    C = pd.DataFrame(cov).drop(columns="seed").groupby("scene").mean()
    C.loc["average"] = C.mean()
    print("\njoint 5-95% box coverage by horizon (target 0.81):\n" + C.round(3).to_string())
    cvl = per[per.arm == "cv_last2"]["ade_k1"].mean(); cvk = per[per.arm == "cv_kalman"]["ade_k1"].mean()
    a1 = sv["ade_k1"].to_numpy(); f1 = sv["fde_k1"].to_numpy()
    a20, f20 = sv["minade_prim"].to_numpy(), sv["minfde_prim"].to_numpy()
    print("\n=== RULE (docs/BENCHMARK_ETHUCY.md section 3) ===")
    if a1.mean() < min(cvl, cvk):
        cvtxt = f"and below constant velocity ({a1.mean():.3f} vs {min(cvl, cvk):.3f} m)"
    else:
        cvtxt = None
        print(f"On this protocol TabPFN with 1,500 rows and no training does not beat constant velocity "
              f"({a1.mean():.3f} vs last-two-point {cvl:.3f} / Kalman {cvk:.3f} m, K = 1).")
    ma, ta = place(a1, K1, 0); mf, tf = place(f1, K1, 1)
    pos = f"by ADE {ta}; by FDE {tf}" if ta != tf else ta
    print(f"K = 1: On the standard ETH/UCY protocol (leave one scene out, 3.2 s observed, 4.8 s predicted), TabPFN with "
          f"1,500 example rows and no training has an average ADE / FDE of {ma:.2f} / {mf:.2f} m for one prediction "
          f"per person (K = 1): {pos}" + (f", {cvtxt}." if cvtxt else "."))
    ma, ta = place(a20, K20, 0); mf, tf = place(f20, K20, 1)
    pos = f"by ADE {ta}; by FDE {tf}" if ta != tf else ta
    print(f"K = 20: ... TabPFN with 1,500 example rows and no training has an average minADE_20 / minFDE_20 of "
          f"{ma:.2f} / {mf:.2f} m for the best of 20 samples drawn from its per-step quantiles (K = 20): {pos}.")
    if "lgbm_all" in set(per.arm):
        lg = per[per.arm == "lgbm_all"]["ade_k1"].mean()
        word = "level with" if min(a1) - 0.005 <= lg <= max(a1) + 0.005 else ("lower than" if a1.mean() < lg else "higher than")
        print(f"LightGBM (K = 1): TabPFN is {word} LightGBM trained on all training rows ({a1.mean():.3f} vs {lg:.3f} m ADE).")


def band_reference():
    """POST HOC (added after the results, not under the rule): a no-model band. For each fold and context seed, the
    per-step, per-axis quantiles at GRID of the 1,500 context rows' residuals, the same for every test case, pushed
    through the same adapter. Shows how much of the K = 20 number comes from adapter plus spread rather than the model."""
    rows = []
    for fold in D.FOLDS:
        train, test = D.folder(fold, "train"), D.folder(fold, "test")
        Y = targets(train)
        for seed in SEEDS:
            idx, _ = context(train, fold, seed)
            q = np.quantile(Y[idx], GRID, axis=0)                          # [G, 12, 2]
            Q = np.broadcast_to(np.transpose(q, (1, 2, 0))[None], (len(test["pid"]),) + q.shape[1:] + (len(GRID),))
            r = evaluate(np.ascontiguousarray(Q), test, fold, seed)
            rows.append({"scene": fold, "arm": "band_posthoc", "seed": seed,
                         **{k: float(np.mean(v)) for k, v in r.items()}})
    B = pd.DataFrame(rows)
    B.to_csv(OUT / "benchmark_ethucy_band_posthoc.csv", index=False)
    mets = ["ade_k1", "fde_k1", "minade_prim", "minfde_prim", "minade_sec", "minfde_sec", "seqade_prim", "seqfde_prim"]
    t = B.groupby("scene")[mets].mean().reindex(D.FOLDS)
    t.loc["average"] = t.mean()
    print("POST HOC no-model band through the same adapter (mean of 3 seeds):\n" + t.round(3).to_string())
    print("coverage by horizon (average):", B[[f"cov_{j:02d}" for j in range(1, 13)]].mean().round(3).tolist())


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("count-only", "pilot", "lgbm", "run", "report", "band"):
        g.add_argument(f"--{f}", action="store_true")
    a = ap.parse_args()
    if a.count_only:
        n = sum(1 for f in D.FOLDS for s in SEEDS for j in range(D.PRED) for ax in range(2)
                if not cpath("tabpfn", f, s, j, ax).exists())
        print(f"headline uncached calls {n} -> {10_000 * n:,} credits at the quoted 10,000; logged {logged_credits():,.0f}")
        return
    if a.pilot:
        val = D.folder("eth", "val")
        jobs = tabpfn_jobs("pilot", "eth", (0,), val)
        hosted(jobs, "pilot")
        Q = load_q("pilot", "eth", 0)
        print("quantiles finite:", bool(np.isfinite(Q).all()), "shape", Q.shape)
        r = evaluate(Q, val, "eth", 0)
        a0, _ = D.ade_fde(D.to_world(val["state"], np.zeros(val["fut"].shape)), val["fut"])
        ok = r["ade_k1"].mean() <= 2 * a0.mean()
        print(f"[pilot gate] val rows of training scenes: K=1 ADE {r['ade_k1'].mean():.3f} m vs Kalman CV "
              f"{a0.mean():.3f} m -> {'pass' if ok else 'FAIL'} (not a result)")
        print("pilot coverage by horizon:", [round(float(np.mean(r[f'cov_{j:02d}'])), 3) for j in range(1, 13)])
        return
    if a.lgbm:
        for f in D.FOLDS:
            lgbm(f)
        return
    if a.run:
        jobs = []
        for f in D.FOLDS:
            jobs += tabpfn_jobs("tabpfn", f, SEEDS, D.folder(f, "test"))
        hosted(jobs, "run")
        return
    if a.band:
        band_reference(); return
    report()


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    main()
