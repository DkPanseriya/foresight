"""Rows from the new place, and similar rows from the bank, on five real scenes (plan: docs/CONTEXT_STUDY.md,
committed before any prediction of this study was scored).

    python tools/context_study.py --dry           # planned hosted calls, uncached calls, credit estimate (no call)
    python tools/context_study.py --pilot         # 2 hosted calls on training-scene rows + LightGBM timing; no score
    python tools/context_study.py --run           # all hosted TabPFN arms (cached; a rerun costs nothing)
    python tools/context_study.py --lgbm eth      # LightGBM arms for one held-out scene (local, 4 threads)
    python tools/context_study.py --report        # scores, bootstrap, verdicts, results/context_study*.csv

Data, test scoring and bootstrap come from tools/loso5.py; hosted calls from tools/model_sweep.py; LightGBM fits and
tuned settings from tools/baselines_tuned.py; similarity from foresight/core/context.py (all imported, not copied).
Tokens come from .env (TABPFN_TOKEN, TABPFN_TOKEN_2) and are never printed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foresight.core import features as F  # noqa: E402
from foresight.core.context import Bank  # noqa: E402
from tools.baselines_tuned import candidates, fit_predict  # noqa: E402  (chdir to repo root on import)
from tools.loso5 import N_CTX, N_TEST, SCENES, SEEDS, boot, load, scores  # noqa: E402
from tools.model_sweep import Api, is_quota, one_axis, _norm  # noqa: E402

QS = (0.05, 0.1, 0.5, 0.9, 0.95)
FRAC, GAP, H = 0.3, 4.0, 2.0          # split at 30% of recording time; test rows start T_s + 4 s
KS = (0, 50, 100, 250, 500)
N_Q, N_EXTRA = 500, 500               # similarity queries; extra bank rows in the control arm
CAP_CALLS = 300                       # 3,000,000 credits at 10,000 per call, whole study incl. pilot
PER_CALL = 10_000
CFG = dict(factor="cs", path="v3.5_default", n_est=None, version="v3.5")
CACHE = ROOT / "results/context_study_cache"
USAGE = ROOT / "results/api_usage.csv"
# tuned settings from docs/BASELINES_TUNED.md (committed table; candidate indices of the original search)
ALL_CAND = {"eth": 9, "hotel": 6, "zara1": 6, "zara2": 15, "univ": 6}
SAME_CAND = 2


# ---------------------------------------------------------------- data, split, contexts
def split(d):
    """Early part (label known by T_s), later-part test rows (a >= T_s + GAP, crossers dropped by raw agent_id)."""
    a = d.episode * 60.0 + d.t
    Ts = FRAC * float(a.max())
    E = d[a + H <= Ts].copy()
    E["tk"] = (E.episode * 60.0 + E.t + H)
    E = E.sort_values(["tk", "agent_id", "t"], ascending=[False, True, True])   # most recent first
    L = d[a >= Ts + GAP]
    cross = set(E.agent_id) & set(L.agent_id)
    L = L[~L.agent_id.isin(cross)]
    te = L.sample(min(N_TEST, len(L)), random_state=0).reset_index(drop=True)
    return dict(Ts=Ts, E=E, test=te, n_cross=len(cross), n_late=len(L))


def setup():
    data = {s: load(s) for s in SCENES}
    sp = {s: split(data[s]) for s in SCENES}
    return data, sp


def base(data, test, seed):
    train = [s for s in SCENES if s != test]
    return pd.concat([data[s].sample(N_CTX // len(train), random_state=seed) for s in train], ignore_index=True)


def extra_bank(data, test, seed):
    """Control: 125 more rows per training scene, not in this seed's base rows."""
    train = [s for s in SCENES if s != test]
    out = []
    for s in train:
        b = data[s].sample(N_CTX // len(train), random_state=seed).index
        out.append(data[s].drop(index=b).sample(N_EXTRA // len(train), random_state=100 + seed))
    return pd.concat(out, ignore_index=True)


def knn_ctx(data, sp, test):
    train = [s for s in SCENES if s != test]
    pool = pd.concat([data[s].assign(src=s) for s in train], ignore_index=True)
    bank = Bank(pool, max_rows=len(pool) + 1)
    assert len(bank.df) == len(pool)
    q = sp[test]["E"].sample(min(N_Q, len(sp[test]["E"])), random_state=0)
    k = int(np.ceil(N_CTX / len(q)))
    while True:
        idx = bank.knn(q, k)
        if len(idx) >= N_CTX:
            break
        k += 1
    idx = idx[:N_CTX]
    assert len(idx) == N_CTX
    return bank.df.iloc[idx].reset_index(drop=True), k


def contexts(data, sp):
    """All TabPFN jobs: (arm, scene, seed, context DataFrame). Deterministic arms only at seed 0."""
    jobs = []
    for s in SCENES:
        E = sp[s]["E"]
        for seed in SEEDS:
            b = base(data, s, seed)
            for k in KS:
                jobs.append((f"tab_k{k}", s, seed, pd.concat([b, E.iloc[:k]], ignore_index=True)))
            jobs.append(("tab_bank500", s, seed, pd.concat([b, extra_bank(data, s, seed)], ignore_index=True)))
        kc, _ = knn_ctx(data, sp, s)
        jobs.append(("tab_knn", s, 0, kc))
        jobs.append(("tab_knn_k500", s, 0, pd.concat([kc, E.iloc[:500]], ignore_index=True)))
    return jobs


# ---------------------------------------------------------------- hosted calls, cache
def key(Xc, yc, Xt):
    h = hashlib.sha1()
    for a in (Xc, yc, Xt):
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes()); h.update(str(a.shape).encode())
    h.update(CFG["path"].encode())
    return h.hexdigest()[:20]


def calls_so_far():
    return len(list(CACHE.glob("*.json")))       # one json per hosted call ever made by this study (pilot too)


def hosted(api, tag, Xc, yc, Xt, meta_extra):
    """One cached hosted regressor call. Returns quantiles [n, 5] and whether a call was made."""
    kk = key(Xc, yc, Xt)
    f = CACHE / f"{kk}.npy"
    if f.exists():
        return np.load(f), False
    if calls_so_far() + 1 > CAP_CALLS:
        raise RuntimeError(f"cap: {calls_so_far()} calls made, next would pass {CAP_CALLS}")
    u0 = api.used()
    try:
        Q, meta, sec = one_axis(api, CFG, Xc, yc, Xt)
    except Exception as e:  # noqa: BLE001
        if api.account == 1 and is_quota(e):
            print(f"account 1 quota/limit error ({type(e).__name__}); switching to account 2", flush=True)
            api.use(2); u0 = api.used()
            Q, meta, sec = one_axis(api, CFG, Xc, yc, Xt)
        else:
            raise
    u1 = api.used()
    meta.update(tag=tag, **meta_extra, account=api.account, server_delta=u1 - u0, seconds=round(sec, 3),
                ctx_rows=len(Xc), key=kk, utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    if meta["billing_model_version"] is not None and _norm(meta["billing_model_version"]) != _norm(CFG["version"]):
        raise RuntimeError(f"billed as {meta['billing_model_version']}, pinned {CFG['version']}; stopping")
    np.save(f, Q)
    f.with_suffix(".json").write_text(json.dumps(meta))
    print(f"  {tag}: {sec:.1f} s, server delta {u1 - u0:,}, billed {meta['billing_model_version']}, "
          f"n_est {meta['n_estimators']}, account {api.account}", flush=True)
    return Q, True


def log_usage(api, label, n_calls, n_acct, err=None):
    after = {}
    cur = api.account
    for i in list(api.before):
        api.use(i); after[i] = api.used()
    api.use(cur)
    cr = sum(after[i] - api.before[i] for i in api.before)
    day = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    U = pd.read_csv(USAGE)
    prev = pd.to_numeric(U.loc[U.date_utc == day, "credits"], errors="coerce").sum()
    usage = "; ".join(f"account {i} server usage {api.before[i]} -> {after[i]}" for i in api.before)
    note = (f"context study (docs/CONTEXT_STUDY.md) {label}; v3.5_default pinned; regressor calls served: account 1 "
            f"{n_acct[1]}; account 2 {n_acct[2]}; {usage} (account may be shared with other sessions); credits column = "
            f"server delta" + (f"; stopped: {err}" if err else "") + f"; running total {day}: {int(prev + cr)} credits")
    with open(USAGE, "a", newline="", encoding="utf-8") as fh:
        fh.write(f"{day},context_study {label} (tools/context_study.py),{n_calls},{cr},{note.replace(',', ';')}\n")
    print(f"hosted calls {n_calls}; credits by server delta {cr:,}; study calls in cache {calls_so_far()}", flush=True)


def dry(data, sp):
    jobs = contexts(data, sp)
    n = unc = 0
    for arm, s, seed, ctx in jobs:
        Xc, Xt = F.X_of(ctx), F.X_of(sp[s]["test"])
        for ax in range(2):
            n += 1
            unc += not (CACHE / f"{key(Xc, ctx[['ddx', 'ddy']].to_numpy(float)[:, ax], Xt)}.npy").exists()
    print(f"planned hosted calls {n}; uncached {unc}; estimate {unc * PER_CALL:,} credits "
          f"(study calls already made {calls_so_far()}; cap {CAP_CALLS} calls = {CAP_CALLS * PER_CALL:,})")
    for s in SCENES:
        kc, k = knn_ctx(data, sp, s)
        print(f"  {s}: T_s {sp[s]['Ts']:.0f} s, early {len(sp[s]['E'])}, later kept {sp[s]['n_late']}, ids dropped "
              f"{sp[s]['n_cross']}, test {len(sp[s]['test'])} rows / {sp[s]['test'].person.nunique()} persons; "
              f"knn neighbours per query {k}, scene mix {kc.src.value_counts().to_dict()}")


def run_hosted(data, sp):
    jobs = contexts(data, sp)
    todo = sum(1 for arm, s, seed, ctx in jobs for ax in range(2)
               if not (CACHE / f"{key(F.X_of(ctx), ctx[['ddx', 'ddy']].to_numpy(float)[:, ax], F.X_of(sp[s]['test']))}.npy").exists())
    if calls_so_far() + todo > CAP_CALLS:
        raise SystemExit(f"{calls_so_far()} made + {todo} planned > cap {CAP_CALLS}; nothing run")
    print(f"uncached hosted calls {todo}", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    api = Api()
    n, n_acct, err = 0, {1: 0, 2: 0}, None
    try:
        for arm, s, seed, ctx in jobs:
            Xc, Yc, Xt = F.X_of(ctx), ctx[["ddx", "ddy"]].to_numpy(float), F.X_of(sp[s]["test"])
            for ax in range(2):
                _, made = hosted(api, f"{arm} {s} seed {seed} ax {ax}", Xc, Yc[:, ax], Xt,
                                 dict(arm=arm, scene=s, seed=seed, axis=ax))
                if made:
                    n += 1; n_acct[api.account] += 1
    except Exception as e:  # noqa: BLE001
        err = repr(e)[:300]; print("stopped:", err, flush=True)
    log_usage(api, "run", n, n_acct, err)


def pilot(data, sp):
    """Training-scene rows only, no score: ETH-out fold, seed-0 base + 500 extra Hotel rows, predict Univ rows."""
    CACHE.mkdir(parents=True, exist_ok=True)
    b = base(data, "eth", 0)
    hot = data["hotel"].drop(index=data["hotel"].sample(375, random_state=0).index).sample(500, random_state=7)
    ctx = pd.concat([b, hot], ignore_index=True)
    te = data["univ"].sample(N_TEST, random_state=11)
    Xc, Yc, Xt = F.X_of(ctx), ctx[["ddx", "ddy"]].to_numpy(float), F.X_of(te)
    api = Api()
    n, n_acct = 0, {1: 0, 2: 0}
    for ax in range(2):
        Q, made = hosted(api, f"pilot ax {ax}", Xc, Yc[:, ax], Xt, dict(arm="pilot", scene="train-only", seed=0, axis=ax))
        n += made; n_acct[api.account] += made
        print(f"  pilot ax {ax}: quantile array {Q.shape}, finite {np.isfinite(Q).all()} (no score computed)")
    log_usage(api, "pilot", n, n_acct)
    pool = pd.concat([data[s] for s in SCENES if s != "eth"], ignore_index=True)   # largest pool, 30k rows
    X, Y = F.X_of(pool), pool[["ddx", "ddy"]].to_numpy(float)
    cands = candidates("lgbm", 16)
    for c in sorted(set(ALL_CAND.values())) + [SAME_CAND]:
        t0 = time.process_time(); w0 = time.perf_counter()
        fit_predict("lgbm", cands[c], X if c != SAME_CAND else X[:2000], Y if c != SAME_CAND else Y[:2000], [Xt])
        print(f"  lgbm c{c:02d}: wall {time.perf_counter() - w0:.1f} s, CPU {time.process_time() - t0:.1f} s "
              f"({len(X) if c != SAME_CAND else 2000} rows)", flush=True)


# ---------------------------------------------------------------- LightGBM arms (local)
def lpath(arm, s, seed):
    return CACHE / f"lgbm_{arm}_{s}_{seed}.npy"


def run_lgbm(data, sp, s):
    CACHE.mkdir(parents=True, exist_ok=True)
    cands = candidates("lgbm", 16)
    E, Xt = sp[s]["E"], F.X_of(sp[s]["test"])
    pool = pd.concat([data[x] for x in SCENES if x != s], ignore_index=True)
    t0 = time.process_time(); w0 = time.perf_counter()
    for k in KS:
        if not lpath(f"all_k{k}", s, 0).exists():
            d = pd.concat([pool, E.iloc[:k]], ignore_index=True)
            (Q,) = fit_predict("lgbm", cands[ALL_CAND[s]], F.X_of(d), d[["ddx", "ddy"]].to_numpy(float), [Xt])
            np.save(lpath(f"all_k{k}", s, 0), Q)
        for seed in SEEDS:
            if not lpath(f"same_k{k}", s, seed).exists():
                d = pd.concat([base(data, s, seed), E.iloc[:k]], ignore_index=True)
                (Q,) = fit_predict("lgbm", cands[SAME_CAND], F.X_of(d), d[["ddx", "ddy"]].to_numpy(float), [Xt])
                np.save(lpath(f"same_k{k}", s, seed), Q)
        print(f"  {s} k {k}: done, wall {time.perf_counter() - w0:.0f} s, CPU {time.process_time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- report
def rows_df(data, sp):
    recs = []
    jobs = contexts(data, sp)
    tab = {}
    for arm, s, seed, ctx in jobs:
        Xc, Yc, Xt = F.X_of(ctx), ctx[["ddx", "ddy"]].to_numpy(float), F.X_of(sp[s]["test"])
        tab[(arm, s, seed)] = np.stack([np.load(CACHE / f"{key(Xc, Yc[:, ax], Xt)}.npy") for ax in range(2)], axis=1)
    for s in SCENES:
        te = sp[s]["test"]; Yt = te[["ddx", "ddy"]].to_numpy(float)
        for seed in SEEDS:
            arms = {a: tab[(a, s, seed if (a, s, seed) in tab else 0)] for a in
                    [f"tab_k{k}" for k in KS] + ["tab_bank500", "tab_knn", "tab_knn_k500"]}
            for k in KS:
                arms[f"lgbm_same_k{k}"] = np.load(lpath(f"same_k{k}", s, seed))
                arms[f"lgbm_all_k{k}"] = np.load(lpath(f"all_k{k}", s, 0))
            for a, Q in arms.items():
                recs.append(pd.DataFrame({"scene": s, "seed": seed, "model": a, "row": np.arange(len(te)),
                                          "person": te.person.to_numpy(), **scores(Q, Yt)}))
    df = pd.concat(recs, ignore_index=True)
    # gain pseudo-arms: score at k minus score at k = 0, per (scene, seed, row)
    g = []
    for fam in ("tab", "lgbm_same", "lgbm_all"):
        z = df[df.model == f"{fam}_k0"].set_index(["scene", "seed", "row"])
        for k in KS[1:]:
            x = df[df.model == f"{fam}_k{k}"].set_index(["scene", "seed", "row"])
            gg = x.copy()
            for m in ("joint90", "is90", "err", "width90"):
                gg[m] = x[m] - z[m]
            g.append(gg.reset_index().assign(model=f"gain_{fam}_k{k}"))
    return df, pd.concat(g, ignore_index=True)


CONTRASTS = (  # (label, a, b, primary)
    [("P1 gain tab k500", "tab_k500", "tab_k0", True),
     ("P2 gain tab - gain lgbm_same, k500", "gain_tab_k500", "gain_lgbm_same_k500", True),
     ("P3 knn - random", "tab_knn", "tab_k0", True)]
    + [(f"gain tab k{k}", f"tab_k{k}", "tab_k0", False) for k in (50, 100, 250)]
    + [(f"gain lgbm_same k{k}", f"lgbm_same_k{k}", "lgbm_same_k0", False) for k in KS[1:]]
    + [(f"gain lgbm_all k{k}", f"lgbm_all_k{k}", "lgbm_all_k0", False) for k in KS[1:]]
    + [(f"gain tab - gain lgbm_same, k{k}", f"gain_tab_k{k}", f"gain_lgbm_same_k{k}", False) for k in (50, 100, 250)]
    + [(f"gain tab - gain lgbm_all, k{k}", f"gain_tab_k{k}", f"gain_lgbm_all_k{k}", False) for k in KS[1:]]
    + [("level tab - lgbm_all, k500", "tab_k500", "lgbm_all_k500", False),
       ("level tab - lgbm_all, k0", "tab_k0", "lgbm_all_k0", False),
       ("level tab - lgbm_same, k500", "tab_k500", "lgbm_same_k500", False),
       ("tab k500 - tab bank500", "tab_k500", "tab_bank500", False),
       ("tab bank500 - tab k0", "tab_bank500", "tab_k0", False),
       ("knn_k500 - tab k500", "tab_knn_k500", "tab_k500", False),
       ("knn_k500 - tab k0", "tab_knn_k500", "tab_k0", False)])


def word(lo, hi):
    lo, hi = round(lo, 9), round(hi, 9)
    return "below" if hi < 0 else "above" if lo > 0 else "includes0"


def report(data, sp):
    df, gains = rows_df(data, sp)
    out = ROOT / "results"
    df.round(6).to_csv(out / "context_study_rows.csv", index=False)
    allr = pd.concat([df, gains], ignore_index=True)
    order = ([f"tab_k{k}" for k in KS] + ["tab_bank500", "tab_knn", "tab_knn_k500"]
             + [f"lgbm_same_k{k}" for k in KS] + [f"lgbm_all_k{k}" for k in KS])
    lvl = df.groupby(["scene", "model"])[["joint90", "is90", "err", "width90"]].mean().reset_index()
    pooled = df.groupby("model")[["joint90", "is90", "err", "width90"]].mean()
    for met in ("is90", "joint90", "err", "width90"):
        t = lvl.pivot(index="model", columns="scene", values=met).reindex(order)[SCENES]
        t["pooled"] = pooled[met].reindex(order)
        print(f"\n{met} (mean over 3 seeds)\n{t.round(3).to_string()}")
    rng = np.random.default_rng(0)
    summ = []
    for lab, a, b, prim in CONTRASTS:
        for scope in ["pooled"] + SCENES:
            sub = allr if scope == "pooled" else allr[allr.scene == scope]
            for met in ("is90", "joint90", "err"):
                if met != "is90" and scope != "pooled":
                    continue
                d, lo, hi = boot(sub, met, a, b, rng)
                summ.append({"contrast": lab, "a": a, "b": b, "primary": prim, "scope": scope, "metric": met,
                             "diff": d, "lo": lo, "hi": hi})
    S = pd.DataFrame(summ)
    S.to_csv(out / "context_study.csv", index=False)
    pis = S[(S.metric == "is90")]
    tab = pis.pivot_table(index="contrast", columns="scope", values="diff", sort=False)[["pooled"] + SCENES]
    print("\nis90 contrasts (diff):\n" + tab.round(3).to_string())
    print("\npooled is90 intervals:")
    for _, r in pis[pis.scope == "pooled"].iterrows():
        print(f"  {r.contrast:<40} {r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]  {word(r.lo, r.hi)}")
    print("\npooled coverage / error differences:")
    for _, r in S[(S.scope == "pooled") & (S.metric != "is90")].iterrows():
        print(f"  {r.contrast:<40} {r.metric} {r['diff']:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]")
    print("\nper-scene is90 intervals (primaries):")
    for _, r in pis[(pis.primary) & (pis.scope != "pooled")].iterrows():
        print(f"  {r.contrast:<40} {r.scope:<6} {r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]")
    P = pis[pis.scope == "pooled"].set_index("contrast")
    for lab in ("P1 gain tab k500", "P2 gain tab - gain lgbm_same, k500", "P3 knn - random"):
        r = P.loc[lab]
        near = min(abs(r.lo), abs(r.hi)) < 0.005 and word(r.lo, r.hi) != "includes0"
        print(f"VERDICT {lab}: {word(r.lo, r.hi)}{' (only just)' if near else ''}; "
              f"{r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]")
    C = [json.loads(f.read_text()) for f in sorted(CACHE.glob("*.json"))]
    if C:
        C = pd.DataFrame(C); C.to_csv(out / "context_study_calls.csv", index=False)
        print("\ncalls by arm/account:\n" + C.groupby(["arm", "account", "billing_model_version"]).size().to_string())
        print(f"round trip s median {C.seconds.median():.2f}; server delta sum {C.server_delta.sum():,}")
    for s in SCENES:
        kc, k = knn_ctx(data, sp, s)
        print(f"knn {s}: neighbours per query {k}; scene mix {kc.src.value_counts().to_dict()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--lgbm", default=None)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    data, sp = setup()
    if a.dry:
        dry(data, sp)
    elif a.pilot:
        pilot(data, sp)
    elif a.run:
        run_hosted(data, sp)
    elif a.lgbm:
        run_lgbm(data, sp, a.lgbm)
    elif a.report:
        report(data, sp)
    else:
        raise SystemExit("give --dry, --pilot, --run, --lgbm SCENE or --report")


if __name__ == "__main__":
    main()
