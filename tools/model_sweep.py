"""TabPFN model-version sweep on the five-scene leave-one-out test (plan: docs/MODEL_SWEEP.md, fixed before any run).

    python tools/model_sweep.py --count-only            # planned calls and server cost quotes (no credits)
    python tools/model_sweep.py --step ref,A            # reference rerun + factor A (hosted, TABPFN_TOKEN)
    python tools/model_sweep.py --step B,C              # factors B and C
    python tools/model_sweep.py --report                # tables, bootstrap, CSVs from the cache (no API)

Legacy versions (v2, v2.5, v2.6) are priced `legacy_v2` by the server (~936,000 per call here, against 10,000 for
v3+). They are ON HOLD (docs/MODEL_SWEEP.md) and run only with `--step L --legacy`, which needs a separate decision.

Tokens come from .env (TABPFN_TOKEN, TABPFN_TOKEN_2); they are never printed or written anywhere.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foresight.core import features as F  # noqa: E402
from foresight.core import models as M  # noqa: E402
from tools.loso5 import BOOT, H, N_CTX, N_TEST, SCENES, SEEDS, boot, load, scores  # noqa: E402,F401

QS = (0.05, 0.1, 0.5, 0.9, 0.95)
CAP_CREDITS = 4_000_000            # whole sweep, all invocations together (sum of model_sweep rows in api_usage.csv)
MIN_GAP_S = 1.5                     # >= 1.5 s between hosted calls (documented limit 60 predicts per minute)
USAGE = ROOT / "results/api_usage.csv"
CACHE = ROOT / "results/model_sweep_cache"
REF_SCENE, REF_SEED = "eth", 0      # reference reproduction check: one scene, one seed
WILD = 0.10                         # reference rerun mean is90 differs from stored by > 10% -> stop (rule)

# name: factor, model_path (None = server "auto", as tools/loso5.py), n_estimators (None = server default), ctx rows
VARIANTS = {
    "ref_rerun":    dict(factor="ref", path=None, n_est=None, ctx=1500, version=None),
    "v3.5":         dict(factor="A", path="v3.5_default", n_est=None, ctx=1500, version="v3.5"),
    "v3":           dict(factor="A", path="v3_default", n_est=None, ctx=1500, version="v3"),
    "v3.5-fast":    dict(factor="A", path="v3.5-fast_default", n_est=None, ctx=1500, version="v3.5-fast"),
    "v3.5_n1":      dict(factor="B", path="v3.5_default", n_est=1, ctx=1500, version="v3.5"),
    "v3.5_n4":      dict(factor="B", path="v3.5_default", n_est=4, ctx=1500, version="v3.5"),
    "v3.5_ctx500":  dict(factor="C", path="v3.5_default", n_est=None, ctx=500, version="v3.5"),
    "v3.5_ctx5000": dict(factor="C", path="v3.5_default", n_est=None, ctx=5000, version="v3.5"),
    "v2":           dict(factor="L", path="v2_default", n_est=None, ctx=1500, version="v2"),
    "v2.5":         dict(factor="L", path="v2.5_default", n_est=None, ctx=1500, version="v2.5"),
    "v2.6":         dict(factor="L", path="v2.6_default", n_est=None, ctx=1500, version="v2.6"),
}
FULL = [v for v, c in VARIANTS.items() if c["factor"] != "ref"]


def _env():
    out = {}
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


class Api:
    """Holds the active account (1 or 2); switches to 2 only on a quota/limit error from account 1."""

    def __init__(self):
        import tabpfn_client
        self.tc, self.env, self.account, self.before, self.last = tabpfn_client, _env(), None, {}, 0.0
        self.use(1)

    def use(self, i):
        tok = self.env["TABPFN_TOKEN" if i == 1 else "TABPFN_TOKEN_2"]
        os.environ["TABPFN_TOKEN"] = tok          # M.make("tabpfn", api=True) reads it (foresight/core/models.py)
        self.tc.set_access_token(tok)
        self.account = i
        if i not in self.before:
            self.before[i] = self.used()
            print(f"account {i}: server usage before {self.before[i]:,}", flush=True)

    def used(self):
        from tabpfn_client.client import ServiceClient
        return int(ServiceClient.get_api_usage(self.tc.config.get_access_token())["current_usage"])

    def spent(self):
        """Credits spent this invocation, all accounts (server delta)."""
        cur = self.account
        tot = 0
        for i, b in self.before.items():
            if i != cur:
                self.use(i)
            tot += self.used() - b
        if self.account != cur:
            self.use(cur)
        return tot

    def quote(self, Xc, Xt, version, n_est):
        from tabpfn_client.cost import estimate_cost
        r = estimate_cost(Xc, Xt, model_version=version, n_estimators=n_est)
        return int(r.estimated_cost), r.pricing_version

    def gap(self):
        w = MIN_GAP_S - (time.monotonic() - self.last)
        if w > 0:
            time.sleep(w)


def _norm(v):
    return re.sub(r"[^a-z0-9]", "", str(v).lower().replace("modelversion.", "")) if v is not None else None


def _meta(m):
    md = getattr(m, "_last_meta", None)
    g = (lambda k: md.get(k)) if isinstance(md, dict) else (lambda k: getattr(md, k, None))
    return {k: (None if md is None else (str(g(k)) if g(k) is not None else None))
            for k in ("billing_model_version", "n_estimators", "execution_mode")}


def one_axis(api, cfg, Xc, yc, Xt):
    """One hosted regressor call (fit + predict) for one axis. Returns quantiles [n, 5], meta, seconds."""
    from tabpfn_client import TabPFNRegressor
    api.gap()
    t0 = time.perf_counter()
    if cfg["factor"] == "ref":           # exactly as tools/loso5.py: M.make("tabpfn", api=True), no model_path
        m = M.make("tabpfn", api=True)
        reg = m._new()
    else:
        kw = {"model_path": cfg["path"]}
        if cfg["n_est"] is not None:
            kw["n_estimators"] = cfg["n_est"]
        reg = TabPFNRegressor(**kw)
    reg.fit(Xc, yc)
    q = reg.predict(Xt, output_type="quantiles", quantiles=list(QS))   # as TabPFNQuantile.predict_quantiles
    sec = time.perf_counter() - t0
    api.last = time.monotonic()
    return np.stack(q, axis=1), _meta(reg), sec


def is_quota(e):
    s = str(e).lower()
    return any(k in s for k in ("quota", "usage limit", "limit exceeded", "exceeded", "429", "too many"))


def prior_spent():
    U = pd.read_csv(USAGE)
    return float(pd.to_numeric(U.loc[U.run.astype(str).str.startswith("model_sweep"), "credits"],
                               errors="coerce").fillna(0).sum())


def setup():
    data = {s: load(s) for s in SCENES}
    old = pd.read_csv(ROOT / "results/loso5_rows.csv")
    tests = {}
    for s in SCENES:
        te = data[s].sample(min(N_TEST, len(data[s])), random_state=0).reset_index(drop=True)
        o = old[(old.scene == s) & (old.model == "tabpfn") & (old.seed == 0)].sort_values("row")
        assert len(o) == len(te) and (o.person.to_numpy() == te.person.to_numpy()).all(), f"{s}: test rows differ"
        tests[s] = te
    print("test rows and persons match results/loso5_rows.csv in all five scenes", flush=True)
    return data, tests, old


def context(data, test, seed, n):
    train = [s for s in SCENES if s != test]
    per = n // len(train)
    for s in train:
        assert len(data[s]) >= per, f"{s}: {len(data[s])} rows < {per} needed"
    return pd.concat([data[s].sample(per, random_state=seed) for s in train], ignore_index=True)


def jobs_for(v):
    if v == "ref_rerun":
        return [(REF_SCENE, REF_SEED)]
    return [(s, seed) for s in SCENES for seed in SEEDS]


def cpath(v, s, seed, ax):
    return CACHE / f"{v}_{s}_{seed}_ax{ax}.npy"


def default_n_est():
    """Ensemble size the server reported for v3.5 at default settings (from factor A metadata)."""
    vals = set()
    for f in CACHE.glob("v3.5_*_ax*.json"):
        if re.match(r"v3\.5_(eth|hotel|zara1|zara2|univ)_", f.name):
            n = json.loads(f.read_text()).get("n_estimators")
            if n is not None:
                vals.add(int(float(n)))
    return vals


def run(steps, legacy, count_only):
    data, tests, old = setup()
    plan = [v for v, c in VARIANTS.items() if c["factor"] in steps]
    if "L" in steps and not legacy:
        raise SystemExit("legacy versions are on hold (docs/MODEL_SWEEP.md); pass --legacy only after a decision")
    if "B" in steps:
        dflt = default_n_est()
        if not dflt and not count_only:
            raise SystemExit("factor B needs factor A's v3.5 metadata first (default ensemble size)")
        for v in ("v3.5_n1", "v3.5_n4"):
            if VARIANTS[v]["n_est"] in dflt:
                print(f"{v}: skipped, equals the server default ensemble size {dflt}", flush=True)
                plan.remove(v)
    todo = [(v, s, seed, ax) for v in plan for (s, seed) in jobs_for(v) for ax in range(2)
            if not cpath(v, s, seed, ax).exists()]
    print(f"planned variants {plan}; uncached hosted calls {len(todo)}", flush=True)
    api = Api()
    prior = prior_spent()
    print(f"sweep credits already logged (api_usage.csv model_sweep rows): {prior:,.0f}; cap {CAP_CREDITS:,}", flush=True)
    quotes = {}
    for v in plan:
        c = VARIANTS[v]
        ctx = context(data, "eth", 0, c["ctx"])
        quotes[v] = api.quote(F.X_of(ctx), F.X_of(tests["eth"]), c["version"], c["n_est"])
        n_v = sum(1 for t in todo if t[0] == v)
        print(f"  {v}: quote {quotes[v][0]:,} per call ({quotes[v][1]}), {n_v} uncached calls", flush=True)
    proj0 = prior + sum(quotes[t[0]][0] for t in todo)
    print(f"projected sweep total from quotes: {proj0:,.0f} (cap {CAP_CREDITS:,})", flush=True)
    if count_only:
        return
    if proj0 > CAP_CREDITS:
        raise SystemExit("quoted projection above the cap; nothing run")
    CACHE.mkdir(parents=True, exist_ok=True)
    calls, err, n_acct, factor_seen = 0, None, {1: 0, 2: 0}, set()
    try:
        for i, (v, s, seed, ax) in enumerate(todo):
            c = VARIANTS[v]
            if prior + api.spent() + quotes[v][0] > CAP_CREDITS:
                raise RuntimeError(f"next call would pass the cap ({prior + api.spent():,.0f} spent)")
            te, ctx = tests[s], context(data, s, seed, c["ctx"])
            Xc, yc, Xt = F.X_of(ctx), ctx[["ddx", "ddy"]].to_numpy(float)[:, ax], F.X_of(te)
            u0 = api.used()
            try:
                Q, meta, sec = one_axis(api, c, Xc, yc, Xt)
            except Exception as e:  # noqa: BLE001
                if api.account == 1 and is_quota(e):
                    print(f"account 1 quota/limit error ({type(e).__name__}); switching to account 2", flush=True)
                    api.use(2); u0 = api.used()
                    Q, meta, sec = one_axis(api, c, Xc, yc, Xt)
                else:
                    raise
            calls += 1; n_acct[api.account] += 1
            u1 = api.used()
            meta.update(variant=v, scene=s, seed=seed, axis=ax, seconds_api_round_trip=round(sec, 3),
                        account=api.account, server_delta=u1 - u0, model_path=c["path"] or "auto(None)",
                        n_estimators_requested=c["n_est"], ctx_rows=len(ctx),
                        utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
            np.save(cpath(v, s, seed, ax), Q)
            cpath(v, s, seed, ax).with_suffix(".json").write_text(json.dumps(meta))
            print(f"  {v} {s} seed {seed} ax {ax}: {sec:.1f} s round trip, server delta {u1 - u0:,}, billed as "
                  f"{meta['billing_model_version']}, n_est {meta['n_estimators']}, account {api.account}", flush=True)
            if c["version"] is not None and meta["billing_model_version"] is not None and \
                    _norm(meta["billing_model_version"]) != _norm(c["version"]):
                raise RuntimeError(f"{v}: pinned {c['version']} but billed as {meta['billing_model_version']}"
                                   " -> cannot be pinned; stopping")
            if c["factor"] not in factor_seen:
                factor_seen.add(c["factor"])
                per = max(u1 - u0, 1)
                rest = sum(quotes[t[0]][0] * per / max(quotes[v][0], 1) for t in todo[i + 1:])
                proj = prior + api.spent() + rest
                print(f"  first call of factor {c['factor']}: measured {per:,} (quote {quotes[v][0]:,}) -> projected "
                      f"sweep total {proj:,.0f} (cap {CAP_CREDITS:,})", flush=True)
                if proj > CAP_CREDITS:
                    raise RuntimeError(f"projected sweep total {proj:,.0f} above cap; stopping")
            if v == "ref_rerun" and ax == 1:
                ref_check(old, tests)
    except Exception as e:  # noqa: BLE001
        err = repr(e)[:300]; print("stopped:", err, flush=True)
    cr = api.spent()
    day = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    after = {}
    for i in list(api.before):
        api.use(i); after[i] = api.used()
    U = pd.read_csv(USAGE)
    prev = pd.to_numeric(U.loc[U.date_utc == day, "credits"], errors="coerce").sum()
    usage = "; ".join(f"account {i} server usage {api.before[i]} -> {after[i]}" for i in api.before)
    note = (f"TabPFN model-version sweep on the five-scene leave-one-out (docs/MODEL_SWEEP.md) steps {'+'.join(steps)}; "
            f"variants {'/'.join(plan)}; regressor calls served: account 1 {n_acct[1]}, account 2 {n_acct[2]}; {usage} "
            f"(account may be shared with other sessions); credits column = server delta"
            + (f"; stopped: {err}" if err else "") + f"; running total {day}: {int(prev + cr)} credits")
    with open(USAGE, "a", newline="", encoding="utf-8") as fh:
        fh.write(f"{day},model_sweep {'+'.join(steps)} (tools/model_sweep.py),{calls},{cr},"
                 f"{note.replace(',', ';')}\n")
    print(f"hosted calls this run {calls}; credits {cr:,}; sweep total {prior + cr:,.0f}", flush=True)


def ref_check(old, tests):
    """Rerun of the hosted default (as tools/loso5.py) on one scene and seed against the stored LOSO5 rows."""
    te = tests[REF_SCENE]; Yt = te[["ddx", "ddy"]].to_numpy(float)
    Q = np.stack([np.load(cpath("ref_rerun", REF_SCENE, REF_SEED, ax)) for ax in range(2)], axis=1)
    sc = scores(Q, Yt)
    o = old[(old.scene == REF_SCENE) & (old.model == "tabpfn") & (old.seed == REF_SEED)].sort_values("row")
    out = {"stored_is90": float(o.is90.mean()), "rerun_is90": float(sc["is90"].mean()),
           "max_abs_row_diff_is90": float(np.abs(o.is90.to_numpy() - sc["is90"]).max()),
           "stored_joint90": float(o.joint90.mean()), "rerun_joint90": float(sc["joint90"].mean()),
           "stored_err": float(o.err.mean()), "rerun_err": float(sc["err"].mean())}
    rel = abs(out["rerun_is90"] - out["stored_is90"]) / out["stored_is90"]
    out["rel_diff_is90"] = rel
    if cpath("v3.5", REF_SCENE, REF_SEED, 0).exists() and cpath("v3.5", REF_SCENE, REF_SEED, 1).exists():
        Q35 = np.stack([np.load(cpath("v3.5", REF_SCENE, REF_SEED, ax)) for ax in range(2)], axis=1)
        out["auto_vs_v3.5_max_abs_quantile_diff"] = float(np.abs(Q35 - Q).max())
    print("reference rerun check:", json.dumps({k: round(v, 6) for k, v in out.items()}), flush=True)
    (CACHE / "ref_check.json").write_text(json.dumps(out, indent=1))
    if rel > WILD:
        raise RuntimeError(f"reference rerun differs from the stored rows by {rel:.1%} (> {WILD:.0%}); stopping")
    return out


def report():
    data, tests, old = setup()
    recs, calls = [], []
    done = []
    for v in FULL:
        if not all(cpath(v, s, seed, ax).exists() for s in SCENES for seed in SEEDS for ax in range(2)):
            continue
        done.append(v)
        for s in SCENES:
            te = tests[s]; Yt = te[["ddx", "ddy"]].to_numpy(float)
            for seed in SEEDS:
                Q = np.stack([np.load(cpath(v, s, seed, ax)) for ax in range(2)], axis=1)
                recs.append(pd.DataFrame({"scene": s, "seed": seed, "model": v, "row": np.arange(len(te)),
                                          "person": te.person, **scores(Q, Yt)}))
    for f in sorted(CACHE.glob("*.json")):
        if f.name != "ref_check.json":
            calls.append(json.loads(f.read_text()))
    C = pd.DataFrame(calls)
    out = ROOT / "results"
    if len(C):
        C.to_csv(out / "model_sweep_calls.csv", index=False)
    if CACHE.joinpath("ref_check.json").exists() and cpath("v3.5", REF_SCENE, REF_SEED, 1).exists():
        ref_check(old, tests)
    if not done:
        print("no complete variant yet"); return
    stored = old[old.model.isin(["tabpfn", "lgbm_all"])].replace({"model": {"tabpfn": "tabpfn_ref"}})
    V = pd.concat(recs, ignore_index=True)
    V.round(6).to_csv(out / "model_sweep_rows.csv", index=False)
    df = pd.concat([stored, V], ignore_index=True)
    order = ["tabpfn_ref", "lgbm_all"] + done
    lvl = df.groupby(["scene", "model"])[["joint90", "is90", "err", "width90"]].mean().reset_index()
    pooled = df.groupby("model")[["joint90", "is90", "err", "width90"]].mean()
    for met in ("is90", "joint90", "err", "width90"):
        t = lvl.pivot(index="model", columns="scene", values=met).reindex(order)[SCENES]
        t["pooled"] = pooled[met].reindex(order)
        print(f"\n{met} (mean over 3 seeds)\n{t.round(3).to_string()}")
    rng = np.random.default_rng(0)
    summ = []
    for v in done:
        for ref in ("tabpfn_ref", "lgbm_all"):
            for scope in SCENES + ["pooled"]:
                sub = df if scope == "pooled" else df[df.scene == scope]
                for met in ("is90", "joint90", "err"):
                    d, lo, hi = boot(sub, met, v, ref, rng)
                    summ.append({"comparison": f"{v} - {ref}", "scope": scope, "metric": met,
                                 "diff": d, "lo": lo, "hi": hi})
    S = pd.DataFrame(summ); S.to_csv(out / "model_sweep.csv", index=False)
    print("\n" + S[S.metric == "is90"].round(3).to_string(index=False))
    if len(C):
        g = C[C.variant.isin(done + ["ref_rerun"])].groupby("variant")
        print("\nAPI round-trip seconds per regressor call (fit + predict, not model latency):")
        print(g.seconds_api_round_trip.describe()[["count", "50%", "25%", "75%"]].round(2).to_string())
        print("\nbilled versions / ensemble sizes reported by the server:")
        print(C.groupby(["variant", "billing_model_version", "n_estimators", "account"]).size().to_string())
        print("\nserver delta per call:\n" + g.server_delta.describe()[["count", "mean", "min", "max"]].to_string())
    for v in done:
        p = S[(S.comparison == f"{v} - tabpfn_ref") & (S.metric == "is90") & (S.scope == "pooled")].iloc[0]
        lo, hi = round(p.lo, 9), round(p.hi, 9)     # float noise (~1e-17) on bit-identical rows counts as 0
        word = "better" if hi < 0 else "worse" if lo > 0 else "the same result"
        line = (f"VERDICT {v} (docs/MODEL_SWEEP.md rule): {word} on this test; pooled is90 vs reference "
                f"{p['diff']:+.3f} [{p.lo:+.3f}, {p.hi:+.3f}]")
        if v == "v2" and word == "the same result":
            line += "; the open-licence v2 weights match on this test"
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="", help="comma list of ref, A, B, C, L")
    ap.add_argument("--legacy", action="store_true", help="allow legacy versions (on hold)")
    ap.add_argument("--count-only", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report(); return
    steps = [s.strip() for s in a.step.split(",") if s.strip()]
    if not steps:
        raise SystemExit("give --step (ref, A, B, C) or --report")
    run(steps, a.legacy, a.count_only)


if __name__ == "__main__":
    main()
