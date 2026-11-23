"""Planner v2 analysis, the rule of docs/PLANNER_V2.md. Reuses tools/curve_compare.py unchanged (its DIAL map is
extended at run time so each risk arm's dial is risk_lambda).

    python tools/planner_v2_compare.py --phase pilot
    python tools/planner_v2_compare.py --phase confirm --out results/planner_v2/confirm

Per crowd (T5 cell, G1, G2), on the seeds every arm finished:
  points      per arm and dial: mean time_capped, moving-collision crowd rate, mean min_gap, goal-reached rate,
              and the straight-line time floor (start-goal distance - 0.5 m arrive radius, at 1.0 m/s)
  gate 1      risk_oracle vs risk_cvband, curve_compare rule (matched safety, 2 s, both axes, every point)
  gate 2      risk_lgbm vs risk_cvband, same rule; Holm across the three crowds (one-sided bootstrap p, worst point
              and axis, as curve_compare --holm)
  secondary   the (lambda_lgbm, lambda_cvband) pair with the closest mean times, if within 1 s: paired-seed
              bootstrap 95% of the difference in moving-collision crowd rate and in mean min_gap (lgbm - control);
              Holm across the three crowds per measure, one-sided (lgbm safer)
  context     every v2 arm against each old baseline curve (stop_go, cv, reactive, vo), curve_compare rule; no claim
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import curve_compare as CC  # noqa: E402

ARMS = ("risk_cvband", "risk_lgbm", "risk_oracle")
CC.DIAL.update({a: "risk_lambda" for a in ARMS})
SEEDS = {"pilot": {"t5": (8000, 8004), "g1": (8010, 8014), "g2": (8020, 8024)},
         "confirm": {"t5": (8100, 8119), "g1": (8200, 8219), "g2": (8300, 8319)}}
TAG = {"pilot": "pv2p", "confirm": "pv2c"}
MATCH_S = 1.0          # secondary: the closest lambda pair must be within this many seconds


def holm(p):
    """Holm-Bonferroni at 5% over a dict name -> p; returns name -> pass."""
    order = sorted(p, key=p.get); out, ok = {}, True
    for i, k in enumerate(order):
        ok = ok and p[k] <= 0.05 / (len(order) - i)
        out[k] = ok
    return out


def points_table(d):
    g = d.groupby("arm")
    t = pd.DataFrame({"n": g.seed.nunique(), "time_capped": g.time_capped.mean(),
                      "mc_rate": g.moving_collision_steps.apply(lambda s: (s > 0).mean()),
                      "min_gap": g.min_gap.mean(), "reached": g.reached.mean(),
                      "seconds_stopped": g.seconds_stopped.mean(), "risk_sat_rate": g.risk_sat_rate.mean(),
                      "pred_ms_per_plan": g.pred_ms_per_plan.mean()})
    return t.reset_index()


def floor(d):
    """Per seed: straight start-goal distance - 0.5 m at 1.0 m/s, from any arm that reached the goal."""
    r = d[d.reached & d.path_efficiency.notna()]
    return (r.path_efficiency * r.path_length).groupby(r.seed).first()


def secondary(d, a="risk_lgbm", b="risk_cvband", n_boot=2000, seed=0):
    pa, pb = d[d.planner == a], d[d.planner == b]
    ta, tb = pa.groupby("arm").time_capped.mean(), pb.groupby("arm").time_capped.mean()
    pairs = sorted(((abs(x - y), i, j) for i, x in ta.items() for j, y in tb.items()))
    if not pairs or pairs[0][0] > MATCH_S:
        return {"pair": None, "dt": pairs[0][0] if pairs else np.nan}
    dt, ia, ib = pairs[0]
    seeds = sorted(set(pa[pa.arm == ia].seed) & set(pb[pb.arm == ib].seed))
    A = pa[pa.arm == ia].set_index("seed").loc[seeds]; B = pb[pb.arm == ib].set_index("seed").loc[seeds]
    mc = (A.moving_collision_steps.to_numpy() > 0).astype(float) - (B.moving_collision_steps.to_numpy() > 0)
    gap = A.min_gap.to_numpy(float) - B.min_gap.to_numpy(float)
    tt = A.time_capped.to_numpy(float) - B.time_capped.to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(seeds), (n_boot, len(seeds)))
    out = {"pair": f"{ia} vs {ib}", "dt": dt, "n": len(seeds)}
    for k, v, better in (("mc", mc, -1), ("gap", gap, +1), ("time", tt, -1)):
        bs = v[idx].mean(axis=1)
        out |= {f"{k}_diff": v.mean(), f"{k}_lo": np.percentile(bs, 2.5), f"{k}_hi": np.percentile(bs, 97.5),
                f"{k}_p": float(np.mean(~(better * bs > 0)))}          # one-sided: lgbm better
    return out


MARGINS = {"gap": 0.158, "mc": 0.244}     # RESULTS.md amendment 2, exploratory matched-time margins


def gate_rows(R, lams):
    """Keep only the comparisons at these control dials (None = all, the rule)."""
    if lams is None:
        return R
    dial = R.b.str.split(":").str[1].astype(float).round(6)
    return R[dial.isin([round(x, 6) for x in lams])]


def summarise(R):
    return bool(R.beats.all()), float(R.p.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=list(SEEDS))
    ap.add_argument("--crowds", nargs="*", default=["t5", "g1", "g2"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--no-context", action="store_true")
    ap.add_argument("--out", default=None, help="prefix for CSV outputs")
    ap.add_argument("--glob", default=None, help="file pattern with {c} for the crowd (default *<tag>-{c}-*)")
    ap.add_argument("--lambdas", type=float, nargs="*", default=None, help="keep only these v2 dials (the rule's list)")
    ap.add_argument("--gate-lambdas", type=float, nargs="*", default=None,
                    help="judge the gates only at these control dials (an option for the approver, not the rule)")
    ap.add_argument("--matched", default="time", choices=["time", "safety"],
                    help="time = the rule; safety = curve_compare --matched safety (margins 0.158 m, 0.244), an option")
    ap.add_argument("--risk-form", default="sum", choices=["union", "sum"], help="v2 rows with this risk form only")
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    gate1, gate2, sec, pts_all, ctx_all = {}, {}, {}, [], []
    for c in a.crowds:
        s0, s1 = SEEDS[a.phase][c]
        pat = (a.glob or "*" + TAG[a.phase] + "-{c}-*").format(c=c)
        d, seeds = CC.load(pat, set(range(s0, s1 + 1)),
                           f"~(planner.str.startswith('risk_') & (risk_form != '{a.risk_form}'))")
        if a.lambdas is not None:
            keep = ~d.planner.isin(ARMS) | d.risk_lambda.round(6).isin([round(x, 6) for x in a.lambdas])
            d = d[keep]
        fl = floor(d)
        print(f"\n=== {c}: {len(seeds)} common seeds; time floor mean {fl.mean():.2f} s "
              f"(range {fl.min():.2f}-{fl.max():.2f}, {len(fl)} seeds)")
        pts = points_table(d).assign(crowd=c)
        pts_all.append(pts)
        print(pts.round(3).to_string(index=False))
        present = set(d.planner)
        if {"risk_oracle", "risk_cvband"} <= present:
            R, _ = CC.compare(d, "risk_oracle", "risk_cvband", n_boot=a.n_boot, matched=a.matched, margins=MARGINS)
            R = gate_rows(R, a.gate_lambdas)
            gate1[c] = summarise(R)
            print("\ngate 1, oracle vs control (diff = control time - oracle time at matched safety, s):\n"
                  + R.round(3).to_string(index=False))
        if {"risk_lgbm", "risk_cvband"} <= present:
            R, _ = CC.compare(d, "risk_lgbm", "risk_cvband", n_boot=a.n_boot, matched=a.matched, margins=MARGINS)
            R = gate_rows(R, a.gate_lambdas)
            gate2[c] = summarise(R)
            print("\ngate 2, lgbm vs control:\n" + R.round(3).to_string(index=False))
            Rr, _ = CC.compare(d, "risk_cvband", "risk_lgbm", n_boot=a.n_boot)
            print(f"  reverse (control beats lgbm every point): {summarise(Rr)}")
            sec[c] = secondary(d, n_boot=a.n_boot)
            print(f"\nsecondary (closest lambda pair): {pd.Series(sec[c]).to_string()}")
        if not a.no_context:
            for arm in sorted(present & set(ARMS)):
                for b in CC.BASELINES:
                    if b in present:
                        R, _ = CC.compare(d, arm, b, n_boot=a.n_boot)
                        ok, p = summarise(R)
                        ctx_all.append(dict(crowd=c, a=arm, b=b, beats=ok, p=p))
    print("\n=== verdicts")
    for c, (ok, p) in gate1.items():
        print(f"gate 1 (sanity) {c}: oracle beats control every point = {ok}, worst p {p:.3f}")
    if gate2:
        hp = holm({c: p for c, (ok, p) in gate2.items()})
        for c, (ok, p) in gate2.items():
            print(f"gate 2 {c}: lgbm beats control every point = {ok}, worst p {p:.3f}, Holm pass {hp[c]}, "
                  f"PASS = {ok and hp[c]}")
    for k in ("mc", "gap"):
        ps = {c: s[f"{k}_p"] for c, s in sec.items() if s.get("pair")}
        if ps:
            hp = holm(ps)
            for c in ps:
                s = sec[c]
                print(f"secondary {k} {c}: {s[f'{k}_diff']:+.3f} [{s[f'{k}_lo']:+.3f}, {s[f'{k}_hi']:+.3f}] "
                      f"p {ps[c]:.3f} Holm pass {hp[c]}  ({s['pair']}, dt {s['dt']:.2f} s)")
    for c, s in sec.items():
        if not s.get("pair"):
            print(f"secondary {c}: no lambda pair within {MATCH_S:g} s (closest {s['dt']:.2f} s): not computable")
    if ctx_all:
        C = pd.DataFrame(ctx_all)
        C["holm_pass"] = False
        for _, g in C.groupby(["crowd", "a"]):                        # Holm across the baselines, as in T5
            hp = holm(dict(zip(g.b, g.p)))
            C.loc[g.index, "holm_pass"] = [hp[b] for b in g.b]
        C["beats_holm"] = C.beats & C.holm_pass
        ctx_all = C.to_dict("records")
        print("\ncontext (no claim):\n" + C.round(3).to_string(index=False))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pd.concat(pts_all).to_csv(f"{a.out}_points.csv", index=False)
        pd.DataFrame([dict(crowd=c, **s) for c, s in sec.items()]).to_csv(f"{a.out}_secondary.csv", index=False)
        g = [dict(gate=1, crowd=c, beats=ok, p=p) for c, (ok, p) in gate1.items()]
        g += [dict(gate=2, crowd=c, beats=ok, p=p) for c, (ok, p) in gate2.items()]
        pd.DataFrame(g).to_csv(f"{a.out}_gates.csv", index=False)
        if ctx_all:
            pd.DataFrame(ctx_all).to_csv(f"{a.out}_context.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
