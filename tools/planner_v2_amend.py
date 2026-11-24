"""Planner v2, amendment 1 analysis (docs/PLANNER_V2.md "Amendment 1"): collision-crowd rate at matched time.

    python tools/planner_v2_amend.py --cond switch   --out results/planner_v2/confirm      # T5, G1, G2, 40 seeds
    python tools/planner_v2_amend.py --cond noswitch --out results/planner_v2/noswitch    # T5, G2, 20 seeds
    python tools/planner_v2_amend.py --cond pilot    --out results/planner_v2/amend_pilot  # pilot seeds (check only)

Per crowd, arm A against the fixed-band control C (both inside planner v2, the same five lambda):
  point     per lambda: (mean time_capped, share of crowds with >= 1 moving-collision step) over the seeds
  D         C's points sorted by time and joined by straight lines; for every point of A whose mean time lies
            inside C's time range, d = C's interpolated collision rate at that time - A's collision rate;
            D = mean of d. Points of A outside C's time range are dropped (counted). None left: "not comparable".
            Positive D = fewer collision crowds than the control at the same speed.
  interval  paired-seed bootstrap, 2,000 draws (seeds resampled, both curves and D recomputed); 95% percentile
            interval. A draw with no comparable point counts as D = -inf (against A).
  pass      lower bound > 0, and Holm over the test family {T5, G2} per arm on the one-sided bootstrap p
            (share of draws with D <= 0) at a family level of 0.025 (the one-sided level of a 95% interval).
            G1 is reported outside the family.
Secondary, intervals only, no verdict: D_gap (same construction on mean min_gap, A - C, positive = more clearance);
T_mc (time at matched collision rate: C's time interpolated at A's collision rate, C sorted by rate, minus A's time,
where A's rate lies inside C's range); goal-reached rate per point; the closest-time lambda pair (planner_v2_compare).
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
import planner_v2_compare as PC  # noqa: E402  (extends CC.DIAL for the risk arms; secondary())

ARMS = ("risk_cvband", "risk_cvband_adapt", "risk_lgbm", "risk_lgbm_split", "risk_tabpfn", "risk_tabpfn_split",
        "risk_oracle")
CC.DIAL.update({a: "risk_lambda" for a in ARMS})
LAMBDAS = (0.1, 0.25, 0.5, 1.0, 2.0)
COND = {   # tag, crowds -> seed range
    "switch": ("pv2c", {"t5": (8100, 8139), "g1": (8200, 8239), "g2": (8300, 8339)}),
    "noswitch": ("pv2n", {"t5": (8400, 8419), "g2": (8500, 8519)}),
    "pilot": ("pv2[po]*", {"t5": (8000, 8004), "g1": (8010, 8014), "g2": (8020, 8024)}),
}
FAMILY = ("t5", "g2")
LABEL = {"risk_cvband": "fixed band (control)", "risk_cvband_adapt": "adaptive band", "risk_lgbm": "LightGBM frozen",
         "risk_lgbm_split": "LightGBM + scene rows", "risk_tabpfn": "TabPFN frozen",
         "risk_tabpfn_split": "TabPFN + scene rows", "risk_oracle": "oracle"}


def curve(D, arms, idx):
    """[(time, mc rate, gap, reached)] per arm (sorted by lambda), seeds resampled by idx."""
    return {a: [(D[a][l]["t"][idx].mean(), (D[a][l]["mc"][idx] > 0).mean(), D[a][l]["g"][idx].mean(),
                 D[a][l]["r"][idx].mean()) for l in sorted(D[a])] for a in arms}


def interp_sorted(x, y, xq):
    """Linear interpolation along points sorted by x (ties: mean y); xq outside the range -> NaN."""
    df = pd.DataFrame({"x": x, "y": y}).groupby("x").y.mean()
    xs, ys = df.index.to_numpy(float), df.to_numpy(float)
    xq = np.asarray(xq, float)
    out = np.interp(xq, xs, ys)
    out[(xq < xs.min() - 1e-12) | (xq > xs.max() + 1e-12)] = np.nan
    return out


def stats(ca, cc):
    """D (collision), D_gap, T_mc and the number of A points used, from A's and C's points."""
    ta, ma, ga = (np.array([p[i] for p in ca]) for i in range(3))
    tc, mcc, gc = (np.array([p[i] for p in cc]) for i in range(3))
    mi = interp_sorted(tc, mcc, ta)
    gi = interp_sorted(tc, gc, ta)
    use = ~np.isnan(mi)
    D = float(np.mean(mi[use] - ma[use])) if use.any() else np.nan
    Dg = float(np.mean(ga[use] - gi[use])) if use.any() else np.nan
    ti = interp_sorted(mcc, tc, ma)
    um = ~np.isnan(ti)
    T = float(np.mean(ti[um] - ta[um])) if um.any() else np.nan
    return D, Dg, T, int(use.sum())


def analyse(d, seeds, arms, n_boot, rng):
    D = {}
    for a in arms:
        D[a] = {}
        for l, g in d[d.planner == a].groupby("risk_lambda"):
            g = g.set_index("seed").loc[seeds]
            D[a][round(float(l), 6)] = {"t": g.time_capped.to_numpy(float), "mc": g.moving_collision_steps.to_numpy(float),
                                       "g": g.min_gap.to_numpy(float), "r": g.reached.to_numpy(float)}
    full = curve(D, arms, slice(None))
    idxs = [rng.integers(0, len(seeds), len(seeds)) for _ in range(n_boot)]
    boots = [curve(D, arms, ix) for ix in idxs]
    rows = []
    for a in arms:
        if a == "risk_cvband":
            continue
        est = stats(full[a], full["risk_cvband"])
        bs = np.array([stats(b[a], b["risk_cvband"])[:3] for b in boots])
        r = {"arm": a, "D": est[0], "D_gap": est[1], "T_mc": est[2], "n_points": est[3],
             "n_dropped": len(full[a]) - est[3]}
        for k, col in (("D", 0), ("D_gap", 1), ("T_mc", 2)):
            v = bs[:, col]
            vv = np.where(np.isnan(v), -np.inf, v) if k == "D" else v[~np.isnan(v)]
            r[f"{k}_lo"], r[f"{k}_hi"] = (np.percentile(vv, [2.5, 97.5]) if len(vv) else (np.nan, np.nan))
            if k == "D":
                r["p"] = float(np.mean(~(vv > 0)))
                r["empty_draws"] = int(np.isnan(v).sum())
        rows.append(r)
    pts = pd.DataFrame([dict(arm=a, risk_lambda=l, time_capped=p[0], mc_rate=p[1], min_gap=p[2], reached=p[3])
                        for a in arms for l, p in zip(sorted(D[a]), full[a])])
    return pd.DataFrame(rows), pts


def gpu_rows(crowd, seeds, n_full, min_lambdas=3):
    """Amendment 2 pod rows for one crowd: only complete blocks (all n_full seeds) count, and an arm needs at least
    min_lambdas complete lambda blocks, otherwise it is reported as not run."""
    fs = [f for f in sorted((ROOT / "results/closed").glob(f"*pv2c-{crowd}-gpu*.csv")) if not f.name.startswith("robotfeat_")]
    notes = []
    if not fs:
        return pd.DataFrame(columns=["planner"]), [f"{crowd}: no pod rows"]
    g = pd.concat([pd.read_csv(f).assign(_file=f.name) for f in fs], ignore_index=True)
    g = g[g.seed.isin(seeds) & (g.features_version == "f4")].copy()
    g["dial"] = g.risk_lambda
    g["arm"] = g.planner + ":" + g.dial.map(lambda v: f"{v:g}")
    dup = g[g.duplicated(["arm", "seed"], keep=False)]
    assert dup.empty, f"duplicate pod rows: {dup[['arm', 'seed', '_file']].head().to_dict('records')}"
    n = g.groupby("arm").seed.nunique()
    keep = set(n[n >= n_full].index)
    for arm, k in n.items():
        if arm not in keep:
            notes.append(f"{crowd}: block {arm} incomplete ({k}/{n_full} seeds): not counted")
    g = g[g.arm.isin(keep)]
    for pl, h in g.groupby("planner"):
        if pl != "risk_cvband" and h.arm.nunique() < min_lambdas:
            notes.append(f"{crowd}: {pl} has {h.arm.nunique()} complete lambda blocks (< {min_lambdas}): reported as not run")
            g = g[g.planner != pl]
    return g, notes


def holm(p, level=0.025):
    order = sorted(p, key=p.get); out, ok = {}, True
    for i, k in enumerate(order):
        ok = ok and p[k] <= level / (len(order) - i)
        out[k] = ok
    return out


def figure(pts_all, base_all, cond, out_dir, src="<out>"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"risk_cvband": "#555555", "risk_cvband_adapt": "#2a78d6", "risk_lgbm": "#1baf7a",
           "risk_lgbm_split": "#e3a21a", "risk_tabpfn": "#9b59b6", "risk_tabpfn_split": "#c0392b",
           "risk_oracle": "#000000"}
    files = []
    for c, pts in pts_all.items():
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        b = base_all.get(c)
        if b is not None and len(b):
            for pl, g in b.groupby("planner"):
                g = g.sort_values("time_capped")
                ax.plot(g.time_capped, 100 * g.mc_rate, ":", color="#bbbbbb", marker=".", lw=1)
                ax.annotate(pl, (g.time_capped.iloc[-1], 100 * g.mc_rate.iloc[-1]), fontsize=7, color="#999999")
        for a, g in pts.groupby("arm"):
            g = g.sort_values("risk_lambda")
            ax.plot(g.time_capped, 100 * g.mc_rate, "-o", color=col.get(a, "k"), lw=1.6, ms=4, label=LABEL.get(a, a))
        ax.set_xlabel("mean time to goal, failures at 40 s (s)")
        ax.set_ylabel("crowds with a moving collision (%)")
        ax.set_title(f"Planner v2, {c.upper()}, {cond}: time against collisions (one point per lambda)", fontsize=9)
        ax.legend(fontsize=7, frameon=False)
        ax.grid(alpha=0.2)
        fig.text(0.01, 0.01, f"Source: results/planner_v2/{src}_points.csv (crowd {c}); grey dotted = old baselines",
                 fontsize=6, color="#777777")
        fig.tight_layout()
        f = out_dir / f"fig_planner_v2_{cond}_{c}.png"
        fig.savefig(f, dpi=150); plt.close(fig)
        files.append(f)
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=list(COND))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fig", action="store_true", help="write media/fig_planner_v2_<cond>_<crowd>.png")
    ap.add_argument("--gpu", action="store_true", help="Amendment 2: add the pod rows (*-gpu-*), complete blocks only")
    ap.add_argument("--control", default="laptop", choices=["laptop", "pod"],
                    help="Amendment 2: control rows from the laptop (parity identical) or the pod (*-gpuctl-*)")
    a = ap.parse_args()
    tag, crowds = COND[a.cond]
    pd.set_option("display.width", 220)
    res, pts_all, base_all = [], {}, {}
    for c, (s0, s1) in crowds.items():
        q = "~(planner.str.startswith('risk_') & ((risk_form != 'sum') | (risk_box != 'outer')))"
        d, _ = CC.load(f"*{tag}-{c}-*", set(range(s0, s1 + 1)), q + " & ~_file.str.contains('-gpu')")
        if a.gpu:                                       # Amendment 2: pod rows, complete blocks only
            g, notes = gpu_rows(c, set(range(s0, s1 + 1)), s1 - s0 + 1)
            print("\n".join(notes))
            if a.control == "pod":
                if "risk_cvband" not in set(g.planner):
                    print(f"{c}: no complete pod control blocks; control not comparable"); continue
                d = d[d.planner != "risk_cvband"]
            else:
                g = g[g.planner != "risk_cvband"]
            d = pd.concat([d, g[[x for x in d.columns if x in g.columns]]], ignore_index=True)
        d = d[~d.planner.isin(ARMS) | d.risk_lambda.round(6).isin([round(x, 6) for x in LAMBDAS])]
        arms = [x for x in ARMS if x in set(d.planner)]
        common = sorted(set.intersection(*[set(g.seed) for _, g in d[d.planner.isin(arms)].groupby("arm")]))
        d = d[d.seed.isin(common)]
        R, pts = analyse(d, common, arms, a.n_boot, np.random.default_rng(0))
        R["crowd"], R["n_seeds"] = c, len(common)
        res.append(R); pts_all[c] = pts.assign(crowd=c)
        bl = d[~d.planner.isin(ARMS)]
        if len(bl):
            g = bl.groupby("arm")
            base_all[c] = pd.DataFrame({"planner": g.planner.first(), "time_capped": g.time_capped.mean(),
                                        "mc_rate": g.moving_collision_steps.apply(lambda s: (s > 0).mean()),
                                        "min_gap": g.min_gap.mean(), "reached": g.reached.mean()}).reset_index()
        print(f"\n=== {c}: {len(common)} common seeds")
        print(pts.round(3).to_string(index=False))
        if c in base_all:
            print(base_all[c].round(3).to_string(index=False))
        sec = PC.secondary(d.assign(arm=d.planner + ":" + d.risk_lambda.map(lambda v: f"{v:g}")), n_boot=a.n_boot) \
            if {"risk_lgbm", "risk_cvband"} <= set(d.planner) else {}
        print(f"closest-time pair (lgbm vs control): {sec}")
    R = pd.concat(res, ignore_index=True)
    R["family"] = R.crowd.isin(FAMILY)
    R["holm_pass"] = False
    for arm, g in R[R.family].groupby("arm"):
        ps = dict(zip(g.crowd, g.p))
        ps |= {c: 1.0 for c in FAMILY if c not in ps}      # a family crowd not run counts as p = 1 (Amendment 2)
        hp = holm(ps)
        R.loc[g.index, "holm_pass"] = [hp[c] for c in g.crowd]
    R["PASS"] = R.family & R.holm_pass & (R.D_lo > 0)
    print("\n=== D = control's collision rate at A's time - A's rate (positive = safer at the same speed)")
    cols = ["crowd", "arm", "n_seeds", "n_points", "n_dropped", "D", "D_lo", "D_hi", "p", "empty_draws", "holm_pass",
            "PASS", "D_gap", "D_gap_lo", "D_gap_hi", "T_mc", "T_mc_lo", "T_mc_hi"]
    print(R[cols].round(3).to_string(index=False).replace("-inf", "-inf (an empty draw)"))
    if a.out:
        R[cols].to_csv(f"{a.out}_D.csv", index=False)
        pd.concat(pts_all.values()).to_csv(f"{a.out}_points.csv", index=False)
        if base_all:
            pd.concat([b.assign(crowd=c) for c, b in base_all.items()]).to_csv(f"{a.out}_baselines.csv", index=False)
    if a.fig:
        if a.gpu:                                       # Amendment 2: family crowds only, separate file names
            pts_all = {c: v for c, v in pts_all.items() if c in FAMILY}
        for f in figure(pts_all, base_all, a.cond + ("_gpu" if a.gpu else ""), ROOT / "media",
                        Path(a.out).name if a.out else "<out>"):
            print("wrote", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
