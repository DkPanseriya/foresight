"""Score the neural arms and apply the rule fixed in docs/BASELINES_NEURAL.md (run only after that doc is committed).

    python -m tools.neural_baselines.score            # checks, per-row scores, paired bootstrap, verdict

Reads results/neural_baselines/q/<arm>_<scene>_s<seed>.npz. An arm counts only when all 5 scenes x 3 seeds exist
(the "complete arms only" rule); incomplete arms are listed and skipped. Reference rows are read, never refitted:
TabPFN, lgbm_all, cv_band from results/loso5_rows.csv; lgbm_tuned_all, lgbm_tuned_same from
results/baselines_tuned_rows.csv. Metrics: scores() and boot() from tools/loso5.py (imported).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from tools.neural_baselines import common as C
from tools.loso5 import boot  # noqa: E402

# primary comparisons, in this fixed order (one rng, default_rng(0)); arm names as saved by the arm scripts
ALL_ARMS = ["lstm_all", "trajectron_all", "eqmotion_cp_all"]
SAME_ARMS = ["lstm_same", "trajectron_same", "eqmotion_cp_same"]
SECONDARY = ["trajectron_all_h7", "eqmotion_cpplain_all"]
REFS = ["lgbm_tuned_all", "lgbm_all", "cv_band"]
METRICS = ("joint90", "is90", "err", "width90")


def complete(arm):
    return all(C.has_q(arm, s, k) for s in C.SCENES for k in C.SEEDS)


def arm_rows(arm, data):
    recs = []
    for s in C.SCENES:
        te = C.test_rows(data, s); Y = te[["ddx", "ddy"]].to_numpy(float)
        for k in C.SEEDS:
            z = np.load(C.WORK / "q" / f"{arm}_{s}_s{k}.npz", allow_pickle=False)
            if (z["person"] != te.person.to_numpy().astype(str)).any() or z["Q"].shape != (len(te), 2, len(C.QS)):
                raise SystemExit(f"CHECK FAILED: {arm} {s} seed {k}: rows differ from the LOSO5 test rows")
            if not np.isfinite(z["Q"]).all():
                raise SystemExit(f"CHECK FAILED: {arm} {s} seed {k}: non-finite quantiles")
            recs.append(pd.DataFrame({"scene": s, "seed": k, "model": arm, "row": np.arange(len(te)),
                                      "person": te.person, **C.scores(z["Q"], Y)}))
    return pd.concat(recs, ignore_index=True)


def sentence(arm, lo, hi):
    if lo > 0:
        return f"{arm} is better than TabPFN (1,500 rows)"
    if hi < 0:
        return f"TabPFN (1,500 rows) is better than {arm}"
    return f"TabPFN (1,500 rows) ties {arm}"


def main():
    data = C.scene_rows(); C.check_rows(data)
    old = pd.read_csv(C.ROOT / "results/loso5_rows.csv")
    tuned = pd.read_csv(C.ROOT / "results/baselines_tuned_rows.csv")
    refs = pd.concat([old[old.model.isin(["tabpfn", "lgbm_all", "cv_band"])],
                      tuned[tuned.model.isin(["lgbm_tuned_all", "lgbm_tuned_same"])]], ignore_index=True)
    arms = ALL_ARMS + SAME_ARMS + SECONDARY
    done = [a for a in arms if complete(a)]
    print("complete arms:", done, "| incomplete or not run:", [a for a in arms if a not in done])
    df = pd.concat([refs] + [arm_rows(a, data) for a in done], ignore_index=True)
    out = C.WORK; df[df.model.isin(done)].to_csv(out / "neural_rows.csv", index=False)
    lvl = df.groupby(["scene", "model"])[list(METRICS)].mean().reset_index()
    pooled = df.groupby("model")[list(METRICS)].mean()
    print(lvl.pivot(index="model", columns="scene", values="is90").assign(pooled=pooled.is90).round(3).to_string())
    print(pooled.round(3).to_string())
    rng = np.random.default_rng(0)
    summ = []
    order = [a for a in ALL_ARMS + SAME_ARMS + SECONDARY if a in done] + REFS
    for rival in order:
        for scope in C.SCENES + ["pooled"]:
            sub = df if scope == "pooled" else df[df.scene == scope]
            for metric in ("is90", "joint90", "err"):
                d, lo, hi = boot(sub, metric, "tabpfn", rival, rng)
                summ.append({"comparison": f"tabpfn - {rival}", "scope": scope, "metric": metric,
                             "diff": d, "lo": lo, "hi": hi})
    for a in [x for x in ALL_ARMS if x in done]:                    # descriptive: neural vs tuned LightGBM
        d, lo, hi = boot(df, "is90", a, "lgbm_tuned_all", rng)
        summ.append({"comparison": f"{a} - lgbm_tuned_all", "scope": "pooled", "metric": "is90",
                     "diff": d, "lo": lo, "hi": hi})
    S = pd.DataFrame(summ); S.to_csv(out / "neural_baselines.csv", index=False)
    P = S[(S.scope == "pooled") & (S.metric == "is90")].set_index("comparison")
    print(P.round(3).to_string())
    print("\nVERDICT (docs/BASELINES_NEURAL.md rule; only complete arms):")
    for group, names in (("A, all rows", ALL_ARMS), ("B, same 1,500 rows", SAME_ARMS)):
        got = [a for a in names if a in done]
        for a in got:
            r = P.loc[f"tabpfn - {a}"]
            print(f"  {group}: {sentence(a, r.lo, r.hi)}: {r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]")
        if got:
            above = [a for a in got if P.loc[f"tabpfn - {a}", "lo"] > 0]
            below = [a for a in got if P.loc[f"tabpfn - {a}", "hi"] < 0]
            if above:
                print(f"  {group} summary: a standard neural predictor is better than TabPFN: {above}")
            elif len(below) == len(got):
                print(f"  {group} summary: TabPFN is better than every standard neural predictor run ({got})")
            else:
                print(f"  {group} summary: TabPFN is level with or better than every standard neural predictor run "
                      f"({got}; better than {below})")


if __name__ == "__main__":
    main()
