"""Planner v2 offline table (docs/PLANNER_V2.md, amendment 1): which quantile sources can differ at all?

    python tools/planner_v2_calib.py [--workers 15] [--out results/planner_v2/offline_table.csv]

Bank data/crowd_cross_t2_h123 (the T5 / G2 bank), horizons 1, 2, 3 s, quantile levels planner.RISK_QS. No seeds, no
closed loop, no TabPFN. Episodes that never contain erratic behaviour are split by episode (features.split_by_episode,
25% test); the fixed band and the frozen LightGBM are fitted on the training episodes only.
  (i)  in-distribution: every row of the held-out non-erratic episodes;
  (ii) post-switch erratic: rows at t >= the switch of every episode that switches into erratic (never trained on).
Arms, as in the loop (run_closed.py risk_*), emulated causally per episode in 2 s refreshes: at refresh time tau the
rows with t_known <= tau are "known"; predictions for rows with tau <= t < tau + 2 use what was known at tau.
  band          ConstantBand on the training rows
  adaptive band band widened by the online conformal offset, batch rule d += 0.05 (miss rate - 0.2) per refresh, scored
                on the raw 5-95% box widened by d_used (per episode from d = 0)
  lgbm frozen   LightGBM quantiles (model defaults) on the training rows
  lgbm + scene  frozen averaged with a LightGBM on the episode's <= 250 most recent known rows (>= 20 rows), as
                risk_lgbm_split
Labels: truth (the loop's scene model and offset use observed, filtered positions; a disclosed difference).
Scores per horizon: pinball loss averaged over the 11 levels and both axes; 90% interval score (5-95%, alpha 0.1)
averaged over both axes.
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foresight.core import features as F, models as M, planner as P  # noqa: E402

BANK = ROOT / "data/crowd_cross_t2_h123"
QS = np.asarray(P.RISK_QS)
REFRESH, REC, THIN = 2.0, 250, 20
G = {}


def scores(Q, Y):
    """Q [n, 2, K], Y [n, 2] -> pinball [n], interval score 90% [n]."""
    e = Y[:, :, None] - Q
    pin = np.maximum(QS * e, (QS - 1) * e).mean(axis=(1, 2))
    lo, hi = Q[:, :, 0], Q[:, :, -1]
    isc = ((hi - lo) + 20 * np.maximum(lo - Y, 0) + 20 * np.maximum(Y - hi, 0)).mean(axis=1)
    return pin, isc


def init(band_tab, lgbm_models):
    G["band"] = band_tab
    m = M.LGBMQuantile(); m.models = lgbm_models
    G["lgbm"] = m


def episode(args):
    """All four arms on one episode's rows (ep: DataFrame, eval_from: first t evaluated)."""
    ep, eval_from = args
    ep = ep.sort_values(["t", "agent_id", "h"]).reset_index(drop=True)
    X, Y = F.X_of(ep), ep[["ddx", "ddy"]].to_numpy()
    hidx = np.searchsorted([1.0, 2.0, 3.0], ep.h.to_numpy())
    band = G["band"][hidx]                                              # [n, 2, K]
    frozen = G["lgbm"].predict_quantiles(X, QS)
    out = {k: np.full((len(ep), 2, len(QS)), np.nan) for k in ("band", "adaptive band", "lgbm frozen", "lgbm + scene")}
    out["band"], out["lgbm frozen"] = band, frozen
    d, sgn = 0.0, np.where(QS < 0.5, -1.0, np.where(QS > 0.5, 1.0, 0.0))
    d_used = np.full(len(ep), np.nan)
    t, tk = ep.t.to_numpy(), ep.t_known.to_numpy()
    taus = np.arange(0.0, t.max() + REFRESH, REFRESH)
    last_tau = None
    for tau in taus:
        win = (t >= tau - 1e-9) & (t < tau + REFRESH - 1e-9)
        if last_tau is not None:                                         # offset: score rows newly known
            new = (tk > last_tau + 1e-9) & (tk <= tau + 1e-9)
            if new.any():
                lo, hi = band[new][:, :, 0] - d_used[new, None], band[new][:, :, -1] + d_used[new, None]
                miss = ((Y[new] < lo) | (Y[new] > hi)).any(axis=1)
                d += 0.05 * (miss.mean() - 0.2)
        last_tau = tau
        if not win.any():
            continue
        d_used[win] = d
        out["adaptive band"][win] = np.sort(band[win] + sgn * d, axis=-1)
        if t[win].max() < eval_from - 1e-9:
            out["lgbm + scene"][win] = frozen[win]                      # not evaluated: skip the scene fit
            continue
        known = np.flatnonzero(tk <= tau + 1e-9)
        rec = known[np.argsort(tk[known], kind="stable")][-REC:]
        if len(rec) < THIN:
            out["lgbm + scene"][win] = frozen[win]
        else:
            sc = M.LGBMQuantile(n_jobs=1).fit(X[rec], Y[rec]).predict_quantiles(X[win], QS)
            out["lgbm + scene"][win] = np.sort((frozen[win] + sc) / 2, axis=2)
    keep = t >= eval_from - 1e-9
    rows = []
    for arm, Q in out.items():
        pin, isc = scores(Q[keep], Y[keep])
        rows.append(pd.DataFrame({"arm": arm, "h": ep.h.to_numpy()[keep], "pinball": pin, "is90": isc,
                                  "episode": ep.episode.to_numpy()[keep]}))
    return pd.concat(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--out", default=str(ROOT / "results/planner_v2/offline_table.csv"))
    a = ap.parse_args()
    b = pd.read_parquet(next(BANK.glob("rows_f4_noise0.1_h1_2_3_*.parquet")))
    em = json.loads((BANK / "meta.json").read_text())["episodes"]
    err_eps = set(b[b.regime == "erratic"].episode.unique()) | {
        int(e) for e, m in em.items() if "erratic" in (m.get("regime_before"), m.get("regime_after"))}
    clean = b[~b.episode.isin(err_eps)]
    tr, _, te = F.split_by_episode(clean)
    train, test = clean[tr], clean[te]
    print(f"train {train.episode.nunique()} episodes / {len(train)} rows; test {test.episode.nunique()} episodes", flush=True)
    band = M.ConstantBand().fit(F.X_of(train), train[["ddx", "ddy"]].to_numpy())
    Xh = np.zeros((3, F.X_of(train).shape[1])); Xh[:, 0] = (1.0, 2.0, 3.0)
    band_tab = band.predict_quantiles(Xh, QS)
    lg = M.LGBMQuantile(n_jobs=a.workers).fit(F.X_of(train), train[["ddx", "ddy"]].to_numpy())
    lg.predict_quantiles(F.X_of(train.iloc[:1]), QS)
    print("frozen LightGBM fitted", flush=True)
    sw = [(int(e), m["regime_switch_t"]) for e, m in em.items()
          if m.get("regime_after") == "erratic" and m.get("regime_before") != "erratic" and m.get("regime_switch_t")]
    jobs = [(g, 0.0) for _, g in test.groupby("episode")] + [(b[b.episode == e], ts) for e, ts in sw]
    tags = ["in-distribution"] * test.episode.nunique() + ["post-switch erratic"] * len(sw)
    with Pool(a.workers, initializer=init, initargs=(band_tab, lg.models)) as pool:
        res = pool.map(episode, jobs)
    R = pd.concat([r.assign(rows=tag) for r, tag in zip(res, tags)], ignore_index=True)
    T = R.groupby(["rows", "h", "arm"]).agg(pinball=("pinball", "mean"), is90=("is90", "mean"),
                                            n=("pinball", "size"), episodes=("episode", "nunique")).reset_index()
    T.to_csv(a.out, index=False)
    pd.set_option("display.width", 200)
    print(T.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
