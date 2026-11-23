"""Planner v2 offline diagnostic (docs/PLANNER_V2.md "Pilot"): the fixed band against the cached LightGBM quantile
models on erratic rows of data/crowd_cross_t2_h123, which neither model saw. No seeds, no closed loop.

    python tools/planner_v2_calib.py
"""
import pickle, json, numpy as np, pandas as pd, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from foresight.core import features as F, models as M, planner as P
b = pd.read_parquet("data/crowd_cross_t2_h123/rows_f4_noise0.1_h1_2_3_kq0.01_kr0.05.parquet")
em = json.load(open("data/crowd_cross_t2_h123/meta.json"))["episodes"]
bad = set(b[b.regime == "erratic"].episode.unique()) | {int(e) for e, m in em.items() if "erratic" in (m.get("regime_before"), m.get("regime_after"))}
tr, te = b[~b.episode.isin(bad)], b[b.episode.isin(bad) & (b.regime == "erratic")].sample(20000, random_state=0)
lg = M.LGBMQuantile(); lg.models = pickle.load(open("results/planner_v2/models/lgbm_crowd_cross_t2_h123_erratic_h1_2_3_K11_n300_rows351513.pkl", "rb"))
band = M.ConstantBand().fit(F.X_of(tr), tr[["ddx", "ddy"]].to_numpy())
X, Y = F.X_of(te), te[["ddx", "ddy"]].to_numpy()
qs = np.array(P.RISK_QS)
for name, m in (("band", band), ("lgbm", lg)):
    Q = m.predict_quantiles(X, P.RISK_QS)
    for h in (1.0, 2.0, 3.0):
        k = np.isclose(te.h, h); q, y = Q[k], Y[k]
        cov = ((y >= q[:, :, 0]) & (y <= q[:, :, -1])).all(1).mean()
        pin = np.mean([np.mean(np.maximum(t * (y - q[:, :, j]), (t - 1) * (y - q[:, :, j]))) for j, t in enumerate(qs)])
        print(f"{name} h{h:g}: joint 5-95 cov {cov:.3f}  width {np.mean(q[:, :, -1] - q[:, :, 0]):.2f} m  pinball {pin:.4f}  med err {np.median(np.linalg.norm(y - q[:, :, 5], axis=1)):.3f}")
