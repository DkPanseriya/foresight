"""Count check and the two anchors (rules fixed in docs/BENCHMARK_ETHUCY.md section 2 before this ran).

    python -m tools.benchmark_ethucy.anchors --sgan <dir with the Social-GAN loader's exported npz files>

The export comes from running Social-GAN's own TrajectoryDataset (sgan 691231e) in a scratch folder, one npz per
<fold>_<split> with obs [n, 2, 8] and pred [n, 2, 12] in loader order. Writes results/benchmark_ethucy_anchors.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tools.benchmark_ethucy import data as D

PUBLISHED_CVM = {"eth": (0.58, 1.15), "hotel": (0.27, 0.51), "zara1": (0.34, 0.76), "zara2": (0.31, 0.69),
                 "univ": (0.46, 1.02), "average": (0.39, 0.83)}      # Schöller et al. 2020, Table I, "OUR"
TOL_B = 0.01            # m, fixed before computing (doc section 2)
TOL_A = 1e-9            # m


def count_check(sgan_dir):
    bad = []
    for fold in D.FOLDS:
        for split in ("test", "train", "val"):
            d = D.folder(fold, split)
            s = np.load(Path(sgan_dir) / f"{fold}_{split}.npz")
            obs = np.transpose(s["obs"], (0, 2, 1)); pred = np.transpose(s["pred"], (0, 2, 1))
            same_n = len(obs) == len(d["obs"]) and len(s["sse"]) == d["n_windows"]
            dmax = float(max(np.abs(obs - d["obs"].astype(np.float32)).max(),
                             np.abs(pred - d["fut"].astype(np.float32)).max())) if same_n else np.inf
            print(f"  {fold}/{split}: Social-GAN {len(s['sse'])} windows / {len(obs)} cases, ours {d['n_windows']} / "
                  f"{len(d['obs'])}, max |coord diff| {dmax:.1e}", flush=True)
            if not same_n or dmax > 0:
                bad.append(f"{fold}/{split}")
    if bad:
        raise SystemExit(f"COUNT CHECK FAILED: {bad}")
    print("count check passed: same windows, same people, same order, identical coordinates in all 15 folders")


def anchor_a():
    out = {}
    for fold in D.FOLDS:
        d = D.folder(fold, "test")
        dd = D.residuals(d["state"], d["fut"])
        ade, fde = D.ade_fde(D.to_world(d["state"], dd), d["fut"])
        out[fold] = (float(ade.max()), float(fde.max()))
        print(f"  anchor (a) {fold}: {len(ade)} cases, max ADE {ade.max():.1e} m, max FDE {fde.max():.1e} m")
    if max(max(v) for v in out.values()) > TOL_A:
        raise SystemExit("ANCHOR (a) FAILED")
    return out


def scholler_windows(path):
    """Schöller et al.'s slicing (ped_dataset.py / dataset_utils.Sample.slice): per person, positions in frame order,
    windows of up to 20 sliding by one, windows shorter than 10 dropped."""
    a = D.read_file(path)
    a = a[np.lexsort((a[:, 0],))]
    out = []
    for pid in np.unique(a[:, 1]):
        xy = a[a[:, 1] == pid][:, 2:4]
        for s in range(len(xy)):
            w = xy[s:s + D.SEQ]
            if len(w) >= 10:
                out.append(w)
    return out


def cv_last_two(obs):
    """Constant velocity from the last observed displacement, repeated for 12 steps: [n, 12, 2]."""
    v = obs[:, -1] - obs[:, -2]
    return obs[:, -1][:, None] + v[:, None] * np.arange(1, D.PRED + 1)[None, :, None]


def anchor_b():
    files = {"eth": ["eth/test/biwi_eth.txt"], "hotel": ["hotel/test/biwi_hotel.txt"],
             "zara1": ["zara1/test/crowds_zara01.txt"], "zara2": ["zara2/test/crowds_zara02.txt"],
             "univ": ["univ/test/students001.txt", "univ/test/students003.txt"]}
    res = {}
    for sc, fs in files.items():
        ade, fde = [], []
        for f in fs:
            for w in scholler_windows(D.DATA / f):
                obs, fut = w[:8], w[8:]
                pred = cv_last_two(obs[None])[0][:len(fut)]
                e = np.linalg.norm(pred - fut, axis=1)
                ade.append(e.mean()); fde.append(e[-1])
        res[sc] = (float(np.mean(ade)), float(np.mean(fde)), len(ade))
    res["average"] = tuple(float(np.mean([res[s][i] for s in files])) for i in (0, 1)) + (0,)
    ok = True
    for sc, (pa, pf) in PUBLISHED_CVM.items():
        a, f, n = res[sc]
        good = abs(a - pa) <= TOL_B and abs(f - pf) <= TOL_B
        ok &= good
        print(f"  anchor (b) {sc}: ours {a:.4f} / {f:.4f} m ({n} windows), published {pa:.2f} / {pf:.2f}, "
              f"diff {a - pa:+.4f} / {f - pf:+.4f} -> {'ok' if good else 'OUT OF TOLERANCE'}")
    if not ok:
        raise SystemExit("ANCHOR (b) FAILED: stop (doc section 2)")
    return res


def cv_on_sgan():
    """Not an anchor: last-two-point and Kalman constant velocity on the Social-GAN test windows."""
    rows = []
    for fold in D.FOLDS:
        d = D.folder(fold, "test")
        a2, f2 = D.ade_fde(cv_last_two(d["obs"]), d["fut"])
        ak, fk = D.ade_fde(D.to_world(d["state"], np.zeros(d["fut"].shape)), d["fut"])
        rows.append({"scene": fold, "cases": len(a2), "cv_last2_ade": a2.mean(), "cv_last2_fde": f2.mean(),
                     "cv_kalman_ade": ak.mean(), "cv_kalman_fde": fk.mean()})
    t = pd.DataFrame(rows)
    print(t.round(4).to_string(index=False))
    print("average of the five scenes:", t.drop(columns=["scene", "cases"]).mean().round(4).to_dict())
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sgan", required=True)
    a = ap.parse_args()
    count_check(a.sgan)
    A = anchor_a()
    B = anchor_b()
    C = cv_on_sgan()
    recs = [{"check": "anchor_a", "scene": s, "max_ade": v[0], "max_fde": v[1]} for s, v in A.items()]
    recs += [{"check": "anchor_b_scholler_cvm", "scene": s, "ade": v[0], "fde": v[1], "windows": v[2],
              "published_ade": PUBLISHED_CVM[s][0], "published_fde": PUBLISHED_CVM[s][1]} for s, v in B.items()]
    recs += [{"check": "cv_on_sgan_windows", **r} for r in C.to_dict("records")]
    out = D.ROOT / "results/benchmark_ethucy_anchors.csv"
    pd.DataFrame(recs).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
