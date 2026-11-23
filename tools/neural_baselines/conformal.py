"""Split-conformal ranges around a deterministic +2.0 s point (arm c; plan: docs/BASELINES_NEURAL.md).

Mondrian (group-conditional) split conformal: the calibration residuals y - point (agent frame, per axis) are
split into four speed bins fixed before any run (Kalman speed at t: < 0.2, 0.2-0.8, 0.8-1.4, >= 1.4 m/s). In each
bin and axis the five quantile offsets are weighted residual quantiles at levels pushed outward by the
finite-sample factor (1 + 1/n), each training scene weighing the same. A bin with fewer than MIN_BIN calibration
rows uses the pooled offsets. Plain (one-bin) split conformal is the same call with edges=().
"""
from __future__ import annotations

import numpy as np

from tools.neural_baselines.common import QS

EDGES = (0.2, 0.8, 1.4)
MIN_BIN = 50


def _wq(x, w, level):
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(c, level), len(x) - 1)])


def _levels(n):
    return [float(np.clip(0.5 + (q - 0.5) * (1 + 1 / n), 0.0, 1.0)) for q in QS]


def fit(res, speed, weights=None, edges=EDGES):
    """res [n, 2] calibration residuals, speed [n]. Returns {"edges", "pooled" [2, 5], "bins" [n_bins, 2, 5]}."""
    w = np.ones(len(res)) if weights is None else np.asarray(weights, float)

    def offsets(m):
        lv = _levels(int(m.sum()))
        return np.array([[_wq(res[m, a], w[m], l) for l in lv] for a in range(2)])

    allm = np.ones(len(res), bool)
    pooled = offsets(allm)
    b = np.digitize(speed, edges)
    bins = np.stack([offsets(b == k) if (b == k).sum() >= MIN_BIN else pooled for k in range(len(edges) + 1)])
    return {"edges": tuple(edges), "pooled": pooled, "bins": bins}


def apply(point, speed, cal):
    """point [n, 2] -> quantiles [n, 2, 5] = point + the offsets of each row's speed bin (sorted)."""
    b = np.digitize(speed, cal["edges"])
    return np.sort(point[:, :, None] + cal["bins"][b], axis=-1)


def scene_weights(scene_labels):
    """Each scene weighs the same: weight 1 / (rows of that scene)."""
    s = np.asarray(scene_labels)
    u, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    return 1.0 / cnt[inv]
