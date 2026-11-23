"""Unit tests for the neural-baseline plumbing (no data files, no scores).

    .venv/Scripts/python.exe -m pytest tools/neural_baselines/test_neural.py -q
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from tools.neural_baselines import common as C
from tools.neural_baselines import conformal as CP
from tools.neural_baselines import lstm as L


def _rows(n=50, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({"px": r.normal(size=n), "py": r.normal(size=n), "vx": r.normal(size=n),
                         "vy": r.normal(size=n), "theta": r.uniform(-np.pi, np.pi, n)})


def test_window_constants():
    assert C.N_OBS == 6 and C.H_STEP == 5 and abs((C.N_OBS - 1) * C.DT - 2.0) < 1e-12


def test_to_residual_matches_build_rows_convention():
    rows = _rows()
    xy = np.random.default_rng(1).normal(size=(len(rows), 2))
    dd = C.to_residual(rows, xy)
    for i in range(len(rows)):
        R = np.array([[np.cos(rows.theta[i]), np.sin(rows.theta[i])], [-np.sin(rows.theta[i]), np.cos(rows.theta[i])]])
        ref = R @ (xy[i] - rows[["px", "py"]].to_numpy()[i] - rows[["vx", "vy"]].to_numpy()[i] * C.H)
        assert np.allclose(dd[i], ref)


def test_to_residual_sample_axis():
    rows = _rows(7)
    xy = np.random.default_rng(2).normal(size=(7, 30, 2))
    dd = C.to_residual(rows, xy)
    assert dd.shape == (7, 30, 2)
    assert np.allclose(dd[:, 3], C.to_residual(rows, xy[:, 3]))


def test_quantiles_from_samples_rotate_first():
    # samples spread only along world x; for theta = 90 deg that is the agent's lateral axis (y after rotation)
    rows = pd.DataFrame({"px": [0.0], "py": [0.0], "vx": [0.0], "vy": [0.0], "theta": [np.pi / 2]})
    xs = np.linspace(-1, 1, 2001)
    xy = np.stack([xs, np.zeros_like(xs)], -1)[None]
    Q = C.quantiles_from_samples(C.to_residual(rows, xy))
    assert Q.shape == (1, 2, 5)
    assert np.allclose(Q[0, 0], 0, atol=1e-12)          # longitudinal: no spread
    assert np.allclose(Q[0, 1, [0, 4]], [-0.9, 0.9], atol=2e-3)


def test_gaussian_quantiles_match_samples():
    rows = _rows(3, seed=3)
    r = np.random.default_rng(4)
    mu = r.normal(size=(3, 2)); A = r.normal(size=(3, 2, 2)); cov = A @ np.transpose(A, (0, 2, 1)) + 0.1 * np.eye(2)
    Qg = C.quantiles_from_gaussian(rows, mu, cov)
    s = np.stack([r.multivariate_normal(mu[i], cov[i], 200000) for i in range(3)])
    Qs = C.quantiles_from_samples(C.to_residual(rows, s))
    assert np.abs(Qg - Qs).max() < 0.03


def test_lstm_shapes_and_monotone():
    m = L.Seq2SeqQ(16)
    q = m(torch.randn(9, C.N_OBS, L.IN_DIM))
    assert q.shape == (9, C.H_STEP, 2, 5)
    assert (q.diff(dim=-1) >= 0).all()


def test_pinball_known_value_and_mask():
    qs = torch.tensor([0.1, 0.5, 0.9])
    q = torch.zeros(1, 1, 2, 3)
    y = torch.tensor([[[1.0, float("nan")]]])
    # only the first axis counts: losses 0.1, 0.5, 0.9 for y = 1 above all quantiles -> mean 0.5
    assert abs(L.pinball(q, y, qs).item() - 0.5) < 1e-6


def test_lstm_learns_a_shift():
    r = np.random.default_rng(0)
    X = r.normal(size=(512, C.N_OBS, L.IN_DIM)).astype(np.float32)
    Y = np.repeat((0.5 * X[:, -1, :2])[:, None, :], C.H_STEP, 1).astype(np.float32)
    out, _ = L.train_eval(X, Y, [X], 16, {1, 300}, "cpu")
    e0 = np.abs(out[1][0][:, :, 2] - Y[:, -1]).mean(); e1 = np.abs(out[300][0][:, :, 2] - Y[:, -1]).mean()
    assert e1 < 0.5 * e0


def test_mondrian_conformal_coverage():
    r = np.random.default_rng(0)
    n = 20000
    speed = r.uniform(0, 2, n)
    res = r.normal(size=(n, 2)) * (0.1 + 0.4 * speed)[:, None]       # spread grows with speed
    cal = CP.fit(res, speed)
    new_speed = r.uniform(0, 2, n)
    new_res = r.normal(size=(n, 2)) * (0.1 + 0.4 * new_speed)[:, None]
    Q = CP.apply(np.zeros((n, 2)), new_speed, cal)
    cover = ((new_res >= Q[:, :, 0]) & (new_res <= Q[:, :, 4])).mean(axis=0)
    assert np.all(np.abs(cover - 0.9) < 0.01)
    assert (np.diff(Q, axis=-1) >= 0).all()
