"""Planner v2 (choose_risk): CDF from quantiles, box probability, lambda ordering, empty scene."""
import numpy as np

from foresight.core import planner as P

LV = np.asarray(P.RISK_QS)


def normal_q(mu=0.0, sd=1.0):
    """Quantiles of N(mu, sd) at RISK_QS (no scipy: Acklam-free table of z values)."""
    z = {0.05: -1.6449, 0.10: -1.2816, 0.20: -0.8416, 0.30: -0.5244, 0.40: -0.2533, 0.50: 0.0,
         0.60: 0.2533, 0.70: 0.5244, 0.80: 0.8416, 0.90: 1.2816, 0.95: 1.6449}
    return mu + sd * np.array([z[round(q, 2)] for q in P.RISK_QS])


def people(*rows):
    a = np.array(rows, float).reshape(-1, 5)
    return dict(px=a[:, 0], py=a[:, 1], vx=a[:, 2], vy=a[:, 3], theta=a[:, 4])


def test_cdf_hits_levels_and_tails():
    q = normal_q()
    assert np.allclose(P.quantile_cdf(q, q), LV, atol=1e-5)
    assert P.quantile_cdf(-10.0, q) == 0.0 and P.quantile_cdf(10.0, q) == 1.0
    x = np.linspace(-5, 5, 201)
    F = P.quantile_cdf(x, np.broadcast_to(q, (len(x), len(q))))
    assert np.all(np.diff(F) >= -1e-12)                      # non-decreasing


def test_cdf_tied_quantiles():
    # a fixed band clamped at 0 (several levels at exactly 0) and a delta: well defined, monotone, 0..1
    q = np.array([-0.4, -0.3, -0.1, 0.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.5])
    F = P.quantile_cdf(np.linspace(-1, 1, 101), np.broadcast_to(q, (101, len(q))))
    assert np.all(np.diff(F) >= -1e-12) and F[0] == 0.0 and F[-1] == 1.0
    d = np.full(len(LV), 0.7)                                # delta at 0.7
    assert P.quantile_cdf(0.69, d) == 0.0 and P.quantile_cdf(0.71, d) == 1.0


def test_prob_far_outside_is_zero_inside_median_is_high():
    q = normal_q(0.0, 0.3)
    far = P.prob_in_box(4.0, 5.0, 4.0, 5.0, q, q)
    assert far < 1e-9
    near = P.prob_in_box(-0.6, 0.6, -0.6, 0.6, q, q)        # box of half-side 0.6 m around the median, sd 0.3 m
    assert near > 0.85
    delta = np.zeros(len(LV))
    assert P.prob_in_box(-0.1, 0.1, -0.1, 0.1, delta, delta) > 0.999


def test_interp_quantiles_zero_at_origin():
    Q = np.ones((1, 3, 2, len(LV))) * np.array([1.0, 2.0, 3.0])[None, :, None, None]
    out = P.interp_quantiles(Q, (1.0, 2.0, 3.0), (0.5, 1.0, 1.5, 3.0))
    assert np.allclose(out[0, :, 0, 0], [0.5, 1.0, 1.5, 3.0])


def test_empty_scene_drives_straight_to_goal():
    empty = people()
    Q = np.zeros((0, len(P.RISK_STEPS), 2, len(LV)))
    for lam in (0.0, 1.0, 100.0):
        v, info = P.choose_risk(np.zeros(2), np.array([8.0, 0.0]), empty, Q, lam=lam, max_speed=1.0)
        assert np.allclose(v, [1.0, 0.0], atol=1e-9) and not info["fallback"] and info["risk"] == 0.0


def test_head_on_walker_risk_and_lambda_ordering():
    # walker 3 m ahead walking at the robot (theta = pi: facing -x), band of sd 0.3 m in its frame
    ppl = people((3.0, 0.0, -1.0, 0.0, np.pi))
    q = np.stack([normal_q(0, 0.3), normal_q(0, 0.3)])                      # [2, K]
    Q = np.broadcast_to(q, (1, len(P.RISK_STEPS), 2, len(LV))).copy()
    goal = np.array([8.0, 0.0])
    lams = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0)
    picks = [P.choose_risk(np.zeros(2), goal, ppl, Q, lam=l)[1] for l in lams]
    risk = [i["risk"] for i in picks]; track = [i["track"] for i in picks]
    assert risk[0] > 0.5                                     # straight at the walker is risky
    assert all(r2 <= r1 + 1e-12 for r1, r2 in zip(risk, risk[1:]))        # more caution, never more risk
    assert all(t2 >= t1 - 1e-12 for t1, t2 in zip(track, track[1:]))      # ... and never closer to v_pref
    assert risk[-1] < 0.05


def test_short_check_vetoes_contact():
    # person 0.9 m ahead standing still: going forward at 1 m/s touches them at 0.4 s
    ppl = people((0.9, 0.0, 0.0, 0.0, 0.0))
    Q = np.zeros((1, len(P.RISK_STEPS), 2, len(LV)))
    v, info = P.choose_risk(np.zeros(2), np.array([8.0, 0.0]), ppl, Q, lam=0.0)
    assert np.linalg.norm(v * 0.4 - np.array([0.9, 0.0])) - 0.7 >= 0.05 - 1e-9 and not info["fallback"]


def test_outer_box_covers_the_disc_and_sum_counts_steps():
    # a standing person exactly 0.75 m ahead (inside contact + margin 0.8 m): the containing square sees it,
    # the equal-area square (half-side 0.709 m) does not
    ppl = people((0.75, 0.0, 0.0, 0.0, 0.0))
    Q = np.zeros((1, len(P.RISK_STEPS), 2, len(LV)))
    stop = np.zeros((1, 2))
    r_out, _ = P.candidate_risk(np.zeros(2), stop, ppl, Q, box="outer", form="sum")
    r_area, _ = P.candidate_risk(np.zeros(2), stop, ppl, Q, box="area", form="sum")
    assert abs(r_out[0] - len(P.RISK_STEPS)) < 1e-6 and r_area[0] < 1e-6       # sum: one overlap per step
