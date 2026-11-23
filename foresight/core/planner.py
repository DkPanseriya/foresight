"""Choose the robot's next move from predicted ranges. Embodiment-agnostic: the robot is a
disc with a velocity command; a car adapter would swap the candidate set.

For every candidate velocity (speed x direction relative to the goal):
  1. robot position at each horizon h = now + cmd * h
  2. distance from that position to each person's predicted box at h (box = constant-velocity
     point + model quantile range, in the person's frame), minus both radii
  3. veto the candidate if any gap < margin, or it leaves the area / enters an obstacle
  4. among the rest, take the one that gets closest to the goal; if none is safe, take the
     one with the largest worst-case gap (fallback)
"""
from __future__ import annotations

import numpy as np

SPEEDS = (0.0, 0.4, 0.8, 1.2)
TURNS_DEG = (-90, -60, -30, 0, 30, 60, 90)


def candidates(p_robot, goal, speeds=SPEEDS, turns=TURNS_DEG):
    g = np.asarray(goal) - p_robot
    base = np.arctan2(g[1], g[0])
    out = [np.zeros(2)]
    for s in speeds:
        if s == 0:
            continue
        for d in turns:
            a = base + np.radians(d)
            out.append(s * np.array([np.cos(a), np.sin(a)]))
    return np.array(out)


SMOOTH = dict(a_max=1.0, a_brake=2.0, w_max=np.radians(90.0), dt=0.4, l_turn=0.3, l_dv=0.2, hyst=0.1)


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def augment(cands, prev, sm, max_speed):
    """Add candidates around the previous command (so the dynamic window is not empty) and prev itself last."""
    ps = float(np.hypot(*prev)); pa = np.arctan2(prev[1], prev[0])
    if ps < 0.05:
        return np.vstack([cands, prev[None, :]])
    dw = sm["w_max"] * sm["dt"]
    speeds = np.clip(ps + np.array([-sm["a_brake"], -sm["a_max"] / 2, 0, sm["a_max"] / 2, sm["a_max"]]) * sm["dt"], 0, max_speed)
    extra = [s * np.array([np.cos(pa + d), np.sin(pa + d)]) for s in np.unique(speeds) if s > 1e-6
             for d in np.linspace(-dw, dw, 5)]
    return np.vstack([cands, np.array(extra), prev[None, :]])


def dynamics(cands, prev, sm):
    """Feasible within one replan (DWA-style window) plus the heading and speed change of each candidate."""
    ps = float(np.hypot(*prev)); sp = np.hypot(cands[:, 0], cands[:, 1])
    dv = sp - ps
    ok_v = (dv <= sm["a_max"] * sm["dt"] + 1e-9) & (dv >= -sm["a_brake"] * sm["dt"] - 1e-9)
    if ps < 0.05:
        dth = np.zeros(len(cands)); ok_h = np.ones(len(cands), bool)
    else:
        dth = np.where(sp > 0.05, _wrap(np.arctan2(cands[:, 1], cands[:, 0]) - np.arctan2(prev[1], prev[0])), 0.0)
        ok_h = np.abs(dth) <= sm["w_max"] * sm["dt"] + 1e-9
    return ok_v & ok_h, dth, dv


def gap_to_box(pt, rows):
    """Distance from world point pt to each row's box (rows: DataFrame with px, py, vx, vy, h,
    theta, lo_a, hi_a, lo_c, hi_c). Zero if inside."""
    cvx = rows.px.to_numpy() + rows.vx.to_numpy() * rows.h.to_numpy()
    cvy = rows.py.to_numpy() + rows.vy.to_numpy() * rows.h.to_numpy()
    c, s = np.cos(rows.theta.to_numpy()), np.sin(rows.theta.to_numpy())
    dx, dy = pt[0] - cvx, pt[1] - cvy
    a, b = c * dx + s * dy, -s * dx + c * dy                      # into the person's frame
    ea = np.maximum(0, np.maximum(rows.lo_a.to_numpy() - a, a - rows.hi_a.to_numpy()))
    eb = np.maximum(0, np.maximum(rows.lo_c.to_numpy() - b, b - rows.hi_c.to_numpy()))
    return np.hypot(ea, eb)


def choose(p_robot, goal, pred_rows, radius_robot=0.4, radius_person=0.3, margin=0.2, bounds=None,
           obstacles=(), horizons=(1.0, 2.0), short_h=0.4, stop_bias=0.15, speeds=SPEEDS, prev_cmd=None, smooth=None):
    """Return (cmd, info). pred_rows: predicted boxes for the people at this moment.

    Besides the predicted boxes at `horizons`, a hard short-range check: at `short_h` seconds
    people are assumed to keep their velocity (too short for behaviour to change), and any
    candidate that would touch someone then is vetoed. If no candidate is safe, the robot
    stops unless some move keeps a clearly larger worst-case gap (by `stop_bias` metres)."""
    cands = candidates(p_robot, goal, speeds=speeds)
    use_sm = smooth is not None and prev_cmd is not None
    if use_sm:                                   # optional: dynamic window + smoothness + commitment (off by default)
        prev = np.asarray(prev_cmd, float)
        cands = augment(cands, prev, smooth, max(speeds))
        feas, dth, dvv = dynamics(cands, prev, smooth)
    worst = np.full(len(cands), np.inf)
    ok = np.ones(len(cands), bool)
    reason = np.array(["none"] * len(cands), dtype=object)        # first reason a candidate is vetoed
    if use_sm:
        ok &= feas
        reason[~feas] = "dynamics"
    now = pred_rows.drop_duplicates("agent_id") if len(pred_rows) else pred_rows
    for i, cmd in enumerate(cands):
        if len(now):                                   # short-range constant-velocity check
            pt = p_robot + cmd * short_h
            d = np.hypot(now.px.to_numpy() + now.vx.to_numpy() * short_h - pt[0],
                         now.py.to_numpy() + now.vy.to_numpy() * short_h - pt[1]) - radius_robot - radius_person
            if d.min() < 0.05:
                ok[i] = False
                reason[i] = "short check"
            worst[i] = min(worst[i], d.min())
        for h in horizons:
            pt = p_robot + cmd * h
            rows = pred_rows[np.isclose(pred_rows.h, h)]
            if len(rows):
                g = gap_to_box(pt, rows) - radius_robot - radius_person
                worst[i] = min(worst[i], g.min())
            if bounds is not None and not (bounds[0] + radius_robot < pt[0] < bounds[2] - radius_robot
                                           and bounds[1] + radius_robot < pt[1] < bounds[3] - radius_robot):
                ok[i] = False
                reason[i] = reason[i] if reason[i] != "none" else "bounds"
            for o in obstacles:
                if np.hypot(pt[0] - o["x"], pt[1] - o["y"]) < o["r"] + radius_robot + margin:
                    ok[i] = False
                    reason[i] = reason[i] if reason[i] != "none" else "obstacle"
    safe = ok & (worst >= margin)
    reason[ok & (worst < margin)] = "box"
    end = p_robot + cands * max(horizons)
    progress = np.linalg.norm(goal - p_robot) - np.linalg.norm(goal - end, axis=1)
    score = progress - (smooth["l_turn"] * np.abs(dth) + smooth["l_dv"] * np.abs(dvv) if use_sm else 0.0)
    if safe.any():
        i = int(np.argmax(np.where(safe, score, -np.inf)))
        if use_sm and safe[-1] and score[-1] >= score[i] - smooth["hyst"]:
            i = len(cands) - 1                   # commitment: keep the previous command (hysteresis)
        fallback = False
    else:
        fallback = True
        best = int(np.argmax(np.where(ok, worst, -np.inf))) if ok.any() else 0
        stop_ok = (not use_sm) or feas[0]
        i = 0 if (not ok[best] or (stop_ok and worst[0] >= worst[best] - stop_bias)) else best     # 0 = stop
    cand_table = {"vx": cands[:, 0], "vy": cands[:, 1], "worst_gap": worst, "progress": progress,
                  "veto_reason": reason, "chosen": np.arange(len(cands)) == i}
    return cands[i], {"n_safe": int(safe.sum()), "fallback": fallback, "worst_gap": float(worst[i]),
                      "candidates": cand_table}


def time_to_collision(p_rel, v_rel, R):
    """Smallest t > 0 with |p_rel + v_rel t| = R (constant velocities); inf if never; 0 if overlapping now.
    p_rel = other - robot, v_rel = other_velocity - robot_velocity."""
    c = p_rel @ p_rel - R * R
    a = v_rel @ v_rel
    b = 2 * (p_rel @ v_rel)
    if c <= 0:                                  # already overlapping: urgent only if still closing in
        return 0.0 if b < 0 else np.inf
    disc = b * b - 4 * a * c
    if a < 1e-12 or disc < 0 or b >= 0:
        return np.inf
    return (-b - np.sqrt(disc)) / (2 * a)


def choose_vo(p_robot, v_robot, goal, people, max_speed=1.0, w=1.0, horizon=5.0, radius_robot=0.4,
              radius_person=0.3, margin=0.1, bounds=None, obstacles=(), n_speeds=5, n_dirs=16, prev_cmd=None,
              smooth=None):
    """Velocity-obstacle (sampling) planner: no learned prediction, people assumed to keep their
    current velocity. Each candidate velocity v gets
        penalty = w / ttc(v) (over people with ttc < horizon) + |v - v_pref|
    where v_pref = max_speed towards the goal; the lowest penalty wins. Not ORCA (no reciprocity)."""
    g = np.asarray(goal) - p_robot
    dist = np.linalg.norm(g)
    v_pref = g / max(dist, 1e-9) * min(max_speed, dist / 0.4)
    cands = [np.zeros(2)] + [s * np.array([np.cos(a), np.sin(a)])
                             for s in np.linspace(max_speed / n_speeds, max_speed, n_speeds)
                             for a in np.linspace(0, 2 * np.pi, n_dirs, endpoint=False)] + [v_pref]
    use_sm = smooth is not None and prev_cmd is not None
    if use_sm:
        prev = np.asarray(prev_cmd, float)
        cands = list(augment(np.array(cands), prev, smooth, max_speed))
        feas, dth, dvv = dynamics(np.array(cands), prev, smooth)
    R = radius_robot + radius_person + margin
    P = people[["px", "py"]].to_numpy() if len(people) else np.zeros((0, 2))
    Vp = people[["vx", "vy"]].to_numpy() if len(people) else np.zeros((0, 2))
    best, best_pen, best_ttc = np.zeros(2), np.inf, np.inf
    pens = np.full(len(cands), np.inf)
    for ci, v in enumerate(cands):
        if use_sm and not feas[ci]:
            continue
        pt = p_robot + v * 1.0
        if bounds is not None and not (bounds[0] + radius_robot < pt[0] < bounds[2] - radius_robot
                                       and bounds[1] + radius_robot < pt[1] < bounds[3] - radius_robot):
            continue
        if any(np.hypot(pt[0] - o["x"], pt[1] - o["y"]) < o["r"] + radius_robot + margin for o in obstacles):
            continue
        ttc = min((time_to_collision(P[j] - p_robot, Vp[j] - v, R) for j in range(len(P))), default=np.inf)
        pen = (w / max(ttc, 1e-3) if ttc < horizon else 0.0) + np.linalg.norm(v - v_pref)
        if use_sm:
            pen += smooth["l_turn"] * abs(dth[ci]) + smooth["l_dv"] * abs(dvv[ci])
        pens[ci] = pen
        if pen < best_pen:
            best, best_pen, best_ttc = v, pen, ttc
    if use_sm and np.isfinite(pens[-1]) and pens[-1] <= best_pen + smooth["hyst"]:
        best = cands[-1]                         # commitment: keep the previous command
    return best, {"fallback": False, "ttc": float(best_ttc), "n_safe": -1}


# ---------------------------------------------------------------------------------------------------------------
# Planner v2: risk-weighted sampling (docs/PLANNER_V2.md). The predictor is swappable: it only supplies quantiles.
# ---------------------------------------------------------------------------------------------------------------

RISK_QS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
RISK_STEPS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
TIE_EPS = 1e-6          # tied quantiles are spread by this much (m) so the CDF is strictly increasing


def quantile_knots(qv, levels=RISK_QS):
    """Knots (x, F) of a piecewise-linear CDF from predicted quantiles.

    qv: [..., K] quantile values at `levels` (ascending). Ties (a fixed band clamped at 0, a near-delta oracle) are
    spread by TIE_EPS per level, so every segment has positive width. Tails: beyond the outermost levels the CDF
    continues with the slope of the outermost segment until it reaches 0 (left) or 1 (right).
    Returns xs [..., K + 2], ys [K + 2]."""
    lv = np.asarray(levels, float)
    q = np.sort(np.asarray(qv, float), axis=-1)
    q = np.maximum.accumulate(q + TIE_EPS * np.arange(q.shape[-1]), axis=-1)
    left = q[..., :1] - (q[..., 1:2] - q[..., :1]) * lv[0] / (lv[1] - lv[0])
    right = q[..., -1:] + (q[..., -1:] - q[..., -2:-1]) * (1 - lv[-1]) / (lv[-1] - lv[-2])
    xs = np.concatenate([left, q, right], axis=-1)
    ys = np.concatenate([[0.0], lv, [1.0]])
    return xs, ys


def knot_cdf(x, xs, ys):
    """F(x) for piecewise-linear CDFs: x [...], xs [..., K + 2] broadcastable with x[..., None]."""
    x = np.asarray(x, float)[..., None]
    dx = np.diff(xs, axis=-1)
    frac = np.clip((x - xs[..., :-1]) / np.maximum(dx, 1e-12), 0.0, 1.0)
    return (frac * np.diff(ys)).sum(axis=-1)


def quantile_cdf(x, qv, levels=RISK_QS):
    """F(x) from quantile values qv [..., K] (see quantile_knots for ties and tails)."""
    xs, ys = quantile_knots(qv, levels)
    return knot_cdf(x, xs, ys)


def prob_in_box(a_lo, a_hi, c_lo, c_hi, qa, qc, levels=RISK_QS):
    """P(residual in [a_lo, a_hi] x [c_lo, c_hi]), the along (a) and across (c) axes taken as independent:
    [F_a(a_hi) - F_a(a_lo)] * [F_c(c_hi) - F_c(c_lo)]. qa, qc: [..., K] quantiles broadcastable with the bounds."""
    xa, ya = quantile_knots(qa, levels)
    xc, yc = quantile_knots(qc, levels)
    pa = knot_cdf(a_hi, xa, ya) - knot_cdf(a_lo, xa, ya)
    pc = knot_cdf(c_hi, xc, yc) - knot_cdf(c_lo, xc, yc)
    return np.clip(pa, 0, 1) * np.clip(pc, 0, 1)


def interp_quantiles(Q, horizons, steps=RISK_STEPS):
    """Residual quantiles at each planner step, linear in h between predicted horizons. The residual is exactly 0
    at h = 0 (constant velocity from the filtered state is the reference), so steps below the first horizon
    interpolate towards 0. Q: [N, H, 2, K] at `horizons` (ascending); returns [N, len(steps), 2, K].
    Steps beyond the last horizon are not allowed (no extrapolation)."""
    hz = np.asarray(horizons, float)
    st = np.asarray(steps, float)
    assert st.max() <= hz.max() + 1e-9, "planner steps beyond the last predicted horizon"
    hz0 = np.concatenate([[0.0], hz])
    Q = np.asarray(Q, float)
    Q0 = np.concatenate([np.zeros_like(Q[:, :1]), Q], axis=1)
    out = np.empty((Q.shape[0], len(st)) + Q.shape[2:])
    for j, s in enumerate(st):
        k = int(np.clip(np.searchsorted(hz0, s - 1e-9), 1, len(hz0) - 1))
        w = (s - hz0[k - 1]) / (hz0[k] - hz0[k - 1])
        out[:, j] = (1 - w) * Q0[:, k - 1] + w * Q0[:, k]
    return out


def risk_candidates(max_speed=1.0, n_speeds=5, n_dirs=16, v_pref=None):
    """choose_vo's sampler: stop, n_speeds speeds x a full circle of n_dirs directions, then v_pref (last)."""
    c = [np.zeros(2)] + [s * np.array([np.cos(a), np.sin(a)])
                         for s in np.linspace(max_speed / n_speeds, max_speed, n_speeds)
                         for a in np.linspace(0, 2 * np.pi, n_dirs, endpoint=False)]
    if v_pref is not None:
        c.append(np.asarray(v_pref, float))
    return np.array(c)


def candidate_risk(p_robot, cands, people, Q, steps=RISK_STEPS, levels=RISK_QS, radius_robot=0.4,
                   radius_person=0.3, margin=0.1, form="sum", box="outer"):
    """Collision risk of each candidate velocity, held for every step.

    people: dict of arrays [N] px, py, vx, vy, theta (filtered state now). Q: [N, T, 2, K] residual quantiles at
    each step (person frame: axis 0 along the heading, axis 1 across). At step t the person's predicted position is
    the constant-velocity point p + v t plus the residual. P(person n inside the robot's disc at t) is read as the
    probability that the residual lies in a square, aligned with the person's frame, of the same area as the disc
    of radius R = radius_robot + radius_person + margin (half-side R sqrt(pi) / 2), centred on the robot's
    position minus the constant-velocity point. box "outer": the square that contains the disc (half-side R).
    form "union": risk = 1 - prod over people and steps of (1 - P); "sum": sum of P.
    Returns risk [C] and P [C, N, T]."""
    C, N, T = len(cands), len(people["px"]), len(steps)
    if N == 0:
        return np.zeros(C), np.zeros((C, 0, T))
    st = np.asarray(steps, float)
    px, py = np.asarray(people["px"], float), np.asarray(people["py"], float)
    vx, vy = np.asarray(people["vx"], float), np.asarray(people["vy"], float)
    th = np.asarray(people["theta"], float)
    rob = p_robot[None, None, :] + cands[:, None, :] * st[None, :, None]                      # [C, T, 2]
    dx = rob[:, None, :, 0] - (px[:, None] + vx[:, None] * st[None, :])[None]                 # [C, N, T]
    dy = rob[:, None, :, 1] - (py[:, None] + vy[:, None] * st[None, :])[None]
    c, s = np.cos(th)[None, :, None], np.sin(th)[None, :, None]
    a, b = c * dx + s * dy, -s * dx + c * dy                                                 # person frame
    half = (radius_robot + radius_person + margin) * (1.0 if box == "outer" else np.sqrt(np.pi) / 2)
    Q = np.asarray(Q, float)
    P = prob_in_box(a - half, a + half, b - half, b + half, Q[None, :, :, 0, :], Q[None, :, :, 1, :], levels)
    if form == "sum":
        return P.sum(axis=(1, 2)), P
    return 1.0 - np.exp(np.log1p(-np.clip(P, 0.0, 1.0 - 1e-12)).sum(axis=(1, 2))), P


def choose_risk(p_robot, goal, people, Q, lam=1.0, max_speed=1.0, steps=RISK_STEPS, levels=RISK_QS,
                radius_robot=0.4, radius_person=0.3, margin=0.1, bounds=None, obstacles=(), n_speeds=5, n_dirs=16,
                short_h=0.4, short_pos=None, form="sum", box="outer"):
    """Planner v2 (docs/PLANNER_V2.md): risk-weighted sampling over choose_vo's candidates.

        cost(v) = |v - v_pref| + lam * risk(v)

    risk from candidate_risk (predicted quantiles at `steps`, 0.5-3 s). Hard checks, as in choose / choose_vo:
      - 0.4 s short-range check: a candidate that would touch anyone at short_h is vetoed. People's positions at
        short_h are short_pos [N, 2] if given (the oracle: true positions), else constant velocity;
      - bounds and obstacles at +1 s, as in choose_vo.
    If every candidate is vetoed: among those inside the bounds and clear of obstacles, the one with the largest
    gap at short_h (stop if none). people: dict of arrays [N] px, py, vx, vy, theta. Q: [N, T, 2, K] at `steps`."""
    p_robot = np.asarray(p_robot, float)
    g = np.asarray(goal, float) - p_robot
    dist = float(np.linalg.norm(g))
    v_pref = g / max(dist, 1e-9) * min(max_speed, dist / 0.4)
    cands = risk_candidates(max_speed, n_speeds, n_dirs, v_pref)
    risk, _ = candidate_risk(p_robot, cands, people, Q, steps, levels, radius_robot, radius_person, margin, form,
                             box)
    track = np.linalg.norm(cands - v_pref, axis=1)
    cost = track + lam * risk
    ok = np.ones(len(cands), bool)
    pt1 = p_robot + cands * 1.0
    if bounds is not None:
        ok &= ((bounds[0] + radius_robot < pt1[:, 0]) & (pt1[:, 0] < bounds[2] - radius_robot)
               & (bounds[1] + radius_robot < pt1[:, 1]) & (pt1[:, 1] < bounds[3] - radius_robot))
    for o in obstacles:
        ok &= np.hypot(pt1[:, 0] - o["x"], pt1[:, 1] - o["y"]) >= o["r"] + radius_robot + margin
    geo_ok = ok.copy()
    gap_short = np.full(len(cands), np.inf)
    if len(people["px"]):
        sp = (np.column_stack([np.asarray(people["px"]) + np.asarray(people["vx"]) * short_h,
                               np.asarray(people["py"]) + np.asarray(people["vy"]) * short_h])
              if short_pos is None else np.asarray(short_pos, float))
        ptq = p_robot + cands * short_h
        gap_short = (np.linalg.norm(ptq[:, None, :] - sp[None], axis=2) - radius_robot - radius_person).min(axis=1)
        ok &= gap_short >= 0.05
    if ok.any():
        i = int(np.argmin(np.where(ok, cost, np.inf)))
        fallback = False
    else:
        fallback = True
        i = int(np.argmax(np.where(geo_ok, gap_short, -np.inf))) if geo_ok.any() else 0
    return cands[i], {"fallback": fallback, "n_safe": int(ok.sum()), "risk": float(risk[i]),
                      "track": float(track[i]), "risk_min": float(risk[ok].min()) if ok.any() else np.nan,
                      "risk_med": float(np.median(risk[ok])) if ok.any() else np.nan,
                      "candidates": {"vx": cands[:, 0], "vy": cands[:, 1], "risk": risk, "track": track,
                                     "cost": cost, "ok": ok, "chosen": np.arange(len(cands)) == i}}
