"""'Robot meets a crowd': a street episode in which the delivery robot crosses the zebra through a group
of people coming the other way, with 2 s ranges for everyone, for the 3D page.

Scenario (foresight/domains/street.py, opt-in event, defaults untouched):

    CROWD = StreetConfig(events=((12, sudden_stop), (22, car_brake_crosswalk), (24, group_at_crossing),
                                 (40, rush_hour)), group_size=10)

    At 24 s ten people gather at the south kerb of the zebra and wait for traffic like everyone else,
    while the robot, on its scripted route from the Café, arrives at the north kerb (about 26-28 s).
    When the cars stop, both sides cross: the robot meets the group head-on on the zebra and slows or
    stops by its distance rule (it does not read the ranges). Rush hour at 40 s fills the Station side.
    The seed is chosen by `--search`: among seeds 0..N-1 of this config with no robot contact (the
    simulator's collision flag) while the robot is on the zebra, the one where the most group members
    come within 2 m of the robot there (ties: the earliest crossing).

Ranges (`--predict`):
    api          TabPFN on the hosted API (foresight.core.models, tabpfn-client), core f4 features at
                 h = 2 s. Context: 2,000 random rows from 12 default street episodes (seed 100); 600
                 validation rows from 3 more; queries: every 0.4 s, every agent within 12 m of the robot
                 between 18 and 56 s (capped at 1,400 rows). One call per axis (2 calls), quoted with
                 estimate_cost first and refused above the caps; server usage read before and after;
                 every call logged in results/street3d_wip/api_calls.csv and one line in
                 results/api_usage.csv. The box drawn is the raw 5-95% quantile box per axis (no
                 rescaling); its coverage on the validation rows is printed and stored in the page.
    placeholder  constant velocity with a fixed box sized to 80% of the validation rows' errors. NOT a
                 model: the page says so on screen. For checking shots only, never for publication.

Camera plan (tools/street3d_story.py builds it from the tracks; the crowd stretch is what matters):
    the robot waits at the north kerb: close robot shot, "Robot waits at the kerb" (first 3 s, then 3x);
    the group arrives opposite: crowd shot from the west, ranges near the robot stronger;
    crossing: real time, crowd shot slowly circling the robot, "Robot in a crowd" and "Robot gives way"
    callouts when they happen; then 2x follow to the Station, where rush-hour commuters make a second,
    looser crowd.

    python tools/street3d_crowd.py --search 30                      # pick the seed (prints the table)
    python tools/street3d_crowd.py --seed S --predict placeholder   # page with the placeholder (labelled)
    python tools/street3d_crowd.py --seed S --predict api           # page with TabPFN ranges (2 hosted calls)
    python tools/record_clip.py --page results/street3d_wip/crowd/crowd_S_<pred>.html --video --scene-only \\
        --size 1920 1080 --log --out results/street3d_wip/crowd/crowd_S_<pred>.mp4
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from foresight.core import features as F  # noqa: E402
from foresight.domains import street as S  # noqa: E402

CROWD = S.StreetConfig(events=((12.0, "sudden_stop"), (22.0, "car_brake_crosswalk"), (24.0, "group_at_crossing"),
                               (40.0, "rush_hour")), group_size=10)
OUT = ROOT / "results/street3d_wip/crowd"
QS = (0.05, 0.5, 0.95)
H = 2.0
CAP_CALLS, CAP_CREDITS = 4, 200_000          # this tool's own caps (the session's are 60 calls, 600,000 credits)
N_CTX, N_VAL, N_Q = 2000, 600, 1400


def meta_of(cfg, eps):
    return dict(sim="street-v1", dt=cfg.dt, bounds=[-S.HALF_W, -S.HALF_H, S.HALF_W, S.HALF_H], episodes=eps, map=S.MAP)


def crossing_score(tr, meta):
    """(group members within 2 m of the robot while it is on the zebra, time the robot starts crossing,
    robot contact steps while on the zebra, robot contact steps in the whole episode)."""
    em = meta
    grp = next((e for e in em["events"] if e["name"] == "group_at_crossing"), None)
    if grp is None:
        return 0, None, 0, 0
    ids = [int(x) for x in grp["note"].split(": ")[1].split(",")]
    r = tr[tr.agent_id == 0].set_index("t")
    on = r[(r.activity == "cross")]
    contacts = int(r.collided.sum())
    if on.empty:
        return 0, None, 0, contacts
    near = set()
    for t, row in on.iterrows():
        g = tr[(tr.t == t) & tr.agent_id.isin(ids)]
        near |= set(g.agent_id[np.hypot(g.x - row.x, g.y - row.y) < 2.0])
    return len(near), float(on.index.min()), int(on.collided.sum()), contacts


def search(n):
    rows = []
    for seed in range(n):
        tr, ob, me = S.simulate(seed, CROWD)
        k, t0, cz, call = crossing_score(tr, me)
        rows.append((seed, k, t0, cz, call))
        print(f"seed {seed:3d}: {k:2d} of the group within 2 m of the robot on the zebra; robot starts crossing at {t0}; "
              f"robot contact steps on the zebra {cz}, whole episode {call}", flush=True)
    ok = [r for r in rows if r[3] == 0] or rows                # no contact on the zebra: the group passes, not into it
    best = max(ok, key=lambda r: (r[1], -(r[2] or 99)))
    print(f"best: seed {best[0]} ({best[1]} people, crossing from {best[2]} s, contact steps on the zebra {best[3]}, "
          f"whole episode {best[4]})")
    return best[0]


# ---------- predictions ----------
def rows_for(tracks, obstacles, meta, eps):
    return F.build_rows(tracks, obstacles, meta, horizons=(H,), row_every=0.4, noise=0.1, seed=0, episodes=eps)


def context_and_val():
    tr, ob, me = S.generate(15, seed=100, config=S.StreetConfig())
    meta = meta_of(S.StreetConfig(), me["episodes"])
    d = rows_for(tr, ob, meta, list(range(15)))
    ctx = d[d.episode < 12].sample(N_CTX, random_state=0)
    val = d[d.episode >= 12].sample(N_VAL, random_state=0)
    return ctx, val


def query_rows(tracks, obstacles, meta):
    q = rows_for(tracks, obstacles, meta, [0])
    r = tracks[tracks.agent_id == 0][["t", "x", "y"]].rename(columns={"x": "rx", "y": "ry"})
    q = q.merge(r, on="t", how="left")
    keep = (q.t >= 18) & (q.t <= 56) & (np.hypot(q.px - q.rx, q.py - q.ry) <= 12)
    q = q[keep].drop(columns=["rx", "ry"]).reset_index(drop=True)
    if len(q) > N_Q:                                      # nearest first
        r2 = tracks[tracks.agent_id == 0].set_index("t")
        d = np.hypot(q.px - r2.loc[q.t, "x"].to_numpy(), q.py - r2.loc[q.t, "y"].to_numpy())
        q = q.iloc[np.argsort(d.to_numpy(), kind="stable")[:N_Q]].sort_values(["t", "agent_id"]).reset_index(drop=True)
    return q


def _env():
    out = {}
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def predict_api(ctx, val, q):
    """Two hosted regressor calls (x and y residuals), quoted first, usage read before and after."""
    import tabpfn_client
    from tabpfn_client import TabPFNRegressor
    from tabpfn_client.client import ServiceClient
    from tabpfn_client.cost import estimate_cost
    tok = _env()["TABPFN_TOKEN"]
    os.environ["TABPFN_TOKEN"] = tok
    tabpfn_client.set_access_token(tok)
    used = lambda: int(ServiceClient.get_api_usage(tabpfn_client.config.get_access_token())["current_usage"])
    Xc, Xt = F.X_of(ctx), np.concatenate([F.X_of(val), F.X_of(q)])
    quote = int(estimate_cost(Xc, Xt).estimated_cost)
    print(f"quote per call: {quote:,} credits ({len(Xc)} x {Xc.shape[1]} context, {len(Xt)} test rows); 2 calls", flush=True)
    if 2 * quote > CAP_CREDITS:
        raise SystemExit(f"projected {2 * quote:,} credits above this tool's cap {CAP_CREDITS:,}: not calling")
    before = used()
    print(f"server usage before: {before:,}", flush=True)
    Q = np.zeros((len(Xt), 2, len(QS)))
    log = OUT.parent / "api_calls.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["utc", "tool", "axis", "context_rows", "features", "test_rows", "quote", "seconds", "usage_after"])
        for ax in range(2):
            t0 = time.perf_counter()
            reg = TabPFNRegressor().fit(Xc, ctx[["ddx", "ddy"]].to_numpy()[:, ax])
            Q[:, ax, :] = np.stack(reg.predict(Xt, output_type="quantiles", quantiles=list(QS)), axis=1)
            u = used()
            w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), "street3d_crowd", "xy"[ax], len(Xc),
                        Xc.shape[1], len(Xt), quote, round(time.perf_counter() - t0, 1), u])
            fh.flush()
            print(f"  call {ax + 1}/2 ({'xy'[ax]}): {time.perf_counter() - t0:.1f} s, server usage {u:,}", flush=True)
    after = used()
    spent = after - before
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with open(ROOT / "results/api_usage.csv", "a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([day, "street3d_crowd (tools/street3d_crowd.py)", 2, spent,
                                 f"robot-meets-crowd episode ranges: 2 TabPFN regressor calls (default hosted model); "
                                 f"{len(Xc)} x {Xc.shape[1]} context; {len(Xt)} test rows; quote {quote} per call; "
                                 f"server usage {before} -> {after} (account may be shared with other sessions); "
                                 f"credits column = server delta"])
    print(f"spent {spent:,} credits (server delta; account may be shared)", flush=True)
    return Q[:len(val)], Q[len(val):], dict(calls=2, credits=spent, quote=quote)


def predict_placeholder(val, q):
    """NOT a model: constant velocity, with the same per-axis box (5-95% of the validation residuals) for everyone."""
    Yv = val[["ddx", "ddy"]].to_numpy()
    lo, hi = np.quantile(Yv, 0.05, axis=0), np.quantile(Yv, 0.95, axis=0)
    def fixed(n):
        Q = np.zeros((n, 2, 3)); Q[:, :, 0] = lo; Q[:, :, 2] = hi; return Q
    return fixed(len(val)), fixed(len(q)), {}


def boxes(q, Q):
    """World corners [n, 4, 2] of the per-axis 5-95% box in the agent frame. Ported from Nooshin
    Pourkamali's experiments/demo.py `boxes` (origin/nooshin/dev, MIT licence), without the rescaling."""
    c, s = np.cos(q.theta.to_numpy()), np.sin(q.theta.to_numpy())
    bx, by = q.px.to_numpy() + q.vx.to_numpy() * H, q.py.to_numpy() + q.vy.to_numpy() * H
    lo, hi = Q[:, :, 0], Q[:, :, 2]
    out = []
    for ax_, ay_ in ((lo[:, 0], lo[:, 1]), (hi[:, 0], lo[:, 1]), (hi[:, 0], hi[:, 1]), (lo[:, 0], hi[:, 1])):
        out.append(np.stack([bx + c * ax_ - s * ay_, by + s * ax_ + c * ay_], axis=1))
    Y = q[["ddx", "ddy"]].to_numpy()
    inside = ((Y >= lo) & (Y <= hi)).all(axis=1)
    return np.stack(out, axis=1), inside


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", type=int, help="try seeds 0..N-1 and report the best")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--predict", choices=["api", "placeholder"], default="placeholder")
    a = ap.parse_args()
    if a.search:
        search(a.search)
        return
    if a.seed is None:
        raise SystemExit("--seed or --search")
    OUT.mkdir(parents=True, exist_ok=True)
    tracks, obstacles, em = S.simulate(a.seed, CROWD)
    meta = meta_of(CROWD, {"0": em})
    k, tc, cz, call = crossing_score(tracks, em)
    print(f"seed {a.seed}: {k} group members within 2 m of the robot on the zebra; crossing from {tc} s; "
          f"robot contact steps on the zebra {cz}, whole episode {call}", flush=True)
    import street3d as S3
    from street3d_story import story
    data = S3.export(tracks, meta, 0)
    t0 = time.time()
    ctx, val = context_and_val()
    q = query_rows(tracks, obstacles, meta)
    print(f"rows: context {len(ctx)}, validation {len(val)}, queries {len(q)} ({time.time() - t0:.0f} s)", flush=True)
    if a.predict == "api":
        Qv, Qq, cost = predict_api(ctx, val, q)
        model, level = "TabPFN", "5–95% range"
        note = "Simulated street, never seen by the model. The robot’s route is scripted; the ranges are TabPFN’s (5–95%)."
    else:
        Qv, Qq, cost = predict_placeholder(val, q)
        model, level = "PLACEHOLDER (constant velocity + fixed box)", "placeholder box, not a model"
        note = "PLACEHOLDER RANGES (constant velocity + fixed box), NOT TabPFN. Not for publication."
    _, inside_v = boxes(val, Qv)
    corners, inside = boxes(q, Qq)
    print(f"{model}: validation coverage {inside_v.mean():.1%}, this episode {inside.mean():.1%} ({len(q)} rows)", flush=True)
    dt = data["dt"]
    rows = [[int(r.agent_id), int(round(r.t / dt)), *np.round(c.ravel(), 2).tolist(), round(float(r.true_x), 2),
             round(float(r.true_y), 2), int(i)] for r, c, i in zip(q.itertuples(), corners, inside)]
    rows.sort(key=lambda x: (x[0], x[1]))
    data["pred"] = dict(model=model, h=H, every=2, rows=rows, level=level, note=note,
                        coverage_val=round(float(inside_v.mean()), 3), coverage_episode=round(float(inside.mean()), 3), cost=cost)
    data["story"] = story(data, start=25.0, end=56.5)      # the kerb wait to the last ranges (queries end at 56 s)
    tag = "tabpfn" if a.predict == "api" else "placeholder"
    (OUT / f"crowd_{a.seed}_{tag}.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    html = S3.TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", json.dumps(data, separators=(",", ":")))
    out = OUT / f"crowd_{a.seed}_{tag}.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out}; story {data['story']['length']:.1f} s in the video")


if __name__ == "__main__":
    main()
