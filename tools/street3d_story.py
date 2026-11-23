"""Robot-centred story for the 3D street page: callouts found in the tracks, and the shot list.

The scripted events of foresight/domains/street.py say *when* the simulator forced something to
happen and to whom; they do not say when it is visible or whether it matters to the robot. This
module reads the exported episode (tools/street3d.py `export`, the JSON the page draws) and

  1. detects events from the tracks themselves, per agent and time window:
       sudden_stop   a person drops from walking (>= 0.7 m/s) to standing (< 0.25 m/s) within 1 s and
                     stays below 0.3 m/s for at least 1 s (curb waits and the Café counter excluded)
       hard_brake    a car decelerates at >= 3 m/s^2 (over 0.4 s) from >= 2.5 m/s
       jaywalk       a person on the carriageway (|y| < 4.7 m) who stays more than 1 m clear of the zebra
                     (|x| > 3 m) all the way; shown for at most 4 s
       swerve        a cyclist more than 0.6 m out of its bike lane
       robot_door    the robot holds inside the Café door (simulator mode wait_door)
       robot_kerb    the robot holds at the kerb before the zebra (mode wait)
       robot_yields  the robot is nearly stopped (< 0.3 m/s) for >= 0.6 s with a person's body within 0.5 m of
                     its body (shown for at least 1.5 s; dropped when it meets a robot_crowd window, whose card says
                     it already, and where it overlaps a contact)
       robot_contact a person's body overlaps the robot's (the simulator's collision test); shown for at
                     least 1.5 s, never dropped
       robot_crowd   four or more people within 3 m of the robot for >= 2 s (gaps under 1.6 s bridged),
                     reaching five at least once
     A person's stop is shown for at most 3 s from the moment they stand still, a hard brake for at least
     2.5 s, the kerb wait for its first 3 s.
  2. says who is affected:
       robot   the agent comes within 3 m of the robot during the window (or it is the robot)
       route   during the event, the agent's outline is within 2.5 m of where the robot will drive in the
               next 20 s (a car braking at the zebra the robot is about to cross counts; one braking
               20 m up the road does not)
       scene   neither: traffic the robot still forecasts, but not in its way
  3. plans shots (video mode of tools/street3d_template.html): robot and route callouts get a
     real-time shot (callouts that overlap share one, framed on the other agent together with the
     robot), held for the callout window clipped to 2-3.5 s (4 s when merged); the stretches between run
     at 2x behind the robot, 3x while it stands at the kerb; each crowd stretch gets a close follow shot
     in real time that slowly circles the robot. Scene callouts are kept in the JSON (the interactive
     page can show them) but are not shown in the robot-centred cut.

The page shows a callout only while its agent is inside the frame and not hidden behind a building, a
car or a tree (checked per frame in the page; record_clip.py --log saves what was shown).

The robot's route and its stops are the simulator's scripted behaviour (it slows by distance to the
nearest person and waits by fixed rules); it does not read the predicted ranges. No callout text says
otherwise.
"""
from __future__ import annotations

import numpy as np

CURB, CROSS_X, BIKE_Y = 4.7, 2.0, 4.1


def _series(a, n):
    """Per-frame arrays (NaN where the agent is absent) for one exported agent."""
    out = {}
    for key in ("x", "y", "v"):
        arr = np.full(n, np.nan)
        vals = np.array([np.nan if v is None else v for v in a[key]], float)
        arr[a["k0"]:a["k0"] + len(vals)] = vals[: n - a["k0"]]
        out[key] = arr
    act = np.full(n, -1)
    act[a["k0"]:a["k0"] + len(a["a"])] = np.array(a["a"])[: n - a["k0"]]
    out["a"] = act
    return out


def _runs(mask, min_len=1):
    """[start, end) index pairs of True runs at least min_len long."""
    runs, k, n = [], 0, len(mask)
    while k < n:
        if mask[k]:
            j = k
            while j < n and mask[j]:
                j += 1
            if j - k >= min_len:
                runs.append((k, j))
            k = j
        else:
            k += 1
    return runs


def _merge(runs, gap):
    out = []
    for s, e in runs:
        if out and s - out[-1][1] <= gap:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def detect(D):
    """All callout candidates: dicts with id, kind, agent, k0, k1 (frames), affects, dist_m, text, why."""
    n, dt, acts = D["n"], D["dt"], D["acts"]
    A = {a["id"]: a for a in D["agents"]}
    S = {i: _series(a, n) for i, a in A.items()}
    R = S[0]
    rp = np.c_[R["x"], R["y"]]
    act_id = {name: i for i, name in enumerate(acts)}
    out = []

    def robot_dist(i, k0, k1):
        p = np.c_[S[i]["x"][k0:k1], S[i]["y"][k0:k1]]
        d = np.hypot(*(p - rp[k0:k1]).T)
        return float(np.nanmin(d)) if np.isfinite(d).any() else np.inf

    def route_dist(i, k0, k1, ahead_s=20.0):
        """Closest approach of the agent (k0..k1) to the robot's path over the next ahead_s, from the
        agent's outline (cars: half their length off the centre distance)."""
        p = np.c_[S[i]["x"][k0:k1], S[i]["y"][k0:k1]]
        p = p[np.isfinite(p[:, 0])]
        path = rp[k0:min(n, k0 + int(ahead_s / dt))]
        path = path[np.isfinite(path[:, 0])]
        if not len(p) or not len(path):
            return np.inf
        return float(np.min(np.hypot(*(p[:, None, :] - path[None, :, :]).transpose(2, 0, 1)))) - A[i].get("len", 0) / 2

    def add(kind, agent, k0, k1, **kw):
        k1 = min(k1, n - 1)
        if agent == 0:
            aff, d = "robot", 0.0
        else:
            d = robot_dist(agent, k0, k1 + int(1 / dt))
            reach = 2.5
            aff = "robot" if d <= 3.0 else "route" if route_dist(agent, k0, k1) <= reach else "scene"
        ahead = rp[k0:min(n, k0 + int(20 / dt))]
        crosses = bool(np.any(np.abs(ahead[np.isfinite(ahead[:, 1]), 1]) < 3.5))   # the robot is on, or about to use, the road
        out.append(dict(kind=kind, agent=int(agent), type=A[agent]["type"], k0=int(k0), k1=int(k1),
                        affects=aff, robot_crosses=crosses, dist_m=round(d, 1) if np.isfinite(d) else None, **kw))

    for i, a in A.items():
        s = S[i]
        v = s["v"]
        if a["type"] == "pedestrian":
            last_stop = -10**9
            for k in range(int(1 / dt), n - int(1 / dt)):
                before = v[k - int(1 / dt):k]
                if k - last_stop < int(3 / dt) or not np.isfinite(before).any():
                    continue
                if not (np.nanmax(before) >= 0.7 and v[k] < 0.25):
                    continue
                if not (v[k - 1] >= 0.25):                          # the first standing frame only
                    continue
                hold = v[k:k + int(1 / dt)]
                if np.isnan(hold).any() or (hold >= 0.3).any():
                    continue
                act = acts[s["a"][k]] if s["a"][k] >= 0 else "walk"
                if act in ("wait", "order", "queue", "wait_door"):   # waiting at the curb, ordering: expected
                    continue
                j = k
                while j < n and np.isfinite(v[j]) and v[j] < 0.3 and j < k + int(3 / dt):   # shown for at most 3 s
                    j += 1
                add("sudden_stop", i, k - 2, j, activity=act)
                last_stop = k
            onroad = np.abs(s["y"]) < CURB                    # each stretch on the carriageway ...
            for k0, k1 in _runs(onroad, int(0.6 / dt)):
                xs = np.abs(s["x"][k0:k1])                    # ... that stays clear of the zebra (not someone
                if np.nanmin(xs) > CROSS_X + 1.0:              # pushed half a metre off it in a crowd)
                    add("jaywalk", i, k0, min(k1, k0 + int(4 / dt)))
        elif a["type"] == "car":
            acc = (v[2:] - v[:-2]) / (2 * dt)
            hard = np.r_[False, (acc <= -3.0) & (v[:-2] >= 2.5), False]
            for k0, k1 in _merge(_runs(hard), 3):
                j = k1
                while j < n and np.isfinite(v[j]) and v[j] > 0.3 and j < k1 + int(2 / dt):
                    j += 1
                add("hard_brake", i, k0 - 1, max(j + int(0.6 / dt), k0 - 1 + int(2.5 / dt)), peak_decel=round(float(-np.nanmin(acc[max(0, k0 - 1):k1])), 1))
        elif a["type"] == "cyclist":
            off = np.abs(np.abs(s["y"]) - BIKE_Y) > 0.6
            for k0, k1 in _runs(off & np.isfinite(s["y"]), int(0.6 / dt)):
                add("swerve", i, k0, k1)

    # the robot itself
    ra = R["a"]
    for name, kind in (("wait_door", "robot_door"), ("wait", "robot_kerb")):
        for k0, k1 in _runs(ra == act_id.get(name, -9), int(1 / dt)):
            add(kind, 0, k0, min(k1, k0 + int(3 / dt)) if kind == "robot_kerb" else k1, held_until=round(k1 * dt, 2))
    peds = [i for i, a in A.items() if a["type"] == "pedestrian"]
    P = np.stack([np.c_[S[i]["x"], S[i]["y"]] for i in peds], axis=1)       # [n, people, 2]
    dist = np.hypot(*(P - rp[:, None, :]).transpose(2, 0, 1))              # [n, people], centre to centre
    rr = np.array([A[i]["r"] for i in peds]) + A[0]["r"]
    gap = dist - rr[None, :]                                               # surface to surface
    near = np.nanmin(np.where(np.isfinite(gap), gap, np.inf), axis=1)
    count3 = (np.nan_to_num(dist, nan=np.inf) < 3.0).sum(axis=1)
    moving_mode = np.isin(ra, [act_id.get("walk", -9), act_id.get("cross", -9)])
    yields = moving_mode & (R["v"] < 0.3) & (near < 0.5) & (np.arange(n) * dt > 5.0)
    for k0, k1 in _merge(_runs(yields, int(0.6 / dt)), int(0.6 / dt)):
        add("robot_yields", 0, k0, k1, nearest_m=round(float(max(0.0, np.min(near[k0:k1]))), 1))
    # contact: someone's body overlaps the robot's (the simulator's collision test for two circles).
    # The scripted robot only slows and stops; people walking past can still touch it. Never hidden.
    for k0, k1 in _merge(_runs(near < 0.0, 1), int(0.6 / dt)):
        add("robot_contact", 0, k0, max(k1, k0 + int(1.5 / dt)), overlap_m=round(float(-np.min(near[k0:k1])), 2))
    for k0, k1 in _merge(_runs(count3 >= 4, int(2 / dt)), int(1.6 / dt)):
        if count3[k0:k1].max() < 5:
            continue
        add("robot_crowd", 0, k0, k1, max_people=int(count3[k0:k1].max()))
    # during (or just before) a crowd the crowd card already says it; elsewhere a give-way card stays up 1.5 s
    crowds = [(c["k0"], c["k1"]) for c in out if c["kind"] == "robot_crowd"]
    out = [c for c in out if not (c["kind"] == "robot_yields" and any(a < c["k1"] + int(1.5 / dt) and c["k0"] < b for a, b in crowds))]
    contacts = [(c["k0"], c["k1"]) for c in out if c["kind"] == "robot_contact"]
    out = [c for c in out if not (c["kind"] == "robot_yields" and any(a < c["k1"] and c["k0"] < b for a, b in contacts))]
    for c in out:
        if c["kind"] == "robot_yields":
            c["k1"] = min(n - 1, max(c["k1"], c["k0"] + int(1.5 / dt)))

    for c in out:
        c["text"], c["why"] = _words(c)
    out.sort(key=lambda c: (c["k0"], c["agent"]))
    for j, c in enumerate(out):
        c["id"] = j
        c["t0"], c["t1"] = round(c["k0"] * dt, 2), round(c["k1"] * dt, 2)
    return out, dict(count3=count3.tolist(), near=np.round(np.where(np.isfinite(near), near, 99), 2).tolist())


def _words(c):
    """Callout headline and one line on why it matters, naming who is affected."""
    k, aff, d = c["kind"], c["affects"], c.get("dist_m")
    dm = f"{d:.0f} m" if d is not None else ""
    if k == "robot_door":
        return "Robot waits inside the door", "A customer is coming in; the doorway fits one at a time."
    if k == "robot_kerb":
        return "Robot waits at the kerb", "It crosses only when traffic is far enough away or stopped."
    if k == "robot_yields":
        return "Robot gives way", f"Someone is within {max(c['nearest_m'], 0.1):.1f} m of it; the robot slows to a stop until there is room."
    if k == "robot_contact":
        return ("Contact: someone brushes the robot",
                "This robot only slows and stops by a distance rule; it does not read the ranges, so people still touch it.")
    if k == "robot_crowd":
        return f"Robot in a crowd: up to {c['max_people']} people within 3 m", "Every one of them gets a 2 s range around them."
    who = {"sudden_stop": "A person stops suddenly" if c.get("activity") == "stop" else "A person stops to check their phone",
           "hard_brake": "A car brakes hard", "jaywalk": "Someone crosses away from the zebra",
           "swerve": "A cyclist swerves out of the bike lane"}[k]
    if aff == "robot":
        head = f"{who}, {dm} from the robot"
        why = {"sudden_stop": "A ‘keep walking’ guess would put them metres ahead, into the robot’s way.",
               "hard_brake": "Its position in 2 s changes fast, right next to the robot.",
               "jaywalk": "Nobody plans for this path; the range has to cover it.",
               "swerve": "It moves into space the robot was counting on."}[k]
    elif aff == "route":
        head = f"{who} where the robot is heading"
        why = {"sudden_stop": "The robot will pass here; it needs to know they stay put.",
               "hard_brake": ("The robot crosses this road next: it has to know where the car will be."
                              if c.get("robot_crosses") else "The robot drives past here next: it has to know where the car will be."),
               "jaywalk": "Their path crosses where the robot is about to drive.",
               "swerve": "The robot’s route runs through here in the next seconds."}[k]
    else:
        head = f"{who}, {dm} away"
        why = "Not in the robot’s way. It still forecasts it, like every agent."
    return head, why


def plan(D, callouts, start=0.0, end=None, follow_speed=2.0, wait_speed=3.0):
    """Shot list for video mode: dicts {t0, t1, speed, shot, focus} in scene seconds. shot is robot
    (close on the robot), pair (the focus agent and the robot in one frame), crowd (close, circling the
    robot), crowd_high (the same crowd from higher up and the other side, to cut to) or follow (behind
    the robot, sped up). Crowd stretches longer than about 6.5 s of video alternate crowd and crowd_high;
    no segment is shorter than 1 s of video."""
    dt = D["dt"]
    T = (D["n"] - 1) * dt if end is None else end
    rob = next(a for a in D["agents"] if a["id"] == 0)
    rv = _series(rob, D["n"])["v"]
    keep = [c for c in callouts if c["affects"] in ("robot", "route") and c["kind"] != "robot_crowd"]
    shots = []                                                # [t0, t1, shot, focus agent, merged]
    for c in sorted(keep, key=lambda c: c["t0"]):
        lead = 1.0 if c["agent"] != 0 else 0.3                # the camera needs about a second to get there
        t0 = max(start, c["t0"] - lead)
        if c["kind"] == "robot_kerb":                         # a long wait: show how it starts, then speed up
            t1 = t0 + 2.5
        else:
            t1 = t0 + float(np.clip(c["t1"] - t0, 2.0, 3.5))
        t1 = min(T, t1)
        if t1 - t0 < 1.0:
            continue
        if shots and t0 < shots[-1][1]:                       # overlapping callouts share one shot
            prev = shots[-1]
            prev[1] = min(max(prev[1], t1), prev[0] + 4.0)
            if c["agent"] != 0:
                prev[2], prev[3] = "pair", c["agent"]
            continue
        shots.append([t0, t1, "robot" if c["agent"] == 0 else "pair", c["agent"]])
    for c in callouts:                                        # the crowd is the point: close, real time
        if c["kind"] == "robot_crowd" and c["t0"] < T:      # (other shots end where it begins)
            a, b = max(start, c["t0"] - 2.0), min(T, c["t1"] + 0.5)
            kept = []
            for s_ in shots:
                if s_[0] < a < s_[1]:
                    s_[1] = a
                if s_[1] <= a or s_[0] >= b:
                    kept.append(s_)
            shots = kept + [[a, b, "crowd", 0]]
    shots.sort()
    segs, t = [], start
    kerb = [(c["t0"], c["held_until"]) for c in callouts if c["kind"] == "robot_kerb"]
    for t0, t1, shot, focus in shots:
        t0 = max(t0, t)
        if t1 - t0 < 0.8:
            continue
        if t0 - t > 0.05:
            segs += _gap(t, t0, kerb, follow_speed, wait_speed)
        speed = 1
        if shot == "crowd" and np.nanmean(rv[int(t0 / dt):int(t1 / dt)]) < 0.2:
            speed = 1.5                                       # a crowd around a robot that stands still: a little faster
        if shot == "crowd" and (t1 - t0) / speed > 6.5:       # long crowd stretch: change angle every ~5 s of video
            parts = int(np.ceil((t1 - t0) / speed / 5.5))
            cuts = np.linspace(t0, t1, parts + 1)
            for j in range(parts):
                segs.append(dict(t0=round(cuts[j], 2), t1=round(cuts[j + 1], 2), speed=speed,
                                 shot="crowd" if j % 2 == 0 else "crowd_high", focus=0))
        else:
            segs.append(dict(t0=round(t0, 2), t1=round(t1, 2), speed=speed, shot=shot, focus=int(focus)))
        t = t1
    if T - t > 0.05:
        segs += _gap(t, T, kerb, follow_speed, wait_speed)
    out = []                                                  # nothing shorter than 1 s of video: fold it into a neighbour
    for g in segs:
        if out and (g["t1"] - g["t0"]) / g["speed"] < 1.0:
            out[-1]["t1"] = g["t1"]
            continue
        if out and (out[-1]["t1"] - out[-1]["t0"]) / out[-1]["speed"] < 1.0:
            g = dict(g, t0=out[-1]["t0"]); out.pop()
        out.append(g)
    return out


def _gap(a, b, kerb, fs, ws):
    """Between shots: follow the robot, faster while it stands at the kerb."""
    out, t = [], a
    seg = lambda s, e, sp: dict(t0=round(s, 2), t1=round(e, 2), speed=sp, shot="follow", focus=0)
    for k0, k1 in kerb:
        s, e = max(t, k0), min(b, k1)
        if e - s > 1.0:
            if s - t > 0.05:
                out.append(seg(t, s, fs))
            out.append(seg(s, e, ws))
            t = e
    if b - t > 0.05:
        out.append(seg(t, b, fs))
    return out


def story(D, start=1.0, end=None):
    """Callouts, the ones the robot-centred cut may show (`show`: robot and route only), and the shots."""
    callouts, series = detect(D)
    segs = plan(D, callouts, start=start, end=end)
    show = [c["id"] for c in callouts if c["affects"] in ("robot", "route")]
    return dict(callouts=callouts, show=show, segments=segs, count3=series["count3"],
                length=round(sum((g["t1"] - g["t0"]) / g["speed"] for g in segs), 2))


if __name__ == "__main__":
    import argparse
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools.street3d import load_page_data
    ap = argparse.ArgumentParser(description="print the detected callouts and the shot list for an episode page or JSON")
    ap.add_argument("src", help="a page written by tools/street3d.py, or its episode JSON")
    a = ap.parse_args()
    st = story(load_page_data(a.src))
    for c in st["callouts"]:
        mark = "*" if c["id"] in st["show"] else " "
        print(f"{mark} {c['id']:2d} {c['t0']:5.1f}-{c['t1']:5.1f} s  {c['kind']:12s} agent {c['agent']:3d} ({c['type']:10s}) "
              f"{c['affects']:6s} {c['text']}")
    print()
    print("shots (scene seconds):")
    for g in st["segments"]:
        print(f"   {g['t0']:5.1f}-{g['t1']:5.1f}  x{g['speed']:<3g} {g['shot']:7s} focus {g['focus']}")
    print(f"scenario length in the video: {st['length']:.1f} s")
