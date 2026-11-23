"""Planner v2, Amendment 2: the TabPFN arms on a rented GPU, in the fixed priority order (docs/PLANNER_V2.md).

    python tools/planner_v2_pod.py --mode smoke                     # one episode per arm: s/episode, ms/plan
    python tools/planner_v2_pod.py --mode run --workers 6 --budget-min 40
    python tools/planner_v2_pod.py --mode list                      # print the priority list, run nothing

Run order (Amendment 2, fixed before any TabPFN confirmatory episode):
  0. parity: risk_cvband, T5, lambda 0.5, seeds 8100-8104, compared with the stored laptop rows. If any row differs,
     the control arm is rerun on the pod for T5 and G2 (all five lambda, 40 seeds) before any TabPFN block, and D
     uses the pod control rows (tools/planner_v2_amend.py --control pod).
  1. risk_tabpfn_split, blocks alternating T5 / G2 in lambda order 0.5, 1, 0.25, 2, 0.1;
  2. risk_tabpfn (frozen), the same order.
A block = (arm, crowd, lambda) over the crowd's 40 confirmatory seeds, run as four chunks of 10 seeds. Workers take
chunks in list order; no new chunk starts after --budget-min minutes; running chunks finish. Resumable: a chunk whose
CSV already holds all its seeds is skipped; a partial chunk CSV is moved to results/closed/partial/ and rerun.
Writes results/planner_v2/pod_blocks.csv (block status) and pod_parity.txt.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from planner_v2_run import COMMON, CROWDS  # noqa: E402

PY = sys.executable
SEEDS = {"t5": list(range(8100, 8140)), "g2": list(range(8300, 8340))}
LAMBDA_ORDER = (0.5, 1.0, 0.25, 2.0, 0.1)
ARMS = (("risk_tabpfn_split", "tabsplit"), ("risk_tabpfn", "tab"))
CHUNK = 10
V2 = "--risk-form sum --risk-box outer --risk-step 0.5 --risk-margin 0.1"
TAB = "--tabpfn-fast 1 --tabpfn-est 1"
RES = ROOT / "results/closed"
OUT = ROOT / "results/planner_v2"


def cmd(crowd, arm, lam, seeds, tag, threads):
    c = CROWDS[crowd]
    return (f"run_closed.py {COMMON} {c['flags']} --seeds {' '.join(map(str, seeds))} --risk-bank {c['risk_bank']} "
            f"--planners {arm} --risk-lambda {lam:g} {V2} {TAB} --threads {threads} --tag {tag}")


def blocks():
    out = []
    for arm, short in ARMS:
        for lam in LAMBDA_ORDER:
            for crowd in ("t5", "g2"):
                out.append((arm, short, crowd, lam))
    return out


def chunks(threads, control=False):
    out = []
    if control:                                  # parity failed: pod control rows first (all lambda, both crowds)
        for lam in LAMBDA_ORDER:
            for crowd in ("t5", "g2"):
                for k in range(len(SEEDS[crowd]) // CHUNK):
                    sd = SEEDS[crowd][k * CHUNK:(k + 1) * CHUNK]
                    tag = f"pv2c-{crowd}-gpuctl-l{lam:g}-c{k}"
                    out.append(dict(block=("risk_cvband", crowd, lam), planner="risk_cvband", seeds=sd, tag=tag,
                                    cmd=cmd(crowd, "risk_cvband", lam, sd, tag, threads)))
    for arm, short, crowd, lam in blocks():
        for k in range(len(SEEDS[crowd]) // CHUNK):
            sd = SEEDS[crowd][k * CHUNK:(k + 1) * CHUNK]
            tag = f"pv2c-{crowd}-gpu-{short}-l{lam:g}-c{k}"
            out.append(dict(block=(arm, crowd, lam), planner=arm, seeds=sd, tag=tag, cmd=cmd(crowd, arm, lam, sd, tag, threads)))
    return out


def rows_for_tag(tag):
    fs = [f for f in RES.glob(f"*-{tag}.csv") if not f.name.startswith("robotfeat_")]
    return (pd.concat([pd.read_csv(f).assign(_file=str(f)) for f in fs], ignore_index=True) if fs else pd.DataFrame()), fs


def status(ch):
    """done / partial / todo for one chunk."""
    d, fs = rows_for_tag(ch["tag"])
    if not fs:
        return "todo"
    got = set(d[d.planner == ch["planner"]].seed) if len(d) else set()
    return "done" if set(ch["seeds"]) <= got else "partial"


def run_pool(todo, workers, budget_s, t0, logdir):
    running = []
    while todo or running:
        while todo and len(running) < workers and time.time() - t0 < budget_s:
            ch = todo.pop(0)
            st = status(ch)
            if st == "done":
                continue
            if st == "partial":
                (RES / "partial").mkdir(exist_ok=True)
                for f in rows_for_tag(ch["tag"])[1]:
                    shutil.move(str(f), RES / "partial" / f.name)
                print(f"moved partial {ch['tag']} to results/closed/partial/", flush=True)
            fh = open(logdir / f"{ch['tag']}.log", "w")
            running.append((ch, subprocess.Popen([PY, *ch["cmd"].split()], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT), fh, time.time()))
        if todo and time.time() - t0 >= budget_s and not getattr(run_pool, "said", False):
            print(f"budget reached at {(time.time() - t0) / 60:.1f} min: no new chunks; {len(todo)} chunks not started", flush=True)
            run_pool.said = True
        for r in running[:]:
            if r[1].poll() is not None:
                r[2].close(); running.remove(r)
                d, _ = rows_for_tag(r[0]["tag"])
                spe = d.wall_s.mean() if len(d) else float("nan")
                mpp = d.pred_ms_per_plan.mean() if len(d) else float("nan")
                print(f"{(time.time() - t0) / 60:6.1f} min  {r[0]['tag']} exit {r[1].returncode}  {len(d)} episodes  "
                      f"{spe:.1f} s/episode  {mpp:.0f} ms/plan  (chunk {time.time() - r[3]:.0f} s)", flush=True)
        if not running and (not todo or time.time() - t0 >= budget_s):
            break
        time.sleep(2)


def block_table(control):
    rows = []
    for ch in chunks(1, control):
        d, _ = rows_for_tag(ch["tag"])
        n = len(set(d[d.planner == ch["planner"]].seed) & set(ch["seeds"])) if len(d) else 0
        rows.append(dict(arm=ch["block"][0], crowd=ch["block"][1], risk_lambda=ch["block"][2], seeds_done=n,
                         wall_s=d.wall_s.mean() if len(d) else float("nan")))
    t = pd.DataFrame(rows).groupby(["arm", "crowd", "risk_lambda"], sort=False).agg(
        seeds_done=("seeds_done", "sum"), s_per_episode=("wall_s", "mean")).reset_index()
    t["complete"] = t.seeds_done >= 40
    return t


def parity(threads, logdir):
    tag, sd = "pv2-smoke-podparity", list(range(8100, 8105))
    d, fs = rows_for_tag(tag)
    if not fs:
        subprocess.run([PY, *cmd("t5", "risk_cvband", 0.5, sd, tag, threads).split()], cwd=ROOT,
                       stdout=open(logdir / f"{tag}.log", "w"), stderr=subprocess.STDOUT, check=True)
        d, _ = rows_for_tag(tag)
    old = pd.concat([pd.read_csv(f) for f in RES.glob("*pv2c-t5-risk-l0.5-a.csv") if not f.name.startswith("robotfeat_")])
    old = old[(old.planner == "risk_cvband") & old.seed.isin(sd)]
    cols = ["seed", "time_capped", "collision_steps", "moving_collision_steps", "min_gap", "path_length"]
    m = d[cols].merge(old[cols], on="seed", suffixes=("_pod", "_laptop"))
    same = len(m) == len(sd) and all((m[f"{c}_pod"] - m[f"{c}_laptop"]).abs().max() <= 1e-9 for c in cols[1:])
    txt = f"parity (risk_cvband, T5, lambda 0.5, seeds 8100-8104): {'IDENTICAL' if same else 'DIFFERENT'}\n" + m.to_string()
    (OUT / "pod_parity.txt").write_text(txt)
    print(txt, flush=True)
    return same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["smoke", "run", "list"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--budget-min", type=float, default=40.0)
    ap.add_argument("--threads", type=int, default=0, help="torch threads per process (default vCPU // workers)")
    a = ap.parse_args()
    import os
    threads = a.threads or max(1, (os.cpu_count() or 12) // a.workers)
    logdir = OUT / "pod_logs"; logdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.mode == "list":
        for i, ch in enumerate(chunks(threads)):
            print(i, ch["tag"])
        return
    if a.mode == "smoke":
        ps = []
        for arm, short in ARMS:
            tag = f"pv2-smoke-pod-{short}"
            ps.append((tag, subprocess.Popen([PY, *cmd("t5", arm, 1.0, [8099], tag, threads).split()], cwd=ROOT,
                                             stdout=open(logdir / f"{tag}.log", "w"), stderr=subprocess.STDOUT)))
        for tag, p in ps:
            p.wait()
            d, _ = rows_for_tag(tag)
            print(f"{tag}: exit {p.returncode}; " + (f"{d.wall_s.iloc[-1]:.1f} s/episode, {d.pred_ms_per_plan.iloc[-1]:.0f} ms/plan"
                                                    if len(d) else "no row (see results/planner_v2/pod_logs)"), flush=True)
        return
    same = parity(threads, logdir)
    run_pool(chunks(threads, control=not same), a.workers, a.budget_min * 60, t0, logdir)
    t = block_table(control=not same)
    t.to_csv(OUT / "pod_blocks.csv", index=False)
    print(t.to_string(index=False))
    print(f"total {(time.time() - t0) / 60:.1f} min; control source for D: {'laptop' if same else 'pod'}")


if __name__ == "__main__":
    main()
