"""Equal-budget tuning of the communication-aware baselines B1-B3 (plan/comms_baselines.py; SCOUT §1).

Each baseline gets the same budget: 12 settings x N seeds (default 24) on one site with the B2 team (3 searchers +
1 relay, 3 h cap). Selection metric: mean cost = T + c_loss * lost (T = time the first true detection is confirmed at
the base, censored at the cap), the World's objective. GreedyRate (no comms rule; REF default, REF_R with responder) runs on the same seeds as references.
B1-B3 run with responder=True for the base's review priority and lead filter only (see comms_baselines).

  python results/scripts/tune_comms_baselines.py [--seeds 24] [--site E1a_smokies] [--det repo|placeholder]
                                                 [--procs N] [--only B1,B2,B3,REF,REF_R] [--out results/tune_comms_baselines.csv]
                                                 [--bands under] [--grid-json '{"B1": [...]}'] [--summary-only]

--det placeholder swaps in detect.PLACEHOLDER coefficients in the worker processes (a configuration of the world, not
an edit); the mode is written to every row. Missions run through _pool.pmap with a JSONL checkpoint (--ckpt, default in
the scratch dir), so an OOM-killed worker fails the run loudly and a rerun resumes. Processes: <= 6, and <= 4 (scaled with RAM) when MemAvailable
< 4 GB. /tmp is RAM-backed on this machine: run with TMPDIR=~/.cache/drones-runs/2026-12/optsearch/scratch/w4.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from _pool import _site, pmap                             # noqa: E402

SEED0 = 5000              # tuning seeds 5000.. (b2_team uses 1000..; keep later evaluation seeds disjoint from both)
T_MAX = 3 * 3600
SCRATCH = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/scratch/w4")

GRIDS = {
    # B1: chance-constraint eps (the SNR_min margin is the same threshold axis) x chain re-placement period
    "B1": [dict(eps=e, replace_s=r) for e in (0.02, 0.05, 0.1, 0.2, 0.35, 0.5) for r in (120.0, 600.0)],
    # B2: period T x event-triggered threshold p_r (None = purely periodic)
    "B2": [dict(T=T, p_r=p) for T in (120.0, 240.0, 480.0, 960.0) for p in (None, 0.3, 0.6)],
    # B3: PRoID alpha x detection weight in U (0 = literal PRoID coverage utility, 1 = belief-mass adaptation)
    "B3": [dict(alpha=a, w_det=wd) for a in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0) for wd in (0.0, 1.0)],
    "REF": [dict()],                       # GreedyRate defaults (FIFO review, no lead filter)
    "REF_R": [dict(responder=True)],       # GreedyRate + the planner's #20 responder and review priority
}


def make(base, prm):
    from optsearch.plan import comms_baselines as CB, greedy as G
    prm = dict(prm)
    if "bands" in prm:
        prm["bands"] = tuple(prm["bands"])
    if base == "B1":
        return CB.Connected(**prm)
    if base == "B2":
        return CB.Rendezvous(**prm)
    if base == "B3":
        return CB.ReturnRule(**prm)
    return G.GreedyRate(**prm)            # REF, REF_R


def key(prm):
    return json.dumps(prm, sort_keys=True)


def job(a):
    sid, base, prm, seed, det = a
    from optsearch.sim import engine as E
    from optsearch.world import detect as D
    if det == "placeholder":
        D.COEF = D.PLACEHOLDER
    s = _site(sid)
    team = [E.DroneSpec(), E.DroneSpec(), E.DroneSpec(), E.DroneSpec(role="relay")]
    w = E.World(s, team, seed=SEED0 + seed, t_max=T_MAX)
    pol = make(base, prm)
    t0 = time.time()
    r = w.run(pol)
    t_det = next((ev[0] for ev in w.events if ev[1] == "det" and ev[3]), None)
    t_dlv = next((ev[0] for ev in w.events if ev[1] == "deliver" and ev[3]), None)
    st = getattr(pol, "stats", {})
    return dict(det=det, site=sid, baseline=base, setting=key(prm), seed=seed, found=int(r["found"]), T=r["T"],
                cost=r["cost"], lost=r["lost"], aborts=r.get("aborts", 0), dets_true=r["dets_true"],
                dets_false=r["dets_false"], delivered=r["delivered"], false_dispatch=r["false_dispatch"],
                t_det1="" if t_det is None else t_det, t_deliv1="" if t_dlv is None else t_dlv,
                km_under=round(r["dist_under"] / 1e3, 2), km_above=round(r["dist_above"] / 1e3, 2),
                mesh_share=round(st["mesh_ticks"] / st["ticks"], 3) if st.get("ticks") else "",
                reconnects=st.get("reconnects", ""), late=st.get("late", ""), rule_fires=st.get("rule_fires", ""),
                handoffs=st.get("handoffs", ""), relay_moves=st.get("relay_moves", ""),
                review_backlog=len(w.review.queue), wall_s=round(time.time() - t0, 1))


def mem_avail_gb():
    with open("/proc/meminfo") as f:
        for ln in f:
            if ln.startswith("MemAvailable"):
                return int(ln.split()[1]) / 1e6
    return 0.0


def summarize(rows, det, site):
    out = {}
    for r in rows:
        if r["det"] != det or r["site"] != site:
            continue
        out.setdefault((r["baseline"], r["setting"]), []).append(r)
    print(f"\nsummary  det={det} site={site}  (cost = T + c_loss*lost, T censored at {T_MAX} s; mean +- s.e.)")
    best = {}
    for (b, k), rs in sorted(out.items()):
        c = np.array([float(x["cost"]) for x in rs]); f = np.array([int(x["found"]) for x in rs])
        T = np.array([float(x["T"]) for x in rs])
        lat = [float(x["t_deliv1"]) - float(x["t_det1"]) for x in rs if x["t_det1"] != "" and x["t_deliv1"] != ""]
        se = c.std(ddof=1) / np.sqrt(len(c)) if len(c) > 1 else float("nan")
        mesh = [float(x["mesh_share"]) for x in rs if x["mesh_share"] != ""]
        print(f"  {b:3s} {k:38s} n={len(rs):2d} found={f.mean():.2f} T_med={np.median(T):6.0f} "
              f"cost={c.mean():6.0f}+-{se:4.0f} det->deliver_med={np.median(lat) if lat else float('nan'):5.0f}s "
              f"mesh={np.mean(mesh) if mesh else float('nan'):.2f}")
        if b not in best or c.mean() < best[b][1]:
            best[b] = (k, c.mean(), se, f.mean(), len(rs))
    print("\nbest setting per baseline (min mean cost):")
    for b, (k, m, se, f, n) in sorted(best.items()):
        print(f"  {b}: {k}  cost {m:.0f} +- {se:.0f}  found {f:.2f}  (n={n})")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--site", default="E1a_smokies")
    ap.add_argument("--det", choices=("repo", "placeholder"), default="repo")
    ap.add_argument("--procs", type=int, default=0)
    ap.add_argument("--only", default="B1,B2,B3,REF,REF_R")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "tune_comms_baselines.csv"))
    ap.add_argument("--ckpt", default=os.path.join(SCRATCH, "tune_comms_baselines.ckpt.jsonl"))
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--bands", default="under,above", help="search bands for every policy (diagnostic: 'under')")
    ap.add_argument("--grid-json", default="", help='override grids, e.g. {"B1": [{"eps": 0.5, "replace_s": 120}]}')
    a = ap.parse_args()

    rows = []
    if os.path.exists(a.out):
        with open(a.out) as f:
            rows = list(csv.DictReader(f))
    if a.summary_only:
        summarize(rows, a.det, a.site)
        return
    grids = dict(GRIDS, **(json.loads(a.grid_json) if a.grid_json else {}))
    if a.bands != "under,above":
        grids = {b: [dict(p, bands=a.bands.split(",")) for p in g] for b, g in grids.items()}
    jobs = [(a.site, b, prm, sd, a.det) for b in a.only.split(",") for prm in grids[b] for sd in range(a.seeds)]
    jobs.sort(key=lambda j: (j[3], j[1], key(j[2])))       # seed-major: partial checkpoints cover every setting
    gb = mem_avail_gb()
    procs = a.procs or (6 if gb >= 4.0 else min(4, max(1, int(gb / 4.0 * 6))))
    procs = min(procs, 6)
    os.makedirs(os.path.dirname(a.ckpt), exist_ok=True)
    print(f"{len(jobs)} missions (checkpoint {a.ckpt}); MemAvailable {gb:.1f} GB -> {procs} procs", flush=True)
    # build the link tables once (disk cache) before the workers start
    from optsearch.sim import engine as E
    from optsearch.plan import comms_baselines as CB
    CB.tables(E.World(_site(a.site), [E.DroneSpec()], seed=0, t_max=10))
    res = pmap(job, jobs, procs=procs, ckpt=a.ckpt)
    new = {(r["det"], r["site"], r["baseline"], r["setting"], str(r["seed"])) for r in res}
    keep = [r for r in rows if (r["det"], r["site"], r["baseline"], r["setting"], r["seed"]) not in new]
    allrows = keep + [{k: ("" if v is None else str(v)) for k, v in r.items()} for r in res]
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(res[0]))
        wr.writeheader(); wr.writerows(allrows)
    print("wrote", a.out, len(allrows), "rows")
    summarize(allrows, a.det, a.site)


if __name__ == "__main__":
    main()
