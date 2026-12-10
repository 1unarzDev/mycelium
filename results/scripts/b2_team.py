"""B2: team search (3 searchers + 1 relay/anchor, 3 h). Writes results/b2_team[_tag].csv.
usage: b2_team.py --seeds 24 --sites E1a_smokies --pols ... --thr 0.25,0.5 --ipp_km 0,1.5 --procs 8 [--tag x]
Comms baselines (connected / rendezvous / returnrule) run at default settings until tuned (tune_comms_baselines.py)."""
import argparse, csv, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from _pool import pmap, _site

POLS = ["mow_under", "mow_above", "planner_v0", "rollout", "rollout_relay", "rollout_anchor",
        "connected", "rendezvous", "returnrule"]


def make(name):
    from optsearch.plan import baselines as B, greedy as G, rollout as RO, comms_baselines as CB
    return {"mow_under": lambda: B.Lawnmower("under", half=1000), "mow_above": lambda: B.Lawnmower("above", half=1500),
            "greedy_both": lambda: G.GreedyRate(), "planner_v0": lambda: G.GreedyRate(responder=True),
            "rollout": lambda: RO.RolloutPlanner(), "rollout_relay": lambda: RO.RolloutRelay(),
            "rollout_anchor": lambda: RO.RolloutRelay(), "connected": lambda: CB.Connected(),
            "rendezvous": lambda: CB.Rendezvous(), "returnrule": lambda: CB.ReturnRule()}[name]()


def job(a):
    sid, seed, pol, thr, ipp_km = a
    from optsearch.sim import engine as E
    from optsearch.world import detect as D
    from optsearch.belief.grid import Belief
    D.set_threshold(thr)
    s = _site(sid)
    last = E.DroneSpec(role="anchor", perch=True) if pol == "rollout_anchor" else E.DroneSpec(role="relay")
    team = [E.DroneSpec(), E.DroneSpec(), E.DroneSpec(), last]
    kw = {"ipp_offset": (1000.0 * ipp_km, 0.0)} if ipp_km else {}
    w = E.World(s, team, seed=1000 + seed, t_max=3 * 3600, **kw)
    r = w.run(make(pol))
    _, dg = Belief(w.prior).posterior(w.know[w.N], w.t)
    return dict(site=sid, seed=seed, policy=pol, thr=thr, ipp_km=ipp_km, found=int(r["found"]), T=r["T"],
                lost=r["lost"], cost=r["cost"], dets_true=r["dets_true"], dets_false=r["dets_false"],
                false_dispatch=r["false_dispatch"], backlog=w.review.backlog, delivered=r["delivered"],
                believed_pod=round(float(dg["p_found_mass"]), 4), km_under=round(r["dist_under"] / 1e3, 2),
                km_above=round(r["dist_above"] / 1e3, 2), strategy=r["subj_strategy"],
                subj_r=round((w.subject.x ** 2 + w.subject.y ** 2) ** 0.5))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--sites", default="E1a_smokies")
    ap.add_argument("--pols", default=",".join(POLS))
    ap.add_argument("--thr", default="0.25")
    ap.add_argument("--ipp_km", default="0")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    jobs = [(sid, sd, p, float(t), float(ip)) for sid in a.sites.split(",") for t in a.thr.split(",")
            for ip in a.ipp_km.split(",") for sd in range(a.seed0, a.seed0 + a.seeds) for p in a.pols.split(",")]
    base = os.path.join(os.path.dirname(__file__), "..", "b2_team" + (f"_{a.tag}" if a.tag else ""))
    rows = pmap(job, jobs, procs=a.procs, ckpt=base + ".ckpt.jsonl")
    with open(base + ".csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("wrote", base + ".csv", len(rows))
