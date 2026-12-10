"""1 h dev sweep: world/detector parameter x policy. Logs truth outcome and the base's believed searched mass.
usage: sweep1h.py <param> <v1,v2,..> <pol1,pol2,..> <seed0> <nseeds> [procs]   param in kappa_crown|thr|persist|ipp_km"""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
from _pool import pmap, _site


def job(a):
    param, val, pol, seed = a
    from optsearch.sim import engine as E
    from optsearch.plan import rollout as RO, baselines as B, greedy as G
    from optsearch.belief.grid import Belief
    from optsearch.world import detect as D
    kw = {}
    if param == "kappa_crown":
        D.KAPPA_CROWN = val
    elif param == "thr":
        D.set_threshold(val)
    elif param == "persist":
        D.P_PERSIST = val
    elif param == "ipp_km":
        kw["ipp_offset"] = (1000.0 * val, 0.0)
    s = _site("E1a_smokies")
    w = E.World(s, [E.DroneSpec(), E.DroneSpec(), E.DroneSpec(), E.DroneSpec(role="relay")], seed=seed, t_max=3600, **kw)
    P = {"rollout_relay": lambda: RO.RolloutRelay(), "rollout": lambda: RO.RolloutPlanner(),
         "mow_above": lambda: B.Lawnmower("above", half=1500), "mow_under": lambda: B.Lawnmower("under", half=1000),
         "planner_v0": lambda: G.GreedyRate(responder=True)}[pol]()
    r = w.run(P)
    _, dg = Belief(w.prior).posterior(w.know[w.N], w.t)
    return dict(param=param, val=val, pol=pol, seed=seed, found=int(r["found"]), T=r["T"], lost=r["lost"],
                dets_true=r["dets_true"], dets_false=r["dets_false"], fd=r["false_dispatch"], backlog=w.review.backlog,
                believed_pod=round(float(dg["p_found_mass"]), 4), km_u=round(r["dist_under"] / 1e3, 1),
                km_a=round(r["dist_above"] / 1e3, 1))


if __name__ == "__main__":
    param, vals, pols = sys.argv[1], [float(v) for v in sys.argv[2].split(",")], sys.argv[3].split(",")
    s0, ns = int(sys.argv[4]), int(sys.argv[5])
    procs = int(sys.argv[6]) if len(sys.argv) > 6 else 6
    jobs = [(param, v, p, sd) for v in vals for p in pols for sd in range(s0, s0 + ns)]
    ck = os.path.join(os.path.dirname(__file__), "..", f"sweep1h_{param}.jsonl")
    rows = pmap(job, jobs, procs=procs, ckpt=ck)
    for r in rows:
        print(json.dumps(r), flush=True)
