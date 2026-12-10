"""Quick check after det_model_v1: threshold x policy, 1 h, E1a, P_PERSIST 0.1, M_CONFIRM 15. Logs the base's
believed found mass (planner-model calibration) next to the truth outcome."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from _pool import pmap, _site


def job(a):
    thr, pol, seed = a
    from optsearch.sim import engine as E
    from optsearch.plan import rollout as RO, baselines as B
    from optsearch.belief.grid import Belief
    from optsearch.world import detect as D
    D.set_threshold(thr)
    s = _site("E1a_smokies")
    w = E.World(s, [E.DroneSpec(), E.DroneSpec(), E.DroneSpec(), E.DroneSpec(role="relay")], seed=seed, t_max=3600)
    P = RO.RolloutRelay() if pol == "rollout_relay" else B.Lawnmower("above", half=1500)
    r = w.run(P)
    _, dg = Belief(w.prior).posterior(w.know[w.N], w.t)
    return dict(thr=thr, pol=pol, seed=seed, found=int(r["found"]), T=r["T"], dets_true=r["dets_true"],
                dets_false=r["dets_false"], fd=r["false_dispatch"], backlog=w.review.backlog,
                believed_pod=round(float(dg["p_found_mass"]), 3),
                km_u=round(r["dist_under"] / 1e3, 1), km_a=round(r["dist_above"] / 1e3, 1))


if __name__ == "__main__":
    jobs = [(thr, pol, sd) for thr in (0.25, 0.5) for pol in ("rollout_relay", "mow_above") for sd in range(1000, 1006)]
    out = os.path.join(os.path.dirname(__file__), "..", "det_check.ckpt.jsonl")
    for r in pmap(job, jobs, procs=6, ckpt=out):
        print(r, flush=True)
