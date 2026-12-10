"""Quick check: review-queue priority and detector threshold vs false-alarm load (RolloutRelay, 1 h, E1a)."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from _pool import pmap, _site


def job(a):
    thr, prio, persist, seed = a
    from optsearch.sim import engine as E
    from optsearch.plan import rollout as RO
    from optsearch.world import detect as D
    D.set_threshold(thr); D.P_PERSIST = persist
    s = _site("E1a_smokies")
    w = E.World(s, [E.DroneSpec(), E.DroneSpec(), E.DroneSpec(), E.DroneSpec(role="relay")], seed=seed, t_max=3600)
    P = RO.RolloutRelay(); P.review_priority = prio
    r = w.run(P)
    return dict(thr=thr, prio=prio, persist=persist, seed=seed, found=r["found"], T=r["T"], dets_true=r["dets_true"],
                dets_false=r["dets_false"], fd=r["false_dispatch"], backlog=w.review.backlog)


if __name__ == "__main__":
    jobs = [(thr, prio, pp, sd) for thr, prio, pp in [(0.25, False, 0.1), (0.25, True, 0.1), (0.5, True, 0.1), (0.25, True, 0.02)]
            for sd in (1001, 1002, 1003)]
    for r in pmap(job, jobs, procs=6):
        print(r, flush=True)
