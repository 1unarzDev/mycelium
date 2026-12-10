"""World smoke across dev sites: each site x seed runs a 40 min rollout+relay mission under drawn conditions.
Checks the world builds and runs everywhere (cell stats, link/relay tables, pass-log tables) and prints basics."""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
from _pool import pmap, _site

SITES = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia"]


def job(a):
    sid, seed = a
    import time
    from optsearch.sim import engine as E
    from optsearch.plan import rollout as RO
    t0 = time.time()
    s = _site(sid)
    w = E.World(s, [E.DroneSpec(), E.DroneSpec(), E.DroneSpec(), E.DroneSpec(role="relay")], seed=seed, t_max=2400)
    r = w.run(RO.RolloutRelay())
    return dict(site=sid, seed=seed, found=r["found"], lost=r["lost"], fa=r["dets_false"], km_u=round(r["dist_under"] / 1e3, 1),
                km_a=round(r["dist_above"] / 1e3, 1), cond=r["cond"], wall_s=round(time.time() - t0))


if __name__ == "__main__":
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    for r in pmap(job, [(s, k) for s in SITES for k in (1, 2)], procs=procs):
        print(json.dumps(r), flush=True)
