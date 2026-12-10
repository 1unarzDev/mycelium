"""Delivery latency with and without shared airtime (W23 F6b): rule at defaults, 3+1, 3 h, real subject, harness seeds,
radio halow (nominal) and lora. Writes results/validation/airtime_latency.json.

  PYTHONPATH=. python results/scripts/airtime_latency.py --seeds 24 --procs 32"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _pool import pmap, _site            # noqa: E402


def job(a):
    shared, radio, seed, tmax = a
    import tune_rule as T
    from optsearch.sim import engine as E
    from optsearch.world import detect as D
    E.AIRTIME_SHARED = shared
    prm = T.defaults(T.space("rule"))
    D.set_threshold(prm.get("thr", 0.25)); D.FA_SCALE = 1.0
    sid = T.SITES[seed % len(T.SITES)]
    kw = {"ipp_offset": (1500.0, 0.0)} if (seed // len(T.SITES)) % 2 else {}
    team = [E.DroneSpec(radio=radio) for _ in range(3)] + [E.DroneSpec(role="relay", radio=radio)]
    w = E.World(_site(sid), team, seed=seed, t_max=tmax, c_loss_s=T.C_LOSS, **kw)
    r = w.run(T.make("rule", prm))
    return dict(shared=shared, radio=radio, seed=seed, dlv_mean=r["dlv_lat_mean_s"], dlv_p90=r["dlv_lat_p90_s"],
                delivered=int(r["delivered"]), fa=int(r["dets_false"]), pos_T=float(r["pos_T"]), found=int(r["found"]),
                fd=int(r["false_dispatch"]), held_end=int(sum(len(d.held) for d in w.drones)), lost=int(r["lost"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--tmax", type=int, default=3 * 3600)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "validation", "airtime_latency.json"))
    a = ap.parse_args()
    jobs = [(sh, rd, 620000 + k, a.tmax) for rd in ("halow", "lora") for sh in (False, True) for k in range(a.seeds)]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows = pmap(job, jobs, procs=a.procs, ckpt=a.out + ".ckpt.jsonl")
    summ = {}
    for rd in ("halow", "lora"):
        for sh in (False, True):
            rr = [r for r in rows if r["radio"] == rd and r["shared"] == sh]
            f = lambda k: float(np.mean([r[k] for r in rr if r[k] is not None]))
            summ[f"{rd}_{'shared' if sh else 'v1'}"] = {k: f(k) for k in ("dlv_mean", "dlv_p90", "delivered", "fa", "pos_T",
                                                                            "found", "fd", "held_end", "lost")}
    json.dump(dict(rows=rows, summary=summ), open(a.out, "w"), indent=1)
    for k, v in summ.items():
        print(k, {kk: round(vv, 3) for kk, vv in v.items()})
