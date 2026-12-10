"""Sweep review.REV_RECALL_B in {0, 0.5, 1} on the harvest missions that had true chips (results/validation/
true_chips.json): rule at defaults, 3+1, 3 h, real subject, harness seeds. Writes results/validation/review_b_sweep.json.

  PYTHONPATH=. python results/scripts/review_b_sweep.py --procs 27"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _pool import pmap, _site            # noqa: E402


def job(a):
    b, seed, tmax = a
    import tune_rule as T
    from optsearch.sim import engine as E
    from optsearch.world import detect as D, review as RV
    RV.REV_RECALL_B = b
    prm = T.defaults(T.space("rule"))
    D.set_threshold(prm.get("thr", 0.25)); D.FA_SCALE = 1.0
    sid = T.SITES[seed % len(T.SITES)]
    kw = {"ipp_offset": (1500.0, 0.0)} if (seed // len(T.SITES)) % 2 else {}
    team = [E.DroneSpec() for _ in range(3)] + [E.DroneSpec(role="relay")]
    w = E.World(_site(sid), team, seed=seed, t_max=tmax, c_loss_s=T.C_LOSS, **kw)
    r = w.run(T.make("rule", prm))
    rev = [(e[0], e[4]) for e in w.events if e[1] == "review" and e[3]]
    return dict(b=b, seed=seed, found=int(r["found"]), T=float(r["T"]), true_reviews=len(rev),
                true_rejected_before_find=sum(1 for _, ok in rev if not ok), obj_rb=float(r["obj_rb"]),
                etd_act_rb=float(r["etd_act_rb"]), fd=int(r["false_dispatch"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--tmax", type=int, default=3 * 3600)
    here = os.path.join(os.path.dirname(__file__), "..", "validation")
    ap.add_argument("--chips", default=os.path.join(here, "true_chips.json"))
    ap.add_argument("--out", default=os.path.join(here, "review_b_sweep.json"))
    a = ap.parse_args()
    seeds = sorted({c["seed"] for c in json.load(open(a.chips))["chips"]})
    rows = pmap(job, [(b, s, a.tmax) for b in (0.0, 0.5, 1.0) for s in seeds], procs=a.procs)
    out = {}
    for b in (0.0, 0.5, 1.0):
        rr = [r for r in rows if r["b"] == b]
        out[str(b)] = dict(n=len(rr), found=sum(r["found"] for r in rr), T_mean=sum(r["T"] for r in rr) / len(rr),
                           true_reviews=sum(r["true_reviews"] for r in rr),
                           rejected=sum(r["true_rejected_before_find"] for r in rr))
    json.dump(dict(seeds=seeds, rows=rows, summary=out), open(a.out, "w"), indent=1)
    for k, v in out.items():
        print(k, v)
