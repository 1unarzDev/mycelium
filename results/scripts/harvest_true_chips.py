"""Harvest the detector's per-look probability p_look (and conf, review score) behind every true chip that reaches
the base review queue. Rule at defaults, 3+1, 3 h, real subject, harness seeds (site SITES[seed % 6], base 1.5 km out
when (seed // 6) % 2), default world (v1.1). Used offline to centre review.REV_RECALL_A (W20, 12-07).

  PYTHONPATH=. python results/scripts/harvest_true_chips.py --seeds 96 --seed0 610000 --procs 12"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _pool import pmap, _site            # noqa: E402


def job(a):
    seed, tmax = a
    import tune_rule as T
    from optsearch.sim import engine as E
    from optsearch.world import detect as D
    prm = T.defaults(T.space("rule"))
    D.set_threshold(prm.get("thr", 0.25)); D.FA_SCALE = 1.0
    sid = T.SITES[seed % len(T.SITES)]
    kw = {"ipp_offset": (1500.0, 0.0)} if (seed // len(T.SITES)) % 2 else {}
    team = [E.DroneSpec() for _ in range(3)] + [E.DroneSpec(role="relay")]
    w = E.World(_site(sid), team, seed=seed, t_max=tmax, c_loss_s=T.C_LOSS, **kw)
    pl, out = {}, []
    det0 = w._detect

    def det(d, x, y, true, p, cam="rgb", **k):
        if true:
            pl[w.pkt_id] = (float(p), cam, d.band)
        return det0(d, x, y, true, p, cam, **k)
    w._detect = det
    sub0 = w.review.submit

    def sub(t, pkt):
        r = sub0(t, pkt)
        if pkt["true"]:
            p, cam, band = pl[pkt["id"]]
            out.append(dict(seed=seed, t=float(t), p_look=p, conf=float(pkt["conf"]), score=float(w.review.queue[-1][2]),
                            cam=cam, band=band))
        return r
    w.review.submit = sub
    w.run(T.make("rule", prm))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=96)
    ap.add_argument("--seed0", type=int, default=610000)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--tmax", type=int, default=3 * 3600)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "validation", "true_chips.json"))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows = pmap(job, [(a.seed0 + k, a.tmax) for k in range(a.seeds)], procs=a.procs, ckpt=a.out + ".ckpt.jsonl")
    chips = [c for r in rows for c in r]
    json.dump(dict(n_missions=len(rows), chips=chips), open(a.out, "w"), indent=1)
    print(len(chips), "true chips from", sum(1 for r in rows if r), "of", len(rows), "missions")
