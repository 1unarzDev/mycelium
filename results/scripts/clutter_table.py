"""World v1.1 clutter sanity table (W20, 12-07): what persistent clutter does to chips and the reviewer.

Rule at defaults, team 3+1, 3 h, real subject, seeds 600000+ with the harness convention (site SITES[seed % 6], base
1.5 km out when (seed // 6) % 2). Per clutter share s_p: confirmed FA chips, clutter chips, unique clutter objects,
chips per object, reviewed chips, repeat reviews of an already-reviewed object, unreviewed backlog / dropped, operator
busy share, false dispatches. Writes results/validation/clutter_table.json.

  PYTHONPATH=. python results/scripts/clutter_table.py --procs 40 [--seeds 24]"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _pool import pmap, _site            # noqa: E402

SHARES = (0.0, 0.5, 0.8, 0.95)


def job(a):
    sp, seed, tmax = a
    import tune_rule as T
    from optsearch.sim import engine as E
    from optsearch.world import detect as D
    prm = T.defaults(T.space("rule"))
    D.set_threshold(prm.get("thr", 0.25)); D.FA_SCALE = 1.0
    sid = T.SITES[seed % len(T.SITES)]
    kw = {"ipp_offset": (1500.0, 0.0)} if (seed // len(T.SITES)) % 2 else {}
    team = [E.DroneSpec() for _ in range(3)] + [E.DroneSpec(role="relay")]
    w = E.World(_site(sid), team, seed=seed, t_max=tmax, c_loss_s=T.C_LOSS, clutter_share=sp, **kw)
    rev = []
    step0 = w.review.step

    def step(t, rng):
        out = step0(t, rng)
        rev.extend((td, pk["id"], pk["true"], ok) for td, pk, ok in out)
        return out
    w.review.step = step
    r = w.run(T.make("rule", prm))
    T_end = float(r["T"])
    obj = w.clutter_obj
    seen, rep, fd_obj = set(), 0, set()
    for _, pid, tr, ok in rev:
        o = obj.get(pid)
        if o is not None:
            rep += o in seen
            seen.add(o)
            if ok:
                fd_obj.add(o)
    n_cl = len(obj)
    u = len(set(obj.values()))
    return dict(sp=sp, seed=seed, site=sid, remote=bool(kw), found=int(r["found"]), T=T_end, pos_T=float(r["pos_T"]),
                obj_rb=float(r["obj_rb"]), fa_chips=int(r["dets_false"]), clutter_chips=n_cl, clutter_objects=u,
                delivered=int(r["delivered"]), reviewed=len(rev), reviewed_false=sum(1 for x in rev if not x[2]),
                repeat_reviews=rep, reviewed_objects=len(seen), backlog=len(w.review.queue),
                busy_share=len(rev) * w.review.t_review_s / max(T_end, 1.0), fd=int(r["false_dispatch"]),
                fd_clutter_objects=len(fd_obj), lost=int(r["lost"]))


def summarise(rows):
    out = {}
    for sp in SHARES:
        rr = [r for r in rows if r["sp"] == sp]
        if not rr:
            continue
        m = lambda k: float(np.mean([r[k] for r in rr]))
        se = lambda k: float(np.std([r[k] for r in rr], ddof=1) / np.sqrt(len(rr))) if len(rr) > 1 else 0.0
        cc, uo = sum(r["clutter_chips"] for r in rr), sum(r["clutter_objects"] for r in rr)
        out[str(sp)] = dict(n=len(rr), fa_chips=m("fa_chips"), fa_chips_se=se("fa_chips"), clutter_chips=m("clutter_chips"),
                            clutter_objects=m("clutter_objects"), chips_per_object=cc / uo if uo else None,
                            delivered=m("delivered"), reviewed=m("reviewed"), repeat_reviews=m("repeat_reviews"),
                            repeat_share=(sum(r["repeat_reviews"] for r in rr) / max(sum(r["reviewed_false"] for r in rr), 1)),
                            backlog=m("backlog"), busy_share=m("busy_share"), fd=m("fd"), fd_se=se("fd"),
                            fd_clutter_objects=m("fd_clutter_objects"), pos_T=m("pos_T"), pos_T_se=se("pos_T"),
                            found=m("found"), obj_rb=m("obj_rb"), lost=m("lost"))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--tmax", type=int, default=3 * 3600)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "validation", "clutter_table.json"))
    a = ap.parse_args()
    jobs = [(sp, 600000 + k, a.tmax) for sp in SHARES for k in range(a.seeds)]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows = pmap(job, jobs, procs=a.procs, ckpt=a.out + ".ckpt.jsonl")
    s = summarise(rows)
    json.dump(dict(rows=rows, summary=s), open(a.out, "w"), indent=1)
    for k, v in s.items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
