"""Held-out-seed evaluation of tuned policies (redirect step 3: a regime with signal).

Runs each (family, parameter set) on the same evaluation seeds (900000.., never used for tuning), same mission
generator as tune_rule.py (6 dev forests in rotation, base at the IPP for even seeds and 1.5 km away for odd seeds,
conditions drawn per seed), and records the time of the confirmed find so P(found by t) curves can be drawn.
Parameter sets: 'default' (hand-set) and 'tuned' (results/tune/<pol>_best.json: final CMA mean), for every family
present; plus the rollout family run with the tuned rule's shared knobs as its base policy (--rollout).

  python results/scripts/eval_rule.py [--seeds 240] [--procs 180] [--pols rule,connected,...] [--rollout]
writes results/eval_rule.csv (one row per mission) and prints a summary with paired differences vs the tuned rule."""
import argparse, csv, json, math, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from _pool import pmap, _site                                       # noqa: E402
import tune_rule as T                                               # noqa: E402

SEED0 = 900000


def mission(a):
    pol, tag, prm, seed, tmax, ns = a
    from optsearch.sim import engine as E
    from optsearch.world import detect as D
    D.set_threshold(prm.get("thr", 0.25))
    sid = T.SITES[seed % len(T.SITES)]
    s = _site(sid)
    team = [E.DroneSpec() for _ in range(ns)] + [E.DroneSpec(role="relay")] * max(1, ns // 3)
    kw = {"ipp_offset": (1500.0, 0.0)} if (seed // len(T.SITES)) % 2 else {}
    w = E.World(s, team, seed=seed, t_max=tmax, **kw)
    if pol.startswith("rollout"):
        from optsearch.plan import rollout as RO
        shared = {k: v for k, v in prm.items() if k in T.SHARED and k != "thr"}
        P = RO.RolloutRelay(**shared) if pol == "rollout_relay" else RO.RolloutPlanner(**shared)
    else:
        P = T.make(pol, prm)
    r = w.run(P)
    c = r["cond"]
    return dict(pol=pol, tag=tag, seed=seed, site=sid, remote=(seed // len(T.SITES)) % 2, found=int(r["found"]), T=float(r["T"]),
                lost=int(r["lost"]), cost=float(r["cost"]), fa=int(r["dets_false"]), tod=c["tod"],
                th_under=c["th_under"], th_above=c["th_above"], u100=c["u100"], temp=c["temp"],
                thr=prm.get("thr", 0.25), n_search=ns, tmax=tmax,
                subj_r=round(math.hypot(w.subject.x - w.ipp[0], w.subject.y - w.ipp[1])))


def load_sets(pols, with_rollout):
    sets = []
    d = os.path.join(os.path.dirname(__file__), "..", "tune")
    for pol in pols:
        sp = T.space(pol)
        sets.append((pol, "default", T.defaults(sp)))
        f = os.path.join(d, f"{pol}_best.json")
        if os.path.exists(f):
            sets.append((pol, "tuned", json.load(open(f))["final_mean"]))
    if with_rollout:
        f = os.path.join(d, "rule_best.json")
        tuned = json.load(open(f))["final_mean"] if os.path.exists(f) else None
        for rp in ("rollout", "rollout_relay"):
            sets.append((rp, "default", T.defaults(T.space("rule"))))
            if tuned:
                sets.append((rp, "tuned", tuned))
    return sets


def summary(rows, tmax):
    key = lambda r: (r["pol"], r["tag"])
    groups = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    ref = groups.get(("rule", "tuned")) or groups.get(("rule", "default"))
    refc = {r["seed"]: r["cost"] for r in ref} if ref else {}
    print(f"{'policy':16} {'set':8} {'n':>4} {'found':>6} {'P(1h)':>6} {'cost min':>9} {'lost':>5} {'d cost vs rule (paired, 95%)':>30}")
    for k, x in sorted(groups.items()):
        n = len(x)
        f = np.mean([r["found"] for r in x]); f1 = np.mean([r["found"] and r["T"] <= 3600 for r in x])
        cm = np.mean([r["cost"] for r in x]) / 60
        dd = [r["cost"] - refc[r["seed"]] for r in x if r["seed"] in refc]
        ds = f"{np.mean(dd) / 60:+.1f} ± {1.96 * np.std(dd) / math.sqrt(len(dd)) / 60:.1f}" if dd and refc else ""
        print(f"{k[0]:16} {k[1]:8} {n:4d} {f:6.3f} {f1:6.3f} {cm:9.1f} {np.mean([r['lost'] for r in x]):5.2f} {ds:>30}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=240)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--pols", default="rule,connected,rendezvous,returnrule,mow_under,mow_above")
    ap.add_argument("--rollout", action="store_true")
    ap.add_argument("--tmax", type=int, default=3 * 3600)
    ap.add_argument("--searchers", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "eval_rule.csv"))
    a = ap.parse_args()
    sets = load_sets([p for p in a.pols.split(",") if p], a.rollout)
    seeds = [SEED0 + k for k in range(a.seeds)]
    jobs = [(pol, tag, prm, s, a.tmax, a.searchers) for pol, tag, prm in sets for s in seeds]
    rows = pmap(mission, jobs, procs=a.procs, ckpt=a.out.replace(".csv", ".ckpt.jsonl"))
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    summary(rows, a.tmax)
