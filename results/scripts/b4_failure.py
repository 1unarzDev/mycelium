"""B4: silent mid-flight failure of one searcher. Team 3 searchers + 1 relay under RolloutRelay; one searcher is
lost silently at a random time in [900, 3600] s. Arms differ only in how nodes decide a silent teammate is gone:
  filter      Bayesian status filter (belief/team.py), threshold 0.5
  timeout:S   silence > S seconds (S tuned over 120/300/600/1200, best reported)
  never       a silent teammate is assumed alive (its claims stand)
  oracle      truth (eval-only upper bound; lives here, not in plan/)
Also logs the base's P(failed) for every silent searcher every 60 s with the truth, for calibration (Brier).
Writes results/b4_failure.csv and results/b4_calib.csv."""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from _pool import pmap, _site

ARMS = ["filter", "timeout:120", "timeout:300", "timeout:600", "timeout:1200", "never", "oracle"]


def job(a):
    sid, seed, arm = a
    from optsearch.sim import engine as E
    from optsearch.plan import rollout as RO
    s = _site(sid)
    rng = np.random.default_rng(90_000 + seed)
    t_fail, who = int(rng.integers(900, 3600)), int(rng.integers(0, 3))
    team = [E.DroneSpec(), E.DroneSpec(), E.DroneSpec(), E.DroneSpec(role="relay")]
    w = E.World(s, team, seed=2000 + seed, t_max=3 * 3600, inject={t_fail: who})
    P = RO.RolloutRelay()
    if arm == "oracle":
        P.gone = lambda w_, i, j: not w_.drones[j].alive
    else:
        P.status = arm
    calib = []
    dec = P.decide

    def decide(w_):
        dec(w_)
        if arm == "filter" and w_.t % 60 == 0:
            kn = w_.know[w_.N]
            for j in range(3):
                if kn.last_contact[j] >= 0 and w_.t - kn.last_contact[j] > 4:
                    calib.append(dict(site=sid, seed=seed, t=w_.t, j=j, silence=w_.t - kn.last_contact[j],
                                      p=round(P.TS.p_failed(w_.N, j), 4), failed=int(not w_.drones[j].alive)))
    P.decide = decide
    r = w.run(P)
    lost_at = next((e[0] for e in w.events if e[1] == "lost" and e[2] == who), None)
    row = dict(site=sid, seed=seed, arm=arm, t_fail=t_fail, who=who, lost_at=lost_at, found=int(r["found"]),
               T=r["T"], lost=r["lost"], cost=r["cost"], false_dispatch=r["false_dispatch"])
    return row, calib


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    sites = sys.argv[2].split(",") if len(sys.argv) > 2 else ["E1a_smokies"]
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    ck = os.path.join(os.path.dirname(__file__), "..", "b4_failure.ckpt.jsonl")
    out = pmap(job, [(sid, sd, a) for sid in sites for sd in range(n) for a in ARMS], procs=procs, ckpt=ck)
    rows = [o[0] for o in out]; cal = [c for o in out for c in o[1]]
    od = os.path.join(os.path.dirname(__file__), "..")
    for name, rr in (("b4_failure.csv", rows), ("b4_calib.csv", cal)):
        if rr:
            with open(os.path.join(od, name), "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rr[0])); wr.writeheader(); wr.writerows(rr)
    print("wrote", len(rows), "rows,", len(cal), "calibration samples")
