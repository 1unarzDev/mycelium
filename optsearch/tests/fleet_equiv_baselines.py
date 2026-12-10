"""Default-fleet equivalence for the communication-aware baselines (SYSTEM §13 I3; W15, 12-06). Extends W20's rule /
lawnmower mission set (tests/fleet_equiv_missions.py, same record via its run_mission) to Connected, Rendezvous and
ReturnRule at their hand-set default knobs. References (incl. the recorded planner actions, for W20's replay form) were
captured on the paper-world-v1 tag (a42b21d), with this file and fleet_equiv_missions.py copied into the tag tree:
    PYTHONPATH=. python optsearch/tests/fleet_equiv_baselines.py --out optsearch/tests/data/fleet_equiv_ref_baselines.pkl
"""
import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fleet_equiv_missions import FAR, SITES, _knobs, run_mission as _run_mission  # noqa: E402


def run_mission(m, record_plans=False):
    """the mission with its policy at the paper-world-v1 planner: tune_rule.AT (above-canopy transfer, added after the
    tag, LOG 12-06 23:1xZ) is held off, and fleet_equiv_missions.run_mission holds every post-tag fix flag at its
    paper-world-v1 value (optsearch.compat.paper_world_v1) for these missions (no "clutter" key), so the run is
    comparable with references captured on a42b21d (the fixes' own effects: their regression tests and attribution)."""
    T, _ = _knobs(m["pol"])
    at = getattr(T, "AT", False)
    T.AT = False
    try:
        return _run_mission(m, record_plans=record_plans)
    finally:
        T.AT = at


def _record(m):
    return run_mission(m, record_plans=True)

# paper-world-v1 missions: no "clutter" key, so fleet_equiv_missions._world pins World(clutter_share=0) (persistent
# clutter off = paper-world-v1 bit for bit); replay and planner-level runs both build their world there.
MISSIONS = []
_k = 0
for pol in ("connected", "rendezvous", "returnrule"):
    for team in ("N3R1", "N4R0"):
        for blank, base in ((True, FAR), (False, None)):
            MISSIONS.append(dict(name=f"{pol}_{team}_{'blank' if blank else 'real'}_{'far' if base else 'ipp'}",
                                 pol=pol, team=team, blank=blank, base=base, seed=772000 + _k,
                                 site=SITES[_k % len(SITES)]))
            _k += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(min(a.procs, 4)) as ex:
        recs = list(ex.map(_record, MISSIONS))
    out = {m["name"]: dict(mission=m, **r) for m, r in zip(MISSIONS, recs)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(out, f)
    for k, v in out.items():
        print(k, v["result"]["pos_T"], v["result"]["found"], v["result"]["lost"], v["n_events"])


if __name__ == "__main__":
    main()
