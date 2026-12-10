"""Fixed mission set for the default-fleet equivalence test (tests/test_fleet_equivalence.py; W20, 12-06).

Each mission: (name, policy, team, blank, base offset, seed, site). 1800 s horizons, hand-set default knobs of
results/scripts/tune_rule.py (never the tuned files, which change). The record per mission is the full World.result
dict plus a digest of the event list, the POS(t) record and the final drone states, so any change in default-fleet
behaviour shows up.

Capture references (on the pre-fleet tree; see the regen note in test_fleet_equivalence.py):
    PYTHONPATH=. python optsearch/tests/fleet_equiv_missions.py --out optsearch/tests/data/fleet_equiv_ref.pkl --procs 8
"""
import argparse
import contextlib
import hashlib
import inspect
import os
import pickle
import sys

TMAX = 1800
SITES = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia"]
FAR = (1500.0, 0.0)

# rule and mow_above x 3+1 / 4+0 x blank / real x base at IPP / 1.5 km out; mow_under adds the under-canopy band
MISSIONS = []
_k = 0
for pol in ("rule", "mow_above", "mow_under"):
    for team in ("N3R1", "N4R0"):
        for blank in (True, False):
            for base in (None, FAR):
                if pol != "rule" and (blank, base) in ((True, FAR), (False, None)):
                    continue                              # mow: 2 of 4 base/blank combinations per team
                seed = 771000 + _k
                MISSIONS.append(dict(name=f"{pol}_{team}_{'blank' if blank else 'real'}_{'far' if base else 'ipp'}",
                                     pol=pol, team=team, blank=blank, base=base, seed=seed,
                                     site=SITES[_k % len(SITES)]))
                _k += 1
# a real-subject mission that ends in a confirmed find (true-detection, delivery and review path) and a perching anchor
MISSIONS.append(dict(name="rule_N3R1_real_ipp_found", pol="rule", team="N3R1", blank=False, base=None, seed=772006,
                     site="E1a_smokies"))
MISSIONS.append(dict(name="rule_N3R0A1_real_far", pol="rule", team="N3R0A1", blank=False, base=FAR, seed=771016,
                     site="E2b_olympic"))

# world v1.1 (persistent clutter, engine CLUTTER_*): a subset at clutter_share 0.8 (data/fleet_equiv_ref_v11.pkl).
# paper-world-v1 missions (no "clutter" key) run at clutter_share 0, which must equal paper-world-v1 bit for bit.
V11_SHARE = 0.8
MISSIONS_V11 = [dict(m, name=m["name"] + "_v11", clutter=V11_SHARE) for m in MISSIONS
                if m["name"] in ("rule_N3R1_blank_ipp", "rule_N3R1_real_far", "rule_N4R0_real_ipp",
                                 "mow_above_N3R1_blank_ipp", "mow_above_N4R0_real_far", "mow_under_N3R1_real_far",
                                 "rule_N3R1_real_ipp_found", "rule_N3R0A1_real_far")]


def _knobs(pol):
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "scripts")
    if here not in sys.path:
        sys.path.insert(0, here)
    import tune_rule as T
    return T, T.defaults(T.space(pol))


def _digest(obj):
    return hashlib.sha256(repr(obj).encode()).hexdigest()


def _world(m):
    from optsearch.sim import engine as E
    from optsearch.world import detect as D
    T, prm = _knobs(m["pol"])
    D.set_threshold(prm.get("thr", 0.25)); D.FA_SCALE = 1.0
    ns, rest = m["team"][1:].split("R")
    nr, na = (int(x) for x in (rest.split("A") if "A" in rest else (rest, 0)))
    team = ([E.DroneSpec() for _ in range(int(ns))] + [E.DroneSpec(role="relay") for _ in range(nr)]
            + [E.DroneSpec(role="relay", perch=True) for _ in range(na)])
    kw = {"ipp_offset": m["base"]} if m["base"] else {}
    if "clutter_share" in inspect.signature(E.World.__init__).parameters:   # absent on the paper-world-v1 tree
        kw["clutter_share"] = m.get("clutter", 0.0)
    return E.World(m["site"], team, seed=m["seed"], t_max=TMAX, blank=m["blank"], **kw), T, prm


def _record(w):
    drones = [(d.i, d.alive, d.band, round(d.x, 9), round(d.y, 9), repr(d.energy), d.lost_cause) for d in w.drones]
    return dict(result=w.result(), events=_digest(w.events), n_events=len(w.events), pos=_digest(w.pos_curve),
                drones=drones, t=w.t)


class _Recorder:
    """wraps a policy and records everything it does to the world from reset / decide, so the world can be replayed
    without planner code: set_plan calls (plan copies), direct `d.plan = None` clears (net, in call order per drone),
    and the review priority hook (w.review.score) as a tape of returned scores. Engine-internal calls (failsafe,
    weather recall) are not recorded: replay re-creates them."""
    def __init__(self, pol):
        self.pol, self.log, self.scores = pol, [], []
        self._on, self._snap, self._w = False, None, None

    def _wrap(self, w):
        if self._w is w:
            return
        self._w = w
        orig = w.set_plan
        import copy

        def sp(i, plan, _o=orig):
            if self._on:
                i = int(i)
                if w.drones[i].plan is None and self._snap[i] is not None:
                    self.log.append((w.t, i, None))
                self.log.append((w.t, i, copy.deepcopy(plan)))
            r = _o(i, plan)
            if self._on:
                self._snap[i] = w.drones[i].plan
            return r
        w.set_plan = sp

    def _hook_score(self, w):
        sc = w.review.score
        if sc is not None and not getattr(sc, "_taped", False):
            def taped(pkt, _f=sc):
                v = float(_f(pkt))
                self.scores.append(v)
                return v
            taped._taped = True
            w.review.score = taped

    def _call(self, w, fn):
        self._snap = [d.plan for d in w.drones]
        self._on = True
        try:
            fn(w)
        finally:
            self._on = False
        for i, d in enumerate(w.drones):
            if d.plan is None and self._snap[i] is not None:
                self.log.append((w.t, i, None))
        self._hook_score(w)

    def reset(self, w):
        self._wrap(w)
        self._call(w, self.pol.reset)

    def decide(self, w):
        self._call(w, self.pol.decide)


class _Replay:
    """replays the recorded actions at their times (world-only equivalence: immune to planner changes)."""
    def __init__(self, log, scores):
        self.log, self.k, self.scores, self.j = list(log), 0, list(scores), 0

    def _score(self, pkt):
        if self.j >= len(self.scores):                     # more chips than recorded: the world diverged (the
            self.j += 1                                    # result comparison then reports it)
            return 0.0
        v = self.scores[self.j]
        self.j += 1
        return v

    def reset(self, w):
        if self.scores:
            w.review.score = self._score
        self._apply(w)

    def decide(self, w):
        self._apply(w)

    def _apply(self, w):
        import copy
        while self.k < len(self.log) and self.log[self.k][0] <= w.t:
            t, i, plan = self.log[self.k]
            assert t == w.t, f"replay out of step: action for t={t} at t={w.t}"
            if plan is None:
                w.drones[i].plan = None
            else:
                w.set_plan(i, copy.deepcopy(plan))
            self.k += 1


# engine switches for fixes made after paper-world-v1 (W23 F1 / F6b): off for the paper-world-v1 missions (no "clutter"
# key), so that set still replays the frozen world bit for bit; the v1.1 missions run the defaults (all on)
V1_SWITCHES = ("AIRTIME_SHARED", "TRANSIT_ONCE", "WX_HOLD_GUARD", "NEG_ENERGY_CLAMP")


@contextlib.contextmanager
def _switches(m):
    """paper-world-v1 missions (no "clutter" key): every post-tag fix flag at its paper-world-v1 value
    (optsearch.compat.paper_world_v1: engine, planner, responder); v1.1 missions: the engine fixes on (V1_SWITCHES),
    everything else at the module defaults (every fix on)."""
    from optsearch import compat
    from optsearch.sim import engine as E
    if "clutter" not in m:
        prev = compat.paper_world_v1()
    else:
        prev = [(E, k, getattr(E, k)) for k in V1_SWITCHES if hasattr(E, k)]
        for _, k, _ in prev:
            setattr(E, k, True)
    try:
        yield
    finally:
        compat.restore(prev)


def run_mission(m, record_plans=False):
    """the mission with its policy (planner + world)."""
    with _switches(m):
        w, T, prm = _world(m)
        pol = T.make(m["pol"], prm)
        if record_plans:
            pol = _Recorder(pol)
        w.run(pol)
        out = _record(w)
    if record_plans:
        out["plans"], out["scores"] = pol.log, pol.scores
    return out


def replay_mission(args):
    """the mission's world driven by the recorded plans only (no planner code)."""
    m, plans, scores = args
    with _switches(m):
        w, _, _ = _world(m)
        w.run(_Replay(plans, scores))
        return _record(w)


def tables_digest(m):
    """planner-facing default-class values of the mission's world at t = 0 (SenseModel tables, v_safe, pack)."""
    import numpy as np
    from optsearch.plan import model as M
    w, _, _ = _world(m)
    sm = M.SenseModel(w)
    from optsearch.world import flight as F
    vs = np.linspace(0.0, 12.0, 25)
    return _digest((np.asarray(sm.W_under).tobytes(), np.asarray(sm.W_above).tobytes(), w.vsafe[1.0].tobytes(),
                    w.vsafe[0.0].tobytes(), repr(w.pack_j), np.asarray(F.power_w(vs, w.af)).tobytes(),
                    repr(F.usable_j(w.af)), repr(F.climb_j(10.0, w.af)), repr(F.latency(w.nav, 1.0)),
                    repr(F.stop_delay(w.af, w.nav, 0.0)), repr(w.af.v_max)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--set", default="v1", choices=("v1", "v11"))
    a = ap.parse_args()
    ms = MISSIONS if a.set == "v1" else MISSIONS_V11
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    with ProcessPoolExecutor(min(a.procs, 8)) as ex:
        recs = list(ex.map(partial(run_mission, record_plans=True), ms))
        tabs = list(ex.map(tables_digest, ms))
    out = {m["name"]: dict(mission=m, tables=tb, **r) for m, r, tb in zip(ms, recs, tabs)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(out, f)
    for k, v in out.items():
        print(k, v["result"]["pos_T"], v["result"]["found"], v["result"]["lost"], v["n_events"])


if __name__ == "__main__":
    main()
