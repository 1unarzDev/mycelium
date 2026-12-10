"""System claims, part 4: truth-simulator invariants (SYSTEM.md §3) on short missions with 2-4 drones: energy, delivery
only through connected components, the comm diagnostics, no policy reads truth (dynamic check), determinism, and the
paired-oracle diagnostics run. Run: PYTHONPATH=. pytest -q optsearch/tests/test_system_claims_engine.py"""
import math
import sys

import numpy as np
import pytest

import _system_claims_util as U
from optsearch.plan import baselines as B, comms_baselines as CB, greedy as G, rollout as RO
from optsearch.sim import engine as E


# ======================================================================================================================
# energy
# ======================================================================================================================
@pytest.mark.parametrize("pol_name,seed", [("greedy", 31), ("greedy", 32), ("mow_under", 33), ("rollout", 34)])
def test_energy_positive_while_airborne_and_no_battery_loss(pol_name, seed):
    """every drone starts the mission on a 30 % pack: no alive airborne drone ever has energy <= 0, and the RTB guard
    (plan/common.return_energy, margin 1.3) brings every drone home before its battery runs out."""
    pol = {"greedy": lambda: G.GreedyRate(responder=True), "mow_under": lambda: B.Lawnmower("under"),
           "rollout": lambda: RO.RolloutPlanner()}[pol_name]()
    w = U.world(("s", "s", "r"), seed=seed, t_max=1500)
    for d in w.drones:
        d.energy = 0.3 * w.pack_j
    bad = []

    def chk(w):
        for d in w.drones:
            if d.alive and d.band in ("under", "above") and d.energy <= 0:
                bad.append((w.t, d.i, d.energy))
    U.run_checked(w, pol, chk)
    assert not bad, f"alive airborne drones with energy <= 0: {bad[:5]}"
    assert not [d.i for d in w.drones if d.lost_cause == "battery"], "a drone ran out of battery"
    assert any(e[1] == "plan" and e[3] in ("rtb", "failsafe") for e in w.events), "no return was exercised"


# ======================================================================================================================
# delivery through the comms graph
# ======================================================================================================================
def _deliveries_this_step(w):
    return [e for e in w.events[-60:] if e[1] == "deliver" and e[0] == w.t - 1]


def test_real_comm_delivers_only_through_a_component_with_the_base():
    """every packet delivered to the base was delivered while its holder was connected to the base (own BFS on the
    link graph of that step)."""
    w = U.world(("s", "s", "r"), seed=35, t_max=900)
    bad, n = [], [0]

    def chk(w):
        for e in _deliveries_this_step(w):
            n[0] += 1
            if not U.reach_base(w.adj, e[2], w.N)[0]:
                bad.append(e)
    U.run_checked(w, G.GreedyRate(responder=True), chk)
    assert n[0] > 0, "no deliveries to test"
    assert not bad, f"deliveries without a path to the base: {bad[:5]}"


def test_comm_none_delivers_only_on_the_ground_at_the_base():
    """World(comm='none'): nothing reaches the base except from a drone on the ground at the base clearing; the base's
    look log does not grow while every drone is airborne."""
    w = U.world(("s", "s"), seed=36, t_max=1500, comm="none")
    for d in w.drones:
        d.energy = 0.3 * w.pack_j                                 # force returns inside the mission
    bad, n, prev = [], [0], {"m": w.know[w.N].m.copy()}

    def chk(w):
        for e in _deliveries_this_step(w):
            n[0] += 1
            d = w.drones[e[2]]
            if not (d.band == "ground" and math.hypot(d.x, d.y) < 30):
                bad.append(("deliver", e, d.band))
        m = w.know[w.N].m
        if not np.array_equal(m, prev["m"]):
            grounded = [d.i for d in w.drones if d.band == "ground" and math.hypot(d.x, d.y) < 30]
            if not grounded:
                bad.append(("looklog", w.t))
            prev["m"] = m.copy()
    U.run_checked(w, G.GreedyRate(responder=True), chk)
    assert n[0] > 0, "no deliveries to test (no drone returned with a held detection)"
    assert not bad, bad[:5]


def test_comm_perfect_delivers_within_one_link_step():
    """World(comm='perfect'): after every link update no airborne, non-transiting drone still holds a detection
    (latency <= DT_LINK), and the base hears every airborne drone."""
    w = U.world(("s", "s", "r"), seed=37, t_max=900, comm="perfect")
    bad, n = [], [0]

    def chk(w):
        if (w.t - 1) % E.DT_LINK:
            return
        for d in w.drones:
            if d.alive and d.band in ("under", "above") and d.transit_s <= 0:
                if d.held:
                    bad.append((w.t - 1, d.i, len(d.held)))
                if w.know[w.N].last_contact[d.i] != w.t - 1:
                    bad.append((w.t - 1, d.i, "no contact"))
        n[0] += len([e for e in w.events[-60:] if e[1] == "deliver" and e[0] == w.t - 1])
    U.run_checked(w, G.GreedyRate(responder=True), chk)
    assert n[0] > 0
    assert not bad, bad[:5]


# ======================================================================================================================
# no policy reads truth (dynamic: trap truth attributes when the reader's frame is in plan/ or belief/)
# ======================================================================================================================
TRUTH_WORLD = {"subject", "kappa_true", "conceal", "_conceal", "fade_bad", "shadow", "inject", "adj", "gput", "rng",
               "events", "stats", "t_found", "false_dispatch", "pl_cache"}
TRUTH_DRONE = {"x", "y", "err", "bias", "bias_left", "lost_cause", "trk", "seen_view", "view_age"}
POLICY_MODS = ("optsearch.plan", "optsearch.belief.grid", "optsearch.belief.team")


class _TrapPkt(dict):
    log = None

    def __getitem__(self, k):
        if k == "true":
            _note(sys._getframe(1), "pkt['true']")
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        if k == "true":
            _note(sys._getframe(1), "pkt.get('true')")
        return dict.get(self, k, default)


def _note(frame, what):
    mod = frame.f_globals.get("__name__", "")
    if mod.startswith(POLICY_MODS):
        _TrapPkt.log.add((mod, frame.f_lineno, what))


def _run_trapped(pol, seed, t_max=400, team=("s", "s", "r"), **kw):
    log = set()
    _TrapPkt.log = log
    w = U.world(team, seed=seed, t_max=t_max, **kw)
    real_detect = E.World._detect
    ga_w, ga_d = E.World.__getattribute__, E.Drone.__getattribute__

    def detect(self, d, x, y, true, p, cam="rgb", **kw):       # **kw: engine extras (rng= for clutter, W20)
        real_detect(self, d, x, y, true, p, cam, **kw)
        t = _TrapPkt(d.held[-1])
        d.held[-1] = t
        self.know[d.i].dets[t["id"]] = t

    def gw(self, name):
        if name in TRUTH_WORLD:
            _note(sys._getframe(1), f"world.{name}")
        return ga_w(self, name)

    def gd(self, name):
        if name in TRUTH_DRONE:
            _note(sys._getframe(1), f"drone.{name}")
        return ga_d(self, name)
    mp = pytest.MonkeyPatch()
    mp.setattr(E.World, "_detect", detect)
    mp.setattr(E.World, "__getattribute__", gw)
    mp.setattr(E.Drone, "__getattribute__", gd)
    try:
        r = w.run(pol)
    finally:
        mp.undo()
    return log, w, r


POLICIES = {
    "greedy": lambda: G.GreedyRate(responder=True),
    "rollout": lambda: RO.RolloutPlanner(),
    "rollout_relay": lambda: RO.RolloutRelay(),
    "rollout_full": lambda: RO.RolloutPlanner(**RO.VARIANTS["ro_xcer"]),
    "rule_above": lambda: RO.RuleAbove(),
    "connected": lambda: CB.Connected(),
    "rendezvous": lambda: CB.Rendezvous(T=300.0),
    "return_rule": lambda: CB.ReturnRule(),
    "lawnmower": lambda: B.Lawnmower("under"),
}


@pytest.mark.parametrize("name", list(POLICIES))
def test_policy_never_reads_truth(name):
    """extends test_uc_world's static AST check: while a real mission runs, no code in plan/ or belief/grid|team reads a
    truth attribute of the world or a drone (subject, link state, true position / drift, tracker state, events, stats)
    or a packet's truth flag. Engine helpers called by a policy run in the engine's frame and are not flagged here."""
    log, w, r = _run_trapped(POLICIES[name](), seed=38, ipp_offset=(1500.0, 0.0))
    assert w.stats["dets_false"] + w.stats["dets_true"] > 0, "no detections: the packet-flag trap was not exercised"
    assert not log, f"{name} read truth: {sorted(log)[:8]}"


_SELFTEST = """
class Peek:
    def reset(self, w):
        pass

    def decide(self, w):
        d = w.drones[0]
        _ = w.subject, d.x, d.err
        for p in w.know[0].dets.values():
            _ = p["true"]
        if d.plan is None:
            w.set_plan(0, E.Plan([(300.0, 0.0), (-300.0, 0.0)] * 5, band="above", speed=8.0))
"""


def test_truth_trap_catches_a_planted_read():
    """self-test of the dynamic trap: a policy whose code lives in a plan/ module and reads truth is flagged."""
    g = {"__name__": "optsearch.plan._trap_selftest", "E": E}
    exec(compile(_SELFTEST, "optsearch/plan/_trap_selftest.py", "exec"), g)
    log, w, r = _run_trapped(g["Peek"](), seed=38, t_max=300, team=("s",))
    what = {x[2] for x in log}
    assert {"world.subject", "drone.x", "drone.err"} <= what, what
    if w.stats["dets_false"] + w.stats["dets_true"] > 0:
        assert "pkt['true']" in what, what


def test_engine_helpers_called_by_policies_use_believed_position():
    seen = []
    real = E.World.transit_cost

    def tc(self, d, new_band):
        mod = sys._getframe(1).f_globals.get("__name__", "")
        if mod.startswith(POLICY_MODS):
            seen.append(mod)
        return real(self, d, new_band)
    mp = pytest.MonkeyPatch()
    mp.setattr(E.World, "transit_cost", tc)
    try:
        w = U.world(("s", "s", "r"), seed=1, t_max=600)
        r = w.run(G.GreedyRate(responder=True))
    finally:
        mp.undo()
    if r["dist_under"] <= 0:
        pytest.fail("precondition: no under-canopy flight, the helper was never needed")
    assert not seen, f"policy modules called the truth-position helper World.transit_cost: {sorted(set(seen))}"


def test_policy_transit_cost_is_engine_rule_at_believed_position():
    """plan/common.transit_cost is World.transit_cost's rule evaluated at the believed position: equal with no drift,
    and with drift it follows the believed cell, not the true one."""
    from optsearch.plan import common as C
    w = U.world(("s",), seed=3, t_max=600)
    d = w.drones[0]
    for x, y, band in ((300.0, 200.0, "under"), (-500.0, 800.0, "under"), (100.0, 100.0, "above"), (900.0, -700.0, "under")):
        d.x, d.y, d.band = x, y, band
        d.agl = w.agl_for(band, x, y)
        d.err[:] = 0.0
        for nb in ("above", "under"):
            assert np.allclose(C.transit_cost(w, d, nb), w.transit_cost(d, nb))
        d.err[:] = (60.0, -40.0)
        bx, by = d.believed
        d.x, d.y = bx, by
        ref = w.transit_cost(d, "above")
        d.x, d.y = x, y
        assert np.allclose(C.transit_cost(w, d, "above"), ref)


# ======================================================================================================================
# determinism and the paired-oracle diagnostics
# ======================================================================================================================
@pytest.mark.parametrize("name", ["greedy", "rollout", "connected"])
def test_same_seed_same_result(name):
    rs = []
    for _ in range(2):
        w = U.world(("s", "s", "r"), seed=40, t_max=600)
        r = w.run(POLICIES[name]())
        rs.append((r, [e for e in w.events if e[1] != "plan"]))
    assert rs[0][0] == rs[1][0]
    assert rs[0][1] == rs[1][1]


@pytest.mark.parametrize("cell", ["N2R1:real:1", "N2R1:perfect:1", "N2R1:none:1", "N2R1:real:0"])
def test_paired_oracle_diagnostics_run(cell):
    """results/scripts/diag_value.py brackets (comm oracle, detector-specificity oracle): ordering is statistical, so
    only check that each cell runs and reports; the detector module's global state is restored afterwards."""
    import diag_value as DV
    with U.DetectorState():
        r = DV.mission((cell, 700001, 300))
    assert r["cell"] == cell and r["T"] <= 300 and r["found"] in (0, 1)
    if cell.endswith(":0"):
        assert r["dets_false"] == 0
