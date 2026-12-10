"""Engine fixes from the adversary review (W23, 12-07), one regression test per item.

F1  weather hold let set_plan through at the minute (decide() ran while swap_until == t) and every re-issued plan
    charged the whole band-transit energy again: weather_recall seed 800007 rule_x, drone 3 at -1.1 MJ, lost at 9323.
    Fixed: no launch while weather-held (Drone.wx_hold); a re-plan to the same pending band keeps the transit (no second
    charge); a new target refunds the unflown share; a ground drone below empty is clamped and counted (w.neg_energy).
F6a hazard_per_m read H2_PER_M / K_SPEED as default arguments (module sweeps were no-ops); now at call time.
F6b chip delivery gave every drone the full bottleneck goodput; now one channel per base component, airtime shared
    max-min fair, each byte charged on every hop of its path."""
import math
import os
import sys

import pytest

from optsearch.sim import engine as E
from optsearch.world import flight as F

SITE = "E1a_smokies"
HERE = os.path.dirname(os.path.abspath(__file__))


def _w(n=3, **kw):
    return E.World(SITE, [E.DroneSpec() for _ in range(n)], seed=21, t_max=3600, blank=True, **kw)


# ---- F1 ---------------------------------------------------------------------------------------------------------------
def test_weather_hold_blocks_launch_without_charging():
    w = _w(1)
    d = w.drones[0]
    e0 = d.energy
    d.wx_hold = True
    for _ in range(20):                                        # a planner re-issuing every decision during the hold
        w.set_plan(0, E.Plan([(100.0, 0.0)], band="above", speed=8.0))
    assert d.energy == e0 and d.plan is None and d.transit_s == 0
    d.wx_hold = False
    w.set_plan(0, E.Plan([(100.0, 0.0)], band="above", speed=8.0))
    assert d.plan is not None and d.transit_s > 0 and e0 - d.energy > 0


def test_replan_during_transit_charges_once_and_refunds_on_new_target():
    w = _w(1)
    d = w.drones[0]
    w.set_plan(0, E.Plan([(100.0, 0.0)], band="above", speed=8.0))
    e1, tr1 = d.energy, d.transit_s
    charged = d.tr_e
    assert charged > 0 and tr1 > 0
    w.t += 1; d.transit_s -= 1.0                               # one second of the climb flown
    for _ in range(5):                                         # same target again: no second charge, progress kept
        w.set_plan(0, E.Plan([(200.0, 0.0)], band="above", speed=8.0))
    assert d.energy == e1 and d.transit_s == tr1 - 1.0
    left = d.transit_s / d.tr_t
    w.set_plan(0, E.Plan([(50.0, 0.0)], band="under", speed=2.0))   # new target: refund the unflown share
    e_new = d.tr_e
    assert d.energy == pytest.approx(e1 + charged * left - e_new)


def test_ground_energy_never_silently_negative():
    w = _w(1)
    d = w.drones[0]
    d.band, d.plan, d.energy = "ground", E.Plan([(0.0, 0.0)], band="above"), -5.0
    d.swap_until = 0.0
    d.transit_s = 5.0
    w.step()
    assert d.energy >= 0.0 and w.neg_energy == 1 and any(e[1] == "neg_energy" for e in w.events)


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("OPTSEARCH_SLOW"), reason="slow: set OPTSEARCH_SLOW=1")
def test_w23_weather_recall_repro_drone_survives():
    sys.path.insert(0, os.path.join(HERE, "..", "..", "results", "scripts"))
    from optsearch.eval import stress as ST
    import stress_suite as SS
    make, _ = SS.policy_factory("rule_x")
    scn = ST.SCENARIOS["weather_recall"]
    with ST.scenario_env(scn):
        w = ST.build_world(scn, 800007)
        p = make(); p.reset(w)
        d = w.drones[3]
        e_min = d.energy
        while not w.done and w.t < 9400:
            if w.t % 10 == 0:
                p.decide(w)
            w.step()
            e_min = min(e_min, d.energy)
    assert d.alive and e_min >= 0 and w.neg_energy == 0


# ---- F6a --------------------------------------------------------------------------------------------------------------
def test_hazard_reads_module_constants_at_call_time(monkeypatch):
    h0 = float(F.hazard_per_m(2.0, F.V_SAFE_REF))
    monkeypatch.setattr(F, "H2_PER_M", 2 * F.H2_PER_M)
    assert float(F.hazard_per_m(2.0, F.V_SAFE_REF)) == pytest.approx(2 * h0)
    monkeypatch.setattr(F, "K_SPEED", 6.0)
    assert float(F.hazard_per_m(4.0, F.V_SAFE_REF)) == pytest.approx(F.H2_PER_M * 2.0 ** 6)   # h2 (v / 2)^k, h2 doubled


# ---- F6b --------------------------------------------------------------------------------------------------------------
def _star(w, g_hop=5000.0, g_relay=5000.0, held=10):
    """drones 0..n-2 -> relay n-1 -> base, every hop at the given goodput (bit/s)."""
    N = w.N
    w.adj[:] = False; w.gput[:] = 0.0
    r = N - 1
    for k in range(N - 1):
        w.adj[k, r] = w.adj[r, k] = True; w.gput[k, r] = w.gput[r, k] = g_hop
        w.drones[k].held = [dict(id=100 * k + j, bytes=E.B_DET, sent=0.0, true=False, t=0.0) for j in range(held)]
    w.adj[r, N] = w.adj[N, r] = True; w.gput[r, N] = w.gput[N, r] = g_relay
    return list(range(N + 1))


def test_shared_relay_hop_divides_airtime():
    w = _w(4)
    members = _star(w)
    b = w._airtime_budgets(members)
    lone = 5000.0 / 8.0 * E.DT_LINK / 2                       # alone over two equal hops: half the hop rate
    assert set(b) == {0, 1, 2}
    for k in range(3):
        assert b[k] == pytest.approx(lone / 3)                 # three senders share the channel
    air = sum(b[k] * (8.0 / 5000.0) * 2 for k in b)
    assert air == pytest.approx(E.DT_LINK)


def test_lone_single_hop_sender_keeps_bottleneck_budget():
    w = _w(2)
    N = w.N
    w.adj[:] = False; w.gput[:] = 0.0
    w.adj[0, N] = w.adj[N, 0] = True; w.gput[0, N] = w.gput[N, 0] = 12345.0
    w.drones[0].held = [dict(id=1, bytes=E.B_DET, sent=0.0, true=False, t=0.0)] * 50
    assert w._airtime_budgets(list(range(N + 1))) == {0: 12345.0 / 8.0 * E.DT_LINK}


def test_uncontended_senders_deliver_everything():
    w = _w(4)
    members = _star(w, g_hop=1e6, g_relay=1e6, held=2)         # HaLow-class rates, 2 chips each: fits in one slot
    b = w._airtime_budgets(members)
    assert all(math.isinf(b[k]) for k in range(3))
