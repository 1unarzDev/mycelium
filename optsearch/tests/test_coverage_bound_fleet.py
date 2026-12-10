"""Coverage bound for heterogeneous fleets (optsearch/bound/coverage.py; SYSTEM §13 I4).

Claims tested:
1. single-class teams give exactly the values of the pre-fleet bound (reference numbers recorded 12-06 22:58Z with the
   committed code on three worlds: team, base, horizon, site differ);
2. grouping: drones with different cameras form separate classes, tethered craft (airframe F) contribute no search,
   a fixed-wing class (bands above only) gets no under-canopy rate;
3. a mixed team's bound is >= the bound of each of its classes alone and nondecreasing in t;
4. the mixed bound is >= the engine's POS(t) record of realised plans of a mixed-camera team (blank missions).
"""
import dataclasses
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "results", "scripts"))

from _pool import _site  # noqa: E402

from optsearch.bound import coverage as CB  # noqa: E402
from optsearch.sim import engine as E  # noqa: E402
from optsearch.world import detect as D  # noqa: E402

# (searchers, relays, seed, t_max, site, remote) -> bound at ts, rho_T.sum(), rho_E.sum()
REF = {
    (3, 1, 650000, 10800, "E1a_smokies", False): ([600, 1800, 3600, 10800, 10800],
                                                  [0.11205179238302533, 0.19030197342682376, 0.25521494918752735,
                                                   0.3356772817384409, 0.3356772817384409]),
    (4, 0, 650001, 10800, "E2b_olympic", True): ([600, 1800, 3600, 10800, 10800],
                                                 [0.07865946456776331, 0.14478870871075017, 0.20980416452318063,
                                                  0.29427349816094617, 0.29427349816094617]),
    (2, 0, 650002, 21600, "E5a_newriver", False): ([600, 1800, 3600, 10800, 21600],
                                                   [0.04919393635954161, 0.09092109035313949, 0.1335427718069968,
                                                    0.2008097251101965, 0.24443494420575923]),
}


def _world(team, seed=650000, t_max=2400, sid="E1a_smokies", remote=False):
    D.set_threshold(0.25)
    kw = {"ipp_offset": (1500.0, 0.0)} if remote else {}
    return E.World(_site(sid), team, seed=seed, t_max=t_max, blank=True, **kw)


@pytest.mark.parametrize("key", sorted(REF))
def test_single_class_identical_to_reference(key):
    ns, nr, seed, t_max, sid, remote = key
    team = [E.DroneSpec() for _ in range(ns)] + [E.DroneSpec(role="relay") for _ in range(nr)]
    b = CB.CoverageBound(_world(team, seed, t_max, sid, remote))
    assert len(b.cls) == 1 and b.N == ns + nr
    ts, ref = REF[key]
    assert [b.pos(float(t)) for t in ts] == ref


def test_grouping_tether_and_bands():
    team = [E.DroneSpec(cams=("rgb",)), E.DroneSpec(), E.DroneSpec(), E.DroneSpec(role="relay")]
    team[3].airframe = "F"                                       # tethered relay at the base: no search
    w = _world(team)
    cl = CB.team_classes(w)
    assert sorted((c["cams"], len(c["idx"])) for c in cl) == [(("rgb",), 1), (("rgb", "thermal"), 2)]
    b = CB.CoverageBound(w)
    assert b.N == 3 and b.K == 3 and "classes" in b.info          # ports: one per pack-flying airframe
    # fixed-wing class: above only
    states, cap, wu, wa = CB.weather_states(w)
    r = CB.CoverageBound._class_rates(w, w.af, ("rgb", "thermal"), np.asarray(w.vsafe[1.0], float), ("above",),
                                      states, wu, wa)
    assert r["rT_u"].max() == 0.0 and r["rT_a"].max() > 0.0


def test_mixed_bound_dominates_each_class_and_is_monotone():
    ts = [0, 600, 1800, 3600, 7200]
    mixed = CB.CoverageBound(_world([E.DroneSpec(cams=("rgb",))] * 2 + [E.DroneSpec()] * 2, t_max=7200)).curve(ts)
    only_rgb = CB.CoverageBound(_world([E.DroneSpec(cams=("rgb",))] * 2, t_max=7200)).curve(ts)
    only_both = CB.CoverageBound(_world([E.DroneSpec()] * 2, t_max=7200)).curve(ts)
    assert np.all(np.diff(mixed) >= -1e-12) and mixed[0] == 0.0
    assert np.all(mixed >= only_rgb - 1e-12) and np.all(mixed >= only_both - 1e-12)
    # two classes with identical parameters: valid (>= the one-class value) and not far from it
    team = [E.DroneSpec() for _ in range(4)]
    one = CB.CoverageBound(_world(team, t_max=7200)).curve(ts)
    w = _world(team, t_max=7200)
    twin = dataclasses.replace(w.af, width_m=w.af.width_m + 1e-9)   # a distinct airframe with the same bound inputs
    w.af_of = lambda i: w.af if i < 2 else twin
    two = CB.CoverageBound(w)
    assert len(two.cls) == 2
    c2 = two.curve(ts)
    assert np.all(c2 >= one - 1e-12) and np.all(c2 <= one + 0.05), (one, c2)


@pytest.mark.parametrize("seed,remote", [(650003, False), (650004, True)])
def test_mixed_bound_dominates_pos_on_blank_missions(seed, remote):
    from optsearch.plan import greedy as G, baselines as B
    t_max = 2400
    team = lambda: [E.DroneSpec(cams=("rgb",)), E.DroneSpec(cams=("thermal",)), E.DroneSpec()]
    b = CB.CoverageBound(_world(team(), seed, t_max, remote=remote))
    assert len(b.cls) == 3
    for mk in (lambda: G.GreedyRate(responder=True), lambda: B.Lawnmower("above"), lambda: B.Lawnmower("under")):
        w = _world(team(), seed, t_max, remote=remote)
        w.run(mk())
        for t, pos in w.pos_curve:
            assert pos <= b.pos(float(t)) + 1e-9, (t, pos, b.pos(float(t)))


@pytest.mark.parametrize("tm,remote", [("2A+2C", True), ("1E+3A", False), ("3A+1F", False), ("2C2+2D", True)])
def test_class_fleet_bound_dominates_pos(tm, remote):
    """real classes (W20's flight.CLASSES): rates per class, tether dropped, fixed wing above only."""
    from optsearch.eval import fleet as FL
    from optsearch.plan import greedy as G
    t_max, seed = 1800, 650005
    b = CB.CoverageBound(_world(FL.make_team(tm), seed, t_max, sid="E1b_shenandoah", remote=remote))
    assert b.N == sum(1 for sp in FL.make_team(tm) if sp.airframe not in ("F", "F100"))
    w = _world(FL.make_team(tm), seed, t_max, sid="E1b_shenandoah", remote=remote)
    w.run(G.GreedyRate(responder=True))
    for t, pos in w.pos_curve:
        assert pos <= b.pos(float(t)) + 1e-9, (tm, t, pos, b.pos(float(t)))
