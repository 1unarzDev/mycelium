"""Coverage-efficiency metrics (optsearch/eval/coverage_metrics.py; SYSTEM §13 I6). Evaluation only.

Claims tested:
1. two drones flying the same line: the second pass's duplicate share = POD of the first (~1 for a strong pass), all of
   it attributed to the other drone; the first pass has none;
2. disjoint lines: duplicate share 0;
3. the same drone re-flying after T_PASS: duplicate attributed to itself; re-credits inside T_PASS are one pass (no
   duplicate);
4. missed mass = reachable prior mass left below POD 0.1 (unvisited or lightly visited); unreachable mass excluded;
5. on an engine mission the effective gains sum to the engine's POS record exactly, the metrics are a pure read
   (POS record unchanged by computing them) and shares are consistent.
"""
import math
import os
import sys

import numpy as np
import pytest

from optsearch.eval import coverage_metrics as CM
from optsearch.world import detect as D

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "results", "scripts"))


def _chunks(spec, n_drones):
    """spec: list of (drone, t, cells, credit) -> engine-style chunks."""
    ch = [[] for _ in range(n_drones)]
    for k, t, cells, val in spec:
        ch[k].append((np.array(cells, np.int64), np.full(len(cells), float(val)), float(t)))
    return ch


def _run(spec, n_drones=2, prior=None, masks=None, classes=None):
    prior = np.full(10, 0.1) if prior is None else prior
    t, d, c, v = CM.entries_from_chunks(_chunks(spec, n_drones))
    return CM.compute(t, d, c, v, prior, n_drones, classes=classes, reach_masks=masks)


def test_same_line_second_pass_is_duplicate():
    line = [0, 1, 2, 3, 4]
    r = _run([(0, 10, line, -5.0), (1, 200, line, -5.0)])
    q = 1 - math.exp(-5.0)
    d0, d1 = r["per_drone"]
    assert d0["dup_share"] == pytest.approx(0.0, abs=1e-12)
    assert d1["dup_share"] == pytest.approx(q, rel=1e-9)            # = POD of the first pass, ~0.993
    assert d1["dup_share"] > 0.99
    assert d1["dup_other"] == pytest.approx(q, rel=1e-9) and d1["dup_self"] == pytest.approx(0.0, abs=1e-12)
    assert r["dup_share"] == pytest.approx(q / 2, rel=1e-9)          # half the nominal gain was wasted
    assert r["pos"] == pytest.approx(0.5 * (1 - math.exp(-10.0)), rel=1e-12)
    assert r["dup_self"] + r["dup_other"] == pytest.approx(r["dup_share"], abs=1e-12)


def test_disjoint_lines_no_duplicate():
    r = _run([(0, 10, [0, 1, 2], -2.0), (1, 10, [5, 6, 7], -2.0), (0, 300, [3, 4], -1.0)])
    assert r["dup_share"] == pytest.approx(0.0, abs=1e-12)
    assert all(abs(x["dup_share"]) < 1e-12 for x in r["per_drone"])
    assert r["pos"] == pytest.approx(r["nominal"], rel=1e-12)


def test_same_drone_refly_and_pass_merging():
    # re-credit inside T_PASS: one pass (credit -1 then -0.5 refinement) -> no duplicate
    r = _run([(0, 10, [0], -1.0), (0, 10 + D.T_PASS - 2, [0], -0.5)], n_drones=1)
    assert r["n_passes"] == 1 and r["dup_share"] == pytest.approx(0.0, abs=1e-12)
    # second pass after T_PASS by the same drone: duplicate attributed to itself
    r = _run([(0, 10, [0], -1.0), (0, 10 + D.T_PASS + 50, [0], -1.0)], n_drones=1)
    assert r["n_passes"] == 2
    q = 1 - math.exp(-1.0)
    assert r["dup_share"] == pytest.approx(q / 2, rel=1e-9)
    assert r["dup_self"] == pytest.approx(q / 2, rel=1e-9) and r["dup_other"] == pytest.approx(0.0, abs=1e-12)
    # mixed: self and other both searched before -> loss split in proportion to the log credit
    r = _run([(0, 10, [0], -1.0), (1, 20, [0], -3.0), (0, 100, [0], -2.0)], n_drones=2)
    last = r["per_drone"][0]
    assert last["dup_self"] > 0 and last["dup_other"] > 0
    assert last["dup_other"] / last["dup_self"] == pytest.approx(3.0, rel=1e-9)


def test_missed_mass_is_unvisited_reachable_mass():
    masks = {"A": np.arange(10) < 8}                                 # cells 8, 9 out of reach
    spec = [(0, 10, [0, 1, 2, 3], -5.0),                             # well searched
            (0, 20, [4], -0.05),                                     # POD 0.049 < 0.1: still missed
            (1, 30, [9], -5.0)]                                      # searched but outside reach: not counted
    r = _run(spec, masks=masks)
    assert r["reach_mass"] == pytest.approx(0.8)
    assert r["missed_mass"] == pytest.approx(0.4)                    # cells 4, 5, 6, 7
    assert r["missed_share"] == pytest.approx(0.5)
    assert r["course"]["missed_mass"][-1] == pytest.approx(0.4)
    assert r["course"]["missed_mass"][0] == pytest.approx(0.8)       # nothing searched at t = 0


def test_classes_and_time_course():
    line = [0, 1, 2]
    spec = [(0, 100, line, -3.0), (1, 2000, [5, 6], -3.0), (2, 4000, line, -3.0)]
    r = _run(spec, n_drones=3, classes=["A", "C", "C"])
    pc = r["per_class"]
    assert pc["A"]["n_drones"] == 1 and pc["C"]["n_drones"] == 2
    assert pc["A"]["pos_share"] + pc["C"]["pos_share"] == pytest.approx(1.0)
    co = r["course"]
    assert co["t"][:3] == [0.0, 1800.0, 3600.0] and co["t"][-1] == 4000.0
    assert co["pos"][-1] == pytest.approx(r["pos"]) and np.all(np.diff(co["pos"]) >= 0)
    assert co["class_pos_share"]["A"][1] == pytest.approx(1.0)       # only drone 0 had flown by 30 min
    assert co["dup_share"][2] == pytest.approx(0.0) and co["dup_share"][-1] == pytest.approx(r["dup_share"])


@pytest.mark.slow
def test_engine_mission_consistency():
    from _pool import _site
    from optsearch.plan import greedy as G
    from optsearch.sim import engine as E
    D.set_threshold(0.25)
    w = E.World(_site("E1a_smokies"), [E.DroneSpec() for _ in range(3)], seed=650010, t_max=2400, blank=True)
    w.run(G.GreedyRate(responder=True))
    pc = list(w.pos_curve)
    t, d, c, v = CM.entries_from_chunks(w.chunks)
    t_last = pc[-1][0]
    sel = t <= t_last
    r = CM.compute(t[sel], d[sel], c[sel], v[sel], w.prior, w.N)
    assert r["pos"] == pytest.approx(pc[-1][1], abs=1e-9)
    full = CM.from_world(w)
    assert list(w.pos_curve) == pc                                   # pure read
    assert 0.0 <= full["dup_share"] < 1.0
    assert full["dup_self"] + full["dup_other"] == pytest.approx(full["dup_share"], abs=1e-9)
    assert sum(x["pos_share"] for x in full["per_drone"]) == pytest.approx(1.0, abs=1e-9)
    assert 0.0 < full["reach_mass"] <= 1.0 + 1e-9 and 0.0 <= full["missed_mass"] <= full["reach_mass"]
    assert full["reach_m"]["A"] > 1000                              # ~15 min multirotor: a few km out and back


# ---- fleet grammar and harness hooks ---------------------------------------------------------------------------------
def test_team_grammar():
    from optsearch.eval import fleet as FL
    assert FL.team_counts("N3R1") == (3, 1, 0) and FL.team_counts("N4R0A1") == (4, 0, 1)
    assert FL.team_counts("3A+1Ar") == (3, 1, 0) and FL.team_counts("3A+1F") == (3, 1, 0)
    assert FL.team_counts("1F100+3A") == (3, 1, 0)
    g = FL.parse_team("2A+2C")
    assert [(x["n"], x["cls"], x["role"]) for x in g] == [(2, "A", "searcher"), (2, "C", "searcher")]
    g = FL.parse_team("6A:t320")[0]
    assert g["cams_op"] == ":" and g["cams"] == ("t320",)
    assert FL._cams(("rgb", "thermal"), ":", ("t320",)) == ("rgb", "t320")
    assert FL._cams(("rgb", "thermal"), "=", ("thermal",)) == ("thermal",)
    assert FL.team_size("2D + 4A") == 6
    g = FL.parse_team("4C:thermal_1280t@orin_agx+2DN")
    assert g[0]["compute"] == "orin_agx" and g[0]["cams"] == ("thermal_1280t",) and g[1]["cls"] == "DN"
    assert FL.make_team("1C@orin_nx")[0].compute == "orin_nx"
    for bad in ("4X", "0A", "N3", "4A:", "3A++1C"):
        with pytest.raises(ValueError):
            FL.parse_team(bad)
    from optsearch.sim import engine as E
    old = [E.DroneSpec(radio="lora") for _ in range(3)] + [E.DroneSpec(role="relay", radio="lora")]
    assert FL.make_team("N3R1", radio="lora") == old and FL.make_team("3A+1Ar", radio="lora") == old
    assert FL.make_team("2A=rgb")[0].cams == ("rgb",)
    assert FL.fleet_usd(old, 4, prices={}) is None
    pr = {"airframe": {"A": 1000.0}, "camera": {"rgb": 100.0, "thermal": 2000.0}, "pack": {"A": 50.0}}
    assert FL.fleet_usd(old, 4, prices=pr) == 4 * (1000 + 2100 + 200)
    assert FL.fleet_usd(old, 4, prices={"airframe": {"C": 1.0}, "camera": {}, "pack": {}}) is None


@pytest.mark.slow
def test_latency_probe_is_pure_observation():
    from _pool import _site
    from optsearch.plan import greedy as G
    from optsearch.sim import engine as E
    res = []
    for probe in (False, True):
        D.set_threshold(0.25)
        w = E.World(_site("E5a_newriver"), [E.DroneSpec() for _ in range(4)], seed=650104, t_max=5400)
        pr = CM.LatencyProbe(w) if probe else None
        r = w.run(G.GreedyRate(responder=True))
        res.append((r["found"], r["T"], r["pos_T"], r["dets_false"], len(w.events)))
        if pr is not None:
            lat = pr.result()
            assert r["found"] and lat["lat_deliver_s"] is not None      # this world: found at ~5 min
            if lat["lat_deliver_s"] is not None:
                assert lat["lat_hold_s"] + lat["lat_route_s"] <= lat["lat_deliver_s"] + 1e-9
                if lat["link_share"] is not None:
                    assert 0.0 <= lat["link_share"] <= 1.0
    assert res[0] == res[1]
