"""Persistent clutter (world v1.1, engine CLUTTER_*; FLEET_2026-12-06 §12).

- the total confirmed-FA rate per look per camera / band is the fitted detect.fa_confirmed_per_look for any share s_p
  (straight flight; MC error);
- at s_p = 0.9 a repeat pass over the same strip re-detects the same objects (rate ~ p_c);
- clutter object ids never enter policy-visible packets (evaluation-only side table w.clutter_obj);
- s_p = 0 is paper-world-v1 bit for bit: test_fleet_equivalence.py (replay at clutter_share 0); v1.1 references at
  s_p 0.8 in data/fleet_equiv_ref_v11.pkl (same file)."""
import math

import numpy as np
import pytest

from optsearch.sim import engine as E
from optsearch.world import detect as D

SITE = "E1a_smokies"


def _world(sp, seed=5):
    D.set_threshold(0.25)
    D.FA_SCALE = 1.0
    w = E.World(SITE, [E.DroneSpec()], seed=seed, t_max=3600, blank=True, clutter_share=sp)
    w._heading = lambda d: 0.0                                 # straight along +x
    return w


def _fly(w, band, cam, lines, length, agl=40.0, y0=0.0, t0=0.0):
    """straight passes along +x, 1 m per look; returns (false chips, expected chips, clutter object ids per line)."""
    d = w.drones[0]
    d.band, d.agl, d.alive = band, (agl if band == "above" else 1.5), True
    n0, exp, ids = w.stats["dets_false"], 0.0, []
    w.t = t0
    for k, y in enumerate(lines):
        p0 = w.pkt_id
        for s in range(length):
            d.x, d.y = -length / 2 + s, y0 + y
            w.t += 1.0
            if band == "under":
                w._look_under(d, 1.0, cam, 1.0, E._FAR)
                exp += D.fa_confirmed_per_look(cam, "under", 1.0)
            else:
                w._look_above(d, 1.0, cam, 1.0, E._FAR)
                r, c = w.site.xy_cell(d.x, d.y)
                exp += D.fa_confirmed_per_look(cam, "above", float(w.site.cells["cover"][r, c]))
        ids.append({w.clutter_obj[p] for p in range(p0, w.pkt_id) if p in w.clutter_obj})
        w.t += 2 * D.T_PASS
    return w.stats["dets_false"] - n0, exp, ids


@pytest.mark.parametrize("band,cam", [("under", "thermal"), ("under", "rgb"), ("above", "thermal")])
def test_fa_rate_per_look_unchanged_across_share(band, cam):
    lines = [i * 120.0 for i in range(-12, 13)]
    for sp in (0.0, 0.5, 0.9):
        w = _world(sp)
        got, exp, _ = _fly(w, band, cam, lines, 2000 if band == "under" else 1000)
        tol = 4 * math.sqrt(exp) + 0.05 * exp
        assert abs(got - exp) < tol, (band, cam, sp, got, exp)
        if sp > 0:
            assert w.clutter_stats["tracks"] > 0 and w.clutter_stats["cap"] == 0


def test_repeat_pass_redetects_same_objects():
    w = _world(0.9)
    lines = [i * 150.0 for i in range(-10, 11)]
    _, _, a = _fly(w, "above", "thermal", lines, 1500)
    _, _, b = _fly(w, "above", "thermal", lines, 1500, t0=w.t + 600.0)
    first = set().union(*a)
    again = set().union(*b)
    assert len(first) > 100
    re = len(first & again) / len(first)
    assert abs(re - E.CLUTTER_PC) < 0.08, re                   # eligible objects re-confirm with p_c per pass
    # a different strip (new ground) shares no objects
    _, _, c = _fly(w, "above", "thermal", [y + 75.0 for y in lines], 1500, t0=w.t + 600.0)
    assert not (first & set().union(*c))


def test_transient_world_has_no_objects():
    w = _world(0.0)
    _fly(w, "above", "thermal", [0.0, 300.0], 1500)
    assert w.clutter_stats == dict(tracks=0, objects=0, cap=0) and not w.clutter_obj


def test_ids_never_in_policy_visible_packets():
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fleet_equiv_missions as FM
    m = dict(next(x for x in FM.MISSIONS if x["name"] == "mow_above_N3R1_blank_ipp"), clutter=0.9)
    w, T, prm = FM._world(m)
    w.t_max = 900
    w.run(T.make(m["pol"], prm))
    assert w.clutter_stats["tracks"] > 0
    pk_all = [pk for kn in w.know for pk in kn.dets.values()] + [pk for d in w.drones for pk in d.held]
    pk_all += [e[1] for e in w.review.queue]
    oids = set(w.clutter_obj.values())
    for pk in pk_all:
        assert not ({"obj", "obj_id", "object", "clutter"} & set(pk)), set(pk)
        assert not any(isinstance(v, (int, np.integer)) and v in oids for k, v in pk.items() if k != "id")
    for pid in w.clutter_obj:                                  # side table: evaluation only, clutter chips are false
        hit = [pk for pk in pk_all if pk["id"] == pid]
        assert all(not pk["true"] for pk in hit)


def test_share_bounds_and_default():
    assert _world(None).clutter_share == E.CLUTTER_SHARE
    with pytest.raises(ValueError):
        _world(1.5)


def test_derived_pc_from_per_look_firing(monkeypatch):
    monkeypatch.setattr(E, "CLUTTER_PC", None)
    w = _world(0.8)
    p5 = w._clutter_pc("thermal", 5)
    p15 = w._clutter_pc("thermal", 15)
    assert 0.7 < p5 < p15 < 0.97                                 # FLEET §12: 0.78-0.93 over 5-15 looks
    assert w._clutter_pc("rgb", 15) < p15
    got, exp, _ = _fly(w, "under", "thermal", [i * 120.0 for i in range(-12, 13)], 2000)
    assert abs(got - exp) < 4 * math.sqrt(exp) + 0.05 * exp


@pytest.mark.parametrize("fill", [False, True])
def test_rotation_in_place_adds_no_tracks_unless_turn_fill(monkeypatch, fill):
    """the fitted per-look rate is a straight-flight rate: objects that come into view only because the heading changed
    start their pass without a draw (CLUTTER_TURN_FILL False, default); True lets a turning camera's new ground draw."""
    monkeypatch.setattr(E, "CLUTTER_TURN_FILL", fill)
    w = _world(0.95)
    d = w.drones[0]
    d.band, d.agl = "under", 1.5
    n = 0
    for k in range(400):                                       # 400 spots, each: look east, then turn to north
        d.x, d.y = -3000.0 + 15.0 * k, 0.0
        w.t += 100.0
        w._heading = lambda d_: 0.0
        w._look_under(d, 0.0, "thermal", 1.0, E._FAR)
        n0 = w.clutter_stats["tracks"]
        w._heading = lambda d_: math.pi / 2
        w.t += 1.0
        w._look_under(d, 0.0, "thermal", 1.0, E._FAR)
        n += w.clutter_stats["tracks"] - n0
    assert (n > 5) if fill else (n == 0), n
