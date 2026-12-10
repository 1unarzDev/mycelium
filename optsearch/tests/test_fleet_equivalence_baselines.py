"""Default-fleet equivalence for the communication-aware baselines and the migrated planners (SYSTEM §13 I3; W15).
References: tests/data/fleet_equiv_ref_baselines.pkl (Connected / Rendezvous / ReturnRule missions of
tests/fleet_equiv_baselines.py, with the recorded planner actions) and W20's tests/data/fleet_equiv_ref.pkl (rule
missions), both captured on paper-world-v1 (a42b21d). Same record as W20's test_fleet_equivalence.py.

  world replay (hard): the baselines' recorded actions replayed into the current world (no planner code) reproduce
          result, events, POS(t) and drone states exactly (W20's replay form, extended to the baselines).
  planner level (hard): the current planners at their paper-world-v1 settings -- GreedyRate(above_transit=False,
          c_haz=0, lam=0, role_choice=False) and the baselines at their defaults (tune_rule.AT held off) -- run on the
          current world reproduce the tag's missions exactly. This does not skip when planner files change: it is the
          guarantee that a re-tune's reference is the tagged rule plus only the switched-on changes (executor fix)."""
import os
import pickle

import pytest

import fleet_equiv_baselines as FB
import fleet_equiv_missions as FM

HERE = os.path.dirname(__file__)
REF = os.path.join(HERE, "data", "fleet_equiv_ref_baselines.pkl")
REF_RULE = os.path.join(HERE, "data", "fleet_equiv_ref.pkl")            # W20's, captured on a42b21d
RULE = [m for m in FM.MISSIONS if m["pol"] == "rule"]
KEYS = ("result", "events", "n_events", "pos", "drones", "t")


def _load(p):
    with open(p, "rb") as f:
        return pickle.load(f)


@pytest.fixture(scope="module")
def ref():
    return _load(REF)


@pytest.fixture(scope="module")
def ref_rule():
    return _load(REF_RULE)


def _same(r, exp, name):
    """bit-for-bit on every recorded field; World.result on the reference's keys (evaluation-only metrics added to
    World.result after the tag, e.g. the act_* / *_act_* keys of 12-07, are new keys, not changed values)."""
    res = {k: r["result"].get(k, "<missing>") for k in exp["result"]}
    assert repr(res) == repr(exp["result"]), f"{name}: result differs from paper-world-v1"
    for k in KEYS[1:]:
        assert r[k] == exp[k], f"{name}: {k} differs from paper-world-v1"


def test_missions_pin_clutter_off():
    """every mission here runs at clutter_share 0 (paper-world-v1), whatever the World default."""
    for m in FB.MISSIONS + RULE:
        assert "clutter" not in m
        assert FM._world(m)[0].clutter_share == 0.0


@pytest.mark.parametrize("m", FB.MISSIONS, ids=[m["name"] for m in FB.MISSIONS])
def test_baseline_world_replay_bit_for_bit(m, ref):
    exp = ref[m["name"]]
    assert exp["mission"] == m and exp["plans"]
    _same(FM.replay_mission((m, exp["plans"], exp["scores"])), exp, m["name"])


@pytest.mark.parametrize("m", FB.MISSIONS, ids=[m["name"] for m in FB.MISSIONS])
def test_baseline_planner_default_matches_paper_world_v1(m, ref):
    _same(FB.run_mission(m), ref[m["name"]], m["name"])


@pytest.mark.parametrize("m", RULE, ids=[m["name"] for m in RULE])
def test_rule_planner_default_matches_paper_world_v1(m, ref_rule):
    """the migrated rule (per-class view, class-aware return energy / transit, team filter, passlog per class) at its
    paper-world-v1 settings on W20's rule missions."""
    _same(FB.run_mission(m), ref_rule[m["name"]], m["name"])
