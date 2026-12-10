"""Default-fleet equivalence (SYSTEM.md §13 I1; W20 12-06): with every DroneSpec at its defaults (airframe "A", cameras
("rgb", "thermal"), no compute tier) the per-drone fleet engine must reproduce the paper-world-v1 world bit for bit.

References: optsearch/tests/data/fleet_equiv_ref.pkl (clutter_share 0; v1.1 persistent clutter: fleet_equiv_ref_v11.pkl,
8 missions at clutter_share 0.8, replay test at the end), 18 missions of fleet_equiv_missions.MISSIONS (1800 s; rule,
mow_above, mow_under; 3+1, 4+0, 3+0+anchor; blank and real subject incl. one confirmed find; base at the IPP and
1.5 km out), captured on paper-world-v1 (a42b21d: pre-fleet engine / flight / detect / model, tag planners). Each
record holds the full World.result dict, digests of the event list and POS(t), the final drone states, the planner's
recorded actions (set_plan calls, direct plan clears, review-priority scores) and a digest of the default-class
planner-facing values (SenseModel tables, v_safe maps, pack, airframe, nav stack).

Tests
  world replay (hard): (new evaluation-only result keys allowed: NEW_KEYS; every reference key must match) the recorded actions are replayed into the current world without planner code; result, events,
          POS(t) and drone states must match exactly. This is the world equivalence and is immune to planner changes
          (W15 / W16 migrate the planners while this holds).
  tables (hard): default-class SenseModel tables / v_safe / pack / af / nav of each mission world match.
  policy run: the same missions with the current planners; run only while the planner sources equal paper-world-v1
          (otherwise skipped: a planner change legitimately changes these).

Regenerate (only for a deliberate change of the frozen world, with the lead): on a tree whose world files are the new
reference, PYTHONPATH=. python optsearch/tests/fleet_equiv_missions.py --out optsearch/tests/data/fleet_equiv_ref.pkl
Runs the missions in a process pool (OPTSEARCH_EQUIV_PROCS, default 6, max 8; the machine is shared)."""
import os
import pickle
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
REF = os.path.join(HERE, "data", "fleet_equiv_ref.pkl")
TAG = "paper-world-v1"
PLANNER_SRC = ["optsearch/plan/greedy.py", "optsearch/plan/common.py", "optsearch/plan/respond.py",
               "optsearch/plan/baselines.py", "optsearch/belief/team.py", "results/scripts/tune_rule.py"]
sys.path.insert(0, HERE)
import fleet_equiv_missions as FM            # noqa: E402

_CACHE = {}
NAMES = [m["name"] for m in FM.MISSIONS]


def _procs():
    return min(int(os.environ.get("OPTSEARCH_EQUIV_PROCS", "6")), 8)


def _ref():
    if "ref" not in _CACHE:
        with open(REF, "rb") as f:
            _CACHE["ref"] = pickle.load(f)
    return _CACHE["ref"]


def _replays():
    if "replay" not in _CACHE:
        ref = _ref()
        with ProcessPoolExecutor(_procs()) as ex:
            got = list(ex.map(FM.replay_mission, [(ref[n]["mission"], ref[n]["plans"], ref[n]["scores"]) for n in NAMES]))
            tabs = list(ex.map(FM.tables_digest, [ref[n]["mission"] for n in NAMES]))
        _CACHE["replay"] = dict(zip(NAMES, got))
        _CACHE["tables"] = dict(zip(NAMES, tabs))
    return _CACHE["replay"]


def _runs():
    if "runs" not in _CACHE:
        with ProcessPoolExecutor(_procs()) as ex:
            _CACHE["runs"] = dict(zip(NAMES, ex.map(FM.run_mission, FM.MISSIONS)))
    return _CACHE["runs"]


def _planners_unchanged():
    try:
        for p in PLANNER_SRC:
            cur = subprocess.run(["git", "hash-object", p], cwd=ROOT, capture_output=True, text=True, check=True)
            tag = subprocess.run(["git", "rev-parse", f"{TAG}:{p}"], cwd=ROOT, capture_output=True, text=True,
                                 check=True)
            if cur.stdout.strip() != tag.stdout.strip():
                return False, p
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        return False, repr(e)
    return True, ""


NEW_KEYS = {"etd_act_rb", "obj_act_rb", "pos_act_T", "act_wait_mean_s", "act_lat_mean_s",   # evaluation-only additions
            "clutter_share", "dets_clutter", "neg_energy", "dlv_lat_mean_s", "dlv_lat_p90_s"}


def _same(got, ref, name):
    gr, rr = got["result"], ref["result"]
    assert set(gr) - set(rr) <= NEW_KEYS, f"{name}: unexpected new result keys {set(gr) - set(rr) - NEW_KEYS}"
    assert repr({k: gr[k] for k in rr}) == repr(rr), f"{name}: World.result differs"   # every reference key, exactly
    assert got["n_events"] == ref["n_events"] and got["events"] == ref["events"], f"{name}: event log differs"
    assert got["pos"] == ref["pos"], f"{name}: POS(t) record differs"
    assert got["drones"] == ref["drones"] and got["t"] == ref["t"], f"{name}: final drone states differ"


def test_reference_covers_the_mission_set():
    ref = _ref()
    assert set(ref) == set(NAMES)
    ms = FM.MISSIONS
    assert len(ms) >= 12
    assert {m["team"] for m in ms} >= {"N3R1", "N4R0"} and {m["pol"] for m in ms} >= {"rule", "mow_above"}
    assert {m["blank"] for m in ms} == {True, False} and {m["base"] for m in ms} == {None, FM.FAR}
    assert any(ref[k]["result"]["found"] for k in ref)
    for m in ms:
        assert ref[m["name"]]["mission"] == m and ref[m["name"]]["plans"]


@pytest.mark.parametrize("name", NAMES)
def test_default_fleet_world_replay_bit_for_bit(name):
    _same(_replays()[name], _ref()[name], name)


@pytest.mark.parametrize("name", NAMES)
def test_default_fleet_planner_tables(name):
    _replays()
    assert _CACHE["tables"][name] == _ref()[name]["tables"], f"{name}: default-class planner tables differ"


@pytest.mark.parametrize("name", NAMES)
def test_default_fleet_policy_run(name):
    ok, why = _planners_unchanged()
    if not ok:
        pytest.skip(f"planner source changed since {TAG} ({why}); world equivalence is the replay test")
    _same(_runs()[name], _ref()[name], name)


# ---- world v1.1 (persistent clutter at clutter_share FM.V11_SHARE): replay reference -----------------------------
# Regenerate (deliberate v1.1 world change only, with the lead):
# PYTHONPATH=. python optsearch/tests/fleet_equiv_missions.py --set v11 --out optsearch/tests/data/fleet_equiv_ref_v11.pkl
REF_V11 = os.path.join(HERE, "data", "fleet_equiv_ref_v11.pkl")
NAMES_V11 = [m["name"] for m in FM.MISSIONS_V11]


def _replays_v11():
    if "replay_v11" not in _CACHE:
        with open(REF_V11, "rb") as f:
            _CACHE["ref_v11"] = pickle.load(f)
        ref = _CACHE["ref_v11"]
        with ProcessPoolExecutor(_procs()) as ex:
            got = list(ex.map(FM.replay_mission, [(ref[n]["mission"], ref[n]["plans"], ref[n]["scores"])
                                                  for n in NAMES_V11]))
        _CACHE["replay_v11"] = dict(zip(NAMES_V11, got))
    return _CACHE["replay_v11"]


@pytest.mark.parametrize("name", NAMES_V11)
def test_world_v11_replay_bit_for_bit(name):
    got = _replays_v11()[name]
    ref = _CACHE["ref_v11"][name]
    assert ref["mission"]["clutter"] == FM.V11_SHARE and ref["result"]["dets_clutter"] > 0
    _same(got, ref, name)
