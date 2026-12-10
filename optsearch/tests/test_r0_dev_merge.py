"""r0_dev_merge: sweep_sel must follow the swapped-in 'sweep:*' arm (OP-305 regression; stale on 4/216 dev cells)."""
import json

from optsearch.campaign import r0_dev_merge as M


def _rec(sel, jt, arm_j, extra_arms=None):
    return dict(site="E5a_newriver", area=75, motion="hashimoto", N=16, seeds={"tune": 21, "eval": 22},
                n_tune=64, n_eval=384, sweep_sel=sel, sweep_J_tune=jt,
                arms={f"sweep:{sel}": {"J8h": arm_j}, **(extra_arms or {})})


def _merge(tmp_path, dev, m2):
    for name, r in (("dev", dev), ("m2", m2)):
        (tmp_path / name).mkdir()
        json.dump(r, open(tmp_path / name / "r0_E5a_newriver_75_hashimoto_N16_rfon.json", "w"))
    M.main(str(tmp_path / "dev"), str(tmp_path / "m2"), str(tmp_path / "out"))
    return json.load(open(tmp_path / "out" / "r0_E5a_newriver_75_hashimoto_N16_rfon.json"))


def _arm_sel(r):
    gi = int(next(a for a in r["arms"] if a.startswith("sweep:")).split(":")[1])
    return gi % 12, 3 if gi >= 12 else 2


def test_m2_wins_sweep_sel_follows_arm(tmp_path):
    jt3, jt2 = [440.0] * 12, [445.0] * 12
    jt3[10], jt2[2] = 431.78, 430.91                # the E5a N16 case: m=3 picks 10, m=2 picks 2 and wins
    r = _merge(tmp_path, _rec(10, jt3, 438.72, {"R6:5": {"J8h": 343.65}}), _rec(2, jt2, 435.95))
    assert r["r0_source"] == "m2"
    assert r["arms"]["sweep:2"]["J8h"] == 435.95 and "R6:5" in r["arms"]
    assert (r["sweep_sel"], 2) == _arm_sel(r) == (2, 2)


def test_m3_wins_sweep_sel_unchanged(tmp_path):
    jt3, jt2 = [440.0] * 12, [445.0] * 12
    jt3[10], jt2[2] = 430.0, 431.0
    r = _merge(tmp_path, _rec(10, jt3, 438.72), _rec(2, jt2, 435.95))
    assert r["r0_source"] == "m3"
    assert (r["sweep_sel"], 3) == _arm_sel(r) == (10, 3)
