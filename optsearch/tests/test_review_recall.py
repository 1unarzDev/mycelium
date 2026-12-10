"""Reviewer recall correlated with detector geometry (review.REV_RECALL_B; world v1.1 option, W20 12-07).

b = 0 is paper-world-v1 bit for bit (test_fleet_equivalence.py replays at the default). For b > 0 the offset a is
centred on the harvested true-chip p_look so the mean recall over true chips stays recall_h."""
import numpy as np
import pytest

from optsearch.sim import engine as E
from optsearch.world import review as RV


def test_default_is_independent_recall():
    assert RV.REV_RECALL_B == 0.0
    assert RV.recall_of_p(0.01) == RV.recall_of_p(0.99) == 0.69


@pytest.mark.parametrize("b", [0.5, 1.0])
def test_centred_mean_recall_and_monotone(b):
    hv = RV.REV_P_LOOK_HARVEST or tuple(np.random.default_rng(0).beta(2, 2, 200))
    a = RV.recall_offset(b, 0.69, harvest=hv)
    r = [1 / (1 + np.exp(-(a + b * RV._logit(p)))) for p in hv]
    assert np.mean(r) == pytest.approx(0.69, abs=1e-9)
    if RV.REV_P_LOOK_HARVEST:
        assert RV.recall_of_p(0.9, b) > RV.recall_of_p(0.5, b) > RV.recall_of_p(0.1, b)
        assert RV.recall_of_p(None, b) == 0.69


def test_engine_side_table_feeds_review_not_packets():
    w = E.World("E1a_smokies", [E.DroneSpec()], seed=3, t_max=600, blank=True)
    assert w.review.chip_p is w._chip_p
    d = w.drones[0]
    w._detect(d, 10.0, 10.0, True, 0.37, "thermal")
    pk = d.held[-1]
    assert w._chip_p[pk["id"]] == 0.37 and "p_look" not in pk and 0.37 not in pk.values()


def test_review_step_uses_correlated_recall_when_on():
    hv = RV.REV_P_LOOK_HARVEST or tuple(np.random.default_rng(0).beta(2, 2, 200))
    old = RV.REV_P_LOOK_HARVEST
    RV.REV_P_LOOK_HARVEST = hv
    try:
        rv = RV.Review(t_review_s=1.0, recall_b=1.0)
        rv.chip_p = {}
        rng = np.random.default_rng(1)
        n, ok = 4000, {0.05: 0, 0.95: 0}
        for k in range(n):
            for p in ok:
                pid = (k, p)
                rv.chip_p[pid] = p
                rv.submit(float(len(rv.chip_p)), dict(id=pid, true=True))
        for _, pk, c in rv.step(1e9, rng):
            ok[rv.chip_p[pk["id"]]] += c
        lo, hi = ok[0.05] / n, ok[0.95] / n
        assert lo == pytest.approx(RV.recall_of_p(0.05, 1.0), abs=0.03)
        assert hi == pytest.approx(RV.recall_of_p(0.95, 1.0), abs=0.03) and hi > lo
    finally:
        RV.REV_P_LOOK_HARVEST = old
