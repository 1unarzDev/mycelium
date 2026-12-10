"""hum_delay (D0113): the base's human imagery check result arrives d ~ U{lo..hi} min after the imagery.
CPU, < 2 GB, run alone:  JAX_PLATFORMS=cpu PYTHONPATH=. pytest -q optsearch/tests/test_f1_humdelay.py
Needs the 50 % products for E6b_joshuatree. data/f1_hum_off_golden_E6b.npz was produced by the PRE-CHANGE f1/env.py
(identical to refs/optsearch/snap-34) on the batch below, so the default test is a bitwise regression guard."""
import os
import numpy as np
import jax
import pytest

from optsearch.f1 import env as E, rollout as RO, policies as PO
from optsearch.f1.world import build_world

GOLD = os.path.join(os.path.dirname(__file__), "data", "f1_hum_off_golden_E6b.npz")
FIELDS = ("tau", "t_find", "t_conf", "t_deliv", "nfd", "n_sweep", "n_true_hit", "conn_steps", "fly_steps", "ret")


def batch(**kw):
    w = build_world("E6b_joshuatree", 50, "static", base="clearing", rf=(True, True, True), **kw)
    S = E.to_static(w)
    res = {}
    for arm in ("rtr", "sbd", "oracle"):
        pp, fl = PO.make_config(arm, PO.arm_grid(arm, False)[0], w, 4, False)
        keys = np.asarray(jax.random.split(jax.random.PRNGKey(20261202), 12))
        o = RO.run_batch(S, 4, keys, RO.stack([fl] * 12), RO.stack([pp] * 12), 480)
        res.update({f"{arm}|{k}": np.asarray(o[k]) for k in FIELDS})
    return res


@pytest.fixture(scope="module")
def gold():
    return dict(np.load(GOLD))


def test_default_bitwise_identical_to_pre_change(gold):
    """hum_delay off (default and explicit (0, 0)): every outcome and diagnostic is bitwise the pre-change code's."""
    a = batch()
    for k in gold:
        assert np.array_equal(a[k], gold[k]), k
    w0, w1 = (build_world("E6b_joshuatree", 50, "static", base="clearing", rf=(True, True, True), **kw)
              for kw in ({}, dict(hum_delay=(0, 0))))
    s0, s1 = E.to_static(w0), E.to_static(w1)
    assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(s0, s1))
    assert np.array_equal(np.asarray(s0.hum), [0, 0])


def test_delay_moves_dispatch_later_on_average(gold):
    """U{2..15}: common random numbers with the nominal run (separate keyed stream, keyed by arrival order), but
    trajectories may diverge after the first imagery reaches the base (the ack to the drones changes while a check is
    pending), so only aggregate properties are asserted: outcomes change, and over episodes found in both runs the
    dispatch is later on average."""
    d = batch(hum_delay=(2, 15))
    moved = 0
    for arm in ("rtr", "sbd", "oracle"):
        assert np.isfinite(d[f"{arm}|ret"]).all()
        t0, t1 = gold[f"{arm}|tau"][:, 1], d[f"{arm}|tau"][:, 1]
        both = (t0 >= 0) & (t1 >= 0)
        assert both.any()
        assert (t1[both] - t0[both]).mean() >= 0, (arm, t0, t1)
        moved += int((t0 != t1).any())
    assert moved == 3


def test_bad_hum_delay_rejected():
    with pytest.raises(ValueError):
        build_world("E6b_joshuatree", 50, "static", hum_delay=(5, 2))
