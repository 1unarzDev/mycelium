"""X3-verify wrappers: B pass-through is bitwise F0; phase decomposition accounts for every post-detection minute."""
import numpy as np
import jax
import pytest
from optsearch.f0 import env as E
from optsearch.f0.policies import make_config, baseline_policy, init_pstate
from optsearch.f0.rollout import run_batch as f0_run
from optsearch.f0.world import build_world
from optsearch.verify import runner as VR
from optsearch.verify import policies as VP

H = 480
N = 8


@pytest.fixture(scope="module")
def setup():
    w = build_world("E5b_columbia", 75, "hashimoto")
    return w, E.to_static(w)


def _keys(n, s=5):
    return np.asarray(jax.random.split(jax.random.PRNGKey(s), n))


@pytest.mark.parametrize("arm", ["oracle", "sbd"])
def test_B_passthrough_bitwise(setup, arm):
    w, S = setup
    n = 16
    pp, fl = make_config(arm, dict(m=2, alt_s=0), w, N, True)
    ref = f0_run(S, N, _keys(n), VR.stack([fl] * n), VR.stack([pp] * n), H)
    o1 = VR.run_batch(S, N, _keys(n), VR.stack([fl] * n), VR.stack([pp] * n), H, baseline_policy, init_pstate)
    o2 = VR.run_batch(S, N, _keys(n), VR.stack([fl] * n), VR.stack([(pp, VP.vparams(mode=0))] * n), H,
                      VP.policy, VP.init_vstate)
    for o in (o1, o2):
        np.testing.assert_array_equal(o["tau"], ref["tau"])
        np.testing.assert_array_equal(o["t_conf"], ref["t_conf"])


def test_phase_sum(setup):
    w, S = setup
    n = 32
    pp, fl = make_config("sbd", dict(m=2, alt_s=0), w, N, True)
    for vp in (VP.vparams(mode=0), VP.vparams(mode=1, reacq=True)):
        o = VR.run_batch(S, N, _keys(n, 7), VR.stack([fl] * n), VR.stack([(pp, vp)] * n), H, VP.policy, VP.init_vstate)
        tau, tc = o["tau"][:, 1], o["t_conf"]
        det = tc >= 0
        assert det.sum() > 3
        L = np.where(tau < 0, H, np.minimum(tau, H)) - tc
        np.testing.assert_array_equal(o["phase"][det].sum(1), L[det] - 1)
        assert (o["phase"][~det] == 0).all()


def test_derived_no_leak_runs(setup):
    """D/T run, and the derived policy never sees privileged fields (it only receives Obs, by construction)."""
    w, S = setup
    n = 8
    pp, fl = make_config("rtr", dict(m=2, alt_s=0), w, N, True)
    vp = VP.vparams(mode=1, reacq=True, assist=True)
    o = VR.run_batch(S, N, _keys(n, 9), VR.stack([fl] * n), VR.stack([(pp, vp)] * n), H, VP.policy, VP.init_vstate)
    assert o["tau"].shape == (n, 4)


def test_phase_sum_keepcue_gate_canopy():
    """A2 world (rf = refix_canopy, imagery_dispatch, sublink, keep_cue all on; canopy base): accounting still closes."""
    w = build_world("E5b_columbia", 75, "fast", base="canopy", rf=(True, True, True, True))
    S = E.to_static(w)
    assert bool(S.rf[3]) and bool(S.rf[1]) and not bool(S.rf[4:].any())   # verified_id, mast off
    n = 32
    pp, fl = make_config("sbd", dict(m=2, alt_s=0), w, 16, True)
    for vp in (VP.vparams(mode=0), VP.vparams(mode=1, reacq=True)):
        o = VR.run_batch(S, 16, _keys(n, 11), VR.stack([fl] * n), VR.stack([(pp, vp)] * n), H, VP.policy, VP.init_vstate)
        tau, tc = o["tau"][:, 1], o["t_conf"]
        det = tc >= 0
        L = np.where(tau < 0, H, np.minimum(tau, H)) - tc
        np.testing.assert_array_equal(o["phase"][det].sum(1), L[det] - 1)
