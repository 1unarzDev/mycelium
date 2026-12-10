"""X2-bound-002 / Theorem B5: validity, reductions and the probability-kernel counterexample on the b3 toy."""
import numpy as np
import pytest

from optsearch.bound import b3_toy as T
from optsearch.bound.b3_lp import toy_bounds

T.PRIORS.update({"deep2": [0, 1, 6, 0, 1, 6], "a3only": [0, 0, 1, 0, 0, 0]})
TOL = 1e-7


@pytest.mark.parametrize("mode", ["fresh", "static"])
@pytest.mark.parametrize("r", [0.6, 0.9])
def test_b5_valid_and_ordered(mode, r):
    m = T.Toy(prior="deep", pd=1.0, mode=mode, r=r, H=10)
    opt = m.optimum()
    b = toy_bounds(m)
    for k in ("B5", "B5_cfg", "B5_noteam", "B2_min", "search_only"):
        assert b[k] <= opt + TOL, (k, b[k], opt)
    # B2_min is a relaxation of B5 (aggregate the latent); the config-level team flow only adds constraints
    assert b["B2_min"] <= b["B5"] + TOL
    assert b["B5"] <= b["B5_cfg"] + TOL
    assert b["B5_noteam"] <= b["B5"] + TOL
    assert b["search_only"] <= b["B2_min"] + TOL


def test_iid_links_collapse_to_probability_kernel():
    """r = 0: the latent carries no information, so B5 equals B2 with the stationary probability kernel."""
    m = T.Toy(prior="deep", pd=1.0, mode="fresh", r=0.0, H=10)
    b = toy_bounds(m, variants=("B5", "B2_prob"))
    assert abs(b["B5"] - b["B2_prob"]) < 1e-6


def test_probability_kernel_is_not_valid_but_b5_is():
    """A policy that sees the persistent link aligns its looks with good link states; the stationary probability
    kernel then over-charges delivery and exceeds the optimum. B5 stays valid (and is exact on one cell)."""
    m = T.Toy(prior="a3only", pd=1.0, mode="static", r=0.9, H=12)
    opt = m.optimum()
    b = toy_bounds(m, variants=("B5", "B2_prob"))
    assert b["B2_prob"] > opt + 1e-3
    assert b["B5"] <= opt + TOL
    assert abs(b["B5"] - opt) < 1e-6


def test_false_alarms_only_raise_the_optimum():
    m0 = T.Toy(prior="flat", pd=1.0, mode="fresh", r=0.6, H=10, f=0.0)
    m1 = T.Toy(prior="flat", pd=1.0, mode="fresh", r=0.6, H=10, f=0.2)
    o0, o1 = m0.optimum(), m1.optimum()
    assert o1 >= o0 - 1e-12
    assert toy_bounds(m1, variants=("B5",))["B5"] <= o1 + TOL


def test_valid_pd_lt1():
    m = T.Toy(prior="deep2", pd=0.6, mode="fresh", r=0.9, H=8)
    opt = m.optimum()
    b = toy_bounds(m, nmax=6, variants=("B5", "B5_cfg"))
    assert b["B5"] <= opt + TOL and b["B5_cfg"] <= opt + TOL


def test_latent_chain_is_stochastic_and_stationary():
    pi, K = T.latent_chain(4, 0.6)
    assert np.allclose(K.sum(1), 1) and np.allclose(pi @ K, pi, atol=1e-6)


def test_f0_track_gradient_matches_finite_difference():
    from optsearch.bound.b3_f0 import FWTrack, sample_tracks
    from optsearch.f0.world import build_world
    w = build_world("E2b_olympic", 75, "fast", base="canopy", rf=(True, True, True, False, False, False))
    tr = sample_tracks(w, "fast", 64, seed=3)
    fw = FWTrack(w, 4, tr)
    rho = fw.lmo(fw.w0) * 0.5
    f, g = fw.f_grad(rho)
    T_, y = np.unravel_index(np.argmin(g), g.shape)
    h = 1e-4
    rho2 = rho.copy()
    rho2[T_, y] += h
    f2, _ = fw.f_grad(rho2)
    assert abs((f2 - f) / h - g[T_, y]) < 1e-3 * max(1.0, abs(g[T_, y]))
