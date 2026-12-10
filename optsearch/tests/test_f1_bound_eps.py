"""f1/bound.py eps penalty (X2-bound-003) and the non-nominal-link guard. Pure numpy, seconds."""
import numpy as np
from optsearch.f1 import bound as BD


def test_region_average_bounds_entries_by_256_eps():
    """A region-average table cell is the mean of 256 entries (16 x 16 block pairs, or 16 blocks x 16 base sub-cells);
    mean <= eps implies every entry <= 256 eps, and 256 is tight (one entry carries all the mass)."""
    eps = 1e-10
    rng = np.random.default_rng(0)
    for _ in range(200):
        x = rng.dirichlet(np.full(256, rng.uniform(0.01, 5))) * 256 * eps * rng.uniform(0, 1)
        assert x.mean() <= eps * (1 + 1e-12) and x.max() <= BD.EPS_AMP * eps * (1 + 1e-12)
    x = np.zeros(256); x[0] = 256 * eps
    assert np.isclose(x.mean(), eps) and np.isclose(x.max(), BD.EPS_AMP * eps)
    assert BD.EPS_AMP == 16 * 16


def test_eps_penalty_value():
    M, H = 17, 480
    assert np.isclose(BD.eps_penalty(M, H, 1e-10), M * (M - 1) / 2 * H * 256e-10 * H)
    assert np.isclose(BD.eps_penalty(M, H, 1e-10), 256 * BD.eps_penalty(M, H, 1e-10, amp=1))
    assert 0.79 < BD.eps_penalty(M, H, 1e-10) < 0.81                 # X2-bound-003: ~0.8 min at N = 16
    assert BD.eps_penalty(65, H, BD.EPS) < 0.02                       # default eps: negligible even at N = 64


def test_links_nominal_guard():
    assert BD.links_nominal()
    assert BD.links_nominal(detect="dense2", hum_delay=(2, 15), foliage="W")
    for kw in (dict(offset_obs_db=10.0), dict(offset_obs_db=-18.0), dict(offset_db=5.0), dict(arm="hw"),
               dict(foliage="low"), dict(sigma_db=3.0), dict(link_model="bull"), dict(link_penalty_db=3.0)):
        assert not BD.links_nominal(**kw), kw


def test_in_area_rescaling_identity():
    """The rev-3.1 in-area fix: with F in full-prior mass and p renormalised, F must be divided by the in-area mass m.
    Without it the in-area objective equals the full-prior one identically (sum_k p_k g_k(H) = m H); with it,
    f_in = (f_full - (1 - m) H) / m."""
    rng = np.random.default_rng(1)
    R, H = 5, 10
    pf = rng.dirichlet(np.ones(R)) * 0.7; m = pf.sum()
    F = pf * rng.uniform(0.1, 0.9, R)                     # detected mass by H, full-prior units
    g = H                                                 # g_k(H) = H (lower envelope reaches H)
    f_full = (pf * g).sum() - F.sum() + (1 - m) * H        # sum p (g + sum c S) collapses to p g(H) - F at the end
    pn = pf / m
    f_bug = (pn * g).sum() - (pn * (F / pn)).sum() * 1.0  # S = 1 - F/p with unscaled F
    f_fix = (pn * g).sum() - (pn * ((F / m) / pn)).sum()
    assert np.isclose(f_bug, f_full) and np.isclose(f_fix, (f_full - (1 - m) * H) / m)
