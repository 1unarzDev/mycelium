"""X2 / C2: validity and reduction tests for the B2 delivery bound on T10-class toys."""
import numpy as np
import pytest

from optsearch.bound.decomp import from_t10
from optsearch.bound.t10_lp import lp_bound
from optsearch.bound.t10_ref import sandwich
from optsearch.exact.t10 import T10

K = 6
PRIORS = {"near": np.exp(-np.arange(1, K + 1) / 2.0), "far": np.exp(np.arange(1, K + 1) / 2.0),
          "bimodal": np.array([3, 1, .3, .3, 1, 3.0])}
TOL = 1e-6          # LP solver tolerance (HiGHS feasibility 1e-7)


def mk(prior="far", ridge=3, shadow=0.1, pd=1.0, H=18, rd=1.0, perfect=False):
    rho_b = np.r_[1.0, [0.95 if c <= ridge else shadow for c in range(1, K + 1)]]
    rho_d = np.r_[1.0, 0.95, 0.8, 0.4, 0.1, 0.0, 0.0] * np.r_[1, [rd] * K]
    rho_d[0] = 1.0
    if perfect:
        rho_b, rho_d = np.ones(K + 1), np.ones(K + 1)
    return T10(K=K, H=H, pd=pd, m=1, eps=0.1, p=PRIORS[prior], rho_b=rho_b, rho_d=rho_d)


@pytest.mark.parametrize("prior", list(PRIORS))
@pytest.mark.parametrize("ridge,shadow,rd", [(2, 0.0, 1.0), (3, 0.1, 0.6), (4, 0.3, 1.0)])
def test_valid_pd1(prior, ridge, shadow, rd):
    """bound <= exact optimum (pd = 1: T10 with m = 1 is exact) for every kernel."""
    mdl = mk(prior, ridge, shadow, 1.0, 18, rd)
    V1, _, V2 = mdl.solve()
    opt = mdl.rmst(V1)
    for kind in ("exact", "envelope", "free"):
        b = lp_bound(mdl, kind, V2=V2)["bound"]
        assert b <= opt + TOL, (kind, b, opt)


def test_valid_pd_lt1_against_true_model():
    """pd < 1: validity against the certified lower end of the true-model optimum (not T10's capped value)."""
    mdl = mk("bimodal", 3, 0.1, 0.6, 18, 1.0)
    V2, _ = mdl.solve_deliver()
    L, U = sandwich(mdl, 6, V2=V2)
    assert L <= U + 1e-9
    for kind in ("exact", "envelope", "free"):
        b = lp_bound(mdl, kind, V2=V2)["bound"]
        assert b <= L + TOL, (kind, b, L)


def test_kernel_order():
    """free <= envelope <= exact (each kernel is a lower bound on the next)."""
    mdl = mk("bimodal", 2, 0.0, 1.0, 18, 0.6)
    V2, _ = mdl.solve_deliver()
    b = {k: lp_bound(mdl, k, V2=V2)["bound"] for k in ("exact", "envelope", "free")}
    assert b["free"] <= b["envelope"] + TOL <= b["exact"] + 2 * TOL


@pytest.mark.parametrize("prior", list(PRIORS))
def test_perfect_comms_reduces_to_classical_and_is_exact(prior):
    """Perfect comms: every kernel gives W = 0, the bound is the classical time-expanded search bound, and on these
    line toys with pd = 1 it equals the exact optimum."""
    mdl = mk(prior, perfect=True)
    V1, _, V2 = mdl.solve()
    assert np.allclose(V2[1:-1], 0)
    b = [lp_bound(mdl, k, V2=V2)["bound"] for k in ("exact", "envelope", "free")]
    assert max(b) - min(b) < TOL
    assert abs(b[0] - mdl.rmst(V1)) < 1e-5


def test_perfect_comms_pd_lt1_classical_bound_valid():
    mdl = mk("far", perfect=True, pd=0.6)
    V2, _ = mdl.solve_deliver()
    L, U = sandwich(mdl, 7, V2=V2)
    b = lp_bound(mdl, "exact", V2=V2)["bound"]
    assert b <= L + TOL and (U - b) / U < 0.01


def test_weak_duality_decomposition():
    """Any mu >= 0 gives L(mu) <= LP; the smoothed dual is below the hard one."""
    mdl = mk("bimodal", 3, 0.1, 1.0, 18, 1.0)
    V2, _ = mdl.solve_deliver()
    lp = lp_bound(mdl, "envelope", V2=V2)["bound"]
    D = from_t10(mdl, "envelope", V2=V2)
    rng = np.random.default_rng(1)
    for _ in range(5):
        mu = rng.random(D.mu.shape) * rng.choice([0.01, 0.1, 1.0])
        L, _, _ = D.dual(mu)
        Ls, _ = D.smooth_dual(mu, 0.01)
        assert L <= lp + TOL and Ls <= L + 1e-9
    best = D.solve_smooth(maxiter=300)
    assert best <= lp + TOL and best >= lp - 0.02 * lp
