"""MVE-B3 invariants: T11N (N drones) reduces to T11 at N = 2; T12 (graph + persistent shadow) reduces to T11N on a
line with no shadowing; probability conservation (I1) for T11N at N = 3 and for the two-valley toy."""
import numpy as np
import pytest

from optsearch.exact.t11 import T11
from optsearch.exact.t11n import T11N
from optsearch.exact.t12 import Graph, T12, toy

K = 4
RB = np.r_[1.0, [0.95 if c <= 2 else 0.1 for c in range(1, K + 1)]]
RD = np.r_[1.0, .95, .8, .4, .1][:K + 1]
P = np.linspace(1, 2, K)


@pytest.mark.parametrize("kw", [dict(), dict(phi_mob=0.5, mu=0.3, pd=0.8, m=2), dict(f=0.15, pd=0.8, m=1, delta_fa=2),
                                dict(s=np.r_[1, .9, .9, .3, .3], beta_s=0.95, phi_mob=0.5, mu=0.1)])
def test_t11n_equals_t11_at_N2(kw):
    a = T11(K=K, H=6, p=P, rho_b=RB, rho_d=RD, **kw).build()
    b = T11N(N=2, K=K, H=6, p=P, rho_b=RB, rho_d=RD, **kw).build()
    assert abs(a.value(a.solve()[0]) - b.value(b.solve()[0])) < 1e-9


def line_graph():
    names = ["B"] + [str(i) for i in range(1, K + 1)]
    return Graph(names, [(names[i], names[i + 1]) for i in range(K)], "B", names[1:])


@pytest.mark.parametrize("N,kw", [(2, {}), (2, dict(phi_mob=0.5, mu=0.3)), (3, {})])
def test_t12_equals_t11n_on_line(N, kw):
    rd = np.array([[RD[abs(x - y)] for y in range(K + 1)] for x in range(K + 1)])
    a = T12(line_graph(), N=N, H=7, p=P, rho_b=RB, rho_d=rd, g=np.ones(K + 1), theta=0.0, **kw).build()
    b = T11N(N=N, K=K, H=7, p=P, rho_b=RB, rho_d=RD, pd=1.0, m=1, **kw).build()
    assert abs(a.value(a.solve()[0]) - b.value(b.solve()[0])) < 1e-9


def test_I1_t11n_N3():
    m = T11N(N=3, K=3, H=4, p=[1, 2, 3], rho_b=RB[:4], rho_d=RD[:4], f=0.1, pd=0.8, m=4, phi_mob=0.5, mu=0.2)
    m.build()
    for t in range(m.H):
        src, dst, prob = m.T[t]
        tot = np.bincount(src, weights=prob, minlength=len(m.layers[t]) * m.NA)
        assert np.allclose(tot, 1.0)


@pytest.mark.parametrize("mech,theta", [("M0", 0.8), ("M1b", 0.8), ("M1a", 0.0)])
def test_I1_two_valley_toy(mech, theta):
    m = toy("deep", 0.1, theta, mech, N=2, H=5).build()
    for t in range(m.H):
        src, dst, prob = m.T[t]
        tot = np.bincount(src, weights=prob, minlength=len(m.layers[t]) * m.NA)
        assert np.allclose(tot, 1.0)
