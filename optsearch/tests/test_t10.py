"""Invariants for T10 (I1 belief conservation, I4 value = RMST by Monte Carlo, I5 perfect-comm reduction)."""
import numpy as np
from optsearch.exact.t10 import T10, comm_agnostic, MOVES, JOINT


def mk(**kw):
    K = kw.pop("K", 5)
    d = dict(K=K, H=20, pd=1.0, m=1, eps=0.1, p=np.linspace(1, 3, K),
             rho_b=np.r_[1.0, np.exp(-np.arange(1, K + 1) / 2.0)], rho_d=np.r_[1, .95, .7, .3, *np.zeros(K - 3)][:K + 1])
    d.update(kw)
    return T10(**d)


def test_belief_conservation():
    m = mk(pd=0.6, m=3)
    assert np.allclose(m.post.sum(1) + m.post_out, 1)


def test_perfect_comm_reduction():
    m = mk(rho_b=np.ones(6), rho_d=np.ones(6))
    V1, _, _ = m.solve()
    assert abs(comm_agnostic(m) - m.rmst(V1)) < 1e-9


def mc(m, A1, A2, n=40000, seed=0):
    rng = np.random.default_rng(seed)
    K, P, C, H = m.K, m.P, m.C, m.H
    pw = (m.m + 1) ** np.arange(K)[::-1]
    cost = np.zeros(n)
    for e in range(n):
        x = rng.choice(np.arange(1, K + 2), p=np.r_[m.p, m.eps])  # K+1 = outside
        a = b = 0; nidx = 0; holder = -1; t = 0
        while t < H:
            if holder >= 0:
                if rng.random() < m.pdel[a * P + b, holder]:
                    break
                j = A2[t][a * P + b, holder]
            else:
                j = A1[t][(a * P + b) * C + nidx]
            a = int(np.clip(a + MOVES[JOINT[j, 0]], 0, K)); b = int(np.clip(b + MOVES[JOINT[j, 1]], 0, K))
            t += 1
            if holder < 0:
                da = a >= 1 and a == x and rng.random() < m.pd
                db = b >= 1 and b == x and rng.random() < m.pd
                if da or db:
                    holder = 2 if (da and db) else (0 if da else 1)
                for c in (a, b):
                    if c >= 1 and m.digits[nidx, c - 1] < m.m:
                        nidx += pw[c - 1]
        cost[e] = t
    return cost.mean(), cost.std() / np.sqrt(n)


def test_value_matches_monte_carlo():
    m = mk(K=4, H=14, pd=1.0, m=1)
    V1, A1, _ = m.solve()
    _, A2 = m.solve_deliver()
    mu, se = mc(m, A1, A2, n=20000)
    assert abs(mu - m.rmst(V1)) < 4 * se + 1e-9, (mu, se, m.rmst(V1))
