"""Invariants for T11 (MVE-B2): I1 conservation, I4/MC = DP against a true-world simulator, I5 reductions, M0 = T10."""
import numpy as np
import pytest

from optsearch.exact.t10 import T10
from optsearch.exact.t11 import T11, JOINT, MOVES, DONE
from optsearch.exact.t11_baselines import evaluate_all, oracle, mask_decoupled, Plan


def links(K, ridge=2, shadow=0.1):
    rb = np.r_[1.0, [0.95 if c <= ridge else shadow for c in range(1, K + 1)]]
    rd = np.r_[1.0, .95, .8, .4, .1, 0, 0, 0][:K + 1]
    return rb, rd


def mk(K=3, H=8, **kw):
    rb, rd = links(K)
    d = dict(K=K, H=H, p=np.linspace(1, 2, K), rho_b=rb, rho_d=rd, eps=0.1)
    d.update(kw)
    return T11(**d).build()


CASES = {
    "M0": dict(),
    "M1": dict(phi_mob=0.5, mu=0.3, pd=0.8, m=8),
    "M2": dict(f=0.15, pd=0.8, m=8, delta_fa=2),
    "M3": dict(neg_delivery=True, elim=True, eps=0.02, pd=1.0, m=1),
    "M1pess": dict(phi_mob=0.5, mu=0.3, pd=0.7, m=1, cap_mode="pess"),
    "M2pess": dict(f=0.15, pd=0.7, m=1, delta_fa=2, cap_mode="pess"),
    "M124": dict(phi_mob=0.5, mu=0.1, f=0.15, pd=0.8, m=8, delta_fa=2, s=np.r_[1, .9, .9, .3], beta_s=0.95),
}


@pytest.mark.parametrize("name", list(CASES))
def test_I1_probability_conservation(name):
    m = mk(**CASES[name])
    for t in range(m.H):
        for st in m.layers[t]:
            for a in range(len(JOINT)):
                tot = sum(p for _, p in m.trans(st, a))
                assert abs(tot - 1) < 1e-9, (name, st, a, tot)


def test_M0_reproduces_t10():
    K, H = 5, 14
    rb, rd = links(K)
    p = np.exp(-np.arange(1, K + 1) / 2.0)
    t10 = T10(K=K, H=H, pd=1.0, m=1, eps=0.1, p=p, rho_b=rb, rho_d=rd)
    V1, _, _ = t10.solve()
    m = T11(K=K, H=H, p=p, rho_b=rb, rho_d=rd, eps=0.1, share=False).build()
    V, _ = m.solve()
    assert abs(m.value(V) - t10.rmst(V1)) < 1e-9


@pytest.mark.parametrize("name", ["M0", "M2"])
def test_I5_perfect_comm_reduction(name):
    K = 3
    m = mk(rho_b=np.ones(K + 1), rho_d=np.ones(K + 1), **CASES[name])
    V, _ = m.solve()
    assert abs(oracle(m) - m.value(V)) < 1e-9
    Vd, _ = m.solve(mask_decoupled(m, Plan(m, 0.0, "direct"), "opt"))
    assert abs(m.value(Vd) - m.value(V)) < 1e-9


def simulate(m, A, n, seed=0):
    """True-world Monte Carlo: target, subject mobility/exits and links are sampled; policy acts on the state."""
    rng = np.random.default_rng(seed)
    K, H = m.K, m.H
    pr = np.r_[m.p, m.eps]
    costs = np.empty(n)
    for e in range(n):
        L = rng.choice(np.arange(1, K + 2), p=pr / pr.sum())
        mob = int(rng.random() < m.phi_mob)
        exits = rng.random(H + 2) < (m.mu if mob else 0.0)   # exits[k]: exit during step k (time k-1 -> k)
        st, t, cost = m.start, 0, H
        while t < H:
            act = A[t][m.index[t][st]]
            ia, ib = JOINT[act]
            a = min(max(st[1] + MOVES[ia], 0), K)
            b = min(max(st[2] + MOVES[ib], 0), K)
            if st[0] == 1:
                cells = st[3]

                def look(c):
                    if c < 1 or cells[c - 1][8]:
                        return None
                    if m.cap_mode == "pess" and not cells[c - 1][4] and cells[c - 1][0] >= m.m:
                        return None
                    if cells[c - 1][4]:
                        return "pos" if L == c else "cneg"
                    if L == c:
                        return ("pos" if m.f == 0 else "cue") if rng.random() < m.pd else "neg"
                    return "cue" if rng.random() < m.f else "neg"
                oA = look(a)
                oB = oA if b == a else look(b)
                s2 = m.apply_look(st, a, b, oA, oB, mob)
            else:
                tA = int(a == st[3] and rng.random() < m.pd)
                tB = int(b == st[3] and rng.random() < m.pd)
                s2 = m.step2(st, a, b, tA, tB)
            t += 1
            q = [m.rho_b[s2[1]], m.rho_b[s2[2]], m.rho_d[abs(s2[1] - s2[2])],
                 m.s[s2[1]] if m.sbd else 0, m.s[s2[2]] if m.sbd else 0]
            bits = tuple(int(rng.random() < x) for x in q)
            s3 = m.comm_apply(s2, bits)
            d = m.dispatch(s3)
            if d is not None:
                _, sf, info = d
                if info[0] == "cell":
                    ok = L == info[1] + 1
                else:
                    age = info[1]
                    ok = not exits[t - age + 1:t + 1].any()
                if ok:
                    cost = t
                    break
                s3 = sf
            st = s3
        costs[e] = cost
    return costs.mean(), costs.std() / np.sqrt(n)


@pytest.mark.parametrize("name", list(CASES))
def test_I4_monte_carlo_equals_dp(name):
    m = mk(**CASES[name])
    V, A = m.solve()
    mu, se = simulate(m, A, 30000, seed=1)
    assert abs(mu - m.value(V)) < 4 * se + 1e-9, (name, mu, se, m.value(V))


def test_I4_comparator_policy():
    m = mk(**CASES["M124"])
    V, A = m.solve(mask_decoupled(m, Plan(m, 0.0, "direct"), "proid", 0.3))
    mu, se = simulate(m, A, 30000, seed=2)
    assert abs(mu - m.value(V)) < 4 * se


def test_evaluate_all_runs_and_orders():
    m = mk(**CASES["M1"])
    r = evaluate_all(m)
    assert r["oracle"] <= r["optimal"] + 1e-9
    for k in ("dedicated_relay", "always_connected", "decoupled", "search_then_return", "proid"):
        assert r["optimal"] <= r[k] + 1e-9
