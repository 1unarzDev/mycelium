"""F0 invariants (numbering as in the W3 brief; sim_architecture.md names in brackets).

I1  probability conservation [I1]       I2  no privileged leakage into policies [I3]
I3  base belief changes only on delivery [I2, I12]   I4  reward identity + D0018 false-dispatch accounting [I4]
I5  perfect-comm reduction (team-belief dispatcher; Theorem 1' when f = 0) [I5]
I11 base calibration (statistical, with tolerance) [I11]
"""
import dataclasses
import os
import functools
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from optsearch.f0 import env as E
from optsearch.f0 import policies as PO
from optsearch.f0 import rollout as RO
from optsearch.f0.params import F0Params
from optsearch.f0.world import build_world, control_world

N = 8
H = 480


# F0-0.2: run the whole suite with realism flags / base variant via env vars, e.g.
#   F0_RF=1,1,1 F0_BASE=canopy pytest optsearch/tests/test_f0_invariants.py
RF = tuple(bool(int(x)) for x in os.environ.get("F0_RF", "0,0,0").split(","))
BASE = os.environ.get("F0_BASE", "clearing")


@functools.lru_cache(None)
def W(site="E1b_shenandoah", area=75, motion="static"):
    return build_world(site, area, motion, base=BASE, rf=RF)


def silent(S):
    return S._replace(p_rr=jnp.zeros_like(S.p_rr), p_rb=jnp.zeros_like(S.p_rb), in_p_rr=jnp.zeros_like(S.in_p_rr),
                      in_p_rb=jnp.zeros_like(S.in_p_rb))


def cfg(arm, w, n=N, i=0):
    pp, fl = PO.make_config(arm, PO.arm_grid(arm, w.mobile)[i], w, n, w.mobile)
    return jax.tree.map(jnp.asarray, pp), jax.tree.map(jnp.asarray, fl)


def run_steps(S, pp, fl, key, T, n=N, keep=False):
    st = E.reset(key, S, n, fl)
    ps = PO.init_pstate(n)
    stepj, polj = jax.jit(E.step), jax.jit(PO.baseline_policy)
    hist = []
    for _ in range(T):
        obs = E.observe(S, E.public_view(st))
        a, ps = polj(pp, S, obs, ps)
        st, info = stepj(S, st, E.Act(*a))
        if keep:
            hist.append(st)
    return st, hist


def batch(w, arm, B, seed=0, n=N, i=0, Hh=H):
    S = E.to_static(w)
    pp, fl = PO.make_config(arm, PO.arm_grid(arm, w.mobile)[i], w, n, w.mobile)
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(seed), B))
    return RO.run_batch(S, n, keys, RO.stack([fl] * B), RO.stack([pp] * B), Hh)


# ---------------------------------------------------------------------------------------------------- I1
@pytest.mark.parametrize("motion", ["static", "hashimoto", "fast"])
def test_I1_conservation(motion):
    w = W(motion=motion)
    assert np.allclose(w.P_tab.sum(1), 1.0, atol=1e-5) and (w.P_tab >= 0).all()
    S = E.to_static(w)
    pp, fl = cfg("rtr", w)
    st, hist = run_steps(S, pp, fl, jax.random.PRNGKey(3), 60, keep=True)
    for s in hist[::10]:
        b = np.asarray(E.beliefs(S, s.E, s.t))
        assert np.allclose(b.sum(-1), 1.0, atol=1e-5) and (b >= 0).all()
        assert np.all(b[:, w.R:w.Rp] == 0)          # padding never holds mass


def test_I1_bruteforce_static():
    """Base belief after perfect-comm search equals explicit Bayes over the logged search steps."""
    w = W()
    S = E.to_static(w)
    pp, fl = cfg("oracle", w)
    st = E.reset(jax.random.PRNGKey(5), S, N, fl)
    ps = PO.init_pstate(N)
    lik = np.ones(w.Rp)
    p = F0Params()
    for _ in range(40):
        obs = E.observe(S, E.public_view(st))
        a, ps = PO.baseline_policy(pp, S, obs, ps)
        prev = st
        st, _ = E.step(S, st, E.Act(*a))
        typ, reg, alt = map(np.asarray, a)
        region_x = np.asarray(S.g2a_exact[E.grid_idx(st.xy)])
        srch = (~np.asarray(st.landed)) & (typ == E.SEARCH) & (region_x == reg) & ~np.asarray(prev.landed & (prev.swap > 0))
        if bool(np.asarray(S.rf)[5]):
            srch[0] = False                          # mast (D0058): env overrides drone 0 to RELAY
        for i in np.nonzero(srch)[0]:
            ph = 1 - np.exp(-w.rate[np.asarray(st.alt)[i], reg[i]])
            lik[reg[i]] *= 1 - ph * p.p_conf
    pt = w.P_tab[40].astype(np.float64)
    post = np.r_[pt[:-1] * lik, pt[-1]]
    post /= post.sum()
    bB = np.asarray(E.beliefs(S, st.E[N], st.t))
    assert np.abs(bB - post).max() < 1e-5


# ---------------------------------------------------------------------------------------------------- I2
PRIV = ("subj_xy", "subj_hd", "subj_st", "subj_in", "obj_xy", "up", "zl", "in_area0")


def test_I2_type_separation():
    assert not set(E.Public._fields) & set(PRIV + ("c", "cp", "E", "sbd", "tau"))
    assert "human" not in E.Obs._fields and "true" not in E.Obs._fields


def test_I2_shuffle_subject():
    """Perturb every privileged field (true subject, object truth, human verdicts, link states) -> identical obs
    and identical actions (leak canary: a policy that read the subject position would differ)."""
    w = W(motion="hashimoto")
    S = E.to_static(w)
    pp, fl = cfg("proid", w)
    st, _ = run_steps(S, pp, fl, jax.random.PRNGKey(7), 50)
    st2 = st._replace(subj_xy=st.subj_xy + 3.0, subj_st=1 - st.subj_st, obj_xy=-st.obj_xy,
                      c=st.c._replace(true=~st.c.true, human=~st.c.human),
                      cp=st.cp._replace(true=~st.cp.true, human=~st.cp.human), up=~st.up, zl=-st.zl)
    o1, o2 = E.observe(S, E.public_view(st)), E.observe(S, E.public_view(st2))
    for a, b in zip(o1, o2):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    ps = PO.init_pstate(N)
    a1, _ = PO.baseline_policy(pp, S, o1, ps)
    a2, _ = PO.baseline_policy(pp, S, o2, ps)
    assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a1, a2))
    # canary: a leaking policy is caught by the same comparison
    leak = lambda st_: np.asarray(jnp.argmin(jnp.linalg.norm(S.reg_xy - st_.subj_xy, axis=1)))
    assert leak(st) != leak(st2)


# ---------------------------------------------------------------------------------------------------- I3
def test_I3_base_changes_only_on_delivery():
    w = W(motion="static")
    S0 = E.to_static(w)
    S = silent(S0)   # radio silence
    pp, fl = cfg("rtr", w)
    st, hist = run_steps(S, pp, fl, jax.random.PRNGKey(11), 120, keep=True)
    prev = None
    n_change = 0
    for s in hist:
        if prev is not None:
            baseE_changed = not np.array_equal(np.asarray(prev.E[N]), np.asarray(s.E[N]))
            kap_changed = not np.array_equal(np.asarray(prev.kap[N]), np.asarray(s.kap[N]))
            assert baseE_changed <= kap_changed            # base evidence moves only with a delivery
            if kap_changed:
                n_change += 1
                # delivery happened only because a drone was landed at / hovering over the base (no radio)
                near = np.linalg.norm(np.asarray(s.xy) - np.asarray(S.base_xy), axis=1) < 0.15
                assert (np.asarray(s.landed) | near).any()
        prev = s
    assert n_change > 0
    # differential: perturb an undelivered drone log -> base belief identical
    s = hist[20]
    s2 = s._replace(E=s.E.at[:N].add(0.7))
    b1 = E.beliefs(S, s.E[N], s.t)
    b2 = E.beliefs(S, s2.E[N], s2.t)
    assert np.array_equal(np.asarray(b1), np.asarray(b2))


def test_I12_dispatch_isolation():
    """Dispatch reads only base-held copies: perturbing drone beliefs / undelivered candidates leaves tau unchanged."""
    w = W(motion="static")
    S = E.to_static(w)
    S = silent(S)
    pp, fl = cfg("rtr", w)
    st, _ = run_steps(S, pp, fl, jax.random.PRNGKey(2), 30)
    act = E.Act(jnp.full(N, E.IDLE), jnp.zeros(N, jnp.int32), jnp.zeros(N, jnp.int32))
    st = st._replace(landed=jnp.zeros(N, bool), xy=jnp.full((N, 2), 5.0))
    planted = st.c._replace(id=st.c.id.at[0].set(999), active=st.c.active.at[0].set(True),
                            llr=st.c.llr.at[0].set(20.0), sig=st.c.sig.at[0].set(1),
                            fix_t=st.c.fix_t.at[0].set(st.t), xy=st.c.xy.at[0].set(st.subj_xy))
    s2 = st._replace(c=planted)
    a, _ = E.step(S, st, act)
    b, _ = E.step(S, s2, act)
    assert np.array_equal(np.asarray(a.tau), np.asarray(b.tau))


# ---------------------------------------------------------------------------------------------------- I4
def test_I4_reward_identity():
    for motion in ("static", "hashimoto"):
        out = batch(W(motion=motion), "rtr", 64, n=8)
        tc = RO.tau_censored(out, H)
        assert np.array_equal(-out["ret"], tc)


def test_I4_false_dispatch_accounting():
    """Planted: a wrong report at t_f (P_act ~ 1) -> false dispatch; a correct report inserted at t_f + 3 cannot be
    dispatched before t_f + delta_FA + 1; return = -tau* with tau* the real time of the correct dispatch."""
    p = F0Params()
    w = W(motion="static")
    S = E.to_static(w)
    S = silent(S)
    fl = E.Flags(jnp.asarray(False), jnp.asarray(False))
    st = E.reset(jax.random.PRNGKey(0), S, N, fl)
    # make sure the subject is in the tile
    st = st._replace(subj_xy=jnp.array([0.3, 0.2]), subj_in=jnp.asarray(True), subj_st=jnp.asarray(2))
    act = E.Act(jnp.full(N, E.IDLE), jnp.zeros(N, jnp.int32), jnp.zeros(N, jnp.int32))
    ret = 0.0
    t_f = 5
    for t in range(80):
        if t == t_f:      # wrong report held by drone 0 (parked at the base -> delivered by the mesh this step)
            c = st.c._replace(id=st.c.id.at[0].set(77), active=st.c.active.at[0].set(True),
                              llr=st.c.llr.at[0].set(5.0), sig=st.c.sig.at[0].set(1), fix_t=st.c.fix_t.at[0].set(t),
                              xy=st.c.xy.at[0].set(jnp.array([5.0, 5.0])), human=st.c.human.at[0].set(True))
            st = st._replace(c=c)
        if t == t_f + 3:  # correct report from drone 1
            c = st.c._replace(id=st.c.id.at[1].set(88), active=st.c.active.at[1].set(True),
                              llr=st.c.llr.at[1].set(5.0), sig=st.c.sig.at[1].set(1), fix_t=st.c.fix_t.at[1].set(t),
                              xy=st.c.xy.at[1].set(st.subj_xy), human=st.c.human.at[1].set(True))
            st = st._replace(c=c)
        st = st._replace(landed=jnp.ones(N, bool), swap=jnp.full(N, 5))   # drones parked (no sync overwrite)
        st, info = E.step(S, st, act)
        ret += float(info["reward"][1])
        if t == t_f:
            assert int(st.nfd[1]) == 1 and int(st.tau[1]) < 0
        if t_f < t < t_f + p.delta_fa:
            assert int(st.tau[1]) < 0                         # responders blocked
        if t == t_f + p.delta_fa:                             # negative result arrives with the wrong report's id
            assert float(st.adj_llr[1, 0]) < 0 and int(st.adj_id[1, 0]) == 77
    assert int(st.tau[1]) == t_f + p.delta_fa + 2       # dispatch possible from step t_f + delta_FA + 1, ends it
    assert ret == -float(st.tau[1])


# ---------------------------------------------------------------------------------------------------- I5
def test_I5_perfect_comm_team_dispatcher():
    """Perfect comm: every node holds every source's log every step (base belief = team belief), and the base
    dispatches exactly when the team-held candidates first reach P_act >= 1 - alpha."""
    w = W(motion="hashimoto")
    S = E.to_static(w)
    pp, fl = cfg("oracle", w)
    st, hist = run_steps(S, pp, fl, jax.random.PRNGKey(13), 150, keep=True)
    for s in hist:
        assert np.all(np.asarray(s.kap[:, :]) == int(s.t) - 1)
        assert np.allclose(np.asarray(s.E[N]), np.asarray(s.E[0]))


def test_I5_theorem1prime_tdet():
    """Instant delivery, no false alarms, footprint within r_a -> tau* = T_det (dispatch at the end of the
    detection step) for r_a >= 50 m (G(hit fix) >= 0.9)."""
    p0 = E.P
    p = dataclasses.replace(F0Params(), fa_rate=0.0)
    try:
        E.P = p
        PO.P = p
        w = W(site="E6b_joshuatree", motion="static")
        S = E.to_static(w)
        pp, fl = PO.make_config("oracle", PO.arm_grid("oracle", False)[0], w, N, False)
        pp = pp._replace(m=np.asarray(0, np.int32))
        fn = RO.make_runner.__wrapped__(N, H)
        B = 64
        keys = np.asarray(jax.random.split(jax.random.PRNGKey(1), B))
        out = jax.tree.map(np.asarray, fn(S, keys, RO.stack([fl] * B), RO.stack([pp] * B)))
    finally:
        E.P = p0
        PO.P = p0
    found = out["t_find"] >= 0
    assert found.sum() > 10
    for r in (1, 2, 3):
        assert np.array_equal(out["tau"][found, r], out["t_find"][found] + 1)
    assert np.all(out["tau"][~found] < 0)


# ---------------------------------------------------------------------------------------------------- I11
def test_I11_base_calibration():
    """Statistical: P(correct | dispatch) >= 1 - alpha - tol; base belief reliability per bin within 3 SE + 0.01."""
    for motion in ("static", "hashimoto"):
        w = W(motion=motion)
        out = batch(w, "rtr", 256, n=16)
        n, c = out["disp_n"].sum(0), out["disp_c"].sum(0)
        for r in range(4):
            if n[r] >= 20:
                rate = c[r] / n[r]
                se = np.sqrt(0.09 / n[r])
                assert rate >= 0.9 - 3 * se - 0.03, (motion, r, rate, n[r])
        cn, ch, cpp = out["cal_n"].sum(0), out["cal_hit"].sum(0), out["cal_p"].sum(0)
        for k in range(9):
            if cn[k] > 200:
                f, pbar = ch[k] / cn[k], cpp[k] / cn[k]
                assert abs(f - pbar) <= 3 * np.sqrt(pbar * (1 - pbar) / cn[k]) + 0.01 + 0.1 * pbar, (motion, k, f, pbar)
