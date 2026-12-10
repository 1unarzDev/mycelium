"""W8 planner tests: I2-style no-privileged-leak, interface/shape sanity, K=1 reduction, comm-aware switch."""
import functools
import numpy as np
import jax
import jax.numpy as jnp

from optsearch.f0 import env as E
from optsearch.f0 import policies as PO
from optsearch.f0.world import build_world
from optsearch.planners import rh_tour as RT

N = 8


@functools.lru_cache(None)
def W(site="E1b_shenandoah", area=75, motion="hashimoto"):
    return build_world(site, area, motion)


def cfg(w, arm="rtr", gamma=0.5, cw=0.0, n=N, free_alt=False):
    pp, fl = PO.make_config(arm, dict(m=3, alt_s=0), w, n, w.mobile)
    prm = jax.tree.map(jnp.asarray, (pp, RT.plan_params(gamma=gamma, cw=cw, free_alt=free_alt)))
    return prm, jax.tree.map(jnp.asarray, fl)


def roll(S, prm, fl, key, T, pol):
    st = E.reset(key, S, N, fl)
    ps = RT.init_plan_state(N)
    stepj = jax.jit(E.step)
    for _ in range(T):
        obs = E.observe(S, E.public_view(st))
        a, ps = pol(prm, S, obs, ps)
        st, _ = stepj(S, st, E.Act(*a))
    return st, ps


def test_I2_planner_no_privileged_leak():
    """Perturb every privileged field (subject, object truth, human verdicts, link states, base copies) -> identical
    actions and planner state, for the comm-agnostic, comm-aware and oracle variants."""
    w = W()
    S = E.to_static(w)
    pol = jax.jit(RT.make_policy())
    for arm, cw, fa in (("rtr", 0.0, False), ("rtr", 0.2, True), ("oracle", 0.0, True)):
        prm, fl = cfg(w, arm, cw=cw, free_alt=fa)
        st, ps = roll(S, prm, fl, jax.random.PRNGKey(7), 50, pol)
        st2 = st._replace(subj_xy=st.subj_xy + 3.0, subj_st=1 - st.subj_st, subj_in=~st.subj_in, obj_xy=-st.obj_xy,
                          c=st.c._replace(true=~st.c.true, human=~st.c.human),
                          cp=st.cp._replace(true=~st.cp.true, human=~st.cp.human), up=~st.up, zl=-st.zl,
                          tau=st.tau + 7, in_area0=~st.in_area0)
        o1, o2 = E.observe(S, E.public_view(st)), E.observe(S, E.public_view(st2))
        ps = ps._replace(dwell=jnp.zeros_like(ps.dwell))                     # force replanning of all searchers
        a1, p1 = pol(prm, S, o1, ps)
        a2, p2 = pol(prm, S, o2, ps)
        for x, y in zip(jax.tree.leaves((a1, p1)), jax.tree.leaves((a2, p2))):
            assert np.array_equal(np.asarray(x), np.asarray(y))
        # the planner's only inputs are (prm, S, Obs, PlanState): Obs has no privileged fields
        assert not {"subj_xy", "up", "zl", "true", "human", "tau"} & set(E.Obs._fields)


def test_planner_targets_valid_and_far_field_reachable():
    w = W()
    S = E.to_static(w)
    prm, fl = cfg(w, "oracle")
    pol = jax.jit(RT.make_policy())
    st, ps = roll(S, prm, fl, jax.random.PRNGKey(1), 80, pol)
    tg = np.asarray(ps.tgt)
    assert ((tg == -1) | (np.asarray(w.valid)[np.maximum(tg, 0)])).all()
    assert (tg >= 0).any()
    assert np.asarray(st.fly_steps) > 0


def test_planner_uses_heard_teammates_only():
    """With nobody hearing anybody, a change in drone 0's private belief (hence its fresh plan) must not change any
    other drone's choice: fresh plans are shared only over links that are up this step."""
    w = W()
    S = E.to_static(w)
    prm, fl = cfg(w, "rtr")
    pol = jax.jit(RT.make_policy())
    st, ps = roll(S, prm, fl, jax.random.PRNGKey(3), 40, pol)
    obs = E.observe(S, E.public_view(st))
    hear = jnp.eye(N, dtype=bool)                                             # nobody hears anybody
    obs = obs._replace(hear=hear)
    ps = ps._replace(dwell=jnp.zeros_like(ps.dwell))
    a1, _ = pol(prm, S, obs, ps)
    b2 = obs.belief.at[0].set(jnp.roll(obs.belief[0], 5))                     # drone 0's own belief changes
    a2, _ = pol(prm, S, obs._replace(belief=b2), ps)
    srch = np.asarray(a1[0]) == E.SEARCH
    # drones 1..N-1 are unaffected by drone 0's private belief when isolated
    assert np.array_equal(np.asarray(a1[1])[1:][srch[1:]], np.asarray(a2[1])[1:][srch[1:]])


def test_comm_weight_switch():
    w = W()
    S = E.to_static(w)
    d = np.asarray(RT.delivery_delay(S))
    assert d[w.base_area] <= 1e-5 and (d[:w.R] >= -1e-5).all()
    assert d[:w.R].max() > 0                                                  # some regions lack a direct base link


def test_return_energy_reservation_forward_base():
    """F0-0.2 forward base: the planner's home time and energy-to-return reservation use S.base_xy, not the IPP."""
    from optsearch.f0.env import P as PP
    w = build_world("E1b_shenandoah", 75, "hashimoto", base="forward")
    S = E.to_static(w)
    bxy = np.asarray(w.base_xy, np.float64)
    assert np.hypot(*bxy) > 1.0                                               # the forward base is off the IPP
    R = w.R
    hand = np.hypot(w.reg_xy[:R, 0] - bxy[0], w.reg_xy[:R, 1] - bxy[1]) / PP.v_cruise
    assert np.allclose(np.asarray(RT.home_time(S))[:R], hand, atol=1e-4)
    # behaviour: airborne drones with little energy, spread over the area, must pick a region they can reach, dwell
    # in and return from (no rollout: keeps the test light)
    import gc
    gc.collect()
    prm, fl = cfg(w, "oracle", gamma=1.0)
    pol = jax.jit(RT.make_policy())
    st = E.reset(jax.random.PRNGKey(2), S, N, fl)
    rng = np.random.default_rng(0)
    xy0 = w.reg_xy[rng.choice(R, N, replace=False)] + rng.uniform(-0.3, 0.3, (N, 2))
    e_low = 14.0
    st = st._replace(xy=jnp.asarray(xy0, jnp.float32), landed=jnp.zeros(N, bool), energy=jnp.full(N, e_low))
    obs = E.observe(S, E.public_view(st))
    air = ~np.asarray(obs.landed)
    ps = RT.init_plan_state(N)
    (typ, reg, _), _ = pol(prm, S, obs, ps)
    typ, reg, xy = np.asarray(typ), np.asarray(reg), np.asarray(obs.xy, np.float64)
    chk = air & (typ == E.SEARCH)
    assert chk.any()
    for i in np.nonzero(chk)[0]:
        trav = np.hypot(*(w.reg_xy[reg[i]] - xy[i])) / PP.v_cruise
        home_hand = np.hypot(*(w.reg_xy[reg[i]] - bxy)) / PP.v_cruise
        reserve = e_low - PP.rtb_margin - 1.0 - trav - home_hand               # hand-computed dwell allowance
        assert reserve > 0, (i, reserve)
