"""X3-verify: instrumented F0 rollouts with a pluggable post-detection policy (wraps optsearch.f0; does not edit it).

Per step, after the first successful confirmation of the TRUE object (t_conf, the conditioning event of the MVE-A
post-hoc latency) and before the first correct dispatch at the primary r_a (tau*), the step is put in exactly one
phase (privileged, metrics only; never seen by a policy):

  BLOCK    responders blocked after a false dispatch (t < blocked or a negative result is pending)
  LOST     no drone holds an active candidate on the true object (released / lost after a negative confirm look,
           a human reject, or a search re-task) -> the team is re-searching
  CONFIRM  the holder of the true candidate is on a CONFIRM look (incl. flying back to the fix)
  DELIVER  the holder has finished confirming but the base holds no copy of that candidate with a fix <= 1 min old
           (mesh copy or side-channel copy), i.e. the information is in transit / ageing on board
  HUMAN    the base holds a fresh copy but P_true < 1 - alpha because the human imagery check rejected it
  EVID     the base holds a fresh copy, human not negative, but P_true < 1 - alpha (not enough confirm evidence)
  STALE    the base holds a copy with P_true >= 1 - alpha but P_act = P_true * G(age) < 1 - alpha (fix too old for
           a moving subject); with fresh = age <= 1 this is the residual 'dispatch wait'
  OTHER    anything else (should be ~0: e.g. P_act >= 1 - alpha but the dispatch happens at the end of the step)

Sum over phases == min(tau*, H) - t_conf - 1 for detected episodes (test_verify.py checks it); the dispatch step
itself is counted (as OTHER). The confirm step at t_conf is the '+1'.
"""
import functools
import math
import jax
import jax.numpy as jnp
import numpy as np
from optsearch.f0 import env as E
from optsearch.f0.motion import FB_MIN

PHASES = ("BLOCK", "LOST", "CONFIRM", "DELIVER", "HUMAN", "EVID", "STALE", "OTHER")
P = E.P
PR = P.primary_r


def _base_view(S, st):
    """Base P_true, G and P_act (primary r_a) of every mesh and side-channel copy, as env.step computes them."""
    N = st.xy.shape[0]
    H = S.P_tab.shape[0] - 1
    nfb = S.G.shape[2]
    mesh = E.Cand(*[x[N] for x in st.cp])
    t = st.t - 1                       # the step that produced st

    def one(copy):
        ptrue = E._p_true_base(st.ver_id, st.ver_pass, st.adj_llr, st.adj_id, copy)[PR]
        age = jnp.clip(t + 1 - copy.fix_t, 0, H)   # age at the NEXT dispatch check
        fb = jnp.clip(copy.fix_t // FB_MIN, 0, nfb - 1)
        Gv = S.G[copy.sig, PR, fb, age]
        return ptrue, Gv, age
    return mesh, one(mesh), st.sbd, one(st.sbd)


def classify(S, st, typ_exec):
    """-> one-hot (len(PHASES),) phase of this step (privileged)."""
    N = st.xy.shape[0]
    thr = 1 - P.alpha
    t = st.t - 1
    c = st.c
    hold = c.active & c.true
    any_hold = jnp.any(hold)
    h = jnp.argmax(hold)
    hid = c.id[h]
    mesh, (pt_m, G_m, age_m), sbd, (pt_s, G_s, age_s) = _base_view(S, st)
    in_m = (mesh.id == hid) & (mesh.id > 0) & any_hold
    in_s = (sbd.id == hid) & (sbd.id > 0) & any_hold & ~S.rf[1]
    fresh_m = in_m & (age_m <= 1)
    fresh_s = in_s & (age_s <= 1)
    have = jnp.any(fresh_m | fresh_s)
    pt = jnp.maximum(jnp.max(jnp.where(fresh_m, pt_m, 0.0)), jnp.max(jnp.where(fresh_s, pt_s, 0.0)))
    pact = jnp.maximum(jnp.max(jnp.where(in_m, pt_m * G_m, 0.0)), jnp.max(jnp.where(in_s, pt_s * G_s, 0.0)))
    hum_neg = jnp.any(in_m & (st.ver_id == mesh.id) & ~st.ver_pass)
    block = (t + 1 < st.blocked[PR]) | (st.pend_t[PR] >= 0)
    conf = any_hold & (typ_exec[h] == E.CONFIRM)
    ph = jnp.select(
        [block, ~any_hold, conf, ~have & (pact < thr), (pt < thr) & hum_neg, pt < thr, pact < thr],
        [0, 1, 2, 3, 4, 5, 6], 7)
    return jax.nn.one_hot(ph, len(PHASES), dtype=jnp.int32)


@functools.lru_cache(maxsize=None)
def make_runner(N, H, policy, init_ps):
    """policy(prm, S, obs, ps) -> ((typ, reg, alt), ps); init_ps(N) -> ps. Returns jit(vmap(episode))."""

    def episode(S, key, flags, prm):
        st = E.reset(key, S, N, flags)
        ps = init_ps(N)
        z = jnp.zeros(len(PHASES), jnp.int32)

        def body(carry, _):
            st, ps, acc, nlost_neg, nlost_rel, nconf_looks, nhum_rej = carry
            obs = E.observe(S, E.public_view(st))
            (typ, reg, alt), ps = policy(prm, S, obs, ps)
            nst, info = E.step(S, st, E.Act(typ, reg, alt))
            typ_exec = jnp.where(nst.forced, E.RETURN, typ)
            live = (st.t_conf >= 0) & (st.tau[PR] < 0)          # steps t_conf+1 .. min(tau*,H)-1
            acc = acc + jnp.where(live, classify(S, nst, typ_exec), 0)
            # loss events of the TRUE candidate before tau*: by a negative confirm look vs by release (search re-task)
            was = st.c.active & st.c.true
            gone = was & ~nst.c.active & (st.tau[PR] < 0)
            negc = gone & (typ_exec == E.CONFIRM)
            nlost_neg = nlost_neg + jnp.sum(negc)
            nlost_rel = nlost_rel + jnp.sum(gone & ~negc)
            nconf_looks = nconf_looks + jnp.sum((typ_exec == E.CONFIRM) & st.c.active & (st.tau[PR] < 0))
            newv = (nst.ver_id != st.ver_id)
            nhum_rej = nhum_rej + jnp.sum(newv & ~nst.ver_pass & nst.cp.true[N] & (nst.cp.id[N] == nst.ver_id))
            return (nst, ps, acc, nlost_neg, nlost_rel, nconf_looks, nhum_rej), None

        z0 = jnp.int32(0)
        (st, ps, acc, nln, nlr, ncl, nhr), _ = jax.lax.scan(body, (st, ps, z, z0, z0, z0, z0), None, length=H)
        return dict(tau=st.tau, t_find=st.t_find, t_conf=st.t_conf, t_deliv=st.t_deliv, nfd=st.nfd,
                    n_cand=st.n_cand, disp_n=st.disp_n, disp_c=st.disp_c, in_area0=st.in_area0,
                    phase=acc, lost_neg=nln, lost_rel=nlr, conf_looks=ncl, hum_rej=nhr,
                    conn_steps=st.conn_steps, fly_steps=st.fly_steps)

    return jax.jit(jax.vmap(episode, in_axes=(None, 0, 0, 0)))


def run_batch(S, N, keys, flags, prms, H, policy, init_ps, chunk=None):
    fn = make_runner(N, H, policy, init_ps)
    B = keys.shape[0]
    chunk = chunk or B
    outs = []
    for s in range(0, B, chunk):
        sl = slice(s, min(B, s + chunk))
        o = fn(S, keys[sl], jax.tree.map(lambda x: x[sl], flags), jax.tree.map(lambda x: x[sl], prms))
        outs.append(jax.tree.map(np.asarray, o))
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def stack(trees):
    return jax.tree.map(lambda *xs: np.stack(xs), *trees)
