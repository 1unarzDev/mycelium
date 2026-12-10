"""F0 adapter: I2 (no privileged field reaches the actor) and reward identity (episode return == F0's own outcome)."""
import functools
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from optsearch.f0 import env as F
from optsearch.f0 import policies as PO
from optsearch.f0.rollout import run_batch, stack, tau_censored
from optsearch.f0.world import build_world
from optsearch.learn import ppo
from optsearch.learn.f0_adapter import F0Adapter

N = 4


@functools.lru_cache(None)
def setup(obs_mode="local", macro=True, cand_k=48):
    w = build_world("E1b_shenandoah", 75, "static")
    env = F0Adapter(N, w.Rp, obs_mode=obs_mode, macro=macro, cand_k=cand_k)
    return w, env, env.make_params(w)


def _advance(env, S, T=40, seed=0):
    """Random-policy trajectory so candidates, links and beliefs are non-trivial."""
    st, obs = env.reset(jax.random.PRNGKey(seed), S)
    params = ppo.init_params(jax.random.PRNGKey(1), env.spec, ppo.PPOConfig(hidden=16))
    stepj = jax.jit(env.step)
    actj = jax.jit(lambda o, k: ppo.act(params, o, k, env.spec.action_dims, env.spec)[0])
    for i in range(T):
        a = actj(obs, jax.random.PRNGKey(100 + i))
        st, obs, *_ = stepj(st, a, jax.random.PRNGKey(0), S)
    return st, obs, params


@pytest.mark.parametrize("obs_mode", ["local", "central"])
def test_i2_actor_view_ignores_privileged_state(obs_mode):
    w, env, S = setup(obs_mode)
    ast, obs, _ = _advance(env, S)
    st = ast.f0
    k = jax.random.split(jax.random.PRNGKey(7), 8)
    flipc = lambda c: c._replace(true=~c.true, human=~c.human)
    pert = st._replace(
        subj_xy=st.subj_xy + 3.0, subj_hd=st.subj_hd + 1.0, subj_st=(st.subj_st + 1) % 3, subj_in=~st.subj_in,
        in_area0=~st.in_area0, key=k[0], zl=jax.random.normal(k[1], st.zl.shape), obj_xy=st.obj_xy + 1.0,
        c=flipc(st.c), cp=flipc(st.cp), sbd=flipc(st.sbd), tau=st.tau + 5, t_find=st.t_find + 3,
        t_conf=st.t_conf + 3, t_deliv=st.t_deliv + 3, up=~st.up, n_cand=st.n_cand + 1)
    av = jax.jit(env.actor_view)
    cj = jax.jit(env.candidates)
    c1, c2 = cj(F.public_view(st), S), cj(F.public_view(pert), S)
    assert np.array_equal(np.asarray(c1), np.asarray(c2)) and np.array_equal(np.asarray(c1), np.asarray(ast.cand))
    a1 = av(F.public_view(st), S, ast.cmd, ast.decide, ast.cand)
    a2 = av(F.public_view(pert), S, ast.cmd, ast.decide, c2)
    o2 = jax.jit(env.observe)(ast._replace(f0=pert), S)           # full observe path, too
    for x, y in zip(jax.tree_util.tree_leaves(a1), jax.tree_util.tree_leaves(o2.actor)):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    for x, y in zip(jax.tree_util.tree_leaves(a1), jax.tree_util.tree_leaves(a2)):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    # the critic view does change (it is privileged), so the perturbation is not vacuous
    c1, c2 = env.critic_view(st, S), env.critic_view(pert, S)
    assert not np.allclose(np.asarray(c1.glob), np.asarray(c2.glob))


def test_i2_policy_gradient_wrt_critic_is_zero():
    w, env, S = setup()
    st, obs, params = _advance(env, S, T=10)
    k = jax.random.PRNGKey(3)
    f = lambda c: ppo.act(params, obs._replace(critic=c), k, env.spec.action_dims, env.spec)[1].sum()
    g = jax.grad(f)(obs.critic)
    assert all(float(jnp.abs(x).max()) == 0.0 for x in jax.tree_util.tree_leaves(g))


def test_return_equals_f0_outcome_with_baseline_policy():
    """Drive the adapter with W3's tuned-rule policy and the same episode keys as F0's runner: the adapter's summed
    reward must equal F0's own ret and -min(tau*, H) at the primary r_a, episode by episode."""
    w, env, S = setup(macro=False, cand_k=None)
    H, B = env.H, 6
    pp, fl = PO.make_config("proid", PO.arm_grid("proid", False)[0], w, N, False)
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(5), B))
    out = run_batch(S, N, keys, stack([fl] * B), stack([pp] * B), H)
    J = tau_censored(out, H)[:, env.r_idx]
    ppj, flj = jax.tree.map(jnp.asarray, pp), jax.tree.map(jnp.asarray, fl)
    assert not bool(flj.perfect) and not bool(flj.sbd)

    def episode(key):
        st, obs = env.reset(key, S)
        ps = PO.init_pstate(N)

        def body(c, _):
            st, ps, done, ret = c
            fo = F.observe(S, F.public_view(st.f0))
            (typ, reg, alt), ps = PO.baseline_policy(ppj, S, fo, ps)
            a = jnp.stack([typ, reg, alt], -1)
            ns, _, r, d, _ = env.step(st, a, key, S)
            return (ns, ps, done | d, ret + jnp.where(done, 0.0, r)), None

        (st, _, done, ret), _ = jax.lax.scan(body, (st, ps, False, 0.0), None, H)
        return ret, done

    ret, done = jax.jit(jax.vmap(episode))(jnp.asarray(keys))
    ret = np.asarray(ret)
    assert np.asarray(done).all()
    assert np.allclose(ret, out["ret"][:, env.r_idx]), (ret, out["ret"][:, env.r_idx])
    assert np.allclose(-ret, J), (ret, J)
    assert (J < H).any(), "no episode resolved: test would be vacuous"


def test_macro_return_equals_minus_censored_tau():
    """Macro-action mode, random policy: summed reward == -min(tau*, H) read from F0's final state; and the
    command is only changed at decision points."""
    w, env, S = setup()
    H, B = env.H, 8
    params = ppo.init_params(jax.random.PRNGKey(2), env.spec, ppo.PPOConfig(hidden=16))

    def episode(key):
        st, obs = env.reset(key, S)

        def body(c, k):
            st, obs, done, ret, bad = c
            a, _ = ppo.act(params, obs, k, env.spec.action_dims, env.spec)
            ns, nobs, r, d, _ = env.step(st, a, k, S)
            changed = (ns.cmd != st.cmd).any(1) & ~st.decide
            return (ns, nobs, done | d, ret + jnp.where(done, 0.0, r), bad | changed.any()), None

        (st, _, done, ret, bad), _ = jax.lax.scan(body, (st, obs, False, 0.0, False), jax.random.split(key, H))
        return ret, st.f0.tau[env.r_idx], done, bad

    ret, tau, done, bad = jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(9), B))
    ret, tau = np.asarray(ret), np.asarray(tau)
    J = np.where(tau < 0, H, np.minimum(tau, H))
    assert np.asarray(done).all() and not np.asarray(bad).any()
    assert np.allclose(-ret, J), (ret, J)
