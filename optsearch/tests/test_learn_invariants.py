"""I2: the actor cannot access privileged fields. Checked three ways:
 (a) structural: the policy's logits/actions are unchanged when every privileged (critic) field is randomised;
 (b) gradient: d logits / d critic-obs == 0 through the training-time action path;
 (c) env: in local mode the actor view of two states differing only in privileged fields (true target x, global
     counts, link draws) is identical, after the same action/key sequence (no detection on the path)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from optsearch.learn import ppo, nets
from optsearch.learn.t10_env import T10Env, params_from_model
from optsearch.learn.t10_tools import model_from_row


def _setup(obs_mode):
    mdl = model_from_row("near", 2, 0.0, 1.0, 30, 1.0)
    env = T10Env(mdl.K, mdl.H, mdl.m, mode="true", obs_mode=obs_mode)
    prm = params_from_model(mdl)
    params = ppo.init_params(jax.random.PRNGKey(0), env.spec, ppo.PPOConfig(hidden=32))
    return mdl, env, prm, params


@pytest.mark.parametrize("obs_mode", ["local", "central"])
def test_actor_ignores_critic_fields(obs_mode):
    _, env, prm, params = _setup(obs_mode)
    st, obs = env.reset(jax.random.PRNGKey(1), prm)
    noisy = obs._replace(critic=jax.tree_util.tree_map(
        lambda x: jax.random.normal(jax.random.PRNGKey(2), x.shape) * 100, obs.critic))
    k = jax.random.PRNGKey(3)
    a1, lp1 = ppo.act(params, obs, k, env.spec.action_dims)
    a2, lp2 = ppo.act(params, noisy, k, env.spec.action_dims)
    assert np.array_equal(a1, a2) and np.allclose(lp1, lp2)
    g = jax.grad(lambda c: ppo.act(params, obs._replace(critic=c), k, env.spec.action_dims)[1].sum())(
        jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), obs.critic))
    assert all(float(jnp.abs(x).max()) == 0.0 for x in jax.tree_util.tree_leaves(g))


def test_local_view_independent_of_privileged_state():
    mdl, env, prm, _ = _setup("local")
    st, _ = env.reset(jax.random.PRNGKey(0), prm)
    sA = st._replace(x=jnp.int32(mdl.K + 1))          # target outside
    sB = st._replace(x=jnp.int32(mdl.K))              # target in the last cell (never reached below)
    acts = [2, 2, 1, 0, 2, 1, 1, 0]                   # stays within cells 0..3
    for i, a in enumerate(acts):
        k = jax.random.PRNGKey(10 + i)
        act = jnp.array([[a], [2 - a]])
        sA, oA, *_ = env.step(sA, act, k, prm)
        sB, oB, *_ = env.step(sB, act, k, prm)
        for xa, xb in zip(jax.tree_util.tree_leaves(oA.actor), jax.tree_util.tree_leaves(oB.actor)):
            assert np.array_equal(np.asarray(xa), np.asarray(xb))
        # perturb the privileged global counts / link draws directly: actor view must not move
        sC = sA._replace(cnt=jnp.zeros_like(sA.cnt) + 1, up=~sA.up, x=jnp.int32(1))
        for xa, xc in zip(jax.tree_util.tree_leaves(env.actor_view(sA)), jax.tree_util.tree_leaves(env.actor_view(sC))):
            assert np.array_equal(np.asarray(xa), np.asarray(xc))


def test_permutation_equivariance_over_teammates():
    """Shared actor: permuting teammate slots leaves each drone's logits unchanged (DeepSets)."""
    from optsearch.learn.iface import ActorObs, EnvSpec
    spec = EnvSpec(n_agents=4, self_dim=5, other_dim=3, n_others=3, glob_dim=2, agent_dim=2, action_dims=(4, 2),
                   horizon=10)
    p = nets.actor_init(jax.random.PRNGKey(0), spec, 16)
    k = jax.random.split(jax.random.PRNGKey(1), 2)
    ao = ActorObs(self=jax.random.normal(k[0], (4, 5)), others=jax.random.normal(k[1], (4, 3, 3)),
                  others_mask=jnp.array([[1, 1, 0]] * 4, bool), action_mask=jnp.ones((4, 6), bool))
    perm = jnp.array([2, 0, 1])
    ao2 = ao._replace(others=ao.others[:, perm], others_mask=ao.others_mask[:, perm])
    assert np.allclose(nets.actor_apply(p, ao), nets.actor_apply(p, ao2), atol=1e-5)
