"""PPO smoke: a short run on T10 (c1) improves RMST well below a random policy and runs vmapped over seeds."""
import jax
import numpy as np
from optsearch.learn import ppo
from optsearch.learn.t10_env import T10Env, params_from_model
from optsearch.learn.t10_tools import model_from_row


def test_ppo_learns_on_t10():
    mdl = model_from_row("near", 2, 0.0, 1.0, 30, 1.0)
    env = T10Env(mdl.K, mdl.H, mdl.m, mode="dp", obs_mode="central")
    prm = params_from_model(mdl)
    cfg = ppo.PPOConfig(num_envs=256, num_steps=32, total_steps=256 * 32 * 60, hidden=64)
    train = jax.jit(jax.vmap(ppo.make_train(env, prm, cfg)))
    params, metrics = train(jax.random.split(jax.random.PRNGKey(0), 2))
    ev = ppo.make_eval(env, prm, 20000)
    tau = np.asarray(ev(jax.tree_util.tree_map(lambda x: x[0], params), jax.random.PRNGKey(1)))
    first = float(np.nanmean(np.asarray(metrics["ep_len"])[:, :3]))
    assert tau.mean() < first - 1.5, (tau.mean(), first)
