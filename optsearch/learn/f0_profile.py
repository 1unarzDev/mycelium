"""Profile the F0 step + adapter + learner at a given cell shape: per-component time (vmapped over E envs) and XLA
cost analysis (flops, bytes accessed). usage: python -m optsearch.learn.f0_profile --site E5b_columbia --area 95
--motion fast --N 64 --E 8"""
import argparse, json, time
import numpy as np
import jax, jax.numpy as jnp
from optsearch.f0 import env as F
from optsearch.f0.world import build_world
from optsearch.learn import ppo, nets
from optsearch.learn.f0_adapter import F0Adapter


def timeit(f, *args, n=5):
    out = f(*args)
    jax.block_until_ready(out)
    t0 = time.time()
    for _ in range(n):
        out = f(*args)
    jax.block_until_ready(out)
    return (time.time() - t0) / n


def cost(f, *args):
    try:
        c = jax.jit(f).lower(*args).compile().cost_analysis()
        c = c[0] if isinstance(c, (list, tuple)) else c
        return dict(gflop=round(c.get("flops", 0) / 1e9, 3), gbytes=round(c.get("bytes accessed", 0) / 1e9, 3))
    except Exception as e:
        return dict(err=repr(e)[:80])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="E5b_columbia")
    ap.add_argument("--area", type=int, default=95)
    ap.add_argument("--motion", default="fast")
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--E", type=int, default=8)
    ap.add_argument("--T", type=int, default=8)
    a = ap.parse_args()
    w = build_world(a.site, a.area, a.motion, rf=(True, True, True))
    N, E = a.N, a.E
    env = F0Adapter(N, w.Rp, macro=False, cand_k=48)
    S = env.make_params(w)
    keys = jax.random.split(jax.random.PRNGKey(0), E)
    st, obs = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))(keys, S)
    params = ppo.init_params(jax.random.PRNGKey(1), env.spec, ppo.PPOConfig(hidden=64))
    act = jnp.zeros((E, N, 3), jnp.int32).at[..., 0].set(F.SEARCH).at[..., 1].set(3)
    # advance a bit so beliefs/candidates are non-trivial
    stepj = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    for i in range(20):
        st, obs, *_ = stepj(st, act, keys, S)
    f0s = st.f0
    acts = F.Act(typ=act[..., 0], reg=act[..., 1], alt=act[..., 2])
    comps = {
        "f0.step": (jax.vmap(F.step, in_axes=(None, 0, 0)), (S, f0s, acts)),
        "f0.observe(public_view)": (jax.vmap(lambda s: F.observe(S, F.public_view(s))), (f0s,)),
        "f0.privileged": (jax.vmap(lambda s: F.privileged(S, s)), (f0s,)),
        "adapter.step_raw": (jax.vmap(env.step_raw, in_axes=(0, 0, 0, None)), (st, act, keys, S)),
        "adapter.obs_and_state": (jax.vmap(env.obs_and_state, in_axes=(0, None)), (st, S)),
        "adapter.critic_view": (jax.vmap(env.critic_view, in_axes=(0, None)), (f0s, S)),
        "actor forward": (lambda o: nets.actor_apply(params["actor"], o.actor, env.spec), (obs,)),
        "critic forward": (lambda o: nets.critic_apply(params["critic"], o.critic), (obs,)),
    }
    res = {}
    for k, (f, args) in comps.items():
        fj = jax.jit(f)
        res[k] = dict(ms_per_env_step=round(1000 * timeit(fj, *args) / E, 4), **cost(f, *args))
        print(k, res[k], flush=True)
    # one full PPO update (rollout T steps x E envs + 4 epochs), amortised per env step
    cfg = ppo.PPOConfig(num_envs=E, num_steps=a.T, total_steps=E * a.T * 3, hidden=64, reward_scale=0.01)
    tr = ppo.make_train(env, S, cfg)
    run = jax.jit(tr.run)
    carry = tr.init(jax.random.PRNGKey(0))
    carry, _ = run(carry, jnp.arange(0, 1))
    jax.block_until_ready(carry[0])
    t0 = time.time()
    carry, _ = run(carry, jnp.arange(1, 3))
    jax.block_until_ready(carry[0])
    res["ppo update (per env step)"] = dict(ms_per_env_step=round(1000 * (time.time() - t0) / (2 * E * a.T), 4))
    print("ppo", res["ppo update (per env step)"], flush=True)
    sz = sum(x.size * x.dtype.itemsize for x in jax.tree_util.tree_leaves(f0s)) / E / 1e6
    res["f0_state_mb_per_env"] = round(sz, 2)
    res["shape"] = dict(N=N, Rp=w.Rp, R=w.R, E=E, device=str(jax.devices()[0]))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
