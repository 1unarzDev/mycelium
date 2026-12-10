"""F0 pipeline smoke: [BC warm start from a tuned-rule arm] -> PPO on one F0 world. Pipeline/throughput check only;
no scientific conclusion. Usage:
  python -m optsearch.learn.f0_smoke OUT [--site E1b_shenandoah --area 75 --motion static --N 8 --obs local
         --bc_steps 1000000 --bc_arm proid --steps 2000000 --envs 128 --T 32 --macro 0]"""
import argparse, json, os, time, resource
import numpy as np
import jax

from optsearch.f0.world import build_world
from optsearch.f0 import policies as PO
from optsearch.f0.rollout import run_batch, stack, tau_censored
from . import ppo
from .f0_adapter import F0Adapter
from .f0_bc import make_bc_train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--site", default="E1b_shenandoah")
    ap.add_argument("--area", type=int, default=75)
    ap.add_argument("--motion", default="static")
    ap.add_argument("--N", type=int, default=8)
    ap.add_argument("--H", type=int, default=480)
    ap.add_argument("--bc_steps", type=int, default=0)
    ap.add_argument("--bc_arm", default="proid")
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--T", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--macro", type=int, default=1)
    ap.add_argument("--obs", default="local")
    ap.add_argument("--n_eval", type=int, default=256)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    w = build_world(a.site, a.area, a.motion)
    env = F0Adapter(a.N, w.Rp, H=a.H, obs_mode=a.obs, macro=bool(a.macro))
    S = env.make_params(w)
    res = dict(args=vars(a))
    key = jax.random.PRNGKey(0)
    warm = None
    if a.bc_steps:
        pp, fl = PO.make_config(a.bc_arm, PO.arm_grid(a.bc_arm, w.mobile)[0], w, a.N, w.mobile)
        assert not fl.perfect and not fl.sbd
        bcfg = ppo.PPOConfig(num_envs=a.envs, num_steps=a.T, hidden=a.hidden, reward_scale=0.01, lr=1e-3,
                             epochs=2, minibatches=4)
        nb = a.bc_steps // (a.envs * a.T)
        envb = F0Adapter(a.N, w.Rp, H=a.H, obs_mode=a.obs, macro=False)
        bc = jax.jit(make_bc_train(envb, S, jax.tree.map(jax.numpy.asarray, pp), bcfg, nb))
        t0 = time.time()
        warm, bm = jax.block_until_ready(bc(key))
        res["bc"] = dict(updates=nb, wall_s=time.time() - t0, env_steps=nb * a.envs * a.T,
                         **{k: np.asarray(v)[[0, nb // 2, -1]].round(4).tolist() for k, v in bm.items()})
        print("BC", res["bc"], flush=True)
    cfg = ppo.PPOConfig(num_envs=a.envs, num_steps=a.T, total_steps=a.steps, hidden=a.hidden, reward_scale=0.01,
                        lr=a.lr, gae_lambda=0.99, minibatches=4, epochs=4)
    ev = ppo.make_eval(env, S, a.n_eval)
    evs = ppo.make_eval(env, S, a.n_eval, greedy=False)
    ekey = jax.random.PRNGKey(99)
    if warm is not None:
        res["bc_eval_greedy"] = float(np.asarray(ev(warm, ekey)).mean())
        res["bc_eval_stoch"] = float(np.asarray(evs(warm, ekey)).mean())
    if a.steps:
        train = jax.jit(ppo.make_train(env, S, cfg, warm_start=warm))
        t0 = time.time()
        lowered = train.lower(key).compile()
        res["compile_s"] = time.time() - t0
        t0 = time.time()
        params, metrics = jax.block_until_ready(lowered(key))
        wall = time.time() - t0
        steps = cfg.num_envs * cfg.num_steps * cfg.n_updates
        curve = np.asarray(metrics["ep_len"])
        res.update(ppo=cfg.as_dict(), n_updates=cfg.n_updates, train_wall_s=wall, env_steps=steps,
                   env_steps_per_s=steps / wall, agent_steps_per_s=steps * a.N / wall,
                   eval_greedy=float(np.asarray(ev(params, ekey)).mean()),
                   eval_stoch=float(np.asarray(evs(params, ekey)).mean()),
                   curve=curve.tolist(), ent=np.asarray(metrics["ent"]).tolist())
    # reference: the BC source rule on the same eval keys (F0's own runner)
    pp, fl = PO.make_config(a.bc_arm, PO.arm_grid(a.bc_arm, w.mobile)[0], w, a.N, w.mobile)
    keys = np.asarray(jax.random.split(ekey, a.n_eval))
    out = run_batch(S, a.N, keys, stack([fl] * a.n_eval), stack([pp] * a.n_eval), a.H, chunk=128)
    res["rule_J"] = float(tau_censored(out, a.H)[:, env.r_idx].mean())
    res["max_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    tag = f"{a.site}_N{a.N}_{a.obs}_bc{a.bc_steps // 1000}k_rl{a.steps // 1000}k_m{a.macro}"
    json.dump(res, open(os.path.join(a.out, f"smoke_{tag}.json"), "w"))
    print({k: v for k, v in res.items() if k not in ("curve", "ent", "ppo", "args")}, flush=True)


if __name__ == "__main__":
    main()
