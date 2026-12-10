"""MVE-C runner (PC4): PPO on 6 T10 configs, centralised (CA) and decentralised (DA) actor, 5 seeds each.
Usage: python -m optsearch.learn.mve_c OUT_DIR [--steps N] [--configs c1,c2] [--arms CA,DA] [--seeds 5]"""
import argparse, json, os, time
import numpy as np
import jax

from . import ppo
from .t10_env import T10Env, params_from_model
from .t10_tools import model_from_row, exact_eval_central

CONFIGS = {  # frozen in Docs/Research/optsearch/experiments/freeze/MVE-C.md (MVE-B sweep rows)
    "c1": dict(row=2, prior="near", ridge=2, shadow=0.0, pd=1.0, H=30, rd_scale=1.0),
    "c2": dict(row=6, prior="near", ridge=2, shadow=0.0, pd=0.6, H=30, rd_scale=1.0),
    "c3": dict(row=78, prior="flat", ridge=2, shadow=0.0, pd=0.6, H=30, rd_scale=1.0),
    "c4": dict(row=102, prior="flat", ridge=3, shadow=0.0, pd=0.6, H=30, rd_scale=1.0),
    "c5": dict(row=146, prior="far", ridge=2, shadow=0.0, pd=1.0, H=30, rd_scale=1.0),
    "c6": dict(row=222, prior="bimodal", ridge=2, shadow=0.0, pd=0.6, H=30, rd_scale=1.0),
}
ARMS = {"CA": "central", "DA": "local"}


def run_one(cid, arm, cfg, n_seeds, seed0, n_eval):
    c = {k: v for k, v in CONFIGS[cid].items() if k != "row"}
    mdl = model_from_row(**c)
    opt = mdl.rmst(mdl.solve()[0])
    env = T10Env(mdl.K, mdl.H, mdl.m, mode="dp", obs_mode=ARMS[arm])
    prm = params_from_model(mdl)
    train = jax.jit(jax.vmap(ppo.make_train(env, prm, cfg)))
    keys = jax.random.split(jax.random.PRNGKey(seed0), n_seeds)
    t0 = time.time()
    params, metrics = jax.block_until_ready(train(keys))
    wall = time.time() - t0
    ev = ppo.make_eval(env, prm, n_eval)
    ev_s = ppo.make_eval(env, prm, n_eval, greedy=False)
    res = []
    for s in range(n_seeds):
        ps = jax.tree_util.tree_map(lambda x: x[s], params)
        tau = np.asarray(ev(ps, jax.random.PRNGKey(10_000 + s)), float)
        tau_s = np.asarray(ev_s(ps, jax.random.PRNGKey(20_000 + s)), float)
        r = dict(seed=seed0 + s, mc_mean=tau.mean(), mc_se=tau.std() / np.sqrt(len(tau)),
                 stoch_mc_mean=tau_s.mean(), stoch_mc_se=tau_s.std() / np.sqrt(len(tau_s)))
        if arm == "CA":
            r["exact"] = exact_eval_central(mdl, env, ps["actor"])
        r["rmst"] = r.get("exact", r["mc_mean"])
        r["gap_pct"] = 100 * (r["rmst"] - opt) / opt
        res.append(r)
    curve = np.asarray(metrics["ep_len"])                      # (seeds, updates) stochastic-policy episode length
    steps = cfg.num_envs * cfg.num_steps * cfg.n_updates * n_seeds
    return dict(config=cid, arm=arm, optimum=opt, seeds=res, wall_s=wall, env_steps_total=steps,
                env_steps_per_s=steps / wall, curve=curve.tolist(),
                curve_x=(np.arange(curve.shape[1]) + 1) * cfg.num_envs * cfg.num_steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=20_000_000)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--arms", default="CA,DA")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--n_eval", type=int, default=200_000)
    ap.add_argument("--num_envs", type=int, default=2048)
    ap.add_argument("--ent", type=float, default=0.01)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = ppo.PPOConfig(total_steps=a.steps, num_envs=a.num_envs, ent_coef=a.ent)
    json.dump(dict(ppo=cfg.as_dict(), n_updates=cfg.n_updates, configs={k: CONFIGS[k] for k in a.configs.split(",")},
                   arms=a.arms.split(","), seeds=a.seeds, seed0=a.seed0, n_eval=a.n_eval),
              open(os.path.join(a.out, "run_config.json"), "w"), indent=1)
    for cid in a.configs.split(","):
        for arm in a.arms.split(","):
            r = run_one(cid, arm, cfg, a.seeds, a.seed0, a.n_eval)
            r["curve_x"] = r["curve_x"].tolist()
            json.dump(r, open(os.path.join(a.out, f"{cid}_{arm}.json"), "w"), default=float)
            g = [s["gap_pct"] for s in r["seeds"]]
            print(f"{cid} {arm}: opt {r['optimum']:.3f} gaps% {np.round(g, 2)} mean {np.mean(g):.2f} "
                  f"wall {r['wall_s']:.0f}s {r['env_steps_per_s']/1e6:.2f}M steps/s", flush=True)


if __name__ == "__main__":
    main()
