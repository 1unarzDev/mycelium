"""MAPPO-style PPO (CTDE) in pure JAX, fully jitted: rollouts = vmap over envs + lax.scan over time; the whole
training run is one lax.scan over updates, and `train` can be vmapped over seeds.

- Decentralised shared actor pi(a_i | o_i) (nets.actor_apply, ActorObs only), multi-discrete macro-actions.
- Centralised critic V(s_priv) (nets.critic_apply, CriticObs only), team reward.
- Per-agent clipped ratio with the shared team advantage (MAPPO). Undiscounted (gamma = 1) by default: the return
  is exactly -min(tau*, H) = -RMST, no shaping.
- Env contract (README.md): env.spec: EnvSpec; env.reset(key, params) -> (state, Obs);
  env.step(state, actions(N, n_heads), key, params) -> (state, Obs, reward, done, info). params are broadcast,
  never batched (large static arrays are fine).
"""
from dataclasses import dataclass, asdict
import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import nets


@dataclass(frozen=True)
class PPOConfig:
    num_envs: int = 512
    num_steps: int = 64
    total_steps: int = 20_000_000     # env steps (not agent steps)
    lr: float = 5e-4
    anneal_lr: bool = True
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.01
    ent_coef_final: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    epochs: int = 4
    minibatches: int = 4
    hidden: int = 128
    reward_scale: float = 0.1

    @property
    def n_updates(self):
        return self.total_steps // (self.num_envs * self.num_steps)

    def as_dict(self):
        return asdict(self)


def init_params(key, spec, cfg):
    ka, kc = jax.random.split(key)
    return dict(actor=nets.actor_init(ka, spec, cfg.hidden), critic=nets.critic_init(kc, spec, cfg.hidden))


def act(params, obs, key, dims, spec=None):
    """Training-time action selection. Only obs.actor reaches the policy (I2)."""
    logits = nets.actor_apply(params["actor"], obs.actor, spec)
    a = nets.sample(key, logits, dims)
    return a, nets.log_prob(logits, a, dims)


def make_train(env, env_params, cfg: PPOConfig, warm_start=None):
    """warm_start: optional initial params (e.g. behaviour cloning, f0_bc.py); else fresh init."""
    spec = env.spec
    dims = spec.action_dims
    E, T = cfg.num_envs, cfg.num_steps
    n_up = cfg.n_updates
    sched = optax.linear_schedule(cfg.lr, 0.0 if cfg.anneal_lr else cfg.lr, n_up * cfg.epochs * cfg.minibatches)
    tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(sched, eps=1e-5))

    v_reset = jax.vmap(env.reset, in_axes=(0, None))
    v_step = jax.vmap(env.step, in_axes=(0, 0, 0, None))

    v_obs = jax.vmap(env.observe, in_axes=(0, None)) if hasattr(env, "observe") else None
    fast = all(hasattr(env, n) for n in ("step_raw", "reset_raw", "obs_and_state"))
    if fast:
        v_step_raw = jax.vmap(env.step_raw, in_axes=(0, 0, 0, None))
        v_reset_raw = jax.vmap(env.reset_raw, in_axes=(0, None))
        v_os = jax.vmap(env.obs_and_state, in_axes=(0, None))

    def env_step_autoreset(states, actions, key):
        k1, k2 = jax.random.split(key)
        ks = jax.random.split(k1, E)
        if fast:   # env builds the observation once, after the auto-reset selection
            ns, r, d, info = v_step_raw(states, actions, ks, env_params)
            rs = v_reset_raw(jax.random.split(k2, E), env_params)
            sel = lambda x, y: jnp.where(d.reshape(d.shape + (1,) * (x.ndim - 1)), x, y)
            return (*v_os(jax.tree_util.tree_map(sel, rs, ns), env_params), r, d)
        ns, nobs, r, d, info = v_step(states, actions, ks, env_params)
        rs, robs = v_reset(jax.random.split(k2, E), env_params)
        sel = lambda x, y: jnp.where(d.reshape(d.shape + (1,) * (x.ndim - 1)), x, y)
        st = jax.tree_util.tree_map(sel, rs, ns)
        if v_obs is not None:      # observe once on the selected state (the unused obs above are DCE'd by XLA)
            return st, v_obs(st, env_params), r, d
        return st, jax.tree_util.tree_map(sel, robs, nobs), r, d

    def loss_fn(params, mb, ent_coef):
        obs, a, old_lp, adv, ret, old_v = mb
        logits = nets.actor_apply(params["actor"], obs.actor, spec)
        lp = nets.log_prob(logits, a, dims)                         # (B, N)
        ratio = jnp.exp(lp - old_lp)
        adv_n = ((adv - adv.mean()) / (adv.std() + 1e-8))[:, None]
        wd = jnp.ones_like(lp) if obs.actor.decide is None else obs.actor.decide.astype(lp.dtype)
        nd = jnp.maximum(wd.sum(), 1.0)
        pg = -(jnp.minimum(ratio * adv_n, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv_n) * wd).sum() / nd
        v = nets.critic_apply(params["critic"], obs.critic)
        v_cl = old_v + jnp.clip(v - old_v, -cfg.clip, cfg.clip)
        vl = 0.5 * jnp.maximum((v - ret) ** 2, (v_cl - ret) ** 2).mean()
        ent = (nets.entropy(logits, dims) * wd).sum() / nd
        return pg + cfg.vf_coef * vl - ent_coef * ent, (pg, vl, ent)

    def init(key):
        key, kp, kr = jax.random.split(key, 3)
        params = init_params(kp, spec, cfg) if warm_start is None else warm_start
        opt = tx.init(params)
        states, obs = v_reset(jax.random.split(kr, E), env_params)
        return (params, opt, states, obs, jnp.zeros(E), key)

    def update(carry, i_up):
        params, opt, states, obs, ep_len, key = carry
        frac = i_up / n_up
        ent_coef = cfg.ent_coef + (cfg.ent_coef_final - cfg.ent_coef) * frac

        def roll(c, _):
            states, obs, ep_len, key = c
            key, ka, ke = jax.random.split(key, 3)
            a, lp = act(params, obs, ka, dims, spec)
            v = nets.critic_apply(params["critic"], obs.critic)
            ns, nobs, r, d = env_step_autoreset(states, a, ke)
            ep_len = ep_len + 1
            fin = jnp.where(d, ep_len, 0.0)
            ep_len = jnp.where(d, 0.0, ep_len)
            return (ns, nobs, ep_len, key), (obs, a, lp, v, r * cfg.reward_scale, d, fin)

        (states, obs, ep_len, key), traj = jax.lax.scan(roll, (states, obs, ep_len, key), None, T)
        tobs, ta, tlp, tv, tr, td, tfin = traj
        last_v = nets.critic_apply(params["critic"], obs.critic)

        def gae(c, x):
            adv_next, v_next = c
            r, v, d = x
            nd = 1.0 - d
            delta = r + cfg.gamma * v_next * nd - v
            adv = delta + cfg.gamma * cfg.gae_lambda * nd * adv_next
            return (adv, v), adv

        _, adv = jax.lax.scan(gae, (jnp.zeros(E), last_v), (tr, tv, td.astype(jnp.float32)), reverse=True)
        ret = adv + tv
        B = T * E
        flat = lambda x: x.reshape((B,) + x.shape[2:])
        batch = jax.tree_util.tree_map(flat, (tobs, ta, tlp, adv, ret, tv))

        def epoch(c, _):
            params, opt, key = c
            key, kperm = jax.random.split(key)
            perm = jax.random.permutation(kperm, B)
            mbs = jax.tree_util.tree_map(
                lambda x: x[perm].reshape((cfg.minibatches, B // cfg.minibatches) + x.shape[1:]), batch)

            def mb_step(c, mb):
                params, opt = c
                (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(params, mb, ent_coef)
                upd, opt = tx.update(g, opt, params)
                return (optax.apply_updates(params, upd), opt), aux

            (params, opt), aux = jax.lax.scan(mb_step, (params, opt), mbs)
            return (params, opt, key), aux

        (params, opt, key), aux = jax.lax.scan(epoch, (params, opt, key), None, cfg.epochs)
        n_fin = (tfin > 0).sum()
        metrics = dict(ep_len=jnp.where(n_fin > 0, tfin.sum() / jnp.maximum(n_fin, 1), jnp.nan),
                       n_eps=n_fin, pg=aux[0].mean(), vl=aux[1].mean(), ent=aux[2].mean())
        return (params, opt, states, obs, ep_len, key), metrics

    def run(carry, idx):
        """Run updates with global indices idx (for LR/entropy schedules); chunkable for checkpointing."""
        return jax.lax.scan(update, carry, idx)

    def train(key):
        (params, *_), metrics = run(init(key), jnp.arange(n_up))
        return params, metrics

    train.init, train.run, train.n_updates = init, run, n_up
    return train


def make_eval(env, env_params, n_episodes, greedy=True):
    """Monte Carlo RMST of the (greedy) policy: returns per-episode tau (min(tau*, H))."""
    dims = env.spec.action_dims
    H = env.spec.horizon

    def run(params, key):
        k0, k1 = jax.random.split(key)
        states, obs = jax.vmap(env.reset, in_axes=(0, None))(jax.random.split(k0, n_episodes), env_params)

        def stp(c, k):
            states, obs, done, tau = c
            ka, ke = jax.random.split(k)
            logits = nets.actor_apply(params["actor"], obs.actor, env.spec)
            a = nets.greedy(logits, dims) if greedy else nets.sample(ka, logits, dims)
            ns, nobs, r, d, _ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(
                states, a, jax.random.split(ke, n_episodes), env_params)
            tau = tau + (~done)
            return (ns, nobs, done | d, tau), None

        (_, _, done, tau), _ = jax.lax.scan(stp, (states, obs, jnp.zeros(n_episodes, bool),
                                                  jnp.zeros(n_episodes, jnp.int32)), jax.random.split(k1, H))
        return tau

    return jax.jit(run)
