"""Behaviour-cloning warm start on F0 (method family E: imitate the tuned rule, then PPO fine-tune).

The F0 reward is sparse (random policies almost never produce a correct dispatch within H; tuned rules do in about
a third of episodes at N = 8), so PPO from scratch gets no signal at pilot budgets. This trainer rolls out W3's
parameterised rule (optsearch/f0/policies.baseline_policy, any arm config) through the adapter with macro=False,
and fits (i) the actor to the rule's per-step actions (NLL; the region head only when the rule's type is
SEARCH/RELAY; samples whose label is illegal under the action mask are dropped) and (ii) the centralised critic to
the rule's returns (GAE targets), so PPO fine-tuning starts with a calibrated critic.
The actor still sees only ActorObs (I2); the rule sees F0's public Obs (also no privileged fields).
"""
import jax
import jax.numpy as jnp
import optax

from optsearch.f0 import env as F
from optsearch.f0 import policies as PO
from . import nets, ppo


def make_bc_train(env, S, pp, cfg: ppo.PPOConfig, n_updates):
    assert not env.macro, "BC labels are per-step rule actions: use F0Adapter(macro=False)"
    spec, dims = env.spec, env.spec.action_dims
    E, T, N = cfg.num_envs, cfg.num_steps, env.N
    tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr, eps=1e-5))
    v_reset = jax.vmap(env.reset, in_axes=(0, None))
    v_step_ids = jax.vmap(lambda st, a, k, S_: env.step_raw(st, a, k, S_, ids=True), in_axes=(0, 0, 0, None))
    v_reset_raw = jax.vmap(env.reset_raw, in_axes=(0, None))
    v_os = jax.vmap(env.obs_and_state, in_axes=(0, None))
    v_obs = jax.vmap(env.observe, in_axes=(0, None))
    rule = jax.vmap(lambda st, ps: PO.baseline_policy(pp, S, F.observe(S, F.public_view(st.f0)), ps))
    ps0 = jax.vmap(lambda _: PO.init_pstate(N))(jnp.arange(E))

    def loss_fn(params, mb):
        obs, a, ret, present = mb
        logits = nets.actor_apply(params["actor"], obs.actor, spec)
        lt, lr_, la = nets.split_heads(logits, dims)
        lp = lambda l, y: jnp.take_along_axis(jax.nn.log_softmax(l), y[..., None], -1)[..., 0]
        legal = lambda l, y: jnp.take_along_axis(l, y[..., None], -1)[..., 0] > -1e8
        use_reg = (a[..., 0] == F.SEARCH) | (a[..., 0] == F.RELAY)
        ok = legal(lt, a[..., 0]) & legal(la, a[..., 2]) & ((legal(lr_, a[..., 1]) & present) | ~use_reg)
        nll = -(lp(lt, a[..., 0]) + lp(la, a[..., 2]) + jnp.where(use_reg, lp(lr_, a[..., 1]), 0.0))
        w = ok.astype(jnp.float32)
        bc = (jnp.where(ok, nll, 0.0)).sum() / jnp.maximum(w.sum(), 1.0)
        v = nets.critic_apply(params["critic"], obs.critic)
        vl = 0.5 * ((v - ret) ** 2).mean()
        acc = ((nets.greedy(logits, dims)[..., 0] == a[..., 0]) * w).sum() / jnp.maximum(w.sum(), 1.0)
        return bc + cfg.vf_coef * vl, (bc, vl, acc, w.mean())

    def train(key):
        key, kp, kr = jax.random.split(key, 3)
        params = ppo.init_params(kp, spec, cfg)
        opt = tx.init(params)
        states, obs = v_reset(jax.random.split(kr, E), S)

        def update(carry, _):
            params, opt, states, obs, ps, key = carry

            def roll(c, _):
                states, obs, ps, key = c
                key, k1, k2 = jax.random.split(key, 3)
                (typ, reg, alt), ps = rule(states, ps)
                slot, present = jax.vmap(env.region_to_slot)(states, jnp.clip(reg, 0, env.Rp - 1).astype(jnp.int32))
                a = jnp.stack([typ, slot, alt], -1).astype(jnp.int32)
                v = nets.critic_apply(params["critic"], obs.critic)
                # the env executes the rule's exact command (region id), even when it is not in the candidate list
                ns, r, d, _ = v_step_ids(states, jnp.stack([typ, reg, alt], -1).astype(jnp.int32),
                                         jax.random.split(k1, E), S)
                rs = v_reset_raw(jax.random.split(k2, E), S)
                sel = lambda x, y: jnp.where(d.reshape(d.shape + (1,) * (x.ndim - 1)), x, y)
                ns = jax.tree_util.tree_map(sel, rs, ns)
                ps = jax.tree_util.tree_map(sel, ps0, ps)
                ns, nobs = v_os(ns, S)
                return (ns, nobs, ps, key), (obs, a, v, r * cfg.reward_scale, d, present)

            (states, obs, ps, key), (tobs, ta, tv, tr, td, tpr) = jax.lax.scan(roll, (states, obs, ps, key), None, T)
            last_v = nets.critic_apply(params["critic"], obs.critic)

            def gae(c, x):
                adv_next, v_next = c
                r, v, d = x
                nd = 1.0 - d
                delta = r + v_next * nd - v
                adv = delta + cfg.gae_lambda * nd * adv_next
                return (adv, v), adv

            _, adv = jax.lax.scan(gae, (jnp.zeros(E), last_v), (tr, tv, td.astype(jnp.float32)), reverse=True)
            B = T * E
            batch = jax.tree_util.tree_map(lambda x: x.reshape((B,) + x.shape[2:]), (tobs, ta, adv + tv, tpr))

            def epoch(c, _):
                params, opt, key = c
                key, kperm = jax.random.split(key)
                perm = jax.random.permutation(kperm, B)
                mbs = jax.tree_util.tree_map(
                    lambda x: x[perm].reshape((cfg.minibatches, B // cfg.minibatches) + x.shape[1:]), batch)

                def mb_step(c, mb):
                    params, opt = c
                    (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(params, mb)
                    upd, opt = tx.update(g, opt, params)
                    return (optax.apply_updates(params, upd), opt), aux

                (params, opt), aux = jax.lax.scan(mb_step, (params, opt), mbs)
                return (params, opt, key), aux

            (params, opt, key), aux = jax.lax.scan(epoch, (params, opt, key), None, cfg.epochs)
            m = dict(bc_nll=aux[0].mean(), vl=aux[1].mean(), typ_acc=aux[2].mean(), legal=aux[3].mean(),
                     reg_in_cand=tpr.mean())
            return (params, opt, states, obs, ps, key), m

        (params, *_), metrics = jax.lax.scan(update, (params, opt, states, obs, ps0, key), None, n_updates)
        return params, metrics

    return train
