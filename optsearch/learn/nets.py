"""Plain-JAX networks (no flax): shared decentralised actor (DeepSets over teammates) and centralised critic.

Actor  pi(a_i | o_i): h_s = f(self_i); h_j = g([others_ij, h_s]); pooled = [mean_j h_j, max_j h_j] over valid j;
       logits = head([h_s, pooled]).  Permutation-invariant over teammates, parameter-shared across drones, so the
       same weights run for any N.
Critic V(s): h = phi(agents_k) pooled (mean, max) over all drones k, concat glob -> MLP -> scalar.
"""
import jax
import jax.numpy as jnp
import numpy as np


def _dense(key, din, dout, scale):
    return dict(w=jax.nn.initializers.orthogonal(scale)(key, (din, dout)), b=jnp.zeros(dout))


def mlp_init(key, sizes, out_scale=np.sqrt(2)):
    ks = jax.random.split(key, len(sizes) - 1)
    return [_dense(k, a, b, np.sqrt(2) if i < len(sizes) - 2 else out_scale)
            for i, (k, a, b) in enumerate(zip(ks, sizes[:-1], sizes[1:]))]


def mlp_apply(layers, x, final_act=False):
    for i, l in enumerate(layers):
        x = x @ l["w"] + l["b"]
        if i < len(layers) - 1 or final_act:
            x = jnp.tanh(x)
    return x


def _pool(h, mask):
    """h (..., M, H), mask (..., M) -> (..., 2H) masked mean and max; zeros when no valid slot."""
    m = mask[..., None].astype(h.dtype)
    cnt = m.sum(-2)
    mean = (h * m).sum(-2) / jnp.maximum(cnt, 1.0)
    mx = jnp.where(m > 0, h, -1e9).max(-2)
    mx = jnp.where(cnt > 0, mx, 0.0)
    return jnp.concatenate([mean, mx], -1)


def actor_init(key, spec, hidden=128):
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    ptr = getattr(spec, "pointer_head", -1)
    A = int(sum(spec.action_dims)) - (spec.action_dims[ptr] if ptr >= 0 else 0)
    p = dict(enc_self=mlp_init(k1, [spec.self_dim, hidden, hidden]),
             enc_other=mlp_init(k2, [spec.other_dim + hidden, hidden, hidden]),
             head=mlp_init(k3, [3 * hidden, hidden, A], out_scale=0.01))
    if ptr >= 0:   # per-entity scoring head: score_k = w . tanh(W_e e_k + W_c ctx + b)
        sh = min(hidden, 32)       # per-entity width: the scoring head runs N x R times per step, keep it narrow
        p["score"] = dict(e=_dense(k4, spec.ent_dim, sh, np.sqrt(2)), c=_dense(k5, 3 * hidden, sh, np.sqrt(2)),
                          out=mlp_init(k6, [sh, 1], out_scale=0.01))
    return p


def actor_apply(p, aobs, spec=None):
    """aobs: ActorObs with leading dims (..., N). Returns masked logits (..., N, sum(action_dims)).
    Takes ONLY the actor view (I2). `spec` is needed only for a pointer head (static head layout)."""
    hs = mlp_apply(p["enc_self"], aobs.self, final_act=True)
    if aobs.others.shape[-2] > 0:
        hs_b = jnp.broadcast_to(hs[..., None, :], aobs.others.shape[:-1] + hs.shape[-1:])
        ho = mlp_apply(p["enc_other"], jnp.concatenate([aobs.others, hs_b], -1), final_act=True)
        pooled = _pool(ho, aobs.others_mask)
    else:
        pooled = jnp.zeros(hs.shape[:-1] + (2 * hs.shape[-1],))
    ctx = jnp.concatenate([hs, pooled], -1)
    logits = mlp_apply(p["head"], ctx)
    ptr = getattr(spec, "pointer_head", -1) if spec is not None else -1
    if ptr >= 0:
        sc = p["score"]
        z = jnp.tanh(aobs.ents @ sc["e"]["w"] + (ctx @ sc["c"]["w"] + sc["c"]["b"])[..., None, :] + sc["e"]["b"])
        score = mlp_apply(sc["out"], z)[..., 0]                                  # (..., N, R)
        i0 = int(sum(spec.action_dims[:ptr]))
        logits = jnp.concatenate([logits[..., :i0], score, logits[..., i0:]], -1)
    return jnp.where(aobs.action_mask, logits, -1e9)


def critic_init(key, spec, hidden=128):
    k1, k2 = jax.random.split(key)
    return dict(enc=mlp_init(k1, [spec.agent_dim, hidden, hidden]),
                head=mlp_init(k2, [2 * hidden + spec.glob_dim, hidden, hidden, 1], out_scale=1.0))


def critic_apply(p, cobs):
    h = mlp_apply(p["enc"], cobs.agents, final_act=True)
    pooled = _pool(h, jnp.ones(h.shape[:-1], bool))
    return mlp_apply(p["head"], jnp.concatenate([pooled, cobs.glob], -1))[..., 0]


# ---------- multi-discrete action distribution ----------
def split_heads(logits, dims):
    out, i = [], 0
    for d in dims:
        out.append(logits[..., i:i + d]); i += d
    return out


def sample(key, logits, dims):
    ks = jax.random.split(key, len(dims))
    return jnp.stack([jax.random.categorical(k, l) for k, l in zip(ks, split_heads(logits, dims))], -1)


def greedy(logits, dims):
    return jnp.stack([l.argmax(-1) for l in split_heads(logits, dims)], -1)


def log_prob(logits, actions, dims):
    lp = 0.0
    for h, l in enumerate(split_heads(logits, dims)):
        ls = jax.nn.log_softmax(l)
        lp = lp + jnp.take_along_axis(ls, actions[..., h:h + 1], -1)[..., 0]
    return lp


def entropy(logits, dims):
    e = 0.0
    for l in split_heads(logits, dims):
        ls = jax.nn.log_softmax(l)
        e = e - (jnp.exp(ls) * ls).sum(-1)
    return e
