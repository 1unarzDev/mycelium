"""T10 helpers: build the exact model for an MVE-B row, MC-evaluate a tabulated DP policy in the JAX env, and
exactly evaluate a learned centralised-actor policy with t10.py's policy evaluation (t10.py is used read-only)."""
import numpy as np
import jax
import jax.numpy as jnp

from optsearch.exact.t10 import T10, comm_agnostic, JOINT
from . import nets
from .t10_env import T10Env, params_from_model

K6 = 6
PRIORS = {"near": np.exp(-np.arange(1, K6 + 1) / 2.0), "flat": np.ones(K6),
          "far": np.exp(np.arange(1, K6 + 1) / 2.0), "bimodal": np.array([3, 1, .3, .3, 1, 3.0])}


def model_from_row(prior, ridge, shadow, pd, H, rd_scale, K=K6, eps=0.1):
    """Same construction as optsearch/scripts/mve_b.py."""
    m = 1 if pd == 1.0 else 3
    rho_b = np.r_[1.0, [0.95 if c <= ridge else shadow for c in range(1, K + 1)]]
    rho_d = np.r_[1.0, 0.95, 0.8, 0.4, 0.1, 0.0, 0.0][:K + 1] * np.r_[1, [rd_scale] * K]
    rho_d[0] = 1.0
    return T10(K=K, H=H, pd=pd, m=m, eps=eps, p=PRIORS[prior], rho_b=rho_b, rho_d=rho_d)


def dp_tables(mdl, which="optimal"):
    """(A1 (H, P2*C), A2 (H, P2, 3), exact value) for the optimal or comm-agnostic policy."""
    if which == "optimal":
        V1, A1, _ = mdl.solve()
        _, A2 = mdl.solve_deliver()
    else:
        perfect = T10(K=mdl.K, H=mdl.H, pd=mdl.pd, m=mdl.m, eps=mdl.eps, p=mdl.p,
                      rho_b=np.ones(mdl.K + 1), rho_d=np.ones(mdl.K + 1))
        _, A1, _ = perfect.solve()
        V2, A2 = mdl.solve_deliver()
        V1, _, _ = mdl.solve(search_policy=A1, V2=V2)
    return A1, A2, mdl.rmst(V1)


def mc_table_policy(mdl, A1, A2, mode, n=200_000, seed=0):
    """MC mean/SE of tau in the JAX env under a DP-tabulated joint policy."""
    env = T10Env(mdl.K, mdl.H, mdl.m, mode=mode, obs_mode="central")
    prm = params_from_model(mdl)
    P, C = mdl.P, mdl.C
    A1j, A2j, J = jnp.asarray(A1), jnp.asarray(A2), jnp.asarray(JOINT)

    def policy(st):
        pair = st.pos[0] * P + st.pos[1]
        nidx = (st.cnt * prm.pw).sum()
        holder = jnp.where(st.hold.all(), 2, jnp.where(st.hold[0], 0, 1))
        tt = jnp.minimum(st.t, mdl.H - 1)
        j = jnp.where(st.hold.any(), A2j[tt, pair, holder], A1j[tt, pair * C + nidx])
        return J[j][:, None]

    def episode(key):
        k0, k1 = jax.random.split(key)
        st, _ = env.reset(k0, prm)

        def stp(c, k):
            st, done, tau = c
            ns, _, _, d, _ = env.step(st, policy(st), k, prm)
            return (ns, done | d, tau + (~done)), None

        (_, _, tau), _ = jax.lax.scan(stp, (st, False, 0), jax.random.split(k1, mdl.H))
        return tau

    tau = np.asarray(jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(seed), n)), float)
    return tau.mean(), tau.std() / np.sqrt(n)


def exact_eval_central(mdl, env, actor_params, batch=65536):
    """Exact RMST of the greedy centralised-actor policy (obs_mode 'central'): tabulate it on every DP state and
    run t10.py's policy evaluation."""
    assert env.obs_mode == "central"
    P, C, H = mdl.P, mdl.C, mdl.H
    P2 = P * P
    dims = env.spec.action_dims

    @jax.jit
    def joint_actions(t, pair, nidx, holder):
        st = env.dp_state_batch(t, pair, nidx, holder)
        aobs = jax.vmap(env.actor_view)(st)
        a = nets.greedy(nets.actor_apply(actor_params, aobs), dims)[..., 0]  # (n, 2)
        return a[:, 0] * 3 + a[:, 1]

    def tab(t, pair, nidx, holder):
        out = []
        for i in range(0, len(t), batch):
            sl = slice(i, i + batch)
            out.append(np.asarray(joint_actions(jnp.asarray(t[sl]), jnp.asarray(pair[sl]), jnp.asarray(nidx[sl]),
                                                jnp.asarray(holder[sl]))))
        return np.concatenate(out)

    S = P2 * C
    tt, ss = np.meshgrid(np.arange(H), np.arange(S), indexing="ij")
    A1 = tab(tt.ravel(), (ss // C).ravel(), (ss % C).ravel(), np.full(tt.size, -1)).reshape(H, S)
    tt, pp, hh = np.meshgrid(np.arange(H), np.arange(P2), np.arange(3), indexing="ij")
    A2 = tab(tt.ravel(), pp.ravel(), np.zeros(tt.size, int), hh.ravel()).reshape(H, P2, 3)
    V2, _ = mdl.solve_deliver(policy=lambda t: A2[t])
    V1, _, _ = mdl.solve(search_policy=A1, V2=V2)
    return mdl.rmst(V1)
