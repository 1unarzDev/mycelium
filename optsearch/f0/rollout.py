"""Batched rollouts: one jit per (N, Rp); episodes vmapped with per-episode keys, flags and policy params."""
import functools
import jax
import jax.numpy as jnp
import numpy as np
from . import env as E
from .policies import baseline_policy, init_pstate, PolicyParams


LOG_BINS = False      # G3 section 8.1: add per-30-min contact bins to the rollout summary (outcomes unaffected)


def _summary(st: E.State):
    extra = dict(conn_bins=st.conn_bins, fly_bins=st.fly_bins) if LOG_BINS else {}
    return dict(**extra, tau=st.tau, t_find=st.t_find, t_conf=st.t_conf, t_deliv=st.t_deliv, nfd=st.nfd, n_cand=st.n_cand,
                conn_steps=st.conn_steps, fly_steps=st.fly_steps, disp_n=st.disp_n, disp_c=st.disp_c,
                disp_p=st.disp_p, cal_n=st.cal_n, cal_hit=st.cal_hit, cal_p=st.cal_p, in_area0=st.in_area0,
                subj_in=st.subj_in)


@functools.lru_cache(maxsize=None)
def make_runner(N, H, policy=None):
    pol = policy or baseline_policy

    def episode(S, key, flags, prm):
        st = E.reset(key, S, N, flags)
        ps = init_pstate(N)

        def body(carry, _):
            st, ps = carry
            obs = E.observe(S, E.public_view(st))
            (typ, reg, alt), ps = pol(prm, S, obs, ps)
            st, info = E.step(S, st, E.Act(typ, reg, alt))
            if E.elim_enabled(S):                     # OP-9 screen only (trace-time): log the elimination probability
                return (st, ps), (info["reward"], info["p_el"])
            return (st, ps), info["reward"]

        (st, ps), rew = jax.lax.scan(body, (st, ps), None, length=H)
        out = _summary(st)
        if E.elim_enabled(S):
            rew, p_el = rew
            out["elim_peak"] = p_el.max()
        out["ret"] = rew.sum(0)
        return out

    return jax.jit(jax.vmap(episode, in_axes=(None, 0, 0, 0)))


def run_batch(S, N, keys, flags, prms, H, chunk=None):
    """keys (B, 2); flags / prms: pytrees with leading B. Returns dict of numpy arrays."""
    fn = make_runner(N, H)
    B = keys.shape[0]
    chunk = chunk or B
    outs = []
    for s in range(0, B, chunk):
        sl = slice(s, min(B, s + chunk))
        o = fn(S, keys[sl], jax.tree.map(lambda x: x[sl], flags), jax.tree.map(lambda x: x[sl], prms))
        outs.append(jax.tree.map(np.asarray, o))
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def stack(trees):
    return jax.tree.map(lambda *xs: np.stack(xs), *trees)


def tau_censored(out, H):
    """min(tau*, H) per episode and r_a: (B, NR)."""
    tau = out["tau"]
    return np.where(tau < 0, H, np.minimum(tau, H)).astype(np.float64)
