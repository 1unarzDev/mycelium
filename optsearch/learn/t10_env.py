"""JAX port of T10 v1 (optsearch/exact/t10.py): 2 drones + base on a line of K cells, iid links, one relay hop.

Dynamics (identical to t10.py and its MC test): each step both drones move -1/0/+1 (clipped to [0, K]), t += 1,
then look at their new cell (cell 0 = base, no look); look counts per cell are capped at m. Before any detection:
  mode "true": static target x ~ p (outside w.p. eps); drone in cell x detects w.p. pd.
  mode "dp"  : outcomes sampled from the DP's own capped-count posterior post[n] (identical in law to "true" when
               pd == 1; for pd < 1 it is exactly the model the DP solves, so the DP value is the env's optimum).
After a detection the holder set (A, B or both) is fixed. At the start of every following step links are drawn
(base link of a drone in cell c up w.p. rho_b[c], D2D up w.p. rho_d[|a-b|]) and delivery succeeds if a holder's base
link is up or (holder A/B only) D2D and the other drone's base link are up. Episode ends at delivery or t = H;
reward -1 per step, so return = -min(tau*, H) (RMST, no proxy).

Information (actor views; the critic gets everything below plus privileged state):
  obs_mode "local"  : own position, t, own holder flag, known looked cells (own looks + teammate looks as of last
                      sync); teammate last-heard position, holder flag, age. Sync when D2D is up or both drones'
                      base links are up (the base relays).
  obs_mode "central": full non-privileged joint state (both positions, global counts, holder flags, t): the MMDP's
                      information (R15 control). Counts are zeroed once a detection exists (irrelevant afterwards),
                      so the central greedy policy is a function of the DP state and can be evaluated exactly.
"""
import itertools
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np

from .iface import ActorObs, CriticObs, Obs, EnvSpec


class T10Params(NamedTuple):
    p: jnp.ndarray        # (K,) prior mass per cell (sums to 1 - eps)
    eps: jnp.ndarray
    pd: jnp.ndarray
    rho_b: jnp.ndarray    # (K+1,)
    rho_d: jnp.ndarray    # (K+1,)
    post: jnp.ndarray     # (C, K) DP posterior per capped-count index
    pw: jnp.ndarray       # (K,) place values of the count index


class T10State(NamedTuple):
    t: jnp.ndarray
    pos: jnp.ndarray      # (2,)
    cnt: jnp.ndarray      # (K,) global look counts, capped at m
    own: jnp.ndarray      # (2, K) own look counts, capped
    x: jnp.ndarray        # target cell 1..K, K+1 = outside (privileged; unused in mode dp)
    hold: jnp.ndarray     # (2,) bool
    l_pos: jnp.ndarray    # (2,) drone i's last-heard position of its teammate
    l_hold: jnp.ndarray   # (2,) teammate holder flag as last heard
    l_own: jnp.ndarray    # (2, K) teammate own counts as last heard
    age: jnp.ndarray      # (2,) steps since last sync
    up: jnp.ndarray       # (3,) links drawn at this step start: base-A, base-B, D2D (privileged)


def params_from_model(mdl):
    """T10Params from an optsearch.exact.t10.T10 instance (read-only use)."""
    return T10Params(p=jnp.asarray(mdl.p, jnp.float32), eps=jnp.float32(mdl.eps), pd=jnp.float32(mdl.pd),
                     rho_b=jnp.asarray(mdl.rho_b, jnp.float32), rho_d=jnp.asarray(mdl.rho_d, jnp.float32),
                     post=jnp.asarray(mdl.post, jnp.float32),
                     pw=jnp.asarray((mdl.m + 1) ** np.arange(mdl.K)[::-1], jnp.int32))


class T10Env:
    def __init__(self, K, H, m, mode="dp", obs_mode="local"):
        assert mode in ("dp", "true") and obs_mode in ("local", "central")
        self.K, self.H, self.m, self.mode, self.obs_mode = K, H, m, mode, obs_mode
        P = K + 1
        ds = 2 + P + 1 + 1 + K + (1 if obs_mode == "central" else 0)
        do = P + 1 + 1
        self.spec = EnvSpec(n_agents=2, self_dim=ds, other_dim=do, n_others=1, glob_dim=1 + K + 2 + (K + 2) + 3,
                            agent_dim=P + K + P + 3, action_dims=(3,), horizon=H)

    # ---------------- core ----------------
    def reset(self, key, params):
        K = self.K
        x = jax.random.choice(key, K + 1, p=jnp.concatenate([params.p, params.eps[None]])) + 1
        z2 = jnp.zeros(2, jnp.int32)
        st = T10State(t=jnp.int32(0), pos=z2, cnt=jnp.zeros(K, jnp.int32), own=jnp.zeros((2, K), jnp.int32),
                      x=x.astype(jnp.int32), hold=jnp.zeros(2, bool), l_pos=z2, l_hold=jnp.zeros(2, bool),
                      l_own=jnp.zeros((2, K), jnp.int32), age=z2, up=jnp.array([True, True, True]))
        return st, self.observe(st, params)

    def step(self, st, actions, key, params):
        K, m, H = self.K, self.m, self.H
        k_det, k_link = jax.random.split(key)
        act = actions.reshape(2, -1)[:, 0]
        pos = jnp.clip(st.pos + act - 1, 0, K)
        t = st.t + 1
        searching = ~st.hold.any()
        # ---- detection ----
        a, b = pos[0], pos[1]
        pd = params.pd
        if self.mode == "true":
            u = jax.random.uniform(k_det, (2,))
            det = (pos >= 1) & (pos == st.x) & (u < pd)
        else:
            nidx = (st.cnt * params.pw).sum()
            pc = jnp.concatenate([jnp.zeros(1), params.post[nidx]])
            pa, pb = pc[a] * (a >= 1), pc[b] * (b >= 1)
            same = (a == b) & (a >= 1)
            p_both = jnp.where(same, pa * pd * pd, 0.0)
            p_A = jnp.where(same, pa * pd * (1 - pd), pa * pd)
            p_B = jnp.where(same, pb * pd * (1 - pd), pb * pd)
            u = jax.random.uniform(k_det)
            dA = u < p_A
            dB = (u >= p_A) & (u < p_A + p_B)
            dAB = (u >= p_A + p_B) & (u < p_A + p_B + p_both)
            det = jnp.stack([dA | dAB, dB | dAB])
        hold = st.hold | (det & searching)
        look = jax.nn.one_hot(pos - 1, K, dtype=jnp.int32) * (pos >= 1)[:, None]      # (2, K)
        cnt = jnp.where(searching, jnp.minimum(st.cnt + look.sum(0), m), st.cnt)
        own = jnp.minimum(st.own + look, m)
        # ---- links at the start of the next step; delivery ----
        ul = jax.random.uniform(k_link, (3,))
        upA, upB = ul[0] < params.rho_b[a], ul[1] < params.rho_b[b]
        dd = ul[2] < params.rho_d[jnp.abs(a - b)]
        hA, hB = hold[0], hold[1]
        deliv = jnp.where(hA & hB, upA | upB,
                          jnp.where(hA, upA | (dd & upB), jnp.where(hB, upB | (dd & upA), False)))
        done = deliv | (t >= H)
        # ---- sync (D2D or via base) ----
        sync = dd | (upA & upB)
        other = jnp.array([1, 0])
        l_pos = jnp.where(sync, pos[other], st.l_pos)
        l_hold = jnp.where(sync, hold[other], st.l_hold)
        l_own = jnp.where(sync, own[other], st.l_own)
        age = jnp.where(sync, 0, st.age + 1)
        nst = T10State(t=t, pos=pos, cnt=cnt, own=own, x=st.x, hold=hold, l_pos=l_pos, l_hold=l_hold, l_own=l_own,
                       age=age, up=jnp.stack([upA, upB, dd]))
        return nst, self.observe(nst, params), jnp.float32(-1.0), done, dict(delivered=deliv)

    # ---------------- views ----------------
    def actor_view(self, st):
        """Built ONLY from fields a drone could know (no x, no global cnt in local mode, no link draws)."""
        K, m, H, P = self.K, self.m, self.H, self.K + 1
        oh = lambda i: jax.nn.one_hot(i, P)
        tt = jnp.full((2, 1), st.t / H)
        other = jnp.array([1, 0])
        ident = jnp.eye(2)   # own index (known to each drone): lets the shared actor break symmetry between drones
        if self.obs_mode == "local":
            known = jnp.minimum(st.own + st.l_own, m) / m
            self_f = jnp.concatenate([ident, oh(st.pos), tt, st.hold[:, None].astype(jnp.float32), known], -1)
            oth = jnp.concatenate([oh(st.l_pos), (st.age / H)[:, None], st.l_hold[:, None].astype(jnp.float32)], -1)
        else:
            anyh = st.hold.any()
            cnt = jnp.where(anyh, 0, st.cnt) / m
            self_f = jnp.concatenate([ident, oh(st.pos), tt, st.hold[:, None].astype(jnp.float32),
                                      jnp.broadcast_to(cnt, (2, K)), jnp.full((2, 1), anyh, jnp.float32)], -1)
            oth = jnp.concatenate([oh(st.pos[other]), jnp.zeros((2, 1)),
                                   st.hold[other][:, None].astype(jnp.float32)], -1)
        return ActorObs(self=self_f, others=oth[:, None, :], others_mask=jnp.ones((2, 1), bool),
                        action_mask=jnp.ones((2, 3), bool))

    def critic_view(self, st, params):
        K, m, H, P = self.K, self.m, self.H, self.K + 1
        oh = lambda i, n: jax.nn.one_hot(i, n)
        xoh = oh(st.x, K + 2) if self.mode == "true" else jnp.zeros(K + 2)
        glob = jnp.concatenate([jnp.array([st.t / H]), st.cnt / m, st.hold.astype(jnp.float32), xoh,
                                st.up.astype(jnp.float32)])
        agents = jnp.concatenate([oh(st.pos, P), st.own / m, oh(st.l_pos, P), (st.age / H)[:, None],
                                  st.l_hold[:, None].astype(jnp.float32), st.hold[:, None].astype(jnp.float32)], -1)
        return CriticObs(glob=glob, agents=agents)

    def observe(self, st, params):
        return Obs(actor=self.actor_view(st), critic=self.critic_view(st, params))

    # ---------------- exact evaluation support (central mode) ----------------
    def dp_state_batch(self, t, pair, nidx, holder):
        """T10State batch for DP states (pair = a*P+b, nidx = capped-count index, holder -1/0/1/2)."""
        K, m, P = self.K, self.m, self.K + 1
        digits = jnp.asarray(np.array(list(itertools.product(range(m + 1), repeat=K))), jnp.int32)
        n = t.shape[0]
        pos = jnp.stack([pair // P, pair % P], -1).astype(jnp.int32)
        hold = jnp.stack([(holder == 0) | (holder == 2), (holder == 1) | (holder == 2)], -1)
        z = jnp.zeros((n, 2), jnp.int32)
        return T10State(t=t.astype(jnp.int32), pos=pos, cnt=digits[nidx], own=jnp.zeros((n, 2, K), jnp.int32),
                        x=jnp.zeros(n, jnp.int32), hold=hold, l_pos=pos[:, ::-1], l_hold=hold[:, ::-1],
                        l_own=jnp.zeros((n, 2, K), jnp.int32), age=z, up=jnp.ones((n, 3), bool))
