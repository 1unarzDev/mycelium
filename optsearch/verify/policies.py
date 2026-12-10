"""X3-verify post-detection policies, as wrappers over the F0 baseline rule (optsearch.f0.policies.baseline_policy).

All variants keep the F0 search layer (probability-rate greedy) and the F0 delivery modes; they change only what a
drone does after a cue.  One compiled policy serves every variant (switches are traced values):

  B   (baseline, tuned)  F0 candidate layer: m positive confirm looks, then deliver; more looks (<= m_max) while the
                         base's acknowledged P_true < 1 - alpha; give up below 0.05; track while the ack is fresh.
  D   (derived index/threshold rule, derivation.txt):
        (a) evidence stopping: the number of confirm looks is adaptive. Before the base acknowledges, the drone
            predicts the base P_true after delivery as sigmoid(llr + L_hum) (human pass assumed, L_hum = log h_t/h_f)
            and stops looking once it is >= (1 - alpha) / G1 + kappa; after an ack it uses the acknowledged P_true
            (which includes the real human verdict).  Looks are capped at m_cap.
        (b) staleness: once evidence suffices, the drone tracks (refixes) instead of looking again (F0 already does
            this; kept).
        (c) cue-aware re-acquisition: a candidate that is lost (negative look -> F0 releases it) or given up leaves a
            cue whose posterior c' = sigmoid(llr_before + L_neg) is still large for a twice-confirmed object.  The cue
            is shared with every teammate in the holder's mesh component (they hold the merged candidate copy), and
            each drone searches on the belief  b' = (1 - w) b + w * 1[region of cue],  with
            w = c' e^{-dE} / (c' e^{-dE} + 1 - c'),  dE = search effort the drone knows was spent in that region since
            the cue (exact from its own belief), times a motion decay e^{-t_since / cue_tau}.  The greedy index is then
            the probability-rate index on the posterior that includes positive evidence (F0's drone belief only holds
            negative evidence).
  T   D + teammate relay assist: when a holder lacks a base link, the nearest teammate in its component flies to the
      region maximising min(P(link holder-region, r), P(link r, base)) at 120 m (one-hop relay) while the holder keeps
      tracking ("teammate delivers while the finder confirms"; the literal 'teammate confirms' needs a candidate
      hand-off hook in f0/env.py, see final report).
"""
from typing import NamedTuple
import math
import jax
import jax.numpy as jnp
import numpy as np
from optsearch.f0 import env as E
from optsearch.f0.policies import baseline_policy, init_pstate, PolicyParams, PState


class VParams(NamedTuple):
    mode: jnp.ndarray       # 0 = B (pass-through), 1 = D/T
    kappa: jnp.ndarray      # margin on the evidence stopping threshold (probability units)
    m_cap: jnp.ndarray      # max positive looks per candidate (D)
    k_min: jnp.ndarray      # min positive looks before delivering (D)
    reacq: jnp.ndarray      # bool: cue-aware re-acquisition
    cue_tau: jnp.ndarray    # min: motion decay of a cue
    cue_min: jnp.ndarray    # cue posterior below which it is ignored
    assist: jnp.ndarray     # bool: teammate relay assist (T)


class VState(NamedTuple):
    base: PState
    p_act: jnp.ndarray      # (N,) previous c_active
    p_id: jnp.ndarray
    p_llr: jnp.ndarray
    p_xy: jnp.ndarray       # (N, 2)
    p_conf: jnp.ndarray     # (N,) bool: previous action was CONFIRM
    cue_reg: jnp.ndarray    # (N,) region of the cue each drone knows (-1 none)
    cue_c: jnp.ndarray      # (N,) posterior at cue time
    cue_t: jnp.ndarray      # (N,) cue time
    cue_E0: jnp.ndarray     # (N,) drone's known effort in the cue region at the time it learned the cue


def init_vstate(N):
    z = jnp.zeros(N, jnp.int32)
    return VState(init_pstate(N), jnp.zeros(N, bool), z, jnp.zeros(N), jnp.zeros((N, 2)), jnp.zeros(N, bool),
                  -jnp.ones(N, jnp.int32), jnp.zeros(N), z, jnp.zeros(N))


def vparams(mode=0, kappa=0.0, m_cap=6, k_min=0, reacq=False, cue_tau=60.0, cue_min=0.05, assist=False):
    return VParams(np.int32(mode), np.float32(kappa), np.int32(m_cap), np.int32(k_min), np.bool_(reacq),
                   np.float32(cue_tau), np.float32(cue_min), np.bool_(assist))


def _known_effort(S, obs):
    """E_n(k) for every drone n from its own belief: e^{-E_k} = b_k P_out / (b_out P_tab[t, k]) (exact in F0)."""
    Pt = S.P_tab[obs.t]
    b = obs.belief
    Rp = S.reg_xy.shape[0]
    r = b[:, :Rp] * Pt[-1] / jnp.maximum(b[:, Rp:Rp + 1] * Pt[None, :Rp], 1e-30)
    return -jnp.log(jnp.clip(r, 1e-30, 1.0))


def policy(prm, S, obs, vs: VState):
    pp, vp = prm
    P = E.P
    N = obs.xy.shape[0]
    Rp = S.reg_xy.shape[0]
    ar = jnp.arange(N)
    t = obs.t
    thr = 1.0 - P.alpha
    Lh = math.log(P.h_true / P.h_false)
    Lneg = math.log((1 - P.p_conf) / (1 - P.q_conf))
    D = vp.mode == 1

    # ---------------- (c) cue bookkeeping ----------------
    lost = vs.p_act & ((~obs.c_active) | (obs.c_id != vs.p_id))
    c_new = jax.nn.sigmoid(vs.p_llr + jnp.where(vs.p_conf, Lneg, 0.0))
    reg_lost = S.g2a[E.grid_idx(vs.p_xy)]
    Ek = _known_effort(S, obs)                                                   # (N, Rp)
    own_new = lost & (c_new >= vp.cue_min)
    # decayed current weight of each drone's cue (for choosing the best cue to adopt)
    cur_w = lambda reg, c, tt, E0: jnp.where(
        reg >= 0, c * jnp.exp(-jnp.maximum(Ek[ar, jnp.maximum(reg, 0)] - E0, 0.0)) * jnp.exp(-(t - tt) / vp.cue_tau), 0.0)
    cue_reg = jnp.where(own_new, reg_lost, vs.cue_reg)
    cue_c = jnp.where(own_new, c_new, vs.cue_c)
    cue_t = jnp.where(own_new, t, vs.cue_t)
    cue_E0 = jnp.where(own_new, Ek[ar, reg_lost], vs.cue_E0)
    w_own = cur_w(cue_reg, cue_c, cue_t, cue_E0)
    # adopt the strongest cue in my mesh component (merged candidate copies); effort baseline = my own knowledge
    cand = jnp.where(obs.hear, w_own[None, :], -1.0)                            # (N, N)
    j = jnp.argmax(cand, axis=1)
    better = cand[ar, j] > w_own + 1e-6
    cue_reg = jnp.where(better, cue_reg[j], cue_reg)
    cue_E0 = jnp.where(better, Ek[ar, jnp.maximum(cue_reg[j], 0)] - jnp.maximum(
        Ek[j, jnp.maximum(cue_reg[j], 0)] - cue_E0[j], 0.0), cue_E0)
    cue_c = jnp.where(better, cue_c[j], cue_c)
    cue_t = jnp.where(better, cue_t[j], cue_t)
    # Bayesian cue weight with negative evidence since the cue
    dE = jnp.maximum(Ek[ar, jnp.maximum(cue_reg, 0)] - cue_E0, 0.0)
    cd = cue_c * jnp.exp(-(t - cue_t) / vp.cue_tau)
    wq = cd * jnp.exp(-dE) / jnp.maximum(cd * jnp.exp(-dE) + 1 - cd, 1e-9)
    wq = jnp.where((cue_reg >= 0) & D & vp.reacq & (wq >= vp.cue_min), wq, 0.0)
    oh = jax.nn.one_hot(jnp.maximum(cue_reg, 0), Rp + 1)
    bel = (1 - wq[:, None]) * obs.belief + wq[:, None] * oh
    obs2 = obs._replace(belief=jnp.where(D, bel, obs.belief))

    # ---------------- (a) evidence stopping via per-drone m ----------------
    mine = obs.c_active & (obs.ack_id == obs.c_id)
    pred = jnp.where(mine, obs.ack_p, jax.nn.sigmoid(obs.c_llr + Lh))
    G1 = S.G[1, P.primary_r, jnp.clip(t // 30, 0, S.G.shape[2] - 1), 1]
    need = (pred < jnp.minimum(thr / G1 + vp.kappa, 0.999)) | (obs.c_nconf < vp.k_min)
    m_d = jnp.where(need & (obs.c_nconf < vp.m_cap), obs.c_nconf + 1, obs.c_nconf)
    m_d = jnp.maximum(m_d, 1)        # F0 needs >= 1 look before a candidate counts as evidence (env docstring)
    pp2 = pp._replace(m=jnp.where(D, m_d, jnp.broadcast_to(pp.m, (N,))),
                      m_max=jnp.where(D, jnp.where(obs.c_nconf < vp.m_cap, m_d, obs.c_nconf),
                                      jnp.broadcast_to(pp.m_max, (N,))))
    (typ, reg, alt), bs = baseline_policy(pp2, S, obs2, vs.base)

    # ---------------- T: teammate relay assist ----------------
    hold_nolink = obs.c_active & ~obs.conn_base & ~obs.perfect & (typ != E.CONFIRM)
    myreg = S.g2a[E.grid_idx(obs.xy)]
    relay_q = jnp.minimum(S.p_rr[1][myreg][:, :], S.p_rb[1][None, :])           # (N holder, Rp)
    relay_q = jnp.where(S.valid[None], relay_q, -1.0)
    r_star = jnp.argmax(relay_q, axis=1)                                         # (N,)
    dist = jnp.linalg.norm(obs.xy[:, None] - obs.xy[None], axis=2)              # (helper, holder)
    elig = obs.hear & hold_nolink[None, :] & ~obs.c_active[:, None] & (ar[:, None] != ar[None, :]) & ~obs.landed[:, None] & (pp.relay_reg < 0)[:, None]   # never pull a chain/decoupled relay
    dmask = jnp.where(elig, dist, 1e9)
    helper_of = jnp.argmin(dmask, axis=0)                                        # nearest helper per holder
    has_helper = jnp.min(dmask, axis=0) < 1e8
    assign = jnp.zeros(N, bool).at[helper_of].max(has_helper)
    tgt_holder = jnp.zeros(N, jnp.int32).at[helper_of].max(jnp.where(has_helper, ar, 0))
    use = assign & vp.assist & D
    typ = jnp.where(use, E.RELAY, typ)
    reg = jnp.where(use, r_star[tgt_holder], reg)
    alt = jnp.where(use, 1, alt)

    lg = jnp.where(mine, jnp.log(obs.ack_p + 1e-7) - jnp.log1p(-obs.ack_p + 1e-7), obs.c_llr)
    nvs = VState(bs, obs.c_active, obs.c_id, lg, obs.c_xy, typ == E.CONFIRM, cue_reg, cue_c, cue_t, cue_E0)
    return (typ, reg, alt), nvs
