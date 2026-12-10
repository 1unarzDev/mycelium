"""F0 baselines: one parameterised rule family (so a single compiled rollout serves every arm).

Search layer (all arms): probability-rate greedy with travel cost, sequential over drones, using each drone's OWN
belief and the last-known targets of teammates (fresh choices of teammates it hears this step):
    score_i(k) = weight(k) * b_i(k) * e^{-c_k rho_k} (1 - e^{-rho_k}) / (travel_ik + dwell_ik + 0.5)
with rho_k = rate_k * dwell_ik, c_k = number of known teammates targeting k, dwell_ik limited by energy.

Candidate layer (all arms): confirm until n_conf >= m; then deliver until the base acknowledges a fresh copy
(ack through the mesh or the SBD MT ack); if the base's P_true is weak, confirm more (up to m_max); if the human check
rejected it (P_true < 0.05) release; while acknowledged-fresh, TRACK (keeps the fix fresh for a moving subject).

Arms (ARMS below; each tuned on a 4-point grid):
  rtr      comm-agnostic greedy + return-to-report on detection (deliver = fly home)
  sbd      rtr + SBD/LoRa-class side channel (hold & track while the side channel works; fly home after hold_W)
  chain    always-connected relay chain: n_r drones hold relay regions (greedy max covered prior mass, each relay
           linked to base or a previous relay at P(up) >= thr); searchers restricted to covered regions
  proid    PRoID-style detection-triggered move-to-transmit: the detecting drone goes to the region minimising
           travel + 1/P(base link at 120 m) (the base itself is a candidate), i.e. the best predicted delivery rate
  decoupled R4: search on b * q_bar^beta (q_bar = best one-hop link to base or a relay), relays placed separately,
           move-to-transmit on detection
  oracle   perfect comm (all links up) with the same search planner -> headroom reference
"""
from typing import NamedTuple
import itertools
import numpy as np
import jax
import jax.numpy as jnp
from .env import IDLE, SEARCH, RELAY, RETURN, CONFIRM, TRACK, P, Obs, Static, Flags


class PolicyParams(NamedTuple):
    m: jnp.ndarray
    m_max: jnp.ndarray
    alt_s: jnp.ndarray
    alt_hold: jnp.ndarray
    deliver: jnp.ndarray      # 0 return, 1 transmit, 2 hold-then-return
    hold_W: jnp.ndarray
    fresh_lag: jnp.ndarray
    T_dw: jnp.ndarray
    relay_reg: jnp.ndarray    # (N,) -1 = searcher
    allowed: jnp.ndarray      # (Rp,)
    weight: jnp.ndarray       # (Rp,)


class PState(NamedTuple):
    tgt: jnp.ndarray
    dwell: jnp.ndarray
    wait: jnp.ndarray


def init_pstate(N):
    return PState(-jnp.ones(N, jnp.int32), jnp.zeros(N, jnp.int32), jnp.zeros(N, jnp.int32))


def baseline_policy(prm: PolicyParams, S: Static, obs: Obs, ps: PState):
    N = obs.xy.shape[0]
    Rp = S.reg_xy.shape[0]
    ar = jnp.arange(N)
    t = obs.t
    has = obs.c_active
    mine = has & (obs.ack_id == obs.c_id)
    fresh = mine & ((t - obs.ack_fix) <= prm.fresh_lag)
    rej = mine & (obs.ack_p < 0.05)
    weak = mine & (obs.ack_p < 1 - P.alpha) & ~rej
    need_conf = has & ((obs.c_nconf < prm.m) | (weak & (obs.c_nconf < prm.m_max)))
    give_up = has & ~need_conf & (rej | (weak & (obs.c_nconf >= prm.m_max)))
    deliv = has & ~need_conf & ~give_up & ~fresh
    track = has & ~need_conf & ~give_up & fresh
    wait = jnp.where(deliv, ps.wait + 1, 0)
    relay = prm.relay_reg >= 0
    searcher = ~relay & (~has | give_up)

    # --- greedy search targets ---
    b = obs.belief[:, :Rp]
    rate = S.rate[prm.alt_s]
    trav = jnp.linalg.norm(obs.xy[:, None, :] - S.reg_xy[None], axis=2) / P.v_cruise
    home = jnp.linalg.norm(S.reg_xy - S.base_xy, axis=1) / P.v_cruise
    Eav = jnp.where(obs.landed, P.endurance, obs.energy)
    dwe = jnp.clip(Eav[:, None] - trav - home[None] - P.rtb_margin - 1.0, 0.0, prm.T_dw)
    ok = S.valid[None] & prm.allowed[None] & (dwe > 0)
    rho = rate[None] * dwe
    gain = prm.weight[None] * b * (1 - jnp.exp(-rho))
    den = trav + dwe + 0.5
    tgt_ok = (ps.tgt >= 0) & prm.allowed[jnp.maximum(ps.tgt, 0)]
    need = searcher & ((ps.dwell <= 0) | obs.landed | ~tgt_ok | give_up)

    def body(carry, i):
        new_tgt, done = carry
        seen = jnp.where(done & obs.hear[i], new_tgt, obs.s_tgt[i])
        seen = jnp.where(ar == i, -1, seen)
        claims = jnp.zeros(Rp + 1).at[jnp.where(seen >= 0, seen, Rp)].add(1.0)[:Rp]
        sc = jnp.where(ok[i], gain[i] * jnp.exp(-claims * rho[i]) / den[i], -1.0)
        k = jnp.argmax(sc)
        new_tgt = new_tgt.at[i].set(jnp.where(need[i], k, new_tgt[i]))
        done = done.at[i].set(need[i])
        return (new_tgt, done), None

    (tgt, _), _ = jax.lax.scan(body, (ps.tgt, jnp.zeros(N, bool)), ar)
    tgt_c = jnp.maximum(tgt, 0)
    dwell = jnp.where(need, (trav[ar, tgt_c] + prm.T_dw).astype(jnp.int32), ps.dwell - 1)

    # --- delivery option for move-to-transmit ---
    txc = jnp.where(S.valid[None], trav + 1.0 / jnp.maximum(S.p_rb[1][None], 0.05), 1e9)
    tx = jnp.argmin(txc, axis=1)

    typ = jnp.where(relay, RELAY, SEARCH)
    reg = jnp.where(relay, prm.relay_reg, tgt_c)
    alt = jnp.where(relay, 1, prm.alt_s)
    d_typ = jnp.where(prm.deliver == 0, RETURN,
                      jnp.where(prm.deliver == 1, RELAY, jnp.where(wait <= prm.hold_W, TRACK, RETURN)))
    hold_typ = jnp.where(need_conf, CONFIRM, jnp.where(track, TRACK, d_typ))
    holding = has & ~give_up
    typ = jnp.where(holding, hold_typ, typ)
    reg = jnp.where(holding & (prm.deliver == 1) & deliv, tx, reg)
    alt = jnp.where(holding, prm.alt_hold, alt)
    alt = jnp.where(holding & (prm.deliver == 1) & deliv, 1, alt)
    return (jnp.asarray(typ, jnp.int32), jnp.asarray(reg, jnp.int32), jnp.asarray(alt, jnp.int32)), \
        PState(tgt=jnp.where(searcher, tgt, ps.tgt), dwell=dwell, wait=wait)


# ------------------------------------------------------------------------------------------------------------------
# numpy-side configuration
def place_relays(w, n_r, thr):
    """Greedy relay placement maximising newly covered prior mass. Returns (relay regions, covered mask, q_bar)."""
    R = w.R
    mass = w.P_tab[0, :R]
    p60, p120 = w.p_rr[0, :R, :R], w.p_rr[1, :R, :R]
    cov = w.p_rb[0, :R] >= thr
    qbar = w.p_rb[0, :R].copy()
    relays = []
    for _ in range(n_r):
        conn = w.p_rb[1, :R] >= thr
        for r in relays:
            conn |= p120[:, r] >= thr
        gain = ((~cov)[None, :] & (p60 >= thr)) @ mass          # (R,) mass newly covered by a relay at r
        gain = np.where(conn, gain, -1.0)
        if gain.max() <= 0:
            gain = np.where(conn, -np.hypot(*w.reg_xy[:R].T) * 1e-3, -1e9)   # nothing new: extend outward
        r = int(np.argmax(gain))
        relays.append(r)
        cov |= p60[:, r] >= thr
        qbar = np.maximum(qbar, p60[:, r])
    return relays, cov, qbar


ARMS = ("rtr", "sbd", "chain", "proid", "decoupled", "oracle")


def arm_grid(arm, mobile):
    """The 4-point tuning grid of each arm (equal budget)."""
    if arm in ("rtr", "proid", "oracle"):
        return [dict(m=m, alt_s=a) for m, a in itertools.product((2, 3), (0, 1))]
    if arm == "sbd":
        return [dict(m=m, alt_s=a) for m, a in itertools.product((2, 4), (0, 1))]
    if arm == "chain":
        return [dict(fr=f, thr=th) for f, th in itertools.product((0.25, 0.5), (0.5, 0.7))]
    if arm == "decoupled":
        return [dict(fr=f, beta=bb) for f, bb in itertools.product((0.125, 0.25), (0.5, 1.0))]
    raise KeyError(arm)


def make_config(arm, cfg, w, N, mobile):
    """-> (PolicyParams as numpy, Flags as numpy)."""
    Rp = w.Rp
    fresh = 5 if mobile else 10 ** 6
    d = dict(m=3, m_max=6, alt_s=0, alt_hold=1, deliver=2, hold_W=10, fresh_lag=fresh, T_dw=12.0,
             relay_reg=-np.ones(N, np.int32), allowed=w.valid.copy(), weight=np.ones(Rp, np.float32))
    perfect, sbd = False, False
    if arm == "rtr":
        d.update(m=cfg["m"], alt_s=cfg["alt_s"], alt_hold=cfg["alt_s"], deliver=0)
    elif arm == "sbd":
        d.update(m=cfg["m"], alt_s=cfg["alt_s"], deliver=2, hold_W=10)
        sbd = True
    elif arm == "oracle":
        d.update(m=cfg["m"], alt_s=cfg["alt_s"], deliver=2)
        perfect = True
    elif arm == "proid":
        d.update(m=cfg["m"], alt_s=cfg["alt_s"], deliver=1)
    elif arm in ("chain", "decoupled"):
        n_r = int(max(1, round(cfg["fr"] * N)))
        n_r = min(n_r, N - 1) if N > 1 else 0
        thr = cfg.get("thr", 0.5)
        relays, cov, qbar = place_relays(w, n_r, thr)
        rr = -np.ones(N, np.int32)
        rr[:n_r] = relays
        d.update(relay_reg=rr)
        if arm == "chain":
            allowed = np.zeros(Rp, bool)
            allowed[:w.R] = cov
            d.update(allowed=allowed, deliver=2, hold_W=10)
        else:
            wt = np.zeros(Rp, np.float32)
            wt[:w.R] = np.maximum(qbar, 0.02) ** cfg["beta"]
            d.update(weight=wt, deliver=1)
    pp = PolicyParams(**{k: np.asarray(v, dtype=(np.float32 if k in ("T_dw", "weight") else
                                                 (bool if k == "allowed" else np.int32))) for k, v in d.items()})
    return pp, Flags(perfect=np.asarray(perfect), sbd=np.asarray(sbd))
