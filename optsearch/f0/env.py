"""F0 environment: functional, single-episode JAX code, vmapped by rollout.py.

API (goal.md 2b, sim_architecture.md 1):
  st  = reset(key, S, N, flags)              S = static arrays of one World (to_static), flags = Flags(perfect, sbd)
  st, info = step(S, st, act)                act = Act(typ (N,), reg (N,), alt (N,)); info has reward (n_r,)
  obs = observe(S, public_view(st))          per-drone observation (leading axis N); NO privileged fields
  priv = privileged(S, st)                   critic view: true subject, link states, true-object flags, base belief

Accounting (D0018): real clock; a dispatch happens at the end of step t (tau* = t + 1 if correct); a false dispatch
blocks responders for delta_FA and returns a negative result to the base at t + delta_FA; reward = -1 per step while
t < tau* (one dispatch process per r_a in P.r_a_m, all driven by the same rollout).

Information model:
  * every node n (drones 0..N-1, base N) holds, per source j, the prefix of j's evidence log up to kap[n, j]:
    effort snapshot E[n, j, :] (negative evidence) and candidate copy cp[n, j] (positive evidence + imagery);
    merging inside a connected component takes, per source, the copy with the largest kap (store-and-forward:
    a component exchanges everything within the 1-min step).
  * beliefs: b_n(k) ~ P_tab[t, k] * exp(-sum_j E[n, j, k]), outside cell = P_tab[t, R]. Exact for a static subject
    (Koopman steps); for a mobile subject effort decays by exp(-4 q_t) per step (approximation; checked by I11).
  * effort per searched step w = -log(1 - p_hit * p_conf): a hit counts as detection evidence only through its
    confirmation (policies always confirm at least once before releasing a candidate).
  * side channel (flags.sbd): each step a drone holding an active candidate reaches the base with prob p_sky(region);
    the base gets coordinate + onboard score (llr, n confirms) but no imagery and no negative evidence.
  * the base: human imagery check on mesh-delivered candidates (LR h_true/h_false), P_act = P_true * G(age, r_a);
    dispatch when max P_act >= 1 - alpha.
"""
from typing import NamedTuple
import math
import jax
import jax.numpy as jnp
import numpy as np
from .params import F0Params
from .motion import FB_MIN

IDLE, SEARCH, RELAY, RETURN, CONFIRM, TRACK = range(6)
P = F0Params()
NR = len(P.r_a_m)
GX0 = 20.05   # km: grid origin offset (regions span [-20.05, 19.95] km around the IPP)


class Static(NamedTuple):
    reg_xy: jnp.ndarray      # (Rp, 2) km
    valid: jnp.ndarray       # (Rp,)
    g2a: jnp.ndarray         # (1600,) nearest area idx
    g2a_exact: jnp.ndarray   # (1600,) area idx or -1
    base_area: jnp.ndarray   # ()
    rate: jnp.ndarray        # (2, Rp)
    p_rr: jnp.ndarray        # (2, Rp, Rp)
    p_rb: jnp.ndarray        # (2, Rp)
    p_sky: jnp.ndarray       # (Rp,)
    P_tab: jnp.ndarray       # (H+1, Rp+1)
    decay: jnp.ndarray       # (H+1,)
    G: jnp.ndarray           # (2, NR, nfb, H+1)
    prior_logit: jnp.ndarray # (1601,) log prior over grid cells + out-of-tile
    mobile: jnp.ndarray      # () bool
    mot: jnp.ndarray         # (6,) v_move km/step, heading_sd, p_move_rest, p_rest_move, p_stop, p_start_moving
    # ---- F0-0.2 additions (defaults reproduce F0-0.1 exactly) ----
    base_xy: jnp.ndarray     # (2,) km, staging base (F0-0.1: the IPP, (0, 0))
    vis: jnp.ndarray         # (Rp,) canopy visibility 1 - canopy_occl * tree_frac (as used by detection at 60 m)
    in_p_rr: jnp.ndarray     # (2, 1600, 1600) float16 link P(up) between the packs' inner 250 m regions (10 km box)
    in_p_rb: jnp.ndarray     # (2, 1600) inner 250 m region -> base
    rf: jnp.ndarray          # (6,) bool [refix_canopy, imagery_dispatch, sublink, keep_cue, verified_id, mast]; all False = F0-0.1
    #                          (7,) only when the world sets rf[6] = elim (dispatch by elimination, OP-9 / D0145)


def to_static(w) -> Static:
    g2a_exact = -np.ones(1600, np.int32)
    g2a_exact[w.area_grid] = np.arange(w.R)
    pl = np.log(np.r_[w.prior0_grid, w.out_tile].astype(np.float64) + 1e-30).astype(np.float32)
    return Static(jnp.asarray(w.reg_xy), jnp.asarray(w.valid), jnp.asarray(w.grid_to_area),
                  jnp.asarray(g2a_exact), jnp.asarray(w.base_area), jnp.asarray(w.rate), jnp.asarray(w.p_rr),
                  jnp.asarray(w.p_rb), jnp.asarray(w.p_sky), jnp.asarray(w.P_tab), jnp.asarray(w.decay),
                  jnp.asarray(w.G), jnp.asarray(pl), jnp.asarray(w.mobile),
                  jnp.asarray([w.mp.v_move_m / 1000 * P.dt, w.mp.heading_sd, w.mp.p_move_rest, w.mp.p_rest_move,
                               w.mp.p_stop, w.mp.p_start_moving], jnp.float32),
                  jnp.asarray(w.base_xy, jnp.float32), jnp.asarray(w.vis), jnp.asarray(w.in_p_rr),
                  jnp.asarray(w.in_p_rb), jnp.asarray(np.array(tuple(w.rf) + (False,) * max(0, 6 - len(w.rf)), bool)))


class Flags(NamedTuple):
    perfect: jnp.ndarray     # () bool: all links up (perfect-comm oracle world)
    sbd: jnp.ndarray         # () bool: side channel fitted
    branch: jnp.ndarray = False   # () bool: paired estimator (D0058): perfect comm from the first true detection on


class Cand(NamedTuple):
    id: jnp.ndarray
    active: jnp.ndarray
    fix_t: jnp.ndarray
    xy: jnp.ndarray
    llr: jnp.ndarray
    nconf: jnp.ndarray
    sig: jnp.ndarray
    human: jnp.ndarray       # privileged until the imagery reaches the base (outcome of the human check)
    true: jnp.ndarray        # privileged (metrics only)


class Act(NamedTuple):
    typ: jnp.ndarray
    reg: jnp.ndarray
    alt: jnp.ndarray


class State(NamedTuple):
    t: jnp.ndarray
    key: jnp.ndarray
    flags: Flags
    subj_xy: jnp.ndarray
    subj_hd: jnp.ndarray
    subj_st: jnp.ndarray
    subj_in: jnp.ndarray
    in_area0: jnp.ndarray     # subject started inside the search area (metrics only)
    xy: jnp.ndarray
    alt: jnp.ndarray
    energy: jnp.ndarray
    landed: jnp.ndarray
    swap: jnp.ndarray
    conf_prog: jnp.ndarray
    forced: jnp.ndarray
    c: Cand
    obj_xy: jnp.ndarray
    E: jnp.ndarray
    kap: jnp.ndarray
    cp: Cand
    s_xy: jnp.ndarray
    s_tgt: jnp.ndarray
    up: jnp.ndarray
    zl: jnp.ndarray
    reach: jnp.ndarray
    sbd: Cand
    ver_id: jnp.ndarray
    ver_pass: jnp.ndarray
    adj_llr: jnp.ndarray
    adj_id: jnp.ndarray
    blocked: jnp.ndarray
    pend_t: jnp.ndarray
    pend_id: jnp.ndarray
    pend_src: jnp.ndarray
    pend_G: jnp.ndarray
    tau: jnp.ndarray
    nfd: jnp.ndarray
    ack_id: jnp.ndarray
    ack_fix: jnp.ndarray
    ack_p: jnp.ndarray
    # metrics / diagnostics (never observed)
    t_find: jnp.ndarray
    t_conf: jnp.ndarray       # first successful confirmation of a TRUE object (metrics / I11 conditioning)
    t_deliv: jnp.ndarray
    n_cand: jnp.ndarray
    conn_steps: jnp.ndarray
    fly_steps: jnp.ndarray
    conn_bins: jnp.ndarray    # (16,) int32 drone-steps connected to base per 30-min bin (G3 section 8.1)
    fly_bins: jnp.ndarray     # (16,) int32 airborne drone-steps per 30-min bin
    disp_n: jnp.ndarray
    disp_c: jnp.ndarray
    disp_p: jnp.ndarray
    cal_n: jnp.ndarray
    cal_hit: jnp.ndarray
    cal_p: jnp.ndarray


def rf_flags(gate=False, refix=False, sublink=False, keep_cue=False, verified_id=False, mast=False, elim=False):
    """Named constructor for the realism-flag tuple (MVE-A2 A3.1): env order is (refix_canopy, imagery_dispatch,
    sublink, keep_cue, verified_id, mast[, elim]). 'gate' = imagery_dispatch. Use this instead of positional tuples.
    elim (OP-9, D0145) appends a 7th entry only when True, so every existing world keeps its 6-flag tuple, its Static
    shapes and its compiled programs (bitwise identical by construction)."""
    t = (bool(refix), bool(gate), bool(sublink), bool(keep_cue), bool(verified_id), bool(mast))
    return t + (True,) if elim else t


def elim_enabled(S):
    """Trace-time check: rf[6] exists only for worlds built with rf_flags(elim=True) (never index a 6-flag rf at 6:
    JAX clamps out-of-range gathers to rf[5] = mast)."""
    return S.rf.shape[0] > 6


ELIM_AREA_KM = None   # OP-9 headroom screen (D0169): area-dispatch radius R_e (km) read at trace time; None = r_a


def elim_dispatch(S, E_base, t):
    """Dispatch by elimination (route iv, OP-9): the base's own negative-evidence posterior (no positive confirmation
    involved) -> best valid region k* and, per responder radius r_a, the probability that the subject is inside the
    disk of radius r_a around k*'s centre, approximating the subject as uniform within its 1 km region:
        p_elim(r_a) = b_base(k*) * min(1, pi r_a^2 / 1 km^2).
    Returns (p_elim (NR,), xy of k* (2,))."""
    b = beliefs(S, E_base, t)[:-1]
    b = jnp.where(S.valid, b, -1.0)
    k = jnp.argmax(b)
    ra = jnp.array(P.r_a_m) / 1000.0 if ELIM_AREA_KM is None else jnp.full(len(P.r_a_m), float(ELIM_AREA_KM))
    return b[k] * jnp.minimum(1.0, math.pi * ra ** 2), S.reg_xy[k]


KEEP_CUE_DROP_LLR = math.log(0.002 / 0.998)     # keep_cue: drop a cue once P(real) < 0.2 %
CAL_EDGES = jnp.array([0.0, 1e-3, 3e-3, 1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1.0001])
CAL_T = (60, 180, 360)


def _empty_cand(shape):
    z = jnp.zeros(shape, jnp.int32)
    return Cand(id=z, active=jnp.zeros(shape, bool), fix_t=z, xy=jnp.zeros(shape + (2,)),
                llr=jnp.full(shape, -30.0), nconf=z, sig=z, human=jnp.zeros(shape, bool), true=jnp.zeros(shape, bool))


def grid_idx(xy):
    col = jnp.clip(jnp.floor(xy[..., 0] + GX0).astype(jnp.int32), 0, 39)
    row = jnp.clip(jnp.floor(GX0 - xy[..., 1]).astype(jnp.int32), 0, 39)
    return row * 40 + col


def beliefs(S, E, t):
    """E (..., Nsrc, Rp) -> belief (..., Rp+1) with the outside cell last."""
    Pt = S.P_tab[t]
    w = Pt[:-1] * jnp.exp(-E.sum(-2))
    tot = w.sum(-1, keepdims=True) + Pt[-1]
    return jnp.concatenate([w, jnp.broadcast_to(Pt[-1], w.shape[:-1] + (1,))], -1) / tot


def reset(key, S: Static, N: int, flags: Flags) -> State:
    Rp = S.reg_xy.shape[0]
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    cell = jax.random.categorical(k1, S.prior_logit)
    inside = cell < 1600
    row, col = cell // 40, cell % 40
    off = jax.random.uniform(k2, (2,), minval=0.0, maxval=1.0)
    sx = (col.astype(jnp.float32) - GX0 + off[0])
    sy = GX0 - row.astype(jnp.float32) - off[1]
    subj_xy = jnp.where(inside, jnp.array([sx, sy]), jnp.array([99.0, 99.0]))
    st0 = jnp.where(S.mobile, jnp.where(jax.random.uniform(k3) < S.mot[5], 0, 1), 2)
    M = N + 1
    zN = jnp.zeros(N, jnp.int32)
    up0 = jnp.eye(M, dtype=bool)
    return State(
        t=jnp.int32(0), key=k5, flags=flags, subj_xy=subj_xy, subj_hd=jax.random.uniform(k4, (), maxval=2 * math.pi),
        subj_st=st0.astype(jnp.int32), subj_in=inside, in_area0=inside & (S.g2a_exact[jnp.minimum(cell, 1599)] >= 0),
        xy=jnp.broadcast_to(S.base_xy, (N, 2)), alt=zN, energy=jnp.full(N, P.endurance), landed=jnp.ones(N, bool), swap=zN,
        conf_prog=zN, forced=jnp.zeros(N, bool), c=_empty_cand((N,)), obj_xy=jnp.zeros((N, 2)),
        E=jnp.zeros((M, N, Rp)), kap=-jnp.ones((M, N), jnp.int32), cp=_empty_cand((M, N)),
        s_xy=jnp.zeros((M, N, 2)), s_tgt=-jnp.ones((M, N), jnp.int32), up=up0,
        zl=(lambda e: jnp.triu(e) + jnp.triu(e, 1).T)(jax.random.normal(k4, (M, M))), reach=jnp.ones((M, M), bool),
        sbd=_empty_cand((N,)), ver_id=zN, ver_pass=jnp.zeros(N, bool),
        adj_llr=jnp.zeros((NR, N)), adj_id=jnp.zeros((NR, N), jnp.int32),
        blocked=jnp.zeros(NR, jnp.int32), pend_t=-jnp.ones(NR, jnp.int32), pend_id=jnp.zeros(NR, jnp.int32),
        pend_src=jnp.zeros(NR, jnp.int32), pend_G=jnp.zeros(NR), tau=-jnp.ones(NR, jnp.int32),
        nfd=jnp.zeros(NR, jnp.int32), ack_id=zN, ack_fix=-jnp.ones(N, jnp.int32), ack_p=jnp.zeros(N),
        t_find=jnp.int32(-1), t_conf=jnp.int32(-1), t_deliv=jnp.int32(-1), n_cand=jnp.zeros(2, jnp.int32), conn_steps=jnp.int32(0),
        fly_steps=jnp.int32(0), conn_bins=jnp.zeros(16, jnp.int32), fly_bins=jnp.zeros(16, jnp.int32), disp_n=jnp.zeros(NR), disp_c=jnp.zeros(NR), disp_p=jnp.zeros(NR),
        cal_n=jnp.zeros(9), cal_hit=jnp.zeros(9), cal_p=jnp.zeros(9))


def _sel(m, a, b):
    """where with broadcasting of a leading-axis mask over trailing dims."""
    return jnp.where(m.reshape(m.shape + (1,) * (a.ndim - m.ndim)), a, b)


def _cand_where(m, a: Cand, b: Cand) -> Cand:
    return Cand(*[_sel(m, x, y) for x, y in zip(a, b)])


def _p_true_base(st_ver_id, st_ver_pass, adj_llr, adj_id, copy: Cand):
    Lh, Lhf = math.log(P.h_true / P.h_false), math.log((1 - P.h_true) / (1 - P.h_false))
    hum = jnp.where(st_ver_id == copy.id, jnp.where(st_ver_pass, Lh, Lhf), 0.0)
    adj = jnp.where(adj_id == copy.id[None], adj_llr, 0.0)                   # (NR, N)
    return jax.nn.sigmoid(copy.llr[None] + hum[None] + adj)                    # (NR, N)


def step(S: Static, st: State, act: Act):
    N = st.xy.shape[0]
    M = N + 1
    Rp = S.reg_xy.shape[0]
    H = S.P_tab.shape[0] - 1
    t = st.t
    ks = jax.random.split(st.key, 16)
    ar = jnp.arange(N)
    v = P.v_cruise * P.dt

    E = st.E * S.decay[t]
    b_old = beliefs(S, E[:N], t)                                               # (N, Rp+1)

    # ---- drones: forced return, motion, energy ----
    thome = jnp.linalg.norm(st.xy - S.base_xy, axis=1) / P.v_cruise
    # flag rf[5] (mast, D0058): drone 0 is a tethered relay parked at 120 m over the staging base (counts in N; never
    # searches; tether power, so no swaps). Justification: a launch-site mast/tethered drone lifts the base antenna
    # above the canopy that blocks a ground antenna (the canopy-base regime of MVE-A2).
    mast = S.rf[5] & (ar == 0)
    forced = (~st.landed) & (st.energy <= thome + P.rtb_margin + P.dt) & ~mast
    typ = jnp.where(forced, RETURN, act.typ)
    typ = jnp.where(mast, RELAY, typ)
    reg = jnp.clip(act.reg, 0, Rp - 1)
    stay = st.landed & ((st.swap > 0) | (typ == RETURN) | (typ == IDLE)) & ~mast
    c = st.c
    c = c._replace(active=c.active & ~(typ == SEARCH))                         # searching releases the candidate
    tgt = jnp.where(((typ == SEARCH) | (typ == RELAY))[:, None], S.reg_xy[reg], st.xy)
    tgt = jnp.where((typ == RETURN)[:, None] | mast[:, None], S.base_xy[None], tgt)
    tgt = jnp.where(((typ == CONFIRM) | (typ == TRACK))[:, None] & c.active[:, None], c.xy, tgt)
    vec = tgt - st.xy
    dist = jnp.linalg.norm(vec, axis=1)
    mv = jnp.minimum(dist, v)
    new_xy = st.xy + vec / jnp.maximum(dist, 1e-9)[:, None] * mv[:, None]
    new_xy = jnp.where(dist[:, None] <= v, tgt, new_xy)
    new_xy = jnp.where(stay[:, None], st.xy, new_xy)
    flying = ~stay
    land_now = flying & (typ == RETURN) & (jnp.linalg.norm(new_xy - S.base_xy, axis=1) < 1e-6)
    landed = stay | land_now
    swap = jnp.where(land_now, P.t_swap, jnp.where(stay, jnp.maximum(st.swap - 1, 0), 0))
    energy = jnp.where(flying, st.energy - P.dt, st.energy)
    energy = jnp.where((landed & (swap == 0)) | mast, P.endurance, energy)
    alt = jnp.where(flying, jnp.clip(act.alt, 0, 1), st.alt)
    alt = jnp.where(mast, 1, alt)
    gi = grid_idx(new_xy)
    region = S.g2a[gi]
    region_x = S.g2a_exact[gi]
    air = flying & ~land_now

    # ---- subject motion ----
    hd = st.subj_hd + jax.random.normal(ks[0]) * S.mot[1]
    moving = S.mobile & (st.subj_st == 0) & st.subj_in
    sv = S.mot[0]
    sxy = st.subj_xy + jnp.where(moving, sv, 0.0) * jnp.array([jnp.cos(hd), jnp.sin(hd)])
    u = jax.random.uniform(ks[1], (2,))
    sst = st.subj_st
    sst = jnp.where((sst == 0) & (u[0] < S.mot[2]), 1, jnp.where((sst == 1) & (u[0] < S.mot[3]), 0, sst))
    sst = jnp.where(S.mobile & (st.subj_st < 2) & (u[1] < S.mot[4]), 2, sst)
    sst = jnp.where(S.mobile, sst, 2)
    subj_in = st.subj_in & (jnp.abs(sxy[0] + 0.05) < GX0) & (jnp.abs(sxy[1] + 0.05) < GX0)
    subj_reg = jnp.where(subj_in, S.g2a_exact[grid_idx(sxy)], -1)

    # ---- sensing: search ----
    searching = air & (typ == SEARCH) & (region_x == reg) & S.valid[reg]
    rate = S.rate[alt, region]
    p_hit = 1 - jnp.exp(-rate * P.dt)
    w = jnp.where(searching, -jnp.log1p(-p_hit * P.p_conf), 0.0)
    p_fa = 1 - math.exp(-P.fa_rate * P.dt)
    uu = jax.random.uniform(ks[2], (N, 4))
    true_hit = searching & (subj_reg == region) & (uu[:, 0] < p_hit)
    fa_hit = searching & (uu[:, 1] < p_fa)
    hit = (true_hit | fa_hit) & ~c.active
    # flag rf[3] (keep_cue, D0059): a step that produced a hit is not booked as negative evidence (its likelihood
    # under 'subject here' is ~p_hit, not 1 - p_hit p_conf); the cue's information lives in the candidate's llr.
    w = jnp.where(S.rf[3] & hit, 0.0, w)
    E = E.at[ar, ar, region].add(w)
    bk = b_old[ar, region]
    x = bk * p_hit
    pt = jnp.clip(x / jnp.maximum(x + p_fa - x * p_fa, 1e-30), 0.0, 1.0)
    llr0 = jnp.clip(jnp.log(pt + 1e-30) - jnp.log1p(-pt + 1e-7), -30.0, 16.0)
    fa_obj = S.reg_xy[region] + jax.random.uniform(ks[3], (N, 2), minval=-0.5, maxval=0.5)
    obj = jnp.where(true_hit[:, None], sxy[None], fa_obj)
    fix = obj + jax.random.normal(ks[4], (N, 2)) * (P.sig_hit_m / 1000)
    human = jnp.where(true_hit, uu[:, 2] < P.h_true, uu[:, 2] < P.h_false)
    newc = Cand(id=t * N + ar + 1, active=jnp.ones(N, bool), fix_t=jnp.full(N, t), xy=fix, llr=llr0,
                nconf=jnp.zeros(N, jnp.int32), sig=jnp.zeros(N, jnp.int32), human=human, true=true_hit)
    c = _cand_where(hit, newc, c)
    obj_xy = jnp.where(hit[:, None], obj, st.obj_xy)
    t_find = jnp.where((st.t_find < 0) & jnp.any(hit & true_hit), t, st.t_find)
    n_cand = st.n_cand + jnp.array([jnp.sum(hit & true_hit), jnp.sum(hit & ~true_hit)])

    # ---- confirm / track ----
    objnow = jnp.where(c.true[:, None], sxy[None], obj_xy)
    at_fix = jnp.linalg.norm(new_xy - c.xy, axis=1) < 1e-6
    near = jnp.linalg.norm(objnow - c.xy, axis=1) * 1000 <= P.r_track_m
    conf = air & (typ == CONFIRM) & c.active & at_fix
    conf_prog = jnp.where(conf, st.conf_prog + 1, 0)
    done = conf & (conf_prog >= P.t_conf)
    pos = near & jnp.where(c.true, uu[:, 3] < P.p_conf, uu[:, 3] < P.q_conf)
    Lc, Lcf = math.log(P.p_conf / P.q_conf), math.log((1 - P.p_conf) / (1 - P.q_conf))
    trk = air & (typ == TRACK) & c.active & at_fix
    # F0-0.2 flag rf[0] (refix_canopy): re-acquisition of an object while tracking is a fresh thermal/visual
    # detection through the same canopy gaps as the first one, so its per-minute probability scales with the canopy
    # visibility of the object's region (same vis = 1 - 0.8 tree_frac as detection; FIELD_ROC canopy pd ~0.2 of open).
    # Default False = F0-0.1 (canopy-independent p_track, audit issue 4 'generous tracking').
    vis_obj = S.vis[S.g2a[grid_idx(objnow)]]
    p_trk = P.p_track * jnp.where(S.rf[0], vis_obj, 1.0)
    refix = (done & pos) | (trk & near & (jax.random.uniform(ks[5], (N,)) < p_trk))
    nfix = objnow + jax.random.normal(ks[6], (N, 2)) * (P.sig_conf_m / 1000)
    # flag rf[3] (keep_cue): standard Bayesian search keeps a cue after a negative look and down-weights it (llr +
    # log((1-p_c)/(1-q_c))) instead of discarding it; the cue is dropped only once P(real) < KEEP_CUE_DROP. The
    # baseline candidate layer then re-confirms it (n_conf < m). Default False = F0-0.1 (drop after one negative).
    llr_new = c.llr + jnp.where(done, jnp.where(pos, Lc, Lcf), 0.0)
    drop = done & ~pos & (~S.rf[3] | (llr_new < KEEP_CUE_DROP_LLR))
    c = c._replace(llr=c.llr + jnp.where(done, jnp.where(pos, Lc, Lcf), 0.0),
                   nconf=c.nconf + (done & pos), active=c.active & ~drop,
                   xy=jnp.where(refix[:, None], nfix, c.xy), fix_t=jnp.where(refix, t, c.fix_t),
                   sig=jnp.where(refix, 1, c.sig))
    conf_prog = jnp.where(done, 0, conf_prog)
    t_conf = jnp.where((st.t_conf < 0) & jnp.any(done & pos & c.true), t, st.t_conf)

    # ---- own evidence log ----
    kap = st.kap.at[ar, ar].set(t)
    cp = Cand(*[x.at[ar, ar].set(y) for x, y in zip(st.cp, c)])
    s_xy = st.s_xy.at[ar, ar].set(new_xy)
    s_tgt = st.s_tgt.at[ar, ar].set(jnp.where(typ == SEARCH, reg, -1))

    # ---- links (two-state Markov per pair, stationary mean from the region tables) ----
    amin = jnp.minimum(alt[:, None], alt[None, :])
    p_dd = S.p_rr[amin, region[:, None], region[None, :]]
    p_db = S.p_rb[alt, region]
    # F0-0.2 flag rf[2] (sublink): links are evaluated at the drone's actual position instead of its 1 km region
    # centre, using the packs' 250 m inner link tables inside the 10 km box (outer 1 km tables outside it). A
    # searching drone sweeps its cell, so its link position is a uniform point in the cell each minute; a drone
    # confirming / tracking sits over the object (often a drainage bottom). Justification: terrain shadowing varies on
    # the 100 m scale (valley floor vs rim), which the 1 km centre sample cannot represent (audit issue 6).
    jit_ = jax.random.uniform(ks[9], (N, 2), minval=-0.5, maxval=0.5)
    lxy = jnp.where((typ == SEARCH)[:, None] & air[:, None], new_xy + jit_, new_xy)
    icol = jnp.floor((lxy[:, 0] + 5.0125) / 0.25).astype(jnp.int32)
    irow = jnp.floor((5.0125 - lxy[:, 1]) / 0.25).astype(jnp.int32)
    inb_ = (icol >= 0) & (icol < 40) & (irow >= 0) & (irow < 40)
    ii = jnp.where(inb_, irow * 40 + icol, 0)
    p_dd_in = S.in_p_rr[amin, ii[:, None], ii[None, :]].astype(jnp.float32)
    p_dd_in = jnp.where(jnp.isnan(p_dd_in), 0.0, p_dd_in)
    use_in = S.rf[2] & inb_
    p_dd = jnp.where(use_in[:, None] & use_in[None, :], p_dd_in, p_dd)
    p_db = jnp.where(use_in, S.in_p_rb[alt, ii], p_db)
    near_base = jnp.linalg.norm(new_xy - S.base_xy, axis=1) < 0.15        # within the staging area
    near_base = near_base & (S.rf[2] | jnp.any(S.base_xy != 0))         # F0-0.1: only landed drones
    p_db = jnp.where(landed | near_base, 1.0, p_db)
    p_dd = jnp.where(landed[:, None] & landed[None, :], 1.0,
                     jnp.where(landed[:, None], p_db[None, :], jnp.where(landed[None, :], p_db[:, None], p_dd)))
    Pm = jnp.zeros((M, M)).at[:N, :N].set(p_dd).at[:N, N].set(p_db).at[N, :N].set(p_db)
    Pm = jnp.where(st.flags.perfect | (st.flags.branch & (t_find >= 0)), 1.0, Pm)
    # latent Gaussian-copula AR(1) per pair: up iff z < Phi^-1(P). Marginal P(up) = P exactly, lag-1 correlation of
    # the latent = exp(-dt/theta); P = 0 / 1 links are down / up at once (no lag when a drone moves into shadow).
    rho = P.rho_link
    eps = jax.random.normal(ks[7], (M, M))
    eps = (jnp.triu(eps) + jnp.triu(eps, 1).T)
    zl = rho * st.zl + math.sqrt(1 - rho ** 2) * eps
    up = (zl < jax.scipy.special.ndtri(jnp.clip(Pm, 0.0, 1.0))) | jnp.eye(M, dtype=bool)
    A = up.astype(jnp.float32)
    for _ in range(int(math.ceil(math.log2(M))) + 1):
        A = jnp.minimum(A @ A, 1.0)
    reach = A > 0

    # ---- store-and-forward merge within components ----
    score = jnp.where(reach[:, :, None], kap[None, :, :], -2)                 # (M, M, N)
    idx = jnp.argmax(score, axis=1)                                            # (M, N)
    jj = jnp.broadcast_to(ar[None], (M, N))
    E = E[idx, jj]
    kap = kap[idx, jj]
    cp = Cand(*[x[idx, jj] for x in cp])
    s_xy = s_xy[idx, jj]
    s_tgt = s_tgt[idx, jj]

    # ---- side channel ----
    sbd_ok = st.flags.sbd & c.active & air & (jax.random.uniform(ks[8], (N,)) < S.p_sky[region])
    sbd = _cand_where(sbd_ok, c, st.sbd)

    # ---- base: negative results of false dispatches, human check, dispatch ----
    arrive = st.pend_t == t                                                    # (NR,)
    onehot_src = jax.nn.one_hot(st.pend_src, N, dtype=bool) & arrive[:, None]
    same = st.adj_id == st.pend_id[:, None]
    lg = jnp.log(jnp.maximum(1 - st.pend_G, 1e-6))[:, None]
    adj_llr = jnp.where(onehot_src, jnp.where(same, st.adj_llr, 0.0) + lg, st.adj_llr)
    adj_id = jnp.where(onehot_src, st.pend_id[:, None], st.adj_id)
    pend_t = jnp.where(arrive, -1, st.pend_t)
    mesh = Cand(*[x[N] for x in cp])
    newv = (mesh.id > 0) & (mesh.id != st.ver_id)
    ver_pass = jnp.where(newv, mesh.human, st.ver_pass)
    ver_id = jnp.where(newv, mesh.id, st.ver_id)
    nfb = S.G.shape[2]

    def pact(copy):
        ptrue = _p_true_base(ver_id, ver_pass, adj_llr, adj_id, copy)           # (NR, N)
        age = jnp.clip(t - copy.fix_t, 0, H)
        fb = jnp.clip(copy.fix_t // FB_MIN, 0, nfb - 1)
        Gv = S.G[copy.sig, :, fb, age].T                                       # (NR, N)
        return jnp.where(copy.id[None] > 0, ptrue * Gv, 0.0), Gv, ptrue

    pm, Gm, ptm = pact(mesh)
    ps, Gs, pts = pact(sbd)
    # F0-0.2 flag rf[1] (imagery_dispatch): incident command commits ground teams only after a human has seen the
    # imagery (operational practice: 'eyes-on' confirmation before dispatch; LIT_D / audit issue 4). The SBD/LoRa side
    # channel (340-byte messages) cannot carry imagery, so its report is a cue only: it cannot trigger dispatch and does
    # not count as an acknowledged delivery. Default False = F0-0.1 (SBD coordinate + onboard score can dispatch).
    # flag rf[4] (verified_id, D0058): once the base has verified a candidate's imagery (mesh), later side-channel
    # cues for the SAME candidate id may dispatch by coordinate (responders already trust that object).
    sbd_gate = S.rf[1] & ~(S.rf[4] & (ver_id == sbd.id) & (sbd.id > 0))                  # (N,)
    ps = jnp.where(sbd_gate[None], 0.0, ps)
    allp = jnp.concatenate([pm, ps], 1)                                        # (NR, 2N)
    allG = jnp.concatenate([Gm, Gs], 1)
    allxy = jnp.concatenate([mesh.xy, sbd.xy], 0)                              # (2N, 2)
    allid = jnp.concatenate([mesh.id, sbd.id])
    alltrue = jnp.concatenate([mesh.true, sbd.true])
    best = jnp.argmax(allp, 1)
    pbest = jnp.take_along_axis(allp, best[:, None], 1)[:, 0]
    # OP-9 / D0145 flag rf[6] (dispatch by elimination). Every elim line is inside `if elim_enabled(S)` (a trace-time
    # check), so default worlds trace exactly the pre-flag program (golden: campaign/elim_golden.py, incl. cal_p).
    if elim_enabled(S):
        p_el, xy_el = elim_dispatch(S, E[N], t)
        use_el = S.rf[6] & (p_el > pbest)
        pbest = jnp.where(use_el, p_el, pbest)
    ra = jnp.array(P.r_a_m) / 1000.0
    found_before = st.tau >= 0
    can = (pbest >= 1 - P.alpha) & (t >= st.blocked) & (~found_before) & (pend_t < 0)
    xhat = allxy[best]
    if elim_enabled(S):
        xhat = jnp.where(use_el[:, None], xy_el[None], xhat)
    correct = subj_in & (jnp.linalg.norm(xhat - sxy[None], axis=1) <= ra)
    if elim_enabled(S) and ELIM_AREA_KM is not None:   # a ground area team sweeps the R_e disk: found at every r_a
        correct = jnp.where(use_el, subj_in & (jnp.linalg.norm(xy_el - sxy) <= float(ELIM_AREA_KM)), correct)
    tau = jnp.where(can & correct, t + 1, st.tau)
    wrong = can & ~correct
    blocked = jnp.where(wrong, t + 1 + P.delta_fa, st.blocked)
    pend_t = jnp.where(wrong, t + P.delta_fa, pend_t)
    pend_id = jnp.where(wrong, allid[best], st.pend_id)
    pend_src = jnp.where(wrong, best % N, st.pend_src)
    pend_G = jnp.where(wrong, jnp.take_along_axis(allG, best[:, None], 1)[:, 0], st.pend_G)
    if elim_enabled(S):          # an elimination dispatch has no candidate: id 0 (ids start at 1), src 0, G = 1
        pend_id = jnp.where(wrong & use_el, 0, pend_id)
        pend_src = jnp.where(wrong & use_el, 0, pend_src)
        pend_G = jnp.where(wrong & use_el, 1.0, pend_G)
    nfd = st.nfd + wrong
    reward = jnp.where(found_before, 0.0, -P.dt)
    t_deliv = jnp.where((st.t_deliv < 0) & jnp.any(alltrue & (allid > 0)), t, st.t_deliv)

    # ---- acknowledgements back to drones (base link or SBD MT) ----
    inb = reach[:N, N]
    pr_ = P.primary_r
    use_mesh = inb & (mesh.id > 0)
    sbd_ok = sbd_ok & ~sbd_gate
    ack_id = jnp.where(use_mesh, mesh.id, jnp.where(sbd_ok, sbd.id, st.ack_id))
    ack_fix = jnp.where(use_mesh, jnp.where(sbd_ok & (sbd.id == mesh.id), jnp.maximum(mesh.fix_t, sbd.fix_t),
                                            mesh.fix_t), jnp.where(sbd_ok, sbd.fix_t, st.ack_fix))
    ack_p = jnp.where(use_mesh, jnp.maximum(ptm[pr_], jnp.where(sbd.id == mesh.id, pts[pr_], 0.0)),
                      jnp.where(sbd_ok, pts[pr_], st.ack_p))

    # ---- diagnostics: dispatch calibration and base-belief calibration (I11) ----
    disp_n = st.disp_n + can
    disp_c = st.disp_c + (can & correct)
    disp_p = st.disp_p + jnp.where(can, pbest, 0.0)
    # negative-evidence beliefs are the posterior given 'no confirmed detection of the subject': calibrate on that event
    snap = ((t == CAL_T[0]) | (t == CAL_T[1]) | (t == CAL_T[2])) & (t_conf < 0)
    bB = beliefs(S, E[N], t + 1)                                               # (Rp+1,)
    valid1 = jnp.concatenate([S.valid, jnp.array([True])])
    occ = jnp.zeros(Rp + 1).at[jnp.where(subj_reg >= 0, subj_reg, Rp)].set(1.0)
    bins = jnp.clip(jnp.searchsorted(CAL_EDGES, bB, side="right") - 1, 0, 8)
    wv = (snap & valid1).astype(jnp.float32)
    cal_n = st.cal_n + jnp.zeros(9).at[bins].add(wv)
    cal_hit = st.cal_hit + jnp.zeros(9).at[bins].add(wv * occ)
    cal_p = st.cal_p + jnp.zeros(9).at[bins].add(wv * bB)

    nst = st._replace(
        t=t + 1, key=ks[15], subj_xy=sxy, subj_hd=hd, subj_st=sst.astype(jnp.int32), subj_in=subj_in,
        xy=new_xy, alt=alt, energy=energy, landed=landed, swap=swap, conf_prog=conf_prog, forced=forced, c=c,
        obj_xy=obj_xy, E=E, kap=kap, cp=cp, s_xy=s_xy, s_tgt=s_tgt, up=up, zl=zl, reach=reach, sbd=sbd, ver_id=ver_id,
        ver_pass=ver_pass, adj_llr=adj_llr, adj_id=adj_id, blocked=blocked, pend_t=pend_t, pend_id=pend_id,
        pend_src=pend_src, pend_G=pend_G, tau=tau, nfd=nfd, ack_id=ack_id, ack_fix=ack_fix, ack_p=ack_p,
        t_find=t_find, t_conf=t_conf, t_deliv=t_deliv, n_cand=n_cand, conn_steps=st.conn_steps + jnp.sum(inb & air),
        fly_steps=st.fly_steps + jnp.sum(air),
        conn_bins=st.conn_bins.at[jnp.minimum(t // 30, 15)].add(jnp.sum(inb & air).astype(jnp.int32)),
        fly_bins=st.fly_bins.at[jnp.minimum(t // 30, 15)].add(jnp.sum(air).astype(jnp.int32)), disp_n=disp_n, disp_c=disp_c, disp_p=disp_p,
        cal_n=cal_n, cal_hit=cal_hit, cal_p=cal_p)
    info = dict(reward=reward, base_changed=None)
    if elim_enabled(S):                               # OP-9 screen: per-step elimination probability (max over r_a)
        info["p_el"] = jnp.max(p_el)
    return nst, info


# ------------------------------------------------------------------------------------------------------------------
# Observation (actor) and privileged (critic) views
class Public(NamedTuple):
    """Everything a drone could know. Built ONLY from these fields (type separation, invariant I2)."""
    t: jnp.ndarray
    flags: Flags
    xy: jnp.ndarray
    alt: jnp.ndarray
    energy: jnp.ndarray
    landed: jnp.ndarray
    swap: jnp.ndarray
    forced: jnp.ndarray
    E_drones: jnp.ndarray     # (N, N, Rp): each drone's own evidence copies
    c_id: jnp.ndarray
    c_active: jnp.ndarray
    c_fix_t: jnp.ndarray
    c_xy: jnp.ndarray
    c_llr: jnp.ndarray
    c_nconf: jnp.ndarray
    s_xy: jnp.ndarray         # (N, N, 2) last known teammate positions
    s_tgt: jnp.ndarray        # (N, N) last known teammate search targets
    hear: jnp.ndarray         # (N, N) whom I am connected to this step (comm-observable)
    conn_base: jnp.ndarray    # (N,)
    ack_id: jnp.ndarray
    ack_fix: jnp.ndarray
    ack_p: jnp.ndarray


def public_view(st: State) -> Public:
    N = st.xy.shape[0]
    return Public(t=st.t, flags=st.flags, xy=st.xy, alt=st.alt, energy=st.energy, landed=st.landed, swap=st.swap,
                  forced=st.forced, E_drones=st.E[:N], c_id=st.c.id, c_active=st.c.active, c_fix_t=st.c.fix_t,
                  c_xy=st.c.xy, c_llr=st.c.llr, c_nconf=st.c.nconf, s_xy=st.s_xy[:N], s_tgt=st.s_tgt[:N],
                  hear=st.reach[:N, :N], conn_base=st.reach[:N, N], ack_id=st.ack_id, ack_fix=st.ack_fix,
                  ack_p=st.ack_p)


class Obs(NamedTuple):
    t: jnp.ndarray
    sbd: jnp.ndarray
    perfect: jnp.ndarray
    xy: jnp.ndarray
    alt: jnp.ndarray
    energy: jnp.ndarray
    landed: jnp.ndarray
    belief: jnp.ndarray       # (N, Rp+1)
    c_id: jnp.ndarray
    c_active: jnp.ndarray
    c_fix_t: jnp.ndarray
    c_xy: jnp.ndarray
    c_llr: jnp.ndarray
    c_nconf: jnp.ndarray
    s_xy: jnp.ndarray
    s_tgt: jnp.ndarray
    hear: jnp.ndarray
    conn_base: jnp.ndarray
    ack_id: jnp.ndarray
    ack_fix: jnp.ndarray
    ack_p: jnp.ndarray


def observe(S: Static, pub: Public) -> Obs:
    b = beliefs(S, pub.E_drones, pub.t)
    return Obs(t=pub.t, sbd=pub.flags.sbd, perfect=pub.flags.perfect, xy=pub.xy, alt=pub.alt, energy=pub.energy,
               landed=pub.landed, belief=b, c_id=pub.c_id, c_active=pub.c_active, c_fix_t=pub.c_fix_t,
               c_xy=pub.c_xy, c_llr=pub.c_llr, c_nconf=pub.c_nconf, s_xy=pub.s_xy, s_tgt=pub.s_tgt, hear=pub.hear,
               conn_base=pub.conn_base, ack_id=pub.ack_id, ack_fix=pub.ack_fix, ack_p=pub.ack_p)


def privileged(S: Static, st: State):
    N = st.xy.shape[0]
    return dict(subj_xy=st.subj_xy, subj_in=st.subj_in, subj_st=st.subj_st, up=st.up, link_latent=st.zl, c_true=st.c.true,
                base_belief=beliefs(S, st.E[N], st.t), team_belief=beliefs(S, jnp.max(st.E[:N], 0), st.t),
                tau=st.tau)
