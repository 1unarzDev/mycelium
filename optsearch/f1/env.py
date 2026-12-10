"""F1 environment: F0's functional single-episode env (f0/env.py, F0-0.2) with F1 physics (plan sections 2-3).

Same API as F0:  reset(key, S, N, flags) / step(S, st, act) -> (st, info) / observe(S, public_view(st)) / privileged.
The information model, base, human imagery check, dispatch and D0018 accounting are F0's code, copied verbatim (the
F0 file is frozen); NC5 (F0-limit equivalence) and I4/I12 guard the copy. RNG: F0's key splits and their uses are kept
(ks[0..9], ks[15]); F1-only randomness uses ks[10..14] and fold_in(key, 1001+) at reset, so in F0-limit mode most
episodes reproduce F0 exactly.

F1 changes (all reduce to F0 when S.lim):
  * evidence = per-copy sweep counts C[n, j, b, k] on 250 m blocks, k = 2 * alt + spd; belief of a block
      b(b) ~ ppub[t, b] * sum_s qw[b, s] prod_k (1 - q[b, s, k] p_conf vis[b])^C_k     (exact for a static subject)
  * search = lane sweeps: a drone searching region k flies to the best block of k (own posterior x expected q) and
    completes a sweep after tsweep[alt, spd] minutes of time on the block; one sweep = one detection trial with
    probability q[b, s_subj, k] (persistent latent visibility s_subj, redrawn when the subject changes block);
  * links: P(up) = Phi((MAPL - PL - e_i - e_j) / sig_r) from per-block / per-sub-cell path loss (arm, foliage level and
    offset applied in world.py), endpoint field e ~ N(0, sig_e) per block per episode, F0's AR(1) Gaussian copula;
  * subject: terrain agent (strategies, Tobler, barriers) on the 100 m tile rasters;
  * energy: per-minute drain in cruise-minutes by activity (slow search, cruise, loiter) + climb cost.
"""
from typing import NamedTuple
import math
import jax
import jax.numpy as jnp
import numpy as np
from optsearch.f0.env import (IDLE, SEARCH, RELAY, RETURN, CONFIRM, TRACK, P, NR, GX0, Cand, Act as _Act0, grid_idx,
                              _empty_cand, _sel, _cand_where, _p_true_base, KEEP_CUE_DROP_LLR, CAL_EDGES, CAL_T)
from optsearch.f0.motion import FB_MIN

__all__ = ["IDLE", "SEARCH", "RELAY", "RETURN", "CONFIRM", "TRACK", "P", "Static", "Flags", "Act", "State", "reset",
           "step", "observe", "public_view", "privileged", "to_static", "beliefs_blk", "region_beliefs"]
NSTRAT = 6
PFA0 = 1 - math.exp(-P.fa_rate * P.dt)                       # F0's constants (F0-limit uses them verbatim)
LC0, LCF0 = math.log(P.p_conf / P.q_conf), math.log((1 - P.p_conf) / (1 - P.q_conf))
CP_T, CP_F = 1 - 1e-6, 1e-6                                   # conf_perfect rates (only used when S.cperf is set)


class Static(NamedTuple):
    # ---- F0 fields (region level; planner-computable averages in F1 mode) ----
    reg_xy: jnp.ndarray
    valid: jnp.ndarray
    g2a: jnp.ndarray
    g2a_exact: jnp.ndarray
    base_area: jnp.ndarray
    rate: jnp.ndarray
    p_rr: jnp.ndarray
    p_rb: jnp.ndarray
    p_sky: jnp.ndarray
    P_tab: jnp.ndarray
    decay: jnp.ndarray
    G: jnp.ndarray
    prior_logit: jnp.ndarray
    mobile: jnp.ndarray
    mot: jnp.ndarray
    base_xy: jnp.ndarray
    vis: jnp.ndarray
    in_p_rr: jnp.ndarray
    in_p_rb: jnp.ndarray
    rf: jnp.ndarray
    # ---- F1 ----
    lim: jnp.ndarray          # () bool: F0-limit (blocks = regions, F0 links / motion / energy)
    blk_reg: jnp.ndarray      # (Bp,)
    blk_valid: jnp.ndarray    # (Bp,)
    blk_xy: jnp.ndarray       # (Bp, 2) km
    reg_blk: jnp.ndarray      # (Rp, nsub)
    lnq: jnp.ndarray          # (Bp, S, 4) log(1 - q p_conf vis): booked negative evidence per sweep
    q: jnp.ndarray            # (Bp, S, 4)
    lqw: jnp.ndarray          # (Bp, S) log latent weights
    visb: jnp.ndarray         # (Bp,)
    tsweep: jnp.ndarray       # (2, 2) minutes
    ppub: jnp.ndarray         # (H+1, Bp+1)
    bdecay: jnp.ndarray       # (H+1, Bp)
    sub_logit: jnp.ndarray    # (1600, 16) log weight of the 16 sub-blocks of each 1 km tile cell (initial position)
    links_f1: jnp.ndarray     # () bool
    pl_dd: jnp.ndarray        # (2, Bp, Bp)
    pl_db: jnp.ndarray        # (2, Bp, 16)
    lk: jnp.ndarray           # (3,) mapl, sig_r, sig_e
    sky: jnp.ndarray          # (2, Bp)
    mot_f1: jnp.ndarray       # () bool: terrain agent
    mfield: jnp.ndarray       # (7, 400, 400) gx, gy, rx, ry, route, veg, barrier
    mpar: jnp.ndarray         # (2 + NSTRAT,) scale, unused, strategy cumulative mix
    e_rel: jnp.ndarray        # (4,) slow, cruise, loiter, 0
    climb_rel: jnp.ndarray    # ()
    blk_half: jnp.ndarray     # () km: half block size (0.5 in F0-limit, 0.125 otherwise)
    cdt: jnp.ndarray          # (0,) dtype probe of the sweep-count state: float16 in F1 (exact integer counts <= 2048),
                              # float32 in F0-limit (F0's effort, bitwise NC5)
    hum: jnp.ndarray          # (2,) int32 hum_delay [lo, hi] minutes (D0113): the base's human imagery check result is
                              # available d ~ U{lo..hi} min after the imagery arrives; [0, 0] = F0 (instant, bitwise)
    cperf: jnp.ndarray = None # () bool, H-pair-F1 `conf_perfect` (D0149; learn/hpair_f1.py). None (default, never set by
                              # to_static) = this code path is not traced at all -> bitwise default. True: a PERFORMED
                              # confirmation look (drone at the fix, object within r_track) is positive w.p. 1 - 1e-6 for
                              # a true object and 1e-6 for a false alarm, independent of the canopy visibility at the fix;
                              # its LLR uses those rates. t_conf, track/refix and the human check are unchanged.
    radio: jnp.ndarray = None # (5,) float32, G-COMMS radio tier (OP-74; f1/radio.py): [goodput B/s, duty cap, imagery chip
                              # bytes, telemetry bytes per drone per step, step seconds]. None (default; to_static never sets
                              # it) = the throughput path is not traced at all -> bitwise default F1.
                              # Dwell follow-on (OP-144; f1/radio.with_dwell): an EXTENDED radio vector (10,) adds
                              # [R_db lo, R_db hi, R_dd lo, R_dd hi] footprint radii in km per altitude band (ITM median
                              # range at the tier MAPL) and dwell_on -> per-step contact
                              # time is limited by the chord through the next hop's footprint / relative speed
                              # (_dwell_tc). A 5-vector traces exactly the pre-change layer (bitwise).
    spdx: jnp.ndarray = None  # (2,) float32, G-COMMS speed follow-on (OP-144; f1/radio.speed_vec): [k, transit power ratio
                              # P(k v_cruise) / P(v_cruise)] (Zeng 2019 curve, f1/products/energy.py). Transit cruise x k;
                              # transit drain x ratio; forced-return threshold in cruise-minutes at k v. Sweeps keep their
                              # detection-table speeds. None (default) = not traced -> bitwise default F1.
    sens: jnp.ndarray = None  # (5,) float32, E-ML2 sensor parameters (f1/sensor.py; prereg E-ML2-perception G1):
                              # [pconf_w, qconf_w, pconf_b, qconf_b, clip]. World: a performed confirm look is positive
                              # w.p. min(pconf_w vfix, clip) at a true object, qconf_w at a false alarm. Belief: its LLR
                              # uses min(pconf_b vfix, clip) and qconf_b. F1 only (F0-limit keeps F0's constants). None
                              # (default; to_static never sets it) = not traced -> bitwise default F1. lnq is rebuilt by
                              # sensor.sensor_static, never here.


def to_static(w) -> Static:
    from optsearch.f0 import env as E0
    s0 = E0.to_static(w)
    from optsearch.f1.sensor import lnq_table
    q = np.asarray(w.q, np.float64)
    lnq = lnq_table(q, w.visb, P.p_conf)                 # log(1 - q p_conf vis), same float64 expression as before
    if w.lim:
        lnq = -np.ones_like(lnq)                     # F0-limit books F0's effort w; logL = -sum(w) exactly as F0
    lqw = np.log(np.maximum(np.asarray(w.qw, np.float64), 1e-30))
    # initial sub-block weights per 1 km tile cell (F1: fine prior; F0-limit: unused)
    sub = np.zeros((1600, 16), np.float32)
    if not w.lim:
        from optsearch.f0.world import _load
        z = _load(w.site.replace("control_", "")) if not w.site.startswith("control_") else None
        if z is not None:
            pr = z["prior"].astype(np.float64)                      # (400, 400) 100 m; 1 km cell = 10 x 10
            c = (np.arange(400) + 0.5) * 0.1 - 20.05
            cc = np.floor((c + 20.05) / 0.25).astype(int) % 4      # sub-col of each 100 m column within its 1 km cell
            rr = np.floor((20.05 - (-c)) / 0.25).astype(int) % 4
            g = pr.reshape(40, 10, 40, 10)
            for i in range(10):
                for j in range(10):
                    sub[:, rr[i] * 4 + cc[j]] += g[:, i, :, j].reshape(1600)
    sub_logit = np.log(np.maximum(sub, 1e-30)) if sub.any() else np.zeros((1600, 16), np.float32)
    if w.mot is not None:
        mf = np.stack([w.mot[k] for k in ("gx", "gy", "rx", "ry", "route", "veg")] + [w.mot["barrier"].astype(np.float32)])
    else:
        mf = np.zeros((7, 1, 1), np.float32)
    mix = np.cumsum(np.asarray(w.strat_mix, np.float64) / np.sum(w.strat_mix))
    lnk = np.array([w.mapl, w.sig_r, w.sig_e], np.float32)
    links_f1 = (not w.lim) and dict(w.factors).get("links", False)
    return Static(*s0, lim=jnp.asarray(bool(w.lim)), blk_reg=jnp.asarray(w.blk_reg), blk_valid=jnp.asarray(w.blk_valid),
                  blk_xy=jnp.asarray(w.blk_xy, jnp.float32), reg_blk=jnp.asarray(w.reg_blk),
                  lnq=jnp.asarray(lnq, jnp.float32), q=jnp.asarray(q, jnp.float32), lqw=jnp.asarray(lqw, jnp.float32),
                  visb=jnp.asarray(w.visb, jnp.float32), tsweep=jnp.asarray(w.tsweep, jnp.float32),
                  ppub=jnp.asarray(w.ppub, jnp.float32), bdecay=jnp.asarray(w.bdecay, jnp.float32),
                  sub_logit=jnp.asarray(sub_logit, jnp.float32), links_f1=jnp.asarray(bool(links_f1)),
                  pl_dd=jnp.asarray(w.pl_dd), pl_db=jnp.asarray(w.pl_db, jnp.float32), lk=jnp.asarray(lnk),
                  sky=jnp.asarray(w.sky, jnp.float32), mot_f1=jnp.asarray(w.mot is not None),
                  mfield=jnp.asarray(mf, jnp.float32),
                  mpar=jnp.asarray(np.r_[w.mot_scale, 0.0, mix], jnp.float32), e_rel=jnp.asarray(w.e_rel, jnp.float32),
                  climb_rel=jnp.asarray(w.climb_rel, jnp.float32),
                  blk_half=jnp.asarray(0.5 if w.nsub == 1 else 0.125, jnp.float32),
                  cdt=jnp.zeros((0,), jnp.float32 if w.lim else jnp.float16),
                  hum=jnp.asarray(tuple(getattr(w, "hum_delay", (0, 0)) or (0, 0)), jnp.int32))


class Flags(NamedTuple):
    perfect: jnp.ndarray
    sbd: jnp.ndarray
    branch: jnp.ndarray = False
    spd: jnp.ndarray = 1          # search speed index: 0 slow (7 m/s), 1 cruise (15 m/s; F0)


class Act(NamedTuple):
    typ: jnp.ndarray
    reg: jnp.ndarray
    alt: jnp.ndarray
    spd: jnp.ndarray = -1         # ignored: the search speed is episode-level (Flags.spd), so counts need 2 classes
    goto: jnp.ndarray = None      # (N, 2) km or None. G-COMMS chase (OP-158): a RELAY drone with a finite row flies to
                                  # that point instead of its region centre. None (every existing caller) = not traced.


class State(NamedTuple):
    t: jnp.ndarray
    key: jnp.ndarray
    flags: Flags
    subj_xy: jnp.ndarray
    subj_hd: jnp.ndarray
    subj_st: jnp.ndarray
    subj_in: jnp.ndarray
    in_area0: jnp.ndarray
    xy: jnp.ndarray
    alt: jnp.ndarray
    energy: jnp.ndarray
    landed: jnp.ndarray
    swap: jnp.ndarray
    conf_prog: jnp.ndarray
    forced: jnp.ndarray
    c: Cand
    obj_xy: jnp.ndarray
    E: jnp.ndarray            # (M, N, Bp, 4) sweep counts per copy (name kept from F0)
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
    t_find: jnp.ndarray
    t_conf: jnp.ndarray
    t_deliv: jnp.ndarray
    n_cand: jnp.ndarray
    conn_steps: jnp.ndarray
    fly_steps: jnp.ndarray
    conn_bins: jnp.ndarray
    fly_bins: jnp.ndarray
    disp_n: jnp.ndarray
    disp_c: jnp.ndarray
    disp_p: jnp.ndarray
    cal_n: jnp.ndarray
    cal_hit: jnp.ndarray
    cal_p: jnp.ndarray
    # ---- F1 ----
    cur_blk: jnp.ndarray      # (N,) block being swept (-1 none)
    prog: jnp.ndarray         # (N,) minutes of sweep progress on cur_blk
    subj_s: jnp.ndarray       # () latent visibility sample
    subj_blk: jnp.ndarray     # () block of the subject (-1 outside the area)
    subj_strat: jnp.ndarray   # () strategy (terrain agent)
    e_field: jnp.ndarray      # (Bp + 1,) endpoint shadowing field (dB); last = base
    n_sweep: jnp.ndarray      # () sweeps completed (diagnostic, I9)
    n_sweep_hit: jnp.ndarray  # () sweeps over the subject's block (diagnostic, I9)
    sum_q_hit: jnp.ndarray    # () sum of the true detection probability on those sweeps (I9)
    n_true_hit: jnp.ndarray   # () true detections
    ver_ready: jnp.ndarray    # (N,) step from which the human check of ver_id is available (hum_delay; t+0 when off)
    hkey: jnp.ndarray         # per-episode key of the hum_delay stream (fold_in(key, 1010); unused when off)
    n_arr: jnp.ndarray        # () imagery arrivals at the base so far (hum_delay draws are keyed by arrival order)
    # ---- G-COMMS (only when S.radio is set; None otherwise, i.e. absent from the scan carry) ----
    img: jnp.ndarray = None      # (N,) imagery bytes of source j's current candidate already at the base
    img_id: jnp.ndarray = None   # (N,) candidate id that img[j] belongs to
    t_img: jnp.ndarray = None    # () first step at which a TRUE candidate's imagery completed at the base (-1 never)
    img_wait: jnp.ndarray = None # () steps the base held a true cue whose imagery was not complete (delivery-bound time)
    img_unl: jnp.ndarray = None  # () true chips completed by unload at the base (ferry / return-to-report), not by link


# ------------------------------------------------------------------------------------------------------------- helpers
def blk_of(S: Static, xy, exact=True):
    """km (..., 2) -> block id (-1 outside the area if exact)."""
    gi = grid_idx(xy)
    r = S.g2a_exact[gi] if exact else S.g2a[gi]
    rr = jnp.maximum(r, 0)
    nsub = S.reg_blk.shape[1]
    if nsub == 1:
        b = S.reg_blk[rr, 0]
    else:
        rx = S.reg_xy[rr]
        j = jnp.clip(jnp.floor((xy[..., 0] - (rx[..., 0] - 0.5)) / 0.25).astype(jnp.int32), 0, 3)
        i = jnp.clip(jnp.floor(((rx[..., 1] + 0.5) - xy[..., 1]) / 0.25).astype(jnp.int32), 0, 3)
        b = S.reg_blk[rr, i * 4 + j]
    return jnp.where(r >= 0, b, -1) if exact else b


def sub_of(S: Static, xy, b):
    bx = S.blk_xy[jnp.maximum(b, 0)]
    j = jnp.clip(jnp.floor((xy[..., 0] - (bx[..., 0] - 0.125)) / 0.0625).astype(jnp.int32), 0, 3)
    i = jnp.clip(jnp.floor(((bx[..., 1] + 0.125) - xy[..., 1]) / 0.0625).astype(jnp.int32), 0, 3)
    return i * 4 + j


def _lnq2(S: Static, spd):
    """(Bp, S, 2) per-sweep log factors for the two count classes (altitude bands) at the episode's search speed."""
    spd = jnp.asarray(spd, jnp.int32)
    return jnp.stack([S.lnq[:, :, spd], S.lnq[:, :, 2 + spd]], -1)


def _logL(S: Static, Ct, spd=1):
    """Ct (..., Bp, 2) counts (class = altitude band; search speed is episode-level) -> (..., Bp) log marginal
    likelihood of 'no confirmed detection'."""
    return jax.scipy.special.logsumexp(S.lqw + jnp.einsum("...bk,bsk->...bs", Ct.astype(jnp.float32), _lnq2(S, spd)), axis=-1)


def beliefs_blk(S: Static, C, t, spd=1):
    """C (..., Nsrc, Bp, 4) -> (..., Bp + 1) block beliefs (outside last)."""
    Pt = S.ppub[t]
    w = Pt[:-1] * jnp.exp(_logL(S, C.astype(jnp.float32).sum(-3), spd))
    tot = w.sum(-1, keepdims=True) + Pt[-1]
    return jnp.concatenate([w, jnp.broadcast_to(Pt[-1], w.shape[:-1] + (1,))], -1) / tot


def region_beliefs(S: Static, bb):
    """(..., Bp + 1) -> (..., Rp + 1)."""
    reg = bb[..., S.reg_blk].sum(-1)                                          # (..., Rp)
    reg = jnp.where(S.valid, reg, 0.0)
    return jnp.concatenate([reg, bb[..., -1:]], -1)


def _post_q(S: Static, Ct_b, b, k, spd=1):
    """Posterior-expected detection probability of a sweep of block b (q column k) given counts Ct_b (..., 2)."""
    lw = S.lqw[b] + jnp.einsum("...k,...sk->...s", Ct_b.astype(jnp.float32), _lnq2(S, spd)[b])
    wn = jax.nn.softmax(lw, axis=-1)
    return (wn * jnp.take_along_axis(S.q[b], k[..., None, None], axis=-1)[..., 0]).sum(-1)


def _mfield(S: Static, xy):
    col = jnp.clip(jnp.floor((xy[0] + 20.05) / 0.1).astype(jnp.int32), 0, S.mfield.shape[2] - 1)
    row = jnp.clip(jnp.floor((20.05 - xy[1]) / 0.1).astype(jnp.int32), 0, S.mfield.shape[1] - 1)
    return S.mfield[:, row, col]


def _terrain_step(S: Static, xy, hd, st, strat, key, moving):
    """JAX twin of products.terrain.step for one subject (same rules; RNG differs)."""
    k1, k2, k3, k4 = jax.random.split(key, 4)
    f = _mfield(S, xy)
    gx, gy, rx, ry, route, veg = f[0], f[1], f[2], f[3], f[4], f[5]
    gn = jnp.hypot(gx, gy) + 1e-9
    rn = jnp.hypot(rx, ry) + 1e-9
    nz = jax.random.normal(k1, (4,))
    h0 = hd + nz[0] * S.mot[1]
    wr = jnp.clip(route / 100.0, 0.0, 1.0)
    h1 = jnp.arctan2(wr * (-ry / rn) + (1 - wr) * jnp.sin(hd), wr * (-rx / rn) + (1 - wr) * jnp.cos(hd)) + 0.2 * nz[1]
    h2 = hd + 0.1 * nz[2]
    h3 = jnp.arctan2(0.5 * (-gy / gn) + 0.5 * jnp.sin(hd), 0.5 * (-gx / gn) + 0.5 * jnp.cos(hd)) + 0.3 * nz[3]
    h4 = jnp.arctan2(0.5 * (gy / gn) + 0.5 * jnp.sin(hd), 0.5 * (gx / gn) + 0.5 * jnp.cos(hd)) + 0.3 * nz[3]
    hd2 = jnp.select([strat == 1, strat == 2, strat == 3, strat == 4], [h1, h2, h3, h4], h0)
    flat_top = (strat == 4) & (gn < 0.02)
    mv = moving & (strat != 5)
    s_dir = gx * jnp.cos(hd2) + gy * jnp.sin(hd2)
    v = S.mot[0] * S.mpar[0] * jnp.exp(-3.5 * jnp.abs(s_dir + 0.05)) / math.exp(-0.175) * jnp.where(route < 25.0, 1.0, veg)
    nxy = xy + jnp.where(mv, v, 0.0) * jnp.array([jnp.cos(hd2), jnp.sin(hd2)])
    blocked = (_mfield(S, nxy)[6] > 0.5) & mv
    nxy = jnp.where(blocked, xy, nxy)
    hd2 = jnp.where(blocked, hd2 + jnp.where(jax.random.uniform(k2) < 0.5, -1.0, 1.0) * math.pi / 2, hd2)
    return nxy, hd2, flat_top


# ------------------------------------------------------------------------------------------------------------- reset
def reset(key, S: Static, N: int, flags: Flags) -> State:
    Rp = S.reg_xy.shape[0]
    Bp = S.blk_reg.shape[0]
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    cell = jax.random.categorical(k1, S.prior_logit)
    inside = cell < 1600
    row, col = cell // 40, cell % 40
    off = jax.random.uniform(k2, (2,), minval=0.0, maxval=1.0)
    # F1: position inside the 1 km cell follows the fine prior (sub-block), F0-limit: uniform (F0)
    kf = jax.random.split(jax.random.fold_in(key, 1001), 4)
    sb = jax.random.categorical(kf[0], S.sub_logit[jnp.minimum(cell, 1599)])
    off1 = jnp.array([(sb % 4).astype(jnp.float32) * 0.25, (sb // 4).astype(jnp.float32) * 0.25]) + 0.25 * off
    off = jnp.where(S.lim, off, off1)
    sx = (col.astype(jnp.float32) - GX0 + off[0])
    sy = GX0 - row.astype(jnp.float32) - off[1]
    subj_xy = jnp.where(inside, jnp.array([sx, sy]), jnp.array([99.0, 99.0]))
    st0 = jnp.where(S.mobile, jnp.where(jax.random.uniform(k3) < S.mot[5], 0, 1), 2)
    strat = jnp.searchsorted(S.mpar[2:], jax.random.uniform(kf[1]), side="right").astype(jnp.int32)
    strat = jnp.minimum(strat, NSTRAT - 1)
    st0 = jnp.where(S.mot_f1 & S.mobile & (strat == 5), 2, st0)
    sblk = jnp.where(inside, blk_of(S, subj_xy), -1)
    s_s = jax.random.categorical(kf[2], S.lqw[jnp.maximum(sblk, 0)])
    sig_e = S.lk[2]
    e_field = jax.random.normal(kf[3], (Bp + 1,)) * sig_e
    M = N + 1
    zN = jnp.zeros(N, jnp.int32)
    up0 = jnp.eye(M, dtype=bool)
    st0_ = State(
        t=jnp.int32(0), key=k5, flags=flags, subj_xy=subj_xy, subj_hd=jax.random.uniform(k4, (), maxval=2 * math.pi),
        subj_st=st0.astype(jnp.int32), subj_in=inside, in_area0=inside & (S.g2a_exact[jnp.minimum(cell, 1599)] >= 0),
        xy=jnp.broadcast_to(S.base_xy, (N, 2)), alt=zN, energy=jnp.full(N, P.endurance), landed=jnp.ones(N, bool), swap=zN,
        conf_prog=zN, forced=jnp.zeros(N, bool), c=_empty_cand((N,)), obj_xy=jnp.zeros((N, 2)),
        E=jnp.zeros((M, N, Bp, 2), S.cdt.dtype), kap=-jnp.ones((M, N), jnp.int32), cp=_empty_cand((M, N)),
        s_xy=jnp.zeros((M, N, 2)), s_tgt=-jnp.ones((M, N), jnp.int32), up=up0,
        zl=(lambda e: jnp.triu(e) + jnp.triu(e, 1).T)(jax.random.normal(k4, (M, M))), reach=jnp.ones((M, M), bool),
        sbd=_empty_cand((N,)), ver_id=zN, ver_pass=jnp.zeros(N, bool),
        adj_llr=jnp.zeros((NR, N)), adj_id=jnp.zeros((NR, N), jnp.int32),
        blocked=jnp.zeros(NR, jnp.int32), pend_t=-jnp.ones(NR, jnp.int32), pend_id=jnp.zeros(NR, jnp.int32),
        pend_src=jnp.zeros(NR, jnp.int32), pend_G=jnp.zeros(NR), tau=-jnp.ones(NR, jnp.int32),
        nfd=jnp.zeros(NR, jnp.int32), ack_id=zN, ack_fix=-jnp.ones(N, jnp.int32), ack_p=jnp.zeros(N),
        t_find=jnp.int32(-1), t_conf=jnp.int32(-1), t_deliv=jnp.int32(-1), n_cand=jnp.zeros(2, jnp.int32), conn_steps=jnp.int32(0),
        fly_steps=jnp.int32(0), conn_bins=jnp.zeros(16, jnp.int32), fly_bins=jnp.zeros(16, jnp.int32), disp_n=jnp.zeros(NR),
        disp_c=jnp.zeros(NR), disp_p=jnp.zeros(NR), cal_n=jnp.zeros(9), cal_hit=jnp.zeros(9), cal_p=jnp.zeros(9),
        cur_blk=-jnp.ones(N, jnp.int32), prog=jnp.zeros(N), subj_s=s_s.astype(jnp.int32), subj_blk=sblk.astype(jnp.int32),
        subj_strat=strat, e_field=e_field, n_sweep=jnp.int32(0), n_sweep_hit=jnp.int32(0), sum_q_hit=jnp.float32(0.0),
        n_true_hit=jnp.int32(0), ver_ready=zN, hkey=jax.random.fold_in(key, 1010),
        n_arr=jnp.int32(0))
    if S.radio is not None:                      # trace-time branch: absent in every default Static
        st0_ = st0_._replace(img=jnp.zeros(N, jnp.float32), img_id=zN, t_img=jnp.int32(-1), img_wait=jnp.int32(0),
                             img_unl=jnp.int32(0))
    return st0_


# ------------------------------------------------------------------------------------------------------------- step
def step(S: Static, st: State, act: Act):
    N = st.xy.shape[0]
    M = N + 1
    Rp = S.reg_xy.shape[0]
    Bp = S.blk_reg.shape[0]
    H = S.P_tab.shape[0] - 1
    t = st.t
    ks = jax.random.split(st.key, 16)
    ar = jnp.arange(N)
    v = P.v_cruise * P.dt
    if S.spdx is not None:                       # OP-144 speed follow-on (trace-time; never in a default Static)
        v = v * S.spdx[0]
    spd_ep = jnp.clip(jnp.asarray(getattr(st.flags, "spd", 1), jnp.int32), 0, 1)     # search speed: episode-level
    spd = spd_ep * jnp.ones(N, jnp.int32)

    E = (st.E * S.bdecay[t][None, None, :, None]).astype(st.E.dtype)
    Cown = E[:N].astype(jnp.float32).sum(1)                                    # (N, Bp, 2) own knowledge (all sources)
    b_old = beliefs_blk(S, E[:N], t, spd_ep)                                   # (N, Bp+1)

    # ---- drones: forced return, motion, energy ----
    thome = jnp.linalg.norm(st.xy - S.base_xy, axis=1) / P.v_cruise
    if S.spdx is not None:                       # cruise-minutes to fly home at k x cruise: (d / k v) min x ratio
        thome = thome * S.spdx[1] / S.spdx[0]
    mast = S.rf[5] & (ar == 0)
    forced = (~st.landed) & (st.energy <= thome + P.rtb_margin + P.dt) & ~mast
    typ = jnp.where(forced, RETURN, act.typ)
    typ = jnp.where(mast, RELAY, typ)
    reg = jnp.clip(act.reg, 0, Rp - 1)
    stay = st.landed & ((st.swap > 0) | (typ == RETURN) | (typ == IDLE)) & ~mast
    c = st.c
    c = c._replace(active=c.active & ~(typ == SEARCH))
    alt_a = jnp.clip(act.alt, 0, 1)
    kcls = 2 * alt_a + spd                                                     # (N,)
    # F1 lane executor: keep the current block if it lies in the commanded region, else pick the best block of the
    # region by own posterior mass x posterior-expected sweep detection probability.
    rb = S.reg_blk[reg]                                                        # (N, nsub)
    keep = (typ == SEARCH) & (st.cur_blk >= 0) & (S.blk_reg[jnp.maximum(st.cur_blk, 0)] == reg)
    cand_b = rb
    pq = _post_q(S, Cown[ar[:, None], cand_b], cand_b, jnp.broadcast_to(kcls[:, None], cand_b.shape), spd_ep)
    score = b_old[ar[:, None], cand_b] * pq * S.blk_valid[cand_b]
    nb = cand_b[ar, jnp.argmax(score, axis=1)]
    cur_blk = jnp.where(typ == SEARCH, jnp.where(keep, st.cur_blk, nb), -1)
    prog = jnp.where(keep, st.prog, 0.0)
    srch_xy = jnp.where(S.lim, S.reg_xy[reg], S.blk_xy[jnp.maximum(cur_blk, 0)])
    tgt = jnp.where(((typ == SEARCH))[:, None], srch_xy, st.xy)
    tgt = jnp.where((typ == RELAY)[:, None], S.reg_xy[reg], tgt)
    if act.goto is not None:                                                   # G-COMMS chase only (trace-time branch)
        gok = (typ == RELAY) & jnp.all(jnp.isfinite(act.goto), axis=1)
        tgt = jnp.where(gok[:, None], act.goto, tgt)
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
    alt = jnp.where(flying, alt_a, st.alt)
    alt = jnp.where(mast, 1, alt)
    gi = grid_idx(new_xy)
    region = S.g2a[gi]
    region_x = S.g2a_exact[gi]
    air = flying & ~land_now
    # energy (F1: drain by activity in cruise-minutes; climbing to the high band costs climb_rel)
    at_tgt = dist <= 1e-6
    sweeping_now = (typ == SEARCH) & (dist <= v)
    act_i = jnp.where(sweeping_now, spd, jnp.where(at_tgt & ((typ == RELAY) | (typ == CONFIRM) | (typ == TRACK)), 2, 1))
    drain = jnp.where(S.lim, P.dt, S.e_rel[act_i] * P.dt + S.climb_rel * (alt > st.alt))
    if S.spdx is not None:                       # the moving fraction of a transit step (not a sweep) at k x cruise
        f_mv = jnp.clip(jnp.minimum(dist, v) / v, 0.0, 1.0)
        drain = drain * jnp.where(~sweeping_now & (act_i == 1), 1.0 + (S.spdx[1] - 1.0) * f_mv, 1.0)
    energy = jnp.where(flying, st.energy - drain, st.energy)
    energy = jnp.where((landed & (swap == 0)) | mast, P.endurance, energy)

    # ---- subject motion ----
    hd = st.subj_hd + jax.random.normal(ks[0]) * S.mot[1]
    moving = S.mobile & (st.subj_st == 0) & st.subj_in
    sv = S.mot[0]
    sxy0 = st.subj_xy + jnp.where(moving, sv, 0.0) * jnp.array([jnp.cos(hd), jnp.sin(hd)])
    sxy1, hd1, flat_top = _terrain_step(S, st.subj_xy, st.subj_hd, st.subj_st, st.subj_strat, ks[10], moving)
    use_tr = S.mot_f1 & S.mobile
    sxy = jnp.where(use_tr, sxy1, sxy0)
    hd = jnp.where(use_tr, hd1, hd)
    u = jax.random.uniform(ks[1], (2,))
    sst = st.subj_st
    sst = jnp.where((sst == 0) & (u[0] < S.mot[2]), 1, jnp.where((sst == 1) & (u[0] < S.mot[3]), 0, sst))
    sst = jnp.where(S.mobile & (st.subj_st < 2) & (u[1] < S.mot[4]), 2, sst)
    sst = jnp.where(use_tr & flat_top & (st.subj_st == 0), 2, sst)
    sst = jnp.where(S.mobile, sst, 2)
    subj_in = st.subj_in & (jnp.abs(sxy[0] + 0.05) < GX0) & (jnp.abs(sxy[1] + 0.05) < GX0)
    subj_reg = jnp.where(subj_in, S.g2a_exact[grid_idx(sxy)], -1)
    subj_blk = jnp.where(subj_in, blk_of(S, sxy), -1)
    redraw = subj_blk != st.subj_blk
    s_new = jax.random.categorical(ks[11], S.lqw[jnp.maximum(subj_blk, 0)])
    subj_s = jnp.where(redraw, s_new, st.subj_s).astype(jnp.int32)

    # ---- sensing: lane sweeps ----
    credit = jnp.where(S.lim, (region_x == reg).astype(jnp.float32),
                       jnp.where(dist <= v, 1.0 - dist / v, 0.0))              # minutes on the block this step
    sw_ok = air & (typ == SEARCH) & jnp.where(S.lim, (region_x == reg) & S.valid[reg], cur_blk >= 0)
    prog = jnp.where(sw_ok, prog + credit, 0.0)
    T_sw = S.tsweep[alt, spd]
    searching = sw_ok & (prog >= T_sw - 1e-6)
    prog = jnp.where(searching, prog - T_sw, prog)
    b_i = jnp.where(S.lim, region, jnp.maximum(cur_blk, 0))                   # block swept
    # F0-limit computes p_hit, p_fa, the booked effort and the confirm LRs exactly as F0 does (same float path), so
    # paired episodes stay bitwise identical (NC5); F1 uses the latent-visibility tables.
    p_hit0 = 1 - jnp.exp(-S.rate[alt, region] * P.dt)
    q_true = jnp.where(S.lim, p_hit0, S.q[b_i, subj_s, kcls])
    p_hit = q_true
    p_fa = jnp.where(S.lim, PFA0, 1 - jnp.exp(-P.fa_rate * T_sw * P.dt))
    uu = jax.random.uniform(ks[2], (N, 4))
    on_subj = (subj_blk == b_i) & (subj_blk >= 0)
    true_hit = searching & on_subj & (uu[:, 0] < p_hit)
    fa_hit = searching & (uu[:, 1] < p_fa)
    c_act0 = c.active
    hit = (true_hit | fa_hit) & ~c.active
    book = searching & ~(S.rf[3] & hit)
    w0 = jnp.where(searching, -jnp.log1p(-p_hit0 * P.p_conf), 0.0)          # F0's effort (lnq = -1 in F0-limit)
    amt = jnp.where(S.lim, jnp.where(book, w0, 0.0), book.astype(jnp.float32))
    kb = jnp.where(S.lim, 0, alt_a)
    E = E.at[ar, ar, b_i, kb].add(amt.astype(E.dtype))
    bk = b_old[ar, b_i]
    x = bk * jnp.where(S.lim, p_hit0, _post_q(S, Cown[ar, b_i], b_i, kcls, spd_ep))
    pt = jnp.clip(x / jnp.maximum(x + p_fa - x * p_fa, 1e-30), 0.0, 1.0)
    llr0 = jnp.clip(jnp.log(pt + 1e-30) - jnp.log1p(-pt + 1e-7), -30.0, 16.0)
    fa_obj = S.blk_xy[b_i] + jax.random.uniform(ks[3], (N, 2), minval=-S.blk_half, maxval=S.blk_half)
    obj = jnp.where(true_hit[:, None], sxy[None], fa_obj)
    fix = obj + jax.random.normal(ks[4], (N, 2)) * (P.sig_hit_m / 1000)
    human = jnp.where(true_hit, uu[:, 2] < P.h_true, uu[:, 2] < P.h_false)
    newc = Cand(id=t * N + ar + 1, active=jnp.ones(N, bool), fix_t=jnp.full(N, t), xy=fix, llr=llr0,
                nconf=jnp.zeros(N, jnp.int32), sig=jnp.zeros(N, jnp.int32), human=human, true=true_hit)
    c = _cand_where(hit, newc, c)
    obj_xy = jnp.where(hit[:, None], obj, st.obj_xy)
    t_find = jnp.where((st.t_find < 0) & jnp.any(hit & true_hit), t, st.t_find)
    n_cand = st.n_cand + jnp.array([jnp.sum(hit & true_hit), jnp.sum(hit & ~true_hit)])

    # ---- confirm / track (F1: the look sees the object only through the canopy at its block) ----
    objnow = jnp.where(c.true[:, None], sxy[None], obj_xy)
    at_fix = jnp.linalg.norm(new_xy - c.xy, axis=1) < 1e-6
    near = jnp.linalg.norm(objnow - c.xy, axis=1) * 1000 <= P.r_track_m
    conf = air & (typ == CONFIRM) & c.active & at_fix
    conf_prog = jnp.where(conf, st.conf_prog + 1, 0)
    done = conf & (conf_prog >= P.t_conf)
    vfix = jnp.where(S.lim, 1.0, S.visb[jnp.maximum(blk_of(S, c.xy, exact=False), 0)])
    pce = P.p_conf * vfix
    pos = near & jnp.where(c.true, uu[:, 3] < jnp.where(S.lim, P.p_conf, pce), uu[:, 3] < P.q_conf)
    Lc = jnp.where(S.lim, LC0, jnp.log(pce / P.q_conf))
    Lcf = jnp.where(S.lim, LCF0, jnp.log((1 - pce) / (1 - P.q_conf)))
    sens_info = {}
    if S.sens is not None:                       # trace-time branch (E-ML2): absent in every default Static
        pw, qw_, pb, qb, clip = S.sens[0], S.sens[1], S.sens[2], S.sens[3], S.sens[4]
        pce_w = jnp.minimum(pw * vfix, clip)
        pce_b = jnp.minimum(pb * vfix, clip)
        pos = near & jnp.where(c.true, uu[:, 3] < jnp.where(S.lim, P.p_conf, pce_w),
                               uu[:, 3] < jnp.where(S.lim, P.q_conf, qw_))
        Lc = jnp.where(S.lim, LC0, jnp.log(pce_b / qb))
        Lcf = jnp.where(S.lim, LCF0, jnp.log((1 - pce_b) / (1 - qb)))
        sens_info = dict(sens_looks=jnp.sum(done), sens_bind=jnp.sum(done & (pb * vfix > clip)))
    if S.cperf is not None:                      # trace-time branch: absent in every default Static
        pos = jnp.where(S.cperf, near & jnp.where(c.true, uu[:, 3] < CP_T, uu[:, 3] < CP_F), pos)
        Lc = jnp.where(S.cperf, math.log(CP_T / CP_F), Lc)
        Lcf = jnp.where(S.cperf, math.log((1 - CP_T) / (1 - CP_F)), Lcf)
    trk = air & (typ == TRACK) & c.active & at_fix
    vis_obj = jnp.where(S.lim, S.vis[S.g2a[grid_idx(objnow)]], S.visb[jnp.maximum(blk_of(S, objnow, exact=False), 0)])
    p_trk = P.p_track * jnp.where(S.rf[0], vis_obj, 1.0)
    refix = (done & pos) | (trk & near & (jax.random.uniform(ks[5], (N,)) < p_trk))
    nfix = objnow + jax.random.normal(ks[6], (N, 2)) * (P.sig_conf_m / 1000)
    llr_new = c.llr + jnp.where(done, jnp.where(pos, Lc, Lcf), 0.0)
    drop = done & ~pos & (~S.rf[3] | (llr_new < KEEP_CUE_DROP_LLR))
    c = c._replace(llr=llr_new, nconf=c.nconf + (done & pos), active=c.active & ~drop,
                   xy=jnp.where(refix[:, None], nfix, c.xy), fix_t=jnp.where(refix, t, c.fix_t),
                   sig=jnp.where(refix, 1, c.sig))
    conf_prog = jnp.where(done, 0, conf_prog)
    t_conf = jnp.where((st.t_conf < 0) & jnp.any(done & pos & c.true), t, st.t_conf)

    # ---- own evidence log ----
    kap = st.kap.at[ar, ar].set(t)
    cp = Cand(*[x_.at[ar, ar].set(y) for x_, y in zip(st.cp, c)])
    s_xy = st.s_xy.at[ar, ar].set(new_xy)
    s_tgt = st.s_tgt.at[ar, ar].set(jnp.where(typ == SEARCH, reg, -1))

    # ---- links ----
    amin = jnp.minimum(alt[:, None], alt[None, :])
    p_dd = S.p_rr[amin, region[:, None], region[None, :]]
    p_db = S.p_rb[alt, region]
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
    near_base = jnp.linalg.norm(new_xy - S.base_xy, axis=1) < 0.15
    near_base = near_base & (S.rf[2] | jnp.any(S.base_xy != 0))
    p_db = jnp.where(landed | near_base, 1.0, p_db)
    # F1 per-position links: a sweeping drone sits anywhere on its block (uniform jitter of half a block)
    lxy1 = jnp.where(searching[:, None] | ((typ == SEARCH) & air)[:, None],
                     new_xy + jit_ * 2.0 * S.blk_half, new_xy)
    lb = blk_of(S, lxy1, exact=False)
    lsub = sub_of(S, lxy1, lb)
    mapl, sig_r = S.lk[0], S.lk[1]
    eb = st.e_field[lb]
    pl_dd = S.pl_dd[amin, lb[:, None], lb[None, :]].astype(jnp.float32)
    p_dd1 = jax.scipy.special.ndtr((mapl - pl_dd - eb[:, None] - eb[None, :]) / sig_r)
    p_db1 = jax.scipy.special.ndtr((mapl - S.pl_db[alt, lb, lsub] - eb - st.e_field[-1]) / sig_r)
    p_dd = jnp.where(S.links_f1, p_dd1, p_dd)
    p_db = jnp.where(S.links_f1, jnp.where(landed, 1.0, p_db1), p_db)
    p_dd = jnp.where(landed[:, None] & landed[None, :], 1.0,
                     jnp.where(landed[:, None], p_db[None, :], jnp.where(landed[None, :], p_db[:, None], p_dd)))
    Pm = jnp.zeros((M, M)).at[:N, :N].set(p_dd).at[:N, N].set(p_db).at[N, :N].set(p_db)
    Pm = jnp.where(st.flags.perfect | (st.flags.branch & (t_find >= 0)), 1.0, Pm)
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
    score_ = jnp.where(reach[:, :, None], kap[None, :, :], -2)
    idx = jnp.argmax(score_, axis=1)
    jj = jnp.broadcast_to(ar[None], (M, N))
    E = E[idx, jj]
    kap = kap[idx, jj]
    cp = Cand(*[x_[idx, jj] for x_ in cp])
    s_xy = s_xy[idx, jj]
    s_tgt = s_tgt[idx, jj]

    # ---- side channel ----
    psky = jnp.where(S.lim, S.p_sky[region], S.sky[alt, blk_of(S, new_xy, exact=False)])
    sbd_ok = st.flags.sbd & c.active & air & (jax.random.uniform(ks[8], (N,)) < psky)
    sbd = _cand_where(sbd_ok, c, st.sbd)

    # ---- base: negative results of false dispatches, human check, dispatch (F0 verbatim) ----
    arrive = st.pend_t == t
    onehot_src = jax.nn.one_hot(st.pend_src, N, dtype=bool) & arrive[:, None]
    same = st.adj_id == st.pend_id[:, None]
    lg = jnp.log(jnp.maximum(1 - st.pend_G, 1e-6))[:, None]
    adj_llr = jnp.where(onehot_src, jnp.where(same, st.adj_llr, 0.0) + lg, st.adj_llr)
    adj_id = jnp.where(onehot_src, st.pend_id[:, None], st.adj_id)
    pend_t = jnp.where(arrive, -1, st.pend_t)
    mesh = Cand(*[x_[N] for x_ in cp])
    newv = (mesh.id > 0) & (mesh.id != st.ver_id)
    if S.radio is not None:                      # G-COMMS throughput layer (trace-time; never in a default Static)
        geo = (lxy1, new_xy - st.xy, alt, v) if S.radio.shape[0] > 5 else None
        img, img_id, img_ok, t_img, img_wait, img_unl = _radio_imagery(S, st, mesh, up, reach, landed, near_base, t, t_find,
                                                                       geo=geo)
        newv = newv & img_ok                     # the human check starts only once the imagery chip is at the base
    ver_pass = jnp.where(newv, mesh.human, st.ver_pass)
    ver_id = jnp.where(newv, mesh.id, st.ver_id)
    # hum_delay (D0113): the check result of a newly arrived candidate is available d ~ U{lo..hi} min later. Draws are
    # keyed by ARRIVAL ORDER (k-th imagery to reach the base in the episode), so arms on the same key get the same
    # delay sequence (common random numbers); checks run in parallel (no operator queue). No other stream is touched.
    # Off ([0, 0]): d = 0, ready at once (F0).
    arr_k = st.n_arr + jnp.cumsum(newv.astype(jnp.int32)) - 1
    dlay = jax.vmap(lambda i: jax.random.randint(jax.random.fold_in(st.hkey, i), (), S.hum[0], S.hum[1] + 1))(arr_k)
    ver_ready = jnp.where(newv, t + dlay, st.ver_ready)
    n_arr = st.n_arr + jnp.sum(newv).astype(jnp.int32)
    ver_ok = t >= ver_ready
    ver_eff = jnp.where(ver_ok, ver_id, -1)                    # the base uses the check only once it is done
    nfb = S.G.shape[2]

    def pact(copy):
        ptrue = _p_true_base(ver_eff, ver_pass, adj_llr, adj_id, copy)
        age = jnp.clip(t - copy.fix_t, 0, H)
        fb = jnp.clip(copy.fix_t // FB_MIN, 0, nfb - 1)
        Gv = S.G[copy.sig, :, fb, age].T
        return jnp.where(copy.id[None] > 0, ptrue * Gv, 0.0), Gv, ptrue

    pm, Gm, ptm = pact(mesh)
    ps, Gs, pts = pact(sbd)
    # imagery gate (rf[1], eyes-on): a mesh candidate whose human check is still pending cannot trigger dispatch
    pm = jnp.where(S.rf[1] & (mesh.id > 0) & (ver_id == mesh.id) & ~ver_ok, 0.0, pm)
    if S.radio is not None:                      # cue without its imagery cannot pass the eyes-on gate either
        pm = jnp.where(S.rf[1] & (mesh.id > 0) & ~img_ok, 0.0, pm)
    sbd_gate = S.rf[1] & ~(S.rf[4] & (ver_eff == sbd.id) & (sbd.id > 0))
    ps = jnp.where(sbd_gate[None], 0.0, ps)
    allp = jnp.concatenate([pm, ps], 1)
    allG = jnp.concatenate([Gm, Gs], 1)
    allxy = jnp.concatenate([mesh.xy, sbd.xy], 0)
    allid = jnp.concatenate([mesh.id, sbd.id])
    alltrue = jnp.concatenate([mesh.true, sbd.true])
    best = jnp.argmax(allp, 1)
    pbest = jnp.take_along_axis(allp, best[:, None], 1)[:, 0]
    ra = jnp.array(P.r_a_m) / 1000.0
    found_before = st.tau >= 0
    can = (pbest >= 1 - P.alpha) & (t >= st.blocked) & (~found_before) & (pend_t < 0)
    xhat = allxy[best]
    correct = subj_in & (jnp.linalg.norm(xhat - sxy[None], axis=1) <= ra)
    tau = jnp.where(can & correct, t + 1, st.tau)
    wrong = can & ~correct
    blocked = jnp.where(wrong, t + 1 + P.delta_fa, st.blocked)
    pend_t = jnp.where(wrong, t + P.delta_fa, pend_t)
    pend_id = jnp.where(wrong, allid[best], st.pend_id)
    pend_src = jnp.where(wrong, best % N, st.pend_src)
    pend_G = jnp.where(wrong, jnp.take_along_axis(allG, best[:, None], 1)[:, 0], st.pend_G)
    nfd = st.nfd + wrong
    reward = jnp.where(found_before, 0.0, -P.dt)
    t_deliv = jnp.where((st.t_deliv < 0) & jnp.any(alltrue & (allid > 0)), t, st.t_deliv)

    inb = reach[:N, N]
    pr_ = P.primary_r
    use_mesh = inb & (mesh.id > 0)
    sbd_ok = sbd_ok & ~sbd_gate
    ack_id = jnp.where(use_mesh, mesh.id, jnp.where(sbd_ok, sbd.id, st.ack_id))
    ack_fix = jnp.where(use_mesh, jnp.where(sbd_ok & (sbd.id == mesh.id), jnp.maximum(mesh.fix_t, sbd.fix_t),
                                            mesh.fix_t), jnp.where(sbd_ok, sbd.fix_t, st.ack_fix))
    ack_p = jnp.where(use_mesh, jnp.maximum(ptm[pr_], jnp.where(sbd.id == mesh.id, pts[pr_], 0.0)),
                      jnp.where(sbd_ok, pts[pr_], st.ack_p))

    disp_n = st.disp_n + can
    disp_c = st.disp_c + (can & correct)
    disp_p = st.disp_p + jnp.where(can, pbest, 0.0)
    snap = ((t == CAL_T[0]) | (t == CAL_T[1]) | (t == CAL_T[2])) & (t_conf < 0)
    bB = region_beliefs(S, beliefs_blk(S, E[N], t + 1, spd_ep))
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
        ver_pass=ver_pass, ver_ready=ver_ready, n_arr=n_arr, adj_llr=adj_llr, adj_id=adj_id, blocked=blocked, pend_t=pend_t, pend_id=pend_id,
        pend_src=pend_src, pend_G=pend_G, tau=tau, nfd=nfd, ack_id=ack_id, ack_fix=ack_fix, ack_p=ack_p,
        t_find=t_find, t_conf=t_conf, t_deliv=t_deliv, n_cand=n_cand, conn_steps=st.conn_steps + jnp.sum(inb & air),
        fly_steps=st.fly_steps + jnp.sum(air),
        conn_bins=st.conn_bins.at[jnp.minimum(t // 30, 15)].add(jnp.sum(inb & air).astype(jnp.int32)),
        fly_bins=st.fly_bins.at[jnp.minimum(t // 30, 15)].add(jnp.sum(air).astype(jnp.int32)), disp_n=disp_n,
        disp_c=disp_c, disp_p=disp_p, cal_n=cal_n, cal_hit=cal_hit, cal_p=cal_p,
        cur_blk=jnp.where(searching, -1, cur_blk), prog=prog, subj_s=subj_s, subj_blk=subj_blk.astype(jnp.int32),
        n_sweep=st.n_sweep + jnp.sum(searching), n_sweep_hit=st.n_sweep_hit + jnp.sum(searching & on_subj & ~c_act0),
        sum_q_hit=st.sum_q_hit + jnp.sum(jnp.where(searching & on_subj & ~c_act0, q_true, 0.0)),
        n_true_hit=st.n_true_hit + jnp.sum(true_hit))
    if S.radio is not None:
        nst = nst._replace(img=img, img_id=img_id, t_img=t_img, img_wait=img_wait, img_unl=img_unl)
    info = dict(reward=reward, base_changed=None, **sens_info)
    return nst, info


def _dwell_tc(p_rel, d_rel, tau, R, dt, tc):
    """Contact seconds inside one step on a moving link (OP-144 dwell follow-on), analytic, no sub-stepping.

    p_rel (n,2) km: the drone's position relative to its next hop at the END of the step; d_rel (n,2) km: the relative
    displacement over the step; tau (n,) s: seconds of relative motion (the rest of the step is spent stationary at
    p_rel); R (n,) km: the next hop's footprint radius; tc (n,) s: F1's contact time (dt, or dt/2 for a link made
    mid-step). The moving phase follows r(s) = p_rel - d_rel + d_rel s / tau, s in [0, tau]; its time inside |r| <= R
    is the chord through the footprint (closest approach b = |r0 x u|, chord 2 sqrt(R^2 - b^2)) clipped to the phase,
    divided by the relative speed. The stationary phase counts in full (zero relative speed = the rate-limited layer
    only). Returns min(tc, t_inside_moving + (dt - tau)); a pair with no relative motion returns tc exactly."""
    L = jnp.linalg.norm(d_rel, axis=-1)                                  # km moved relative to the next hop
    mov = (L > 1e-6) & (tau > 1e-6)
    vrel = jnp.where(mov, L / jnp.maximum(tau, 1e-9), 1.0)              # km / s
    u = d_rel / jnp.maximum(L, 1e-12)[..., None]
    r0 = p_rel - d_rel
    a = jnp.sum(r0 * u, axis=-1)                                         # along-track coordinate of the start (km)
    b2 = jnp.sum(r0 * r0, axis=-1) - a * a                               # squared closest approach (km^2)
    half = jnp.sqrt(jnp.maximum(R * R - b2, 0.0))                        # half chord (km)
    lo = jnp.clip(-a - half, 0.0, L)                                     # entry / exit along the moved segment
    hi = jnp.clip(-a + half, 0.0, L)
    t_in = jnp.where(R * R > b2, (hi - lo) / vrel, 0.0)
    return jnp.where(mov, jnp.minimum(tc, t_in + (dt - tau)), tc)


def _radio_imagery(S: Static, st: State, mesh, up, reach, landed, near_base, t, t_find, geo=None):
    """G-COMMS throughput layer (OP-74/77/84; experiments/G-COMMS/DESIGN.md section 4). Only traced when S.radio is set.

    Links (up / reach) are F1's own (ITM tables at the tier MAPL). The cue (coordinate + score, < 100 B) still merges
    instantly as in F1; the base's human imagery check of source j's candidate waits for its chip (B bytes), carried
    from drone j to the base over this step's hop path. Bytes moved by flow j in one step:
        b_j = min(rem_j, eta*R * duty * tc_j / (min(h_j, 3) * c_j)),  then scaled so that sum_j b_j <= base airtime
      * h_j: BFS hop count j -> base on this step's link graph (application-layer store-and-forward relay);
      * min(h_j, 3): intra-flow spatial reuse of a relay chain (hops >= 3 apart transmit concurrently; ideal chain
        throughput 1/3 of one hop: Li et al., MobiCom 2001, section 3.2; 802.11 measured 1/7, so this favours the radio);
        interference range = link range (protocol model);
      * c_j: LOCAL contention, active flows whose source is drone j or one of its one-hop neighbours (not global N);
      * base airtime: the base has one receiver; per step it takes dt * eta*R bytes minus the telemetry it receives
        (B_tel per connected drone);
      * tc_j: seconds of contact inside the step: dt if j was also connected at the previous step, else dt / 2 (link
        made mid-step; first-order sub-step contact);
      * duty: regulatory per-transmitter cap where one applies (1 on every US tier; the 915 MHz FHSS 400 ms dwell is
        charged in the LoRa goodput instead);
      * resumable chunks: progress is kept across outages; it restarts only when the base's copy of j's candidate id
        changes;
      * ferry / return-to-report: a drone landed at or within 150 m of the base unloads at once;
      * perfect-comm twin (flags.perfect): infinite throughput; branch twin (flags.branch): infinite throughput from the
        first true detection on (F1's own branch semantics for links)."""
    g, duty, B, b_tel, dt = S.radio[0], S.radio[1], S.radio[2], S.radio[3], S.radio[4]
    N = mesh.id.shape[0]
    M = N + 1
    BIG = jnp.int32(10 * M)
    adj = up & ~jnp.eye(M, dtype=bool)

    def bfs(_, d):
        nb = jnp.min(jnp.where(adj, d[None, :] + 1, BIG), axis=1)
        return jnp.minimum(d, nb)

    d0 = jnp.full(M, BIG).at[N].set(0)
    hop_all = jax.lax.fori_loop(0, M - 1, bfs, d0)
    hop = hop_all[:N]
    conn = reach[:N, N] & (hop < BIG)
    h = jnp.maximum(hop, 1).astype(jnp.float32)
    same = (mesh.id == st.img_id) & (mesh.id > 0)
    img0 = jnp.where(same, st.img, 0.0)
    img_id = jnp.where(mesh.id > 0, mesh.id, st.img_id)
    rem = jnp.where(mesh.id > 0, jnp.maximum(B - img0, 0.0), 0.0)
    act = conn & (rem > 0)
    nbr = adj[:N, :N] | jnp.eye(N, dtype=bool)
    c_loc = jnp.maximum(jnp.sum(nbr & act[None, :], axis=1), 1).astype(jnp.float32)
    tc = jnp.where(st.reach[:N, N], dt, 0.5 * dt)
    if geo is not None:                          # OP-144 dwell: first hop's footprint chord / relative speed
        lxy, disp, alt, v_step = geo
        pos = jnp.concatenate([lxy, S.base_xy[None]], 0)                 # (M, 2) km, end of step
        dsp = jnp.concatenate([disp, jnp.zeros((1, 2), disp.dtype)], 0)  # (M, 2) km moved this step
        tmv = dt * jnp.clip(jnp.linalg.norm(dsp, axis=1) / v_step, 0.0, 1.0)  # s in motion (v_step = transit km/step)
        dist = jnp.linalg.norm(pos[:N, None] - pos[None], axis=2)        # (N, M)
        nxt = adj[:N] & (hop_all[None, :] == (hop[:, None] - 1))
        k = jnp.argmin(jnp.where(nxt, dist, jnp.inf), axis=1)            # nearest next hop toward the base
        oh = k[:, None] == jnp.arange(M)[None]                          # one-hot selects (exact; no matmul / TF32)
        p_k = jnp.sum(jnp.where(oh[:, :, None], pos[None], 0.0), 1)
        d_k = jnp.sum(jnp.where(oh[:, :, None], dsp[None], 0.0), 1)
        t_k = jnp.sum(jnp.where(oh, tmv[None], 0.0), 1)
        alt_m = jnp.concatenate([alt, jnp.ones(1, alt.dtype)], 0)
        a_k = jnp.sum(jnp.where(oh, alt_m[None], 0), 1).astype(jnp.int32)
        to_base = k == N
        R = jnp.where(to_base, S.radio[5 + jnp.clip(alt, 0, 1)], S.radio[7 + jnp.clip(jnp.minimum(alt, a_k), 0, 1)])
        tcd = _dwell_tc(lxy - p_k, disp - d_k, jnp.maximum(tmv[:N], t_k), R, dt, tc)
        tc = jnp.where(S.radio[9] > 0.5, tcd, tc)
    b = jnp.where(act, jnp.minimum(rem, g * duty * tc / (jnp.minimum(h, 3.0) * c_loc)), 0.0)
    sink = jnp.maximum(g * dt - b_tel * jnp.sum(conn), 0.0)
    tot = jnp.sum(b)
    b = b * jnp.where(tot > sink, sink / jnp.maximum(tot, 1e-9), 1.0)
    img1 = img0 + b
    local = landed | near_base | st.flags.perfect | (st.flags.branch & (t_find >= 0))
    unl = (mesh.id > 0) & local & (img1 < B - 0.5)
    img1 = jnp.where((mesh.id > 0) & local, B, img1)
    img_ok = (mesh.id > 0) & (img1 >= B - 0.5)
    tru = (mesh.id > 0) & mesh.true
    t_img = jnp.where((st.t_img < 0) & jnp.any(tru & img_ok), t, st.t_img)
    img_wait = st.img_wait + jnp.any(tru & ~img_ok).astype(jnp.int32)
    img_unl = st.img_unl + jnp.sum(tru & unl).astype(jnp.int32)
    return img1, img_id, img_ok, t_img, img_wait, img_unl


# ------------------------------------------------------------------------------------------------------------- views
class Public(NamedTuple):
    t: jnp.ndarray
    flags: Flags
    xy: jnp.ndarray
    alt: jnp.ndarray
    energy: jnp.ndarray
    landed: jnp.ndarray
    swap: jnp.ndarray
    forced: jnp.ndarray
    E_drones: jnp.ndarray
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
    belief: jnp.ndarray       # (N, Rp + 1) region level (F0 API)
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
    belief_fine: jnp.ndarray = None   # (N, Bp + 1) block level (F1-aware policies)


def observe(S: Static, pub: Public) -> Obs:
    bb = beliefs_blk(S, pub.E_drones, pub.t, getattr(pub.flags, "spd", 1))
    b = region_beliefs(S, bb)
    return Obs(t=pub.t, sbd=pub.flags.sbd, perfect=pub.flags.perfect, xy=pub.xy, alt=pub.alt, energy=pub.energy,
               landed=pub.landed, belief=b, c_id=pub.c_id, c_active=pub.c_active, c_fix_t=pub.c_fix_t,
               c_xy=pub.c_xy, c_llr=pub.c_llr, c_nconf=pub.c_nconf, s_xy=pub.s_xy, s_tgt=pub.s_tgt, hear=pub.hear,
               conn_base=pub.conn_base, ack_id=pub.ack_id, ack_fix=pub.ack_fix, ack_p=pub.ack_p, belief_fine=bb)


def privileged(S: Static, st: State):
    N = st.xy.shape[0]
    return dict(subj_xy=st.subj_xy, subj_in=st.subj_in, subj_st=st.subj_st, up=st.up, link_latent=st.zl,
                c_true=st.c.true, subj_s=st.subj_s, subj_blk=st.subj_blk,
                base_belief=region_beliefs(S, beliefs_blk(S, st.E[N], st.t, getattr(st.flags, "spd", 1))),
                base_belief_fine=beliefs_blk(S, st.E[N], st.t, getattr(st.flags, "spd", 1)),
                team_belief=region_beliefs(S, beliefs_blk(S, jnp.max(st.E[:N], 0)[None], st.t, getattr(st.flags, "spd", 1))),
                tau=st.tau)
