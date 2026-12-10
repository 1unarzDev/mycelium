"""G0 confirm-index ladder at F1 (counsel OP-39, D0162; docs/push_6h/DEEP_PLAN_C3.md G0 as amended by the red-team).

Every arm is the F0/F1 baseline rule family (f0.policies.baseline_policy, unchanged) with ONE replaced component: the
candidate-layer stopping decision of a drone that holds a candidate (LOOK = confirm again / ACCEPT = deliver /
RELEASE = resume search). The delivery layer after ACCEPT (ack, weak -> re-confirm up to m_max, human-check reject ->
release, track while fresh) is the rule's, shared by every rung. The env is the H-pair-F1 world (keep_cue ON in the env,
so a candidate is only ever dropped by the policy or by the env's P(real) < 0.2 % backstop).

Named flag = CIParams.mode (per config; default 0 with L = inf, kc_off = False, acc = +inf is the rule, BITWISE: `test`
compares tau / t_conf / nfd with f1.rollout.run_batch(baseline_policy) on the same keys):
  CI-0 count rule  : LOOK while n_pos < m (m in {0..4}; m = 0 = accept at once) unless llr >= acc (llr-accept, acc in
                     {+inf, -0.75}); RELEASE when the look cap L is hit first (L in {3, 6, 10, inf}); keep_cue off
                     (kc_off) = RELEASE on the first negative look (the env's keep_cue-off drop, done by the policy).
  CI-1 fixed k     : exactly k looks (k in {1, 2, 3, 4, 6}), then ACCEPT iff n_pos >= j (j in {1..k}) else RELEASE.
  CI-2 SPRT        : ACCEPT at llr >= a, RELEASE at llr <= r or after L looks; a in {-0.75, 0, 0.75, 1.5, 2.2, 2.9}
                     (-0.75 = logit(0.9) - log(h_true / h_false): the lowest llr a passing human check can dispatch),
                     r in {-2, -3, -4, -6.2}, L in {3, 6, 10, inf}.
  CI-3 Bayes       : exact optimal single-candidate stopping rule on an llr grid (bayes_table): state llr, look outcome
                     LRs from pce = p_conf x vfix (map visibility of the fix block, as the env), q_conf; costs: look c
                     drone-min, release p x C_L, accept (1 - p) x C_F with C_F = 10 drone-min (unit: only c / C_F and
                     C_L / C_F matter, so the two tuned scalars span the whole family); ACCEPT only at llr >= -0.75.
                     Solved by value iteration to convergence per vfix bin (21 bins); tuned c in {0.25 .. 8},
                     C_L in {5 .. 500}.
  clair            : clairvoyant confirm (privileged c.true): RELEASE a false alarm at once (zero looks); LOOK at a real
                     one until llr >= a (a in {-0.75, 0, 0.75, 1.5, 2.2}), never release it, also not on a
                     delivery-layer reject (failed human check: look until llr >= a + HUM_SPAN; weak ack: look up to
                     m_max, then keep delivering), except at its tuned look cap L in {3, 6, 10, inf} or (uninf) in an
                     uninformative fix bin (p_conf vfix <= q_conf). Ceiling for any confirm policy of this delivery
                     layer (reviewer rev 2).
  perf             : H-pair-F1 perfect-confirmation twin (f1.env Static.cperf) re-tuned with the CI-0 pool.

Identical draws: every arm's 60 configs share the base draw (arm, delivery params, speed: learn/hpair.pool, seed 1234,
m1 = False; speed alternates by draw) and differ only in the confirm dims, drawn per rung from rng(seed, rung).
Same successive halving for every arm (hpair.STAGES), then the arm's FULL confirm grid on the SH-winning base (every
point x GRID_EP tuning episodes, top GRID_TOP x 512), then 1024 eval keys; same tune / eval keys (fresh roots 171 / 172).
Prereg: learn/G0_PREREG.md (byte copy of Docs/Research/optsearch/experiments/G0-confirm/prereg.md).

  python -m optsearch.learn.g0_confirm run OUT --site E2b_olympic --N 16 --arms ci0,ci1,ci2,ci3,clair,perf
  python -m optsearch.learn.g0_confirm test OUT
  python -m optsearch.learn.g0_confirm jobs CAMP CODE WP F1P OUTDIR [--test|--canary]
"""
import argparse, functools, json, math, os, time, resource
from typing import NamedTuple
import numpy as np

from . import hpair as HP
from . import hpair_f1 as HF

H, RA = 480, 1
ROOTS = {"main": (171, 172), "canary": (177, 178), "test": (179, 180)}
SITES = HF.SITES
NS = (16, 64)
ARMS = ("ci0", "ci1", "ci2", "ci3", "clair", "perf")
RUNG = {"ci0": 0, "ci1": 1, "ci2": 2, "ci3": 3, "clair": 4, "perf": 0}
INF_L = 10 ** 6
A_ACC = math.log(0.9 / 0.1) - math.log(0.95 / 0.05)     # -0.747: base dispatch (P >= 0.9) after a passing human check
C_F = 10.0
HUM_SPAN = math.log(0.95 / 0.05) - math.log(0.05 / 0.95)     # llr swing between a passed and a failed human check
LG0, LGD, NL = -10.0, 0.02, 1101                        # llr grid -10 .. 12
NV = 21                                                 # vfix bins 0, 0.05, .., 1
GRID = dict(
    ci0=dict(m=(0, 1, 2, 3, 4), acc=(np.inf, A_ACC), L=(3, 6, 10, INF_L), kc_off=(False, True)),
    ci1=dict(k=(1, 2, 3, 4, 6)),
    ci2=dict(a=(A_ACC, 0.0, 0.75, 1.5, 2.2, 2.9), r=(-2.0, -3.0, -4.0, -6.2), L=(3, 6, 10, INF_L)),
    ci3=dict(c=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0), CL=(5.0, 15.0, 50.0, 150.0, 500.0)),
    clair=dict(a=(A_ACC, 0.0, 0.75, 1.5, 2.2), L=(3, 6, 10, INF_L), uninf=(False, True)))
GRID["perf"] = GRID["ci0"]
GRID_EP, GRID_TOP = 64, 4          # confirm-grid sweep on the SH-winning base: every grid point x 64 tuning episodes,
                                   # then the top 4 x 512 (the SH final-stage keys); same for every arm


class CIParams(NamedTuple):
    mode: np.ndarray      # 0 count, 1 fixed k, 2 SPRT, 3 Bayes table, 4 clairvoyant
    L: np.ndarray         # look cap (modes 0, 2)
    acc: np.ndarray       # llr-accept (mode 0)
    kc_off: np.ndarray    # release on the first negative look (mode 0)
    k: np.ndarray
    j: np.ndarray
    a: np.ndarray         # accept llr (modes 2, 4)
    r: np.ndarray         # release llr (mode 2)
    tab: np.ndarray       # (NV, NL) int8: 0 LOOK, 1 ACCEPT, 2 RELEASE (mode 3); (1, 1) placeholder otherwise
    uninf: np.ndarray     # clair: release real candidates in uninformative fix bins (p_conf vfix <= q_conf)


class CIState(NamedTuple):
    cid: object
    llr: object
    nc: object
    looks: object
    neg: object
    # diagnostics only (never read by a decision)
    n_looks: object
    rel_true: object
    rel_false: object


def ci_default():
    return CIParams(mode=np.int32(0), L=np.int32(INF_L), acc=np.float32(np.inf), kc_off=np.bool_(False), k=np.int32(0),
                    j=np.int32(0), a=np.float32(np.inf), r=np.float32(-np.inf), tab=np.zeros((1, 1), np.int8),
                    uninf=np.bool_(False))


def init_cistate(N):
    import jax.numpy as jnp
    z = jnp.zeros(N, jnp.int32)
    return CIState(cid=z, llr=jnp.zeros(N), nc=z, looks=z, neg=z, n_looks=z, rel_true=z, rel_false=z)


# ------------------------------------------------------------------------------------------------------- CI-3 solver
def bayes_table(c, CL, CF=C_F, tol=1e-10, it_max=20000, pconf=None, qconf=None, clip=None):
    """Exact optimal stopping for one candidate on the llr grid, per vfix bin. -> (tab (NV, NL) int8, info).
    pconf / qconf / clip (E-ML2 G3): the belief's confirm rates, pce = min(pconf vfix, clip); None = F0Params'
    p_conf / q_conf and no clip (the G0 table, bitwise: the same Python float expressions).
    V(l) = min(p C_L [release], (1 - p) C_F if l >= A_ACC [accept], c + P+ V(l + Lc) + P- V(l + Lcf) [look]);
    P+ = p pce + (1 - p) q. Value iteration from the stopping value (monotone, converges since c > 0); linear
    interpolation on the grid, the stopping value outside it."""
    from optsearch.f0.params import F0Params
    P = F0Params()
    pc = P.p_conf if pconf is None else float(pconf)
    qc = P.q_conf if qconf is None else float(qconf)
    lg = LG0 + LGD * np.arange(NL)
    p = 1 / (1 + np.exp(-lg))
    R = p * CL
    A = np.where(lg >= A_ACC - 1e-9, (1 - p) * CF, np.inf)
    stop = np.minimum(R, A)

    def stop_at(x):
        px = 1 / (1 + np.exp(-x))
        return np.minimum(px * CL, np.where(x >= A_ACC - 1e-9, (1 - px) * CF, np.inf))

    tab = np.zeros((NV, NL), np.int8)
    iters = []
    for vi in range(NV):
        pce = pc * vi / (NV - 1)
        if clip is not None:
            pce = min(pce, float(clip))
        act_stop = np.where(A <= R, 1, 2).astype(np.int8)
        if pce <= qc + 1e-9:
            tab[vi] = act_stop
            iters.append(0)
            continue
        Lc, Lcf = math.log(pce / qc), math.log((1 - pce) / (1 - qc))
        pp = p * pce + (1 - p) * qc
        xu, xd = lg + Lc, lg + Lcf
        inu, ind = (xu >= lg[0]) & (xu <= lg[-1]), (xd >= lg[0]) & (xd <= lg[-1])
        su, sd = stop_at(xu), stop_at(xd)
        V = stop.copy()
        for it in range(it_max):
            Vu = np.where(inu, np.interp(xu, lg, V), su)
            Vd = np.where(ind, np.interp(xd, lg, V), sd)
            cont = c + pp * Vu + (1 - pp) * Vd
            Vn = np.minimum(stop, cont)
            if np.max(np.abs(Vn - V)) < tol:
                V = Vn
                break
            V = Vn
        iters.append(it)
        tab[vi] = np.where(cont < stop - 1e-12, 0, act_stop)
    return tab, dict(iters=iters)


# ------------------------------------------------------------------------------------------------------------ policy
def ci_policy(prm, S, obs, ps, truth):
    """baseline_policy (f0/policies.py) with the candidate stopping decision replaced by CIParams. Every line outside
    the marked block is the original's; with ci_default() the booleans need_conf / give_up are the original's."""
    import jax
    import jax.numpy as jnp
    from optsearch.f0.policies import PState
    from optsearch.f1.env import P, SEARCH, RELAY, RETURN, CONFIRM, TRACK, blk_of
    pp_, ci = prm
    prm = pp_
    ps, cs = ps
    N = obs.xy.shape[0]
    Rp = S.reg_xy.shape[0]
    ar = jnp.arange(N)
    t = obs.t
    has = obs.c_active
    mine = has & (obs.ack_id == obs.c_id)
    fresh = mine & ((t - obs.ack_fix) <= prm.fresh_lag)
    rej = mine & (obs.ack_p < 0.05)
    weak = mine & (obs.ack_p < 1 - P.alpha) & ~rej
    # ---------------- G0 block: candidate stopping index ----------------
    nc, l = obs.c_nconf, obs.c_llr
    same = has & (cs.cid == obs.c_id)
    looked = same & ((l != cs.llr) | (nc != cs.nc))
    negl = looked & (nc == cs.nc)
    looks = jnp.where(same, cs.looks + looked, 0)
    neg = jnp.where(same, cs.neg + negl, 0)
    capped = looks >= ci.L
    # mode 0: count rule (+ llr-accept, look cap, keep_cue off)
    want0 = (nc < prm.m) & (l < ci.acc)
    look0, rel0 = want0 & ~capped, want0 & capped
    # mode 1: fixed k looks, then accept iff n_pos >= j
    look1 = looks < ci.k
    rel1 = ~look1 & (nc < ci.j)
    # mode 2: SPRT
    acc2 = l >= ci.a
    rel2 = ~acc2 & ((l <= ci.r) | capped)
    look2 = ~acc2 & ~rel2
    # mode 3: Bayes table on (vfix bin, llr bin)
    vfix = S.visb[jnp.maximum(blk_of(S, obs.c_xy, exact=False), 0)]
    nv_, nl_ = ci.tab.shape[-2:]                     # (1, 1) placeholder outside mode 3 (value unused there)
    vi = jnp.clip(jnp.round(vfix * (NV - 1)), 0, nv_ - 1).astype(jnp.int32)
    li = jnp.clip(jnp.round((l - LG0) / LGD), 0, nl_ - 1).astype(jnp.int32)
    a3 = ci.tab[vi, li]
    look3, rel3 = a3 == 0, a3 == 2
    # mode 4: clairvoyant
    drop_real = truth & (capped | (ci.uninf & (P.p_conf * vfix <= P.q_conf)))
    look4 = truth & (l < ci.a) & ~drop_real
    rel4 = ~truth | drop_real
    md = ci.mode
    pre_look = jnp.select([md == 1, md == 2, md == 3, md == 4], [look1, look2, look3, look4], look0)
    pre_rel = jnp.select([md == 1, md == 2, md == 3, md == 4], [rel1, rel2, rel3, rel4], rel0)
    forced = (md == 0) & ci.kc_off & (neg > 0)
    need_conf = has & ~forced & (pre_look | (weak & (nc < prm.m_max)))
    give_up = has & ~need_conf & (pre_rel | forced | rej | (weak & (nc >= prm.m_max)))
    # clairvoyant: releases every false alarm at once; keeps a real candidate (also through a delivery-layer reject:
    # failed human check -> look until the llr also covers the failed check; weak ack -> look up to m_max, then keep
    # delivering) unless its tuned look cap L is reached or (uninf) its fix bin is uninformative, where releasing
    # and re-detecting can beat looking
    c4 = md == 4
    need4 = has & truth & ~drop_real & (look4 | (rej & (l < ci.a + HUM_SPAN)) | (weak & (nc < prm.m_max)))
    need_conf = jnp.where(c4, need4, need_conf)
    give_up = jnp.where(c4, has & (~truth | drop_real), give_up)
    cs = CIState(cid=obs.c_id, llr=l, nc=nc, looks=looks, neg=neg, n_looks=cs.n_looks + looked,
                 rel_true=cs.rel_true + (give_up & truth), rel_false=cs.rel_false + (give_up & ~truth))
    # ---------------- end G0 block ----------------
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
        (PState(tgt=jnp.where(searcher, tgt, ps.tgt), dwell=dwell, wait=wait), cs)


@functools.lru_cache(maxsize=None)
def make_runner(N, H_):
    import jax
    from optsearch.f1 import env as E
    from optsearch.f1.rollout import _summary
    from optsearch.f0.policies import init_pstate

    def episode(S, key, flags, prm):
        st = E.reset(key, S, N, flags)
        ps = (init_pstate(N), init_cistate(N))

        def body(carry, _):
            st, ps = carry
            obs = E.observe(S, E.public_view(st))
            out, ps = ci_policy(prm, S, obs, ps, st.c.true & st.c.active)
            st, info = E.step(S, st, E.Act(*out))
            if S.sens is not None:               # trace-time (E-ML2 sensor Static): also count looks / clip binds
                return (st, ps), (info["reward"], info["sens_looks"], info["sens_bind"])
            return (st, ps), info["reward"]

        (st, ps), rew = jax.lax.scan(body, (st, ps), None, length=H_)
        out = _summary(st)
        if S.sens is not None:
            rew, sl, sb = rew
            out.update(sens_looks=sl.sum(), sens_bind=sb.sum())
        out["ret"] = rew.sum(0)
        cs = ps[1]
        out.update(n_looks=cs.n_looks.sum(), rel_true=cs.rel_true.sum(), rel_false=cs.rel_false.sum())
        return out

    return jax.jit(jax.vmap(episode, in_axes=(None, 0, 0, 0)))


def rollouts(S, w, N, cfgs, keys):
    """cfgs: (meta, (PolicyParams, CIParams), F1 Flags). -> tau (C, B, NR), dict of per-episode diagnostics."""
    import jax
    from optsearch.f1.rollout import stack
    from optsearch.f1.claims import chunk
    B = len(keys)
    K = np.concatenate([keys] * len(cfgs))
    fl = stack([c[2] for c in cfgs for _ in range(B)])
    pr = stack([c[1] for c in cfgs for _ in range(B)])
    fn = make_runner(N, H)
    ch = chunk(N, w)
    outs = []
    for s in range(0, len(K), ch):
        sl = slice(s, min(len(K), s + ch))
        o = fn(S, K[sl], jax.tree.map(lambda x: x[sl], fl), jax.tree.map(lambda x: x[sl], pr))
        outs.append({k: np.asarray(o[k]) for k in ("tau", "t_conf", "nfd", "n_cand", "n_looks", "rel_true",
                                                  "rel_false", "sens_looks", "sens_bind") if k in o})
    o = {k: np.concatenate([x[k] for x in outs]) for k in outs[0]}
    C = len(cfgs)
    return o["tau"].reshape(C, B, -1), {k: o[k].reshape((C, B) + o[k].shape[1:]) for k in o if k != "tau"}


# ------------------------------------------------------------------------------------------------------------- pools
def ci_from(arm, cm):
    """confirm dims (dict) -> CIParams."""
    d = ci_default()._asdict()
    if arm in ("ci0", "perf"):
        d.update(L=np.int32(cm["L"]), acc=np.float32(cm["acc"]), kc_off=np.bool_(cm["kc_off"]))
    elif arm == "ci1":
        d.update(mode=np.int32(1), k=np.int32(cm["k"]), j=np.int32(cm["j"]))
    elif arm == "ci2":
        d.update(mode=np.int32(2), a=np.float32(cm["a"]), r=np.float32(cm["r"]), L=np.int32(cm["L"]))
    elif arm == "ci3":
        d.update(mode=np.int32(3), tab=bayes_table(cm["c"], cm["C_L"])[0])
    elif arm == "clair":
        d.update(mode=np.int32(4), a=np.float32(cm["a"]), L=np.int32(cm["L"]), uninf=np.bool_(cm["uninf"]))
    return CIParams(**d)


def draw(arm, rng):
    g = GRID[arm]
    if arm in ("ci0", "perf"):
        return dict(m=int(rng.choice(g["m"])), acc=float(g["acc"][rng.integers(len(g["acc"]))]),
                    L=int(rng.choice(g["L"])), kc_off=bool(rng.integers(2)))
    if arm == "ci1":
        k = int(rng.choice(g["k"]))
        return dict(k=k, j=int(rng.integers(1, k + 1)))
    if arm == "ci2":
        return dict(a=float(rng.choice(g["a"])), r=float(rng.choice(g["r"])), L=int(rng.choice(g["L"])))
    if arm == "ci3":
        return dict(c=float(rng.choice(g["c"])), C_L=float(rng.choice(g["CL"])))
    return dict(a=float(rng.choice(g["a"])), L=int(rng.choice(g["L"])), uninf=bool(rng.integers(2)))


def full_grid(arm):
    """Every point of the arm's confirm grid (sizes: ci0 / perf 80, ci1 16, ci2 96, ci3 30, clair 40)."""
    import itertools
    g = GRID[arm]
    if arm in ("ci0", "perf"):
        return [dict(m=m, acc=float(c), L=L, kc_off=kc) for m, c, L, kc in itertools.product(g["m"], g["acc"], g["L"],
                                                                                          g["kc_off"])]
    if arm == "ci1":
        return [dict(k=k, j=j) for k in g["k"] for j in range(1, k + 1)]
    if arm == "ci2":
        return [dict(a=a, r=r, L=L) for a, r, L in itertools.product(g["a"], g["r"], g["L"])]
    if arm == "ci3":
        return [dict(c=c, C_L=CL) for c, CL in itertools.product(g["c"], g["CL"])]
    return [dict(a=a, L=L, uninf=u) for a, L, u in itertools.product(g["a"], g["L"], g["uninf"])]


def with_ci(arm, base_cfg, cm):
    meta, pp, fl = base_cfg
    if arm in ("ci0", "perf"):
        pp = pp._replace(m=np.asarray(cm["m"], np.asarray(pp.m).dtype),
                         m_max=np.asarray(max(int(pp.m_max), cm["m"]), np.asarray(pp.m_max).dtype))
    return (dict(meta, g0=arm, **{f"ci_{k}": v for k, v in cm.items()}), (pp, ci_from(arm, cm)), fl)


def pool(w, N, arm, seed=1234):
    """Base draws shared by every arm (hpair.pool, m1 = False; speed alternates by draw); confirm dims per rung.
    -> (configs, base configs)."""
    base = HF.pool(w, N, seed, m1=False)
    rng = np.random.default_rng([seed, 7 + RUNG[arm]])
    return [with_ci(arm, b, draw(arm, rng)) for b in base], base


# --------------------------------------------------------------------------------------------------------------- run
def tune_eval(S, w, N, arm, kt, ke, seed, stages, log, tick, S_eval=None, with_ci_fn=None, return_best=False):
    """(1) successive halving over the 60 drawn configs; (2) the arm's FULL confirm grid on the SH-winning base:
    every point x GRID_EP tuning episodes, top GRID_TOP x the SH final-stage episodes; (3) the winner on the eval
    keys. Same keys and per-point budget for every arm.
    E-ML2 (G5): S_eval (default S) = the Static of the evaluation world (tuning runs on S); with_ci_fn (default
    with_ci) builds every config from (arm, base config, confirm dims), e.g. with the belief's CI-3 table;
    return_best: also return the winning config and its base draw (E-ML2 A/A)."""
    S_eval = S if S_eval is None else S_eval
    wc = with_ci if with_ci_fn is None else with_ci_fn
    base = HF.pool(w, N, seed, m1=False)
    rng = np.random.default_rng([seed, 7 + RUNG[arm]])
    cfgs = [wc(arm, b, draw(arm, rng)) for b in base]
    alive = list(range(len(cfgs)))
    hist = []
    for n_keep, n_ep in stages:
        alive = alive[:n_keep]
        tau, _ = rollouts(S, w, N, [cfgs[i] for i in alive], kt[:n_ep])
        J = HF.J_of(tau).mean(1)
        o = np.argsort(J, kind="stable")
        hist.append(dict(n_cfg=len(alive), n_ep=n_ep, J_best=float(J[o[0]]), J_med=float(np.median(J))))
        log(f"  {arm} SH {len(alive)}x{n_ep}: best {J[o[0]]:.2f} median {np.median(J):.2f}")
        alive = [alive[i] for i in o]
        tick()
    sh_best = cfgs[alive[0]]
    b = base[alive[0]]
    grid = [wc(arm, b, cm) for cm in full_grid(arm)]
    n1 = min(GRID_EP, stages[-1][1])
    tau, _ = rollouts(S, w, N, grid, kt[:n1])
    J1 = HF.J_of(tau).mean(1)
    top = list(np.argsort(J1, kind="stable")[:GRID_TOP])
    tau, _ = rollouts(S, w, N, [grid[i] for i in top], kt[:stages[-1][1]])
    J2 = HF.J_of(tau).mean(1)
    win = top[int(np.argmin(J2))]
    hist.append(dict(grid=len(grid), n_ep=n1, J_best=float(J1.min()), J_med=float(np.median(J1))))
    hist.append(dict(n_cfg=len(top), n_ep=stages[-1][1], J_best=float(J2.min())))
    log(f"  {arm} grid {len(grid)}x{n1} best {J1.min():.2f}; top{len(top)}x{stages[-1][1]} best {J2.min():.2f}")
    tick()
    best = grid[win]
    tau, dg = rollouts(S_eval, w, N, [best], ke)
    tick()
    out = (dict(cfg=best[0], sh_cfg=sh_best[0], sh=hist, grid_size=len(grid), J_tune=float(J2.min())), tau[0],
           {k: v[0] for k, v in dg.items()})
    return out + ((best, b),) if return_best else out


def cmd_run(a):
    from optsearch.f1.claims import keys as ckeys
    from .c3a_screen import progress
    arms = a.arms.split(",")
    assert all(x in ARMS for x in arms), arms
    roots = ROOTS[a.roots]
    stages = tuple((c, max(8, int(e * a.scale))) for c, e in HP.STAGES)
    ne = max(32, int(HP.N_EVAL * a.scale))
    log = lambda s: print(f"[G0 {a.site} N{a.N}] {s}", flush=True)
    cnt, tot = [0], len(arms) * (len(stages) + 2)
    tick = lambda: (cnt.__setitem__(0, cnt[0] + 1), progress(cnt[0], tot, "g0"))
    progress(0, tot, "start")
    os.makedirs(a.out, exist_ok=True)
    kref, worlds = None, {}
    for arm in arms:
        t0 = time.time()
        cp = arm == "perf"
        if cp not in worlds:
            worlds[cp] = HF.world(a.site, conf_perfect=cp)
        w, S = worlds[cp]
        kt = ckeys(S, w.area_mass, roots[0], stages[-1][1])
        ke = ckeys(S, w.area_mass, roots[1], ne)
        kref = ke if kref is None else kref
        assert np.array_equal(ke, kref), "eval keys differ between arms"
        info, tau, dg = tune_eval(S, w, a.N, arm, kt, ke, a.seed, stages, log, tick)
        J = HF.J_of(tau)
        res = dict(study="G0-confirm", campaign=a.campaign, code_ref=a.code, fidelity="F1", site=a.site, N=a.N, arm=arm, motion="static", roots=roots,
                   stages=stages, scale=a.scale, n_eval=ne, seed=a.seed, keep_cue_env=bool(HF.RF[3]),
                   conf_perfect=(arm == "perf"), J=float(J.mean()), **info,
                   diag={k: float(np.mean(v)) for k, v in dg.items() if v.ndim == 1},
                   keys_sha=__import__("hashlib").sha256(np.ascontiguousarray(ke).tobytes()).hexdigest()[:16],
                   wall_s=time.time() - t0, max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
        tag = f"g0_{a.site}_N{a.N}_{arm}"
        np.savez_compressed(os.path.join(a.out, tag + ".npz"), tau=tau, **dg)
        json.dump(res, open(os.path.join(a.out, tag + ".json"), "w"), indent=1, default=float)
        json.dump(dict(J=res["J"]), open(os.path.join(a.out, tag + ".metrics.json"), "w"))
        log(f"{arm}: J {res['J']:.2f} cfg {info['cfg']} diag {res['diag']}")


def cmd_test(a):
    """Golden (CI default == baseline_policy, bitwise on tau / t_conf / nfd / n_cand) + Bayes-table sanity + ladder
    semantics on 128 keys + tiny e2e of all six arms; no pytest."""
    import jax
    from optsearch.f1.rollout import run_batch, stack
    from optsearch.f1.claims import chunk
    from .c3a_screen import progress
    rep = {}
    site, N = "E2b_olympic", 16
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(ROOTS["test"][0]), 128))
    w, S = HF.world(site)
    base = HF.pool(w, N, 1234, m1=False)
    gold = [base[i] for i in (0, 13, 26, 39, 50)]               # one per arm family (rtr, sbd, proid, chain, decoupled)
    B = len(keys)
    o0 = run_batch(S, N, np.concatenate([keys] * len(gold)), stack([c[2] for c in gold for _ in range(B)]),
                   stack([c[1] for c in gold for _ in range(B)]), H, chunk=chunk(N, w))
    progress(1, 6, "test")
    t1, d1 = rollouts(S, w, N, [(m, (pp, ci_default()), fl) for m, pp, fl in gold], keys)
    rep["golden_tau"] = bool(np.array_equal(o0["tau"].reshape(t1.shape), t1))
    rep["golden_t_conf"] = bool(np.array_equal(o0["t_conf"].reshape(d1["t_conf"].shape), d1["t_conf"]))
    rep["golden_nfd"] = bool(np.array_equal(o0["nfd"].reshape(d1["nfd"].shape), d1["nfd"]))
    rep["golden_n_cand"] = bool(np.array_equal(o0["n_cand"].reshape(d1["n_cand"].shape), d1["n_cand"]))
    progress(2, 6, "test")
    # Bayes table sanity: monotone in llr (release below, look, accept above) for every vfix bin with pce > q
    tab, info = bayes_table(1.0, 50.0)
    mono = []
    for vi in range(NV):
        r = tab[vi].astype(int)
        order = np.where(r == 2, 0, np.where(r == 0, 1, 2))
        mono.append(bool(np.all(np.diff(order) >= 0)))
    rep["bayes_monotone"] = all(mono)
    rep["bayes_iters_max"] = int(max(info["iters"]))
    rep["bayes_accept_floor"] = bool(np.all(LG0 + LGD * np.where(tab == 1)[1] >= A_ACC - 1e-6))
    rep["bayes_looks_more_when_cheap"] = int((bayes_table(0.25, 50.0)[0] == 0).sum()) > int((bayes_table(4.0, 50.0)[0] == 0).sum())
    its = [max(bayes_table(cm["c"], cm["C_L"])[1]["iters"]) for cm in full_grid("ci3")]
    rep["bayes_grid_iters_max"] = int(max(its))
    rep["bayes_converged"] = max(its) < 20000 - 1
    rep["grid_sizes"] = {arm: len(full_grid(arm)) for arm in ARMS}
    # ladder semantics on the rtr grid config
    m0, pp0, fl0 = gold[0]
    ci = ci_default()._replace(tab=np.zeros((NV, NL), np.int8))    # one tab shape across the mixed-mode batch
    sem = dict(rule=(pp0, ci),
               clair=(pp0, ci._replace(mode=np.int32(4), a=np.float32(A_ACC))),
               clair_cap=(pp0, ci._replace(mode=np.int32(4), a=np.float32(A_ACC), L=np.int32(3), uninf=np.bool_(True))),
               ci2=(pp0, ci._replace(mode=np.int32(2), a=np.float32(1.5), r=np.float32(-3.0), L=np.int32(6))),
               ci3=(pp0, ci._replace(mode=np.int32(3), tab=bayes_table(1.0, 50.0)[0])),
               ci1=(pp0, ci._replace(mode=np.int32(1), k=np.int32(2), j=np.int32(1))),
               m0=(pp0._replace(m=np.asarray(0, np.asarray(pp0.m).dtype)), ci),
               kc_off=(pp0, ci._replace(kc_off=np.bool_(True))))
    ts, ds = rollouts(S, w, N, [(k, v, fl0) for k, v in sem.items()], keys)
    progress(3, 6, "test")
    J = HF.J_of(ts).mean(1)
    rep["J"] = {k: float(J[i]) for i, k in enumerate(sem)}
    rep["diag"] = {k: {d: float(np.mean(ds[d][i])) for d in ("n_looks", "rel_true", "rel_false", "nfd")}
                   for i, k in enumerate(sem)}
    rep["clair_never_releases_true"] = rep["diag"]["clair"]["rel_true"] == 0.0
    rep["clair_fewer_false_dispatch"] = rep["diag"]["clair"]["nfd"] <= rep["diag"]["rule"]["nfd"]
    rep["clair_le_rule"] = rep["J"]["clair"] <= rep["J"]["rule"]
    rep["modes_change_behaviour"] = all(not np.array_equal(ts[0], ts[i]) for i in range(1, len(sem)))
    t_ = time.time()
    cmd_run(argparse.Namespace(out=a.out, site=site, N=16, roots="test", scale=0.02, seed=1234, arms=",".join(ARMS),
                               campaign="test", code="test"))
    rep["wall_tiny"] = time.time() - t_
    progress(5, 6, "test")
    pools = {arm: pool(w, N, arm)[0] for arm in ARMS}
    rep["base_draws_identical"] = all([(c[0]["arm"], c[0]["spd"]) for c in pools[x]] ==
                                      [(c[0]["arm"], c[0]["spd"]) for c in pools["ci0"]] for x in ARMS)
    rep["ci0_m_values"] = sorted({int(np.asarray(c[1][0].m)) for c in pools["ci0"]})
    rep["ci0_kc_values"] = sorted({bool(c[0]["ci_kc_off"]) for c in pools["ci0"]})
    rep["pass"] = all(rep[k] for k in ("golden_tau", "golden_t_conf", "golden_nfd", "golden_n_cand", "bayes_monotone",
                                       "bayes_accept_floor", "bayes_looks_more_when_cheap", "clair_never_releases_true",
                                       "bayes_converged",
                                       "modes_change_behaviour", "base_draws_identical")) and \
        0 in rep["ci0_m_values"] and rep["ci0_kc_values"] == [False, True]
    json.dump(rep, open(os.path.join(a.out, "g0_test.metrics.json"), "w"), indent=1, default=float)
    progress(6, 6, "done")
    print(json.dumps(rep, default=float))


# -------------------------------------------------------------------------------------------------------------- jobs
JOB_ARMS = {16: ("ci0,ci1,ci2,ci3,clair,perf",), 64: ("ci0,ci1,ci2", "ci3,clair,perf")}


def job_seconds(N, arms, scale=1.0):
    arms = arms.split(",")
    ep = (len(arms) * (sum(c * e for c, e in HP.STAGES) + HP.N_EVAL + GRID_TOP * HP.STAGES[-1][1]) +
          GRID_EP * sum(len(full_grid(x)) for x in arms)) * scale
    return ep * H / HF.THR[N] * 1.15 + 8 * 60


def cmd_jobs(a):
    from optsearch.f1 import ship as SH
    from .c3a_screen import with_pip
    mk = lambda jid, args, est, canary: with_pip(dict(SH.make_job(
        jid, a.camp, f"optsearch.learn.g0_confirm {args} --campaign {a.camp} --code {a.code}", a.code, a.wp, a.f1p, est_s=est, vram_gb=6, canary=canary,
        purpose=f"optsearch G0 confirm ladder {args}"), timeout_s=int(max(2400, 2 * est))))
    if a.test:
        js = [mk(f"os.g0.{a.camp}.test", "test $CRANE_RUN_DIR/artifacts", 1500, True)]
        kind = "test"
    elif a.canary:
        js = [mk(f"os.g0.{a.camp}.canary", "run $CRANE_RUN_DIR/artifacts --site E2b_olympic --N 64 --roots canary "
                 "--scale 0.1 --arms ci0,ci1,ci2", job_seconds(64, "ci0,ci1,ci2", 0.1), True)]
        kind = "canary"
    else:
        js = []
        for s in SITES:
            for N in NS:
                for g, arms in enumerate(JOB_ARMS[N]):
                    js.append(mk(f"os.g0.{a.camp}.{s[:3]}.N{N}.{g}", f"run $CRANE_RUN_DIR/artifacts --site {s} --N {N} "
                                 f"--arms {arms}", job_seconds(N, arms), False))
        kind = "batch"
    for j in js:
        j["spec"]["lineage"] = "os-g0-confirm"
    os.makedirs(a.outdir, exist_ok=True)
    p = os.path.join(a.outdir, f"jobs_{a.camp}_{kind}.json")
    json.dump({"jobs": js}, open(p, "w"), indent=1)
    tot = sum(j["est_seconds"] for j in js)
    print(json.dumps(dict(path=p, n_jobs=len(js), box_h=tot / 3600, usd=tot / 3600 * HF.USD_H,
                          usd_overrun=tot / 3600 * HF.USD_H * HF.OVERRUN)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "test", "jobs"])
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--site", default="E2b_olympic")
    ap.add_argument("--N", type=int, default=16)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--roots", default="main", choices=list(ROOTS))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--canary", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--campaign", default="local")
    ap.add_argument("--code", default="local")
    a = ap.parse_args()
    if a.cmd == "jobs":
        a.camp, a.code, a.wp, a.f1p, a.outdir = a.rest[:5]
        return cmd_jobs(a)
    a.out = a.rest[0]
    {"run": cmd_run, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
