"""G-SCHED: fleet confirm scheduling at F1 (D0167 / owner OP-64; review changes D0170; method hook D0171 / OP-71).

Question (headroom gate): with the confirm stopping rule fixed at CI-3 (exact Bayes single-candidate rule,
learn/g0_confirm.py), how much RMST does a tuned greedy fleet scheduler lose against a clairvoyant scheduler (knows
which cues are real) acting in the SAME action space, under the same look physics and mesh links? Gate: ci3g - ci3s.
CLOSED means closed for this action space and rule class (value of truth within the family), not for scheduling.
Information set: BASE-COORDINATED (fleet view via base link; Amendment 9): every action needs the base link of every
drone it touches; `dispatch` enforces this for every scheduler, plug-ins included.

ACTION SPACE (identical for every scheduler; applied between observe and the policy, env untouched)
The fleet holds cues in N drone rows (F1: the finder holds its candidate) plus a POOL of K parked-cue slots
(K = max(4, N // 8)) kept at the base. A scheduler returns a set of DISJOINT TRANSPOSITIONS over the N + K "cue rows"
plus a drop mask:
  reassign      holder i <-> free drone j        (both linked to the base); i resumes search, j flies to the cue
  pre-empt      holder i <-> holder j            (both linked to the base); the two cues trade drones
  release-pool  holder i <-> empty slot k        (holder linked to the base); i resumes search, the cue waits
  pickup        slot k   <-> free drone j        (j linked to the base); j flies to the parked cue
  confirm       no-op                             (the holder keeps its cue; CI-3 / clair decide LOOK/ACCEPT/RELEASE)
  drop          holder's cue deactivated          (holder linked to the base; release-to-search without parking; unused by the rule classes,
                                                   available to plug-in schedulers)
A transposition swaps every CANDIDATE-attached field (State: c, obj_xy, conf_prog, sbd, ver_id/ver_pass/ver_ready,
ack_id/ack_fix/ack_p, the cp AND kap columns of every copy (review item 6), adj_llr/adj_id columns, pend_src remapped;
policy: CIState decision rows, PState.wait). Airframe fields stay (xy, energy, alt, landed, swap, forced, E, s_xy,
s_tgt, cur_blk, prog). Exact limits of the env (stated, not approximated away): (L1) a parked cue is invisible to the
base dispatcher (its cp column is in the pool) - parking defers; (L2) a false-dispatch negative result that arrives
while its cue is parked is dropped (env one_hot(pend_src, N)); only greedy's parked-then-picked-up cues can lose
negatives this way (clair never picks up a cue it parked early), which slightly inflates the gap; (L3) E / s_xy /
s_tgt merges use kap, which now moves with the cue, so after a swap a stale E column of the two swapped airframes can
persist in a non-own copy until that copy next reaches the airframe (own rows are reset every step and win); swap
counts per arm are reported next to the gap. Mode 0 = identity: the rollout is BITWISE the G0 runner (test golden_*).

PLUG-IN HOOK (D0171; W1's `opt` arm): a scheduler is fn(sp, view, priv) -> (perm (N+K,) int32, drop (N,) bool), where
`view` is a SchedView of PUBLIC state only (below) and `priv` is privileged truth (only clairvoyant schedulers may read
it; plug-ins must ignore it). Register with `register(mode_id, fn)` BEFORE the first rollout (make_runner is cached);
SchedParams.mode selects it per config. `transpose` builds a valid perm; a perm that is not
an involution is replaced by the identity (no-op step), and any pair whose drone lacks the base link (or is a relay,
or slot <-> slot) is masked to the identity for that pair, so no plug-in can act outside the action space.

Rule classes (one implementation, `rule_sched`, information differs):
  greedy (mode 1): P(real) = sigmoid(llr); clairvoyant (mode 2): P(real) = truth in {0, 1}; priority = P / (1 + travel
  of the best receiver) (review item 1). Holders in priority order: release-pool if P < th_park (and a slot is free);
  else, if P >= th_p and (reserve at the cue < th_E or a capable free drone is within th_T min), reassign to the
  best capable free drone (recv 0 nearest / 1 largest reserve), or, with pre-emption on, to a capable holder of a
  lower-priority cue. With park on and no receiver, a low-reserve holder of a cue with P >= th_pick linked to the base
  parks it (energy park). Then slots in P order: pickup by the nearest capable free drone linked to the base if
  P >= th_pick (the base relays the cue). th_park < th_pick and a parked cue's P is frozen, so an early-release park
  is never picked up and nothing ping-pongs.
  Capable = both linked to the base, not a relay, reserve after the trip >= th_E and > the giver's reserve.
  Grid (96 points, per class): th_E {3, 8, 15} x recv {0, 1} x th_T {0, 2} x pre {0, 1} x park {off, (0.15, 0.5)} x
  th_p {0, 0.3}. Clairvoyant arms sweep their 96 mode-2 points PLUS the 96 greedy points (192): the reference's policy
  class contains greedy's (review item 1), so it is a true ceiling up to tuning noise.

Arms (shared G0 base pool seed 1234; same keys; same per-point budget):
  ci3     CI-3, scheduler off                  (decomposition)
  ci3g    CI-3 + greedy                        (GATE, rule side)
  ci3s    CI-3 + clairvoyant scheduling        (GATE, reference; review item 2)
  clairg  clair confirm + greedy               (decomposition)
  clairs  clair confirm + clairvoyant sched.   (decomposition)
Keys: fresh roots 6301 / 6302 (canary 6307 / 6308, test 6309 / 6310).

  python -m optsearch.learn.gsched run OUT --site E2b_olympic --N 16 --arms ci3,ci3g,ci3s,clairg,clairs
  python -m optsearch.learn.gsched test OUT
"""
import argparse, functools, itertools, json, math, os, time, resource
from typing import NamedTuple
import numpy as np

from . import hpair as HP
from . import hpair_f1 as HF
from . import g0_confirm as G0

H, RA = 480, 1
ROOTS = {"main": (6301, 6302), "canary": (6307, 6308), "test": (6309, 6310)}
SITES = HF.SITES
NS = (16, 64)
ARMS = ("ci3", "ci3g", "ci3s", "clairg", "clairs")
CONF = {"ci3": "ci3", "ci3g": "ci3", "ci3s": "ci3", "clairg": "clair", "clairs": "clair"}
SCHED = {"ci3": None, "ci3g": "greedy", "ci3s": "clair", "clairg": "greedy", "clairs": "clair"}
GDIM = dict(th_E=(3.0, 8.0, 15.0), recv=(0, 1), th_T=(0.0, 2.0), pre=(0, 1), park=((0.0, 1.1), (0.15, 0.5)),
            th_p=(0.0, 0.3))


# Radio / link profile (D0173, owner OP-77: scarcity axis). A profile = extra build_world kwargs for the TRUTH link model
# (f1/world.py: offset_db adds path loss to every drone-drone / drone-base link; arm 'mesh' | 'hw'; foliage; sigma_db).
# Planner-visible region tables stay nominal (world.py contract). 'f1' = {} = HF.world exactly (bitwise current F1).
RADIO = {"f1": {}, "off6": dict(offset_db=6.0), "off12": dict(offset_db=12.0), "off18": dict(offset_db=18.0),
         "hw": dict(arm="hw")}


def radio_kw(name):
    if name in RADIO:
        return name, dict(RADIO[name])
    kw = json.loads(name)                       # ad-hoc profile, e.g. '{"offset_db": 9}'
    assert set(kw) <= {"offset_db", "arm", "foliage", "sigma_db"}, kw
    return "x" + __import__("hashlib").sha256(json.dumps(kw, sort_keys=True).encode()).hexdigest()[:8], kw


def world(site, radio="f1"):
    name, kw = radio_kw(radio)
    if not kw:
        return HF.world(site)
    from optsearch.f1.world import build_world
    from optsearch.f1 import env as E
    w = build_world(site, HF.AREA, "static", base=HF.BASE, rf=HF.RF, **kw)
    return w, E.to_static(w)


def n_pool(N):
    return max(4, N // 8)


class SchedParams(NamedTuple):
    mode: np.ndarray      # 0 off, 1 greedy, 2 clairvoyant, >= 3 plug-ins
    th_E: np.ndarray
    recv: np.ndarray
    th_T: np.ndarray
    pre: np.ndarray
    th_park: np.ndarray
    th_pick: np.ndarray
    th_p: np.ndarray


def sched_default():
    return SchedParams(mode=np.int32(0), th_E=np.float32(0.0), recv=np.int32(0), th_T=np.float32(0.0),
                       pre=np.int32(0), th_park=np.float32(0.0), th_pick=np.float32(1.1), th_p=np.float32(0.0))


def sched_from(sm):
    if sm is None:
        return sched_default()
    return SchedParams(mode=np.int32(sm["mode"]), th_E=np.float32(sm["th_E"]), recv=np.int32(sm["recv"]),
                       th_T=np.float32(sm["th_T"]), pre=np.int32(sm["pre"]), th_park=np.float32(sm["park"][0]),
                       th_pick=np.float32(sm["park"][1]), th_p=np.float32(sm["th_p"]))


def sched_grid(kind):
    g = [dict(th_E=a, recv=b, th_T=c, pre=d, park=e, th_p=f) for a, b, c, d, e, f in
         itertools.product(GDIM["th_E"], GDIM["recv"], GDIM["th_T"], GDIM["pre"], GDIM["park"], GDIM["th_p"])]
    greedy = [dict(x, mode=1) for x in g]
    return greedy if kind == "greedy" else [dict(x, mode=2) for x in g] + greedy


# --------------------------------------------------------------------------------------------- hook: public view
class SchedView(NamedTuple):
    """Public state for a scheduler (no truth). Drone rows 0..N-1, pool slots N..N+K-1 in the perm index space."""
    t: object
    xy: object            # (N, 2) km
    energy: object        # (N,) usable minutes (endurance when landed)
    hear: object          # (N, N) live drone-drone links
    conn_base: object     # (N,) live link to the base
    relay: object         # (N,) relay drones (never schedulable)
    hold: object          # (N,) holds a cue
    cue_xy: object        # (N, 2)
    cue_llr: object       # (N,)
    cue_nconf: object     # (N,)
    cue_fix_t: object     # (N,)
    pool_active: object   # (K,) parked cue present
    pool_xy: object       # (K, 2)
    pool_llr: object      # (K,)
    pool_fix_t: object    # (K,)
    base_xy: object       # (2,)
    v_cruise: object      # km / min
    rtb_margin: object    # min


def make_view(S, obs, pool, pp):
    import jax.numpy as jnp
    from optsearch.f1.env import P
    return SchedView(t=obs.t, xy=obs.xy, energy=jnp.where(obs.landed, P.endurance, obs.energy), hear=obs.hear,
                     conn_base=obs.conn_base, relay=pp.relay_reg >= 0, hold=obs.c_active, cue_xy=obs.c_xy,
                     cue_llr=obs.c_llr, cue_nconf=obs.c_nconf, cue_fix_t=obs.c_fix_t, pool_active=pool["c"].active,
                     pool_xy=pool["c"].xy, pool_llr=pool["c"].llr, pool_fix_t=pool["c"].fix_t, base_xy=S.base_xy,
                     v_cruise=P.v_cruise, rtb_margin=P.rtb_margin)


def transpose(perm, a, b, ok):
    """Apply the transposition (a b) to an involutive perm when ok (caller guarantees a, b unused)."""
    return perm.at[a].set(jnp_where(ok, b, perm[a])).at[b].set(jnp_where(ok, a, perm[b]))


def jnp_where(c, x, y):
    import jax.numpy as jnp
    return jnp.where(c, x, y)


# ---------------------------------------------------------------------------------- rule schedulers (greedy / clair)
def rule_sched(sp, v, P_hold, P_pool):
    """One implementation for both rule classes; P_* = P(real) of held / parked cues (sigmoid(llr) or truth)."""
    import jax
    import jax.numpy as jnp
    N, K = v.xy.shape[0], v.pool_xy.shape[0]
    ar = jnp.arange(N)
    home_h = jnp.linalg.norm(v.cue_xy - v.base_xy, axis=1) / v.v_cruise
    home_p = jnp.linalg.norm(v.pool_xy - v.base_xy, axis=1) / v.v_cruise
    trav_h = jnp.linalg.norm(v.xy[None] - v.cue_xy[:, None], axis=2) / v.v_cruise         # (cue i, drone j)
    trav_p = jnp.linalg.norm(v.xy[None] - v.pool_xy[:, None], axis=2) / v.v_cruise        # (slot k, drone j)
    res_h = v.energy - trav_h[ar, ar] - home_h - v.rtb_margin                            # giver reserve
    rr_h = v.energy[None] - trav_h - home_h[:, None] - v.rtb_margin                      # receiver j for cue i
    rr_p = v.energy[None] - trav_p - home_p[:, None] - v.rtb_margin
    free = ~v.hold & ~v.relay
    cap_h = v.conn_base[:, None] & v.conn_base[None] & (rr_h >= sp.th_E) & (rr_h > res_h[:, None]) & ~v.relay[None] & (ar[None] != ar[:, None])
    cap_p = (rr_p >= sp.th_E) & free[None] & v.conn_base[None]
    best_t = jnp.min(jnp.where(cap_h & free[None], trav_h, jnp.inf), axis=1)
    prio_h = P_hold / (1.0 + jnp.where(jnp.isfinite(best_t), best_t, 1e3))
    near = best_t <= sp.th_T
    park_ok = (sp.th_park > 0) & (P_hold < sp.th_park) & v.conn_base
    give = (P_hold >= sp.th_p) & ((res_h < sp.th_E) | ((sp.th_T > 0) & near))
    act_h = v.hold & (park_ok | give)
    order = jnp.argsort(-jnp.where(act_h, prio_h, -jnp.inf))
    sc_h = jnp.where(sp.recv == 0, -trav_h, rr_h)

    def hold_body(carry, i):
        perm, used, n = carry
        free_slot = v.pool_active == False                                           # noqa: E712
        slot_ok = free_slot & ~used[N:]
        k = jnp.argmax(slot_ok)
        do_park = act_h[i] & park_ok[i] & slot_ok[k] & ~used[i]
        perm = transpose(perm, i, N + k, do_park)
        used = used.at[i].set(used[i] | do_park).at[N + k].set(used[N + k] | do_park)
        rec_f = cap_h[i] & free & ~used[:N]
        sf = jnp.where(rec_f, sc_h[i], -jnp.inf)
        jf = jnp.argmax(sf)
        rec_p = cap_h[i] & v.hold & ~used[:N] & (prio_h < prio_h[i]) & (sp.pre == 1)
        sp_ = jnp.where(rec_p, sc_h[i], -jnp.inf)
        jp = jnp.argmax(sp_)
        can = act_h[i] & give[i] & ~do_park & ~used[i]
        use_f = can & jnp.isfinite(sf[jf])
        use_p = can & ~use_f & jnp.isfinite(sp_[jp])
        j = jnp.where(use_f, jf, jp)
        ok = use_f | use_p
        perm = transpose(perm, i, j, ok)
        used = used.at[i].set(used[i] | ok).at[j].set(used[j] | ok)
        # energy park: no receiver, low reserve, cue worth keeping -> the base holds it for a later pickup
        slot_ok = slot_ok & ~used[N:]
        k2 = jnp.argmax(slot_ok)
        do_e = can & ~ok & (sp.th_park > 0) & (res_h[i] < sp.th_E) & (P_hold[i] >= sp.th_pick) & v.conn_base[i] & \
            slot_ok[k2]
        perm = transpose(perm, i, N + k2, do_e)
        used = used.at[i].set(used[i] | do_e).at[N + k2].set(used[N + k2] | do_e)
        n = n + jnp.array([do_park | do_e, use_f, use_p, False]).astype(jnp.int32)
        return (perm, used, n), None

    perm0 = jnp.arange(N + K)
    (perm, used, n), _ = jax.lax.scan(hold_body, (perm0, jnp.zeros(N + K, bool), jnp.zeros(4, jnp.int32)), order)
    want_p = v.pool_active & (P_pool >= sp.th_pick)
    porder = jnp.argsort(-jnp.where(want_p, P_pool, -jnp.inf))

    def pick_body(carry, k):
        perm, used, n = carry
        rec = cap_p[k] & ~used[:N]
        s = jnp.where(rec, -trav_p[k], -jnp.inf)
        j = jnp.argmax(s)
        ok = want_p[k] & ~used[N + k] & jnp.isfinite(s[j])
        perm = transpose(perm, N + k, j, ok)
        used = used.at[N + k].set(used[N + k] | ok).at[j].set(used[j] | ok)
        n = n.at[3].add(ok.astype(jnp.int32))
        return (perm, used, n), None

    (perm, used, n), _ = jax.lax.scan(pick_body, (perm, used, n), porder)
    return perm.astype(jnp.int32), jnp.zeros(N, bool)


def greedy_sched(sp, v, priv):
    import jax.numpy as jnp
    return rule_sched(sp, v, 1 / (1 + jnp.exp(-v.cue_llr)), 1 / (1 + jnp.exp(-v.pool_llr)))


def clair_sched(sp, v, priv):
    import jax.numpy as jnp
    return rule_sched(sp, v, (priv["hold"] & v.hold).astype(jnp.float32), (priv["pool"] & v.pool_active).astype(jnp.float32))


_REG = {1: greedy_sched, 2: clair_sched}


def register(mode_id, fn):
    """Plug-in scheduler (e.g. W1's `opt`, mode 3). Must be called before the first rollout (runner is cached)."""
    assert mode_id >= 3 and mode_id not in _REG
    _REG[mode_id] = fn


def dispatch(sp, v, priv):
    import jax.numpy as jnp
    N, K = v.xy.shape[0], v.pool_xy.shape[0]
    perm = jnp.arange(N + K, dtype=jnp.int32)
    drop = jnp.zeros(N, bool)
    for m, fn in sorted(_REG.items()):
        p, d = fn(sp, v, priv)
        perm = jnp.where(sp.mode == m, p, perm)
        drop = jnp.where(sp.mode == m, d, drop)
    ar = jnp.arange(N + K, dtype=jnp.int32)
    ok = jnp.all(perm[perm] == ar) & jnp.all((perm >= 0) & (perm < N + K))     # involution guard (plug-ins)
    perm = jnp.where(ok, perm, ar)
    # legality mask (review v2 item 6, Amendment 9): base-coordinated. A drone row may take part in a swap only if it
    # is linked to the base and is not a relay; slot <-> slot is meaningless. An illegal pair becomes the identity
    # for that pair only (symmetric, so the perm stays an involution). Drop also needs the base link.
    row_ok = jnp.concatenate([v.conn_base & ~v.relay, jnp.ones(K, bool)])
    legal = row_ok & row_ok[perm] & ~((ar >= N) & (perm >= N))
    perm = jnp.where((perm != ar) & ~legal, ar, perm)
    return perm, drop & v.hold & v.conn_base


# ------------------------------------------------------------------------------------ state surgery (cue rows)
ROW0 = ("obj_xy", "conf_prog", "ver_id", "ver_pass", "ver_ready", "ack_id", "ack_fix", "ack_p")
COL1 = ("kap", "adj_llr", "adj_id")


def pool_init(st, ps, K):
    """K empty slots with the dtypes of drone row 0 of the reset state (every reset row is empty)."""
    import jax.numpy as jnp
    from optsearch.f0.env import Cand
    rep0 = lambda x: jnp.repeat(x[:1], K, axis=0)
    rep1 = lambda x: jnp.repeat(x[:, :1], K, axis=1)
    pool = {f: rep0(getattr(st, f)) for f in ROW0}
    pool.update({f: rep1(getattr(st, f)) for f in COL1})
    pool["c"] = Cand(*[rep0(x) for x in st.c])
    pool["sbd"] = Cand(*[rep0(x) for x in st.sbd])
    pool["cp"] = Cand(*[rep1(x) for x in st.cp])
    pool["wait"] = rep0(ps[0].wait)
    pool["ci"] = tuple(rep0(x) for x in ps[1][:5])
    return pool


def apply_perm(st, ps, pool, perm, drop):
    """Gather every cue-attached field over the N + K cue rows by perm, split back, apply drop."""
    import jax.numpy as jnp
    from optsearch.f0.env import Cand
    from optsearch.f0.policies import PState
    N = st.xy.shape[0]
    g0 = lambda a, b: jnp.concatenate([a, b], 0)[perm]
    g1 = lambda a, b: jnp.concatenate([a, b], 1)[:, perm]
    new, npool = {}, {}
    for f in ROW0:
        x = g0(getattr(st, f), pool[f])
        new[f], npool[f] = x[:N], x[N:]
    for f in COL1:
        x = g1(getattr(st, f), pool[f])
        new[f], npool[f] = x[:, :N], x[:, N:]
    for f, gf, ax in (("c", g0, 0), ("sbd", g0, 0), ("cp", g1, 1)):
        xs = [gf(a, b) for a, b in zip(getattr(st, f), pool[f])]
        new[f] = Cand(*[x[:N] if ax == 0 else x[:, :N] for x in xs])
        npool[f] = Cand(*[x[N:] if ax == 0 else x[:, N:] for x in xs])
    new["c"] = new["c"]._replace(active=new["c"].active & ~drop)
    st = st._replace(pend_src=perm[st.pend_src].astype(st.pend_src.dtype), **new)
    pps, cs = ps
    w = g0(pps.wait, pool["wait"])
    npool["wait"] = w[N:]
    moved = perm[:N] != jnp.arange(N)
    pps = PState(tgt=pps.tgt, dwell=jnp.where(moved, 0, pps.dwell), wait=w[:N])
    rows = [g0(a, b) for a, b in zip(cs[:5], pool["ci"])]
    npool["ci"] = tuple(x[N:] for x in rows)
    cs = G0.CIState(*[x[:N] for x in rows], *cs[5:])
    return st, (pps, cs), npool


NDIAG = ("n_park", "n_reassign", "n_preempt", "n_pick")


@functools.lru_cache(maxsize=None)
def make_runner(N, H_):
    import jax
    import jax.numpy as jnp
    from optsearch.f1 import env as E
    from optsearch.f1.rollout import _summary
    from optsearch.f0.policies import init_pstate
    K = n_pool(N)

    def episode(S, key, flags, prm):
        st = E.reset(key, S, N, flags)
        ps = (init_pstate(N), G0.init_cistate(N))
        pool = pool_init(st, ps, K)
        pp, ci, sp = prm

        def body(carry, _):
            st, ps, pool, cnt = carry
            obs = E.observe(S, E.public_view(st))
            v = make_view(S, obs, pool, pp)
            priv = dict(hold=st.c.true & st.c.active, pool=pool["c"].true & pool["c"].active)
            perm, drop = dispatch(sp, v, priv)
            ar = jnp.arange(N + K)
            mv = perm != ar
            tru = jnp.concatenate([st.c.true & st.c.active, pool["c"].true & pool["c"].active])
            isd, isp = ar < N, ar >= N
            cnt = cnt + jnp.array([
                jnp.sum(mv & isd & (perm >= N)),                                   # parks (drone row -> slot)
                jnp.sum(mv & isd & (perm < N) & jnp.concatenate([st.c.active, jnp.zeros(K, bool)])
                        & ~jnp.concatenate([st.c.active, jnp.zeros(K, bool)])[perm]),   # reassign (holder -> free)
                jnp.sum(mv & isd & (perm < N) & jnp.concatenate([st.c.active, jnp.zeros(K, bool)])
                        & jnp.concatenate([st.c.active, jnp.zeros(K, bool)])[perm]) // 2,  # pre-empt pairs
                jnp.sum(mv & isp & (perm < N) & pool["c"].active[jnp.clip(ar - N, 0, K - 1)]),  # pickups
                jnp.sum(mv & tru),                                                 # moved real cues (rows)
                jnp.sum(drop)]).astype(jnp.int32)
            st, ps, pool = apply_perm(st, ps, pool, perm, drop)
            obs = E.observe(S, E.public_view(st))
            out, ps = G0.ci_policy((pp, ci), S, obs, ps, st.c.true & st.c.active)
            st, info = E.step(S, st, E.Act(*out))
            return (st, ps, pool, cnt), info["reward"]

        (st, ps, pool, cnt), rew = jax.lax.scan(body, (st, ps, pool, jnp.zeros(6, jnp.int32)), None, length=H_)
        out = _summary(st)
        out["ret"] = rew.sum(0)
        cs = ps[1]
        out.update(n_looks=cs.n_looks.sum(), rel_true=cs.rel_true.sum(), rel_false=cs.rel_false.sum(),
                   n_park=cnt[0], n_reassign=cnt[1], n_preempt=cnt[2], n_pick=cnt[3], n_moved_true=cnt[4],
                   n_drop=cnt[5])
        return out

    return jax.jit(jax.vmap(episode, in_axes=(None, 0, 0, 0)))


DIAG = ("t_conf", "nfd", "n_cand", "n_looks", "rel_true", "rel_false") + NDIAG + ("n_moved_true", "n_drop")


def rollouts(S, w, N, cfgs, keys):
    """cfgs: (meta, (PolicyParams, CIParams, SchedParams), F1 Flags) -> tau (C, B, NR), diagnostics."""
    import jax
    from optsearch.f1.rollout import stack
    from optsearch.f1.claims import chunk
    B = len(keys)
    K_ = np.concatenate([keys] * len(cfgs))
    fl = stack([c[2] for c in cfgs for _ in range(B)])
    pr = stack([c[1] for c in cfgs for _ in range(B)])
    fn = make_runner(N, H)
    ch = chunk(N, w)
    outs = []
    for s in range(0, len(K_), ch):
        sl = slice(s, min(len(K_), s + ch))
        o = fn(S, K_[sl], jax.tree.map(lambda x: x[sl], fl), jax.tree.map(lambda x: x[sl], pr))
        outs.append({k: np.asarray(o[k]) for k in ("tau",) + DIAG})
    o = {k: np.concatenate([x[k] for x in outs]) for k in outs[0]}
    C = len(cfgs)
    return o["tau"].reshape(C, B, -1), {k: o[k].reshape((C, B) + o[k].shape[1:]) for k in o if k != "tau"}


def with_sched(cfg, sm):
    meta, (pp, ci), fl = cfg[0], cfg[1][:2], cfg[2]
    return (dict(meta, sched=(sm or {}).get("mode", 0), **{f"s_{k}": v for k, v in (sm or {}).items() if k != "mode"}),
            (pp, ci, sched_from(sm)), fl)


def tune_eval(S, w, N, arm, kt, ke, seed, stages, log, tick):
    conf = CONF[arm]
    cfgs, base = G0.pool(w, N, conf, seed)
    cfgs = [with_sched(c, None) for c in cfgs]
    alive = list(range(len(cfgs)))
    hist = []
    J_of = HF.J_of
    for n_keep, n_ep in stages:                                   # (1) G0 successive halving (scheduler off)
        alive = alive[:n_keep]
        tau, _ = rollouts(S, w, N, [cfgs[i] for i in alive], kt[:n_ep])
        J = J_of(tau).mean(1)
        o = np.argsort(J, kind="stable")
        hist.append(dict(n_cfg=len(alive), n_ep=n_ep, J_best=float(J[o[0]])))
        log(f"  {arm} SH {len(alive)}x{n_ep}: best {J[o[0]]:.2f}")
        alive = [alive[i] for i in o]
        tick()
    b = base[alive[0]]
    n1, n2 = min(G0.GRID_EP, stages[-1][1]), stages[-1][1]

    def sweep(grid, tag, carry=0):
        """carry = length of a trailing sub-grid that is EXACTLY the greedy arm's grid (same configs, same order): it is
        rolled out in its own call (bitwise the greedy arm's stage 1), and its top GRID_TOP (which contains the greedy
        arm's chosen point) joins the final stage (review v2 item 1: the superset never drops greedy's winner)."""
        parts = [grid] if not carry else [grid[:-carry], grid[-carry:]]
        J1 = np.concatenate([J_of(rollouts(S, w, N, g, kt[:n1])[0]).mean(1) for g in parts])
        top = list(np.argsort(J1, kind="stable")[:G0.GRID_TOP])
        gtop = []
        if carry:
            off = len(grid) - carry
            gtop = [off + int(i) for i in np.argsort(J1[off:], kind="stable")[:G0.GRID_TOP]]
            top = top + [i for i in gtop if i not in top]
        tau, _ = rollouts(S, w, N, [grid[i] for i in top], kt[:n2])
        J2 = J_of(tau).mean(1)
        k = int(np.argmin(J2))
        h = dict(stage=tag, grid=len(grid), n_ep=n1, J_best=float(J1.min()), top=len(top), J_top=float(J2[k]))
        if carry:
            kg = int(np.argmin([J2[top.index(i)] for i in gtop]))
            h.update(carried_cfg=grid[gtop[kg]][0], carried_J=float(J2[top.index(gtop[kg])]))
        hist.append(h)
        log(f"  {arm} {tag} grid {len(grid)}x{n1} best {J1.min():.2f}; top{len(top)}x{n2} best {J2[k]:.2f}")
        tick()
        return grid[top[k]], float(J2[k])

    best, Jt = sweep([with_sched(G0.with_ci(conf, b, cm), None) for cm in G0.full_grid(conf)], "confirm")      # (2)
    if SCHED[arm]:                                                                                           # (3)
        best0 = (best[0], best[1][:2], best[2])
        sg = sched_grid(SCHED[arm])
        best, Jt = sweep([with_sched(best0, sm) for sm in sg], "sched",
                         carry=len(sched_grid("greedy")) if SCHED[arm] == "clair" else 0)
    tau, dg = rollouts(S, w, N, [best], ke)                                                                  # (4)
    tick()
    return dict(cfg=best[0], sh=hist, J_tune=Jt), tau[0], {k: v[0] for k, v in dg.items()}


def n_ticks(arms, stages):
    return sum(len(stages) + 2 + (SCHED[a] is not None) for a in arms)


def cmd_run(a):
    from optsearch.f1.claims import keys as ckeys
    from .c3a_screen import progress
    arms = a.arms.split(",")
    assert all(x in ARMS for x in arms), arms
    roots = ROOTS[a.roots]
    stages = tuple((c, max(8, int(e * a.scale))) for c, e in HP.STAGES)
    ne = max(32, int(HP.N_EVAL * a.scale))
    log = lambda s: print(f"[GS {a.site} N{a.N}] {s}", flush=True)
    cnt, tot = [0], n_ticks(arms, stages)
    tick = lambda: (cnt.__setitem__(0, cnt[0] + 1), progress(cnt[0], tot, "gsched"))
    progress(0, tot, "start")
    os.makedirs(a.out, exist_ok=True)
    rname, rkw = radio_kw(a.radio)
    w, S = world(a.site, a.radio)
    kt = ckeys(S, w.area_mass, roots[0], stages[-1][1])
    ke = ckeys(S, w.area_mass, roots[1], ne)
    for arm in arms:
        t0 = time.time()
        info, tau, dg = tune_eval(S, w, a.N, arm, kt, ke, a.seed, stages, log, tick)
        J = HF.J_of(tau)
        res = dict(study="G-SCHED", campaign=a.campaign, code_ref=a.code, fidelity="F1", site=a.site, N=a.N, arm=arm,
                   motion="static", roots=roots, stages=stages, scale=a.scale, n_eval=ne, seed=a.seed, pool_K=n_pool(a.N),
                   radio=rname, radio_kw=rkw, link_lk=[float(x) for x in np.asarray(S.lk)],
                   keep_cue_env=bool(HF.RF[3]), J=float(J.mean()), **info,
                   diag={k: float(np.mean(v)) for k, v in dg.items() if v.ndim == 1},
                   keys_sha=__import__("hashlib").sha256(np.ascontiguousarray(ke).tobytes()).hexdigest()[:16],
                   wall_s=time.time() - t0, max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
        tag = f"gs_{a.site}_N{a.N}_{arm}" + ("" if rname == "f1" else f"_r{rname}")
        np.savez_compressed(os.path.join(a.out, tag + ".npz"), tau=tau, **dg)
        json.dump(res, open(os.path.join(a.out, tag + ".json"), "w"), indent=1, default=float)
        json.dump(dict(J=res["J"]), open(os.path.join(a.out, tag + ".metrics.json"), "w"))
        log(f"{arm}: J {res['J']:.2f} cfg {info['cfg']} diag {res['diag']}")


def cmd_test(a):
    """Box only (no local compute): golden (scheduler off == G0 runner, bitwise), surgery invariants (incl. kap and
    the pool), action semantics of both rule classes, class containment, ms/episode for sizing, tiny e2e of all arms."""
    import jax
    import jax.numpy as jnp
    from optsearch.f1 import env as E
    from optsearch.f0.policies import init_pstate
    from .c3a_screen import progress
    rep = {}
    site, N = "E2b_olympic", 16
    K = n_pool(N)
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(ROOTS["test"][0]), 128))
    w, S = HF.world(site)
    base = HF.pool(w, N, 1234, m1=False)
    gold = [base[i] for i in (0, 13, 26, 39, 50)]
    ci3 = G0.ci_from("ci3", dict(c=1.0, C_L=50.0))
    g0c = [(m, (pp, ci3), fl) for m, pp, fl in gold]
    t_ = time.time()
    t0, d0 = G0.rollouts(S, w, N, g0c, keys)
    rep["ms_ep_g0"] = 1000 * (time.time() - t_) / (len(gold) * len(keys))
    t_ = time.time()
    t1, d1 = rollouts(S, w, N, [(m, (pp, ci, sched_default()), fl) for m, (pp, ci), fl in g0c], keys)
    rep["ms_ep_gs_off"] = 1000 * (time.time() - t_) / (len(gold) * len(keys))
    progress(1, 5, "test")
    rep["golden_tau"] = bool(np.array_equal(t0, t1))
    for k in ("t_conf", "nfd", "n_cand", "n_looks", "rel_true", "rel_false"):
        rep[f"golden_{k}"] = bool(np.array_equal(d0[k], d1[k]))
    rep["golden_no_moves"] = all(int(d1[k].sum()) == 0 for k in NDIAG + ("n_drop",))
    # surgery invariants: fabricated cue at drone 0; swap 0<->5, park 0->slot 0, pickup slot 0->7
    st = E.reset(jnp.asarray(keys[0]), S, N, gold[0][2])
    ps = (init_pstate(N), G0.init_cistate(N))
    pool = pool_init(st, ps, K)                  # pool from the clean reset state (as in make_runner), THEN plant
    rep["pool_init_empty"] = not bool(pool["c"].active.any())
    st = st._replace(c=st.c._replace(active=st.c.active.at[0].set(True), id=st.c.id.at[0].set(7)),
                     pend_src=st.pend_src.at[0].set(0), kap=st.kap.at[:, 0].set(3))
    ps = (ps[0], ps[1]._replace(llr=ps[1].llr.at[0].set(2.5)))
    nod = jnp.zeros(N, bool)
    sw = jnp.arange(N + K).at[0].set(5).at[5].set(0)
    s2, p2, q2 = apply_perm(st, ps, pool, sw, nod)
    s3, p3, q3 = apply_perm(s2, p2, q2, sw, nod)
    rep["swap_moves_cue"] = bool(s2.c.active[5]) and not bool(s2.c.active[0]) and int(s2.c.id[5]) == 7
    rep["swap_moves_kap"] = int(s2.kap[0, 5]) == 3
    rep["swap_involution"] = all(bool(jnp.array_equal(x, y)) for x, y in zip(jax.tree.leaves(s3), jax.tree.leaves(st)))
    rep["swap_airframe_kept"] = bool(jnp.array_equal(s2.xy, st.xy)) and bool(jnp.array_equal(s2.energy, st.energy)) \
        and bool(jnp.array_equal(s2.E, st.E))
    rep["swap_pend_src"] = int(s2.pend_src[0]) == 5
    pk = jnp.arange(N + K).at[0].set(N).at[N].set(0)
    s4, p4, q4 = apply_perm(st, ps, pool, pk, nod)
    up = jnp.arange(N + K).at[N].set(7).at[7].set(N)
    s5, p5, q5 = apply_perm(s4, p4, q4, up, nod)
    rep["park_pick"] = (not bool(s4.c.active[0])) and bool(q4["c"].active[0]) and int(q4["c"].id[0]) == 7 and \
        int(q4["kap"][0, 0]) == 3 and float(q4["ci"][1][0]) == 2.5 and bool(s5.c.active[7]) and \
        int(s5.c.id[7]) == 7 and not bool(q5["c"].active[0])
    rep["park_pick_carries"] = bool(jnp.array_equal(s5.kap[:, 7], st.kap[:, 0])) and \
        float(p5[1].llr[7]) == 2.5 and bool(jnp.array_equal(s5.obj_xy[7], st.obj_xy[0])) and \
        all(bool(jnp.array_equal(a_[7], b_[0])) for a_, b_ in zip(s5.c, st.c))
    # positive decision case: the greedy rule PICKS UP a parked high-P cue with a free, base-linked, capable drone
    z2 = jnp.zeros((N, 2)); zN = jnp.zeros(N)
    cbp = jnp.zeros(N, bool).at[7].set(True)     # only drone 7 is linked to the base
    vp = SchedView(t=0, xy=z2, energy=jnp.full(N, 60.0), hear=jnp.ones((N, N), bool), conn_base=cbp,
                   relay=jnp.zeros(N, bool), hold=jnp.zeros(N, bool), cue_xy=z2, cue_llr=zN, cue_nconf=zN,
                   cue_fix_t=zN, pool_active=jnp.zeros(K, bool).at[0].set(True), pool_xy=jnp.zeros((K, 2)),
                   pool_llr=jnp.zeros(K).at[0].set(3.0), pool_fix_t=jnp.zeros(K), base_xy=jnp.zeros(2),
                   v_cruise=1.0, rtb_margin=0.0)
    spp = sched_from(dict(mode=1, th_E=3.0, recv=0, th_T=0.0, pre=0, park=(0.15, 0.5), th_p=0.0))
    pmp, _ = dispatch(spp, vp, dict(hold=jnp.zeros(N, bool), pool=jnp.zeros(K, bool)))
    s6, p6, q6 = apply_perm(s4, p4, q4, pmp, nod)        # s4 has the planted cue parked in slot 0
    rep["pickup_decided"] = int(pmp[N]) == 7 and int(pmp[7]) == N
    rep["pickup_applied"] = bool(s6.c.active[7]) and int(s6.c.id[7]) == 7 and \
        bool(jnp.array_equal(s6.kap[:, 7], st.kap[:, 0])) and not bool(q6["c"].active[0])
    progress(2, 5, "test")
    # action semantics on the rtr config (high thresholds force each action)
    m0, pp0, fl0 = gold[0]
    clair = G0.ci_from("clair", dict(a=G0.A_ACC, L=G0.INF_L, uninf=False))
    base_s = dict(th_E=3.0, recv=0, th_T=0.0, pre=0, park=(0.0, 1.1), th_p=0.0)
    sem = dict(off=(pp0, ci3, sched_default()),
               g_energy=(pp0, ci3, sched_from(dict(base_s, mode=1, th_E=15.0))),
               g_energy_r1=(pp0, ci3, sched_from(dict(base_s, mode=1, th_E=15.0, recv=1))),
               g_near=(pp0, ci3, sched_from(dict(base_s, mode=1, th_T=2.0))),
               g_pre=(pp0, ci3, sched_from(dict(base_s, mode=1, th_E=15.0, pre=1))),
               g_park=(pp0, ci3, sched_from(dict(base_s, mode=1, th_E=15.0, park=(0.15, 0.5)))),
               c_all=(pp0, ci3, sched_from(dict(base_s, mode=2, th_E=15.0, th_T=2.0, pre=1, park=(0.15, 0.5),
                                                th_p=0.3))))
    ts, ds = rollouts(S, w, N, [(k, v, fl0) for k, v in sem.items()], keys)
    J = HF.J_of(ts).mean(1)
    rep["J"] = {k: float(J[i]) for i, k in enumerate(sem)}
    rep["diag"] = {k: {d: float(np.mean(ds[d][i])) for d in DIAG} for i, k in enumerate(sem)}
    D = rep["diag"]
    rep["act_reassign_energy"] = D["g_energy"]["n_reassign"] > 0
    rep["act_park"] = D["g_park"]["n_park"] + D["c_all"]["n_park"] > 0
    rep["seen"] = dict(reassign_near=D["g_near"]["n_reassign"], pick=D["g_park"]["n_pick"] + D["c_all"]["n_pick"],
                       preempt=D["g_pre"]["n_preempt"] + D["c_all"]["n_preempt"],
                       recv_changes=bool(not np.array_equal(ts[1], ts[2])))   # reported; rare events on 128 keys
    rep["clair_moves_only_real"] = D["c_all"]["n_reassign"] + D["c_all"]["n_preempt"] + D["c_all"]["n_pick"] <= \
        D["c_all"]["n_moved_true"] + 1e-9
    g, c = sched_grid("greedy"), sched_grid("clair")
    rep["grid_sizes"] = dict(greedy=len(g), clair=len(c))
    rep["clair_contains_greedy"] = all(x in c for x in g)
    progress(3, 5, "test")
    t_ = time.time()
    cmd_run(argparse.Namespace(out=a.out, site=site, N=16, roots="test", scale=0.02, seed=1234, arms=",".join(ARMS),
                               campaign="test", code="test", radio="f1"))
    R = {x: json.load(open(os.path.join(a.out, f"gs_{site}_N16_{x}.json"))) for x in ARMS}
    car = lambda x: [h for h in R[x]["sh"] if h.get("stage") == "sched"][0]["carried_cfg"]
    rep["carry_ci3s_has_ci3g"] = car("ci3s") == R["ci3g"]["cfg"]
    rep["carry_clairs_has_clairg"] = car("clairs") == R["clairg"]["cfg"]
    rep["swaps"] = {x: {k: R[x]["diag"].get(k) for k in NDIAG} for x in ARMS}
    # dispatch legality (Amendment 9 / item 6): a plug-in asking for illegal swaps gets the identity for those pairs
    def bad(sp_, v_, pr_):
        p_ = jnp.arange(N + K, dtype=jnp.int32)
        p_ = transpose(p_, 0, 1, True)            # drone 0 has no base link -> masked
        p_ = transpose(p_, 2, 3, True)            # both linked -> kept
        p_ = transpose(p_, N, N + 1, True)        # slot <-> slot -> masked
        p_ = transpose(p_, 4, N + 2, True)        # drone 4 linked -> kept
        return p_, jnp.ones(N, bool)
    register(99, bad)
    z2 = jnp.zeros((N, 2)); zN = jnp.zeros(N); zK = jnp.zeros(K)
    cb = jnp.ones(N, bool).at[0].set(False)
    vv = SchedView(t=0, xy=z2, energy=zN, hear=jnp.ones((N, N), bool), conn_base=cb, relay=jnp.zeros(N, bool),
                   hold=jnp.ones(N, bool), cue_xy=z2, cue_llr=zN, cue_nconf=zN, cue_fix_t=zN,
                   pool_active=jnp.zeros(K, bool), pool_xy=jnp.zeros((K, 2)), pool_llr=zK, pool_fix_t=zK,
                   base_xy=jnp.zeros(2), v_cruise=1.0, rtb_margin=0.0)
    pm, dm = dispatch(sched_default()._replace(mode=np.int32(99)), vv, dict(hold=jnp.zeros(N, bool), pool=jnp.zeros(K, bool)))
    pm = np.asarray(pm)
    rep["dispatch_masks_illegal"] = bool(pm[0] == 0 and pm[1] == 1 and pm[2] == 3 and pm[3] == 2 and pm[N] == N
                                         and pm[N + 1] == N + 1 and pm[4] == N + 2 and pm[N + 2] == 4
                                         and not bool(dm[0]) and bool(dm[1:].all()))
    del _REG[99]
    w6, S6 = world(site, "off12")                                       # radio profile hook: scarcer links
    t6, _ = rollouts(S6, w6, N, [(m0, (pp0, ci3, sched_default()), fl0)], keys[:32])
    rep["radio_off12_runs"] = bool(np.isfinite(HF.J_of(t6)).all()) and \
        not np.array_equal(np.asarray(S6.pl_dd), np.asarray(S.pl_dd))
    rep["radio_J32"] = dict(f1=float(HF.J_of(t0[0][:32]).mean()), off12=float(HF.J_of(t6).mean()))
    rep["radio_lk"] = dict(f1=[float(x) for x in np.asarray(S.lk)], off12=[float(x) for x in np.asarray(S6.lk)])
    rep["wall_tiny"] = time.time() - t_
    rep["pass"] = all(rep[k] for k in rep if k.startswith(("golden_", "swap_", "act_")) or k in (
        "park_pick", "clair_moves_only_real", "clair_contains_greedy", "radio_off12_runs", "carry_ci3s_has_ci3g",
        "carry_clairs_has_clairg", "dispatch_masks_illegal", "pool_init_empty", "park_pick_carries", "pickup_decided",
        "pickup_applied"))
    json.dump(rep, open(os.path.join(a.out, "gs_test.metrics.json"), "w"), indent=1, default=float)
    progress(5, 5, "done")
    print(json.dumps(rep, default=float))


# -------------------------------------------------------------------------------------------------------------- jobs
SLOW = 1.5       # scheduler scans + pool surgery + second observe per step (unmeasured; the test job reports ms/ep)


def arm_episodes(arm):
    ep = sum(c * e for c, e in HP.STAGES) + HP.N_EVAL + G0.GRID_TOP * HP.STAGES[-1][1] + \
        G0.GRID_EP * len(G0.full_grid(CONF[arm]))
    if SCHED[arm]:
        ep += G0.GRID_TOP * HP.STAGES[-1][1] * (2 if SCHED[arm] == "clair" else 1) + \
            G0.GRID_EP * len(sched_grid(SCHED[arm]))
    return ep


def job_seconds(N, arms, scale=1.0):
    return sum(arm_episodes(x) for x in arms.split(",")) * scale * H / HF.THR[N] * 1.15 * SLOW + 8 * 60


JOB_ARMS = {16: ("ci3,ci3g,ci3s", "clairg,clairs"), 64: ARMS}      # N64: one arm per job


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "test"])
    ap.add_argument("out")
    ap.add_argument("--site", default="E2b_olympic")
    ap.add_argument("--N", type=int, default=16)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--roots", default="main", choices=list(ROOTS))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--radio", default="f1", help="radio/link profile name in RADIO or a JSON kwargs dict")
    ap.add_argument("--campaign", default="local")
    ap.add_argument("--code", default="local")
    a = ap.parse_args()
    {"run": cmd_run, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
