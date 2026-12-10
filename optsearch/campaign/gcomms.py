"""G-COMMS phase 1 (owner OP-74/77, D0172/D0173/D0176/D0177): comms-tier headroom screen at F1 (experiments/G-COMMS).

  python -m optsearch.campaign.run optsearch.campaign.gcomms test OUT --old-src DIR [--keys 32]
        T0 golden (radio layer absent == the pre-change snapshot, bitwise, old-vs-old control, deterministic ops),
        planted negative / positive controls of the throughput layer, tier smoke, R0-on-F1 smoke, regime numbers,
        and per-cell timing for the price
  python -m optsearch.campaign.run optsearch.campaign.gcomms run OUT --cells SITE:TIER:PAYLOAD:AREA:N[,...] [--canary]
        one cell: every arm tuned by successive halving at the SAME episode budget on tuning keys (rule family R7,
        chain, rtr, re-tuned perfect-comm twin, re-tuned branch twin, R0 IAMSAR 24-config grid), the selections
        evaluated on evaluation keys. Writes gc_<cell>.json/.npz.
  python -m optsearch.campaign.gcomms score DIR --out JSON
Key roots (fresh, outside every root in use): phase 1 tune 7301 / eval 7302; pilot 7311 / 7312; canary 7397 / 7398;
test 7350 / 7351.
"""
import argparse, glob, json, math, os, sys, time
import numpy as np

from optsearch.campaign import gcomms_ci as CI    # OP-150 CI-3 confirm layer + keep_cue (defaults off: unused)

H = 480
RI = 1                                           # r_a = 50 m
SITES = ("E1a_smokies", "E1b_shenandoah", "E2b_olympic", "E5a_newriver")     # dev, (iii) in-scope (canopy)
MOTION, BASE = "static", "d200"                 # framing section 6: static subject; canopy base (realism case)
RF_ON = (True, True, True, False, False, False)
ROOTS = {"main": (7301, 7302), "pilot": (7311, 7312), "canary": (7397, 7398),
         # OP-138 redesign (REDESIGN_PLAN.md): dev headroom screen, re-designed pilot, its canary. 7311/7312 and 7397/7398
         # are retired for the pilot (never touched / #358 exposure).
         "screen": (7321, 7322), "pilot2": (7331, 7332), "canary2": (7393, 7394)}
B_ARM = {4: 2560, 16: 2560, 64: 1280}            # tuning episodes per arm (= 40 configs x claims GATING n_t)
N_EVAL = {4: 1024, 16: 1024, 64: 512}            # = claims GATING n_e
CANARY_DIV = 16
ARMS = ("rule", "chain", "rtr", "twin", "branch", "r0", "clair")
EXTRA_ARMS = ("adapt",)                          # OP-138: observable-only delivery arm (never in the phase-1 default)
RUNNER = {"r0": "run_r0", "clair": "run_clair", "adapt": "run_adapt"}
FIELDS = ("tau", "t_find", "t_conf", "t_deliv", "t_img", "img_wait", "img_unl", "nfd", "in_area0", "conn_steps", "fly_steps")
PREREG_SHA256 = None                             # phase 1: frozen with prereg.md (sha recorded in every record)
PILOT_PREREG_SHA256 = "c557f9805f0d3fc87c1818bf6beb1d4f21661115b07c5bdfe38318f579af47ce"                       # pilot (OP-88, D0180): frozen with prereg_pilot.md
PILOT_ARMS = ("rule", "twin", "clair")
_prog = [0, 1]


def progress():
    _prog[0] += 1
    print(f'RC-PROGRESS {{"done": {_prog[0]}, "total": {max(_prog[1], _prog[0])}}}', flush=True)


def J(tau):
    return np.where(tau < 0, H, np.minimum(tau, H)).astype(float)


# Scoring-only objectives (OP-138 time-critical variant; REDESIGN_PLAN section 3). Each maps tau (keys,) to a per-episode
# LOSS (lower is better) so successive halving and the score step can use any of them; "rmst" is J itself (default, so
# every existing selection is unchanged).
#   psi120: 1 - psi(tau), psi(t) = 1{found and t <= 120 min} (time-critical window).
#   adams:  1 - psi_land(tau). Adams 2007 land survival has its first CART cut at 17 h, so psi_land is flat over H = 8 h
#           and this equals 1{not found by H} (as scripts/mve_a_conditional.py Jland; constant survival factor dropped).
T_CRIT = 120
SCORES = {
    "rmst": J,
    "psi120": lambda tau: 1.0 - ((tau >= 0) & (tau <= T_CRIT)).astype(float),
    "adams": lambda tau: 1.0 - ((tau >= 0) & (tau <= H)).astype(float),
}


def world(site, tier, payload="chip", area=75, detect=None, keep_cue=False):
    """(w, S): F1 world on the tier's ITM band at the tier MAPL, plus the throughput layer. tier 't0' = current F1.
    detect: None / "nom" = nominal detection; "dense2" = the D0099 detection variant (f1/products/detvar.py).
    keep_cue: env rf[3] on (OP-150, gcomms_ci; default off = RF_ON)."""
    from optsearch.f1 import env as E, radio as RD
    from optsearch.f1.world import build_world
    kw = {} if tier == "t0" else RD.world_kwargs(tier)
    if detect not in (None, "nom"):
        kw["detect"] = detect
    w = build_world(site, area, MOTION, base=BASE, rf=RF_ON if not keep_cue else RF_ON[:3] + (True,) + RF_ON[4:], **kw)
    S = E.to_static(w)
    if tier != "t0":
        S = S._replace(radio=RD.static_radio(tier, payload))
    return w, S


def _exec(fn, S, keys, fl, pr, ch, extra=None):
    """run fn over a batch in chunks of EXACTLY ch episodes (the tail is padded with copies of the last episode and
    dropped): one compiled shape per runner, so successive-halving rounds of any size never recompile."""
    import jax
    B = len(keys)
    pad = (-B) % ch
    if pad:
        rep = lambda x: np.concatenate([x, np.repeat(x[-1:], pad, axis=0)])
        keys = rep(keys)
        fl, pr = jax.tree.map(rep, fl), jax.tree.map(rep, pr)
        extra = None if extra is None else rep(extra)
    outs = []
    for s0 in range(0, len(keys), ch):
        sl = slice(s0, s0 + ch)
        a = (S, keys[sl], jax.tree.map(lambda x: x[sl], fl), jax.tree.map(lambda x: x[sl], pr))
        o = fn(*a) if extra is None else fn(*a, extra[sl])
        outs.append(jax.tree.map(np.asarray, o))
    return {f: np.concatenate([x[f] for x in outs])[:B] for f in outs[0]}


def _split(o, n, k):
    return [{f: o[f][i * n:(i + 1) * n] for f in FIELDS if f in o} for i in range(k)]


@CI.grouped
def run_cfgs(S, w, N, ks, cf):
    from optsearch.f1.rollout import stack
    from optsearch.f1.claims import chunk
    n = len(ks)
    o = _exec(CI.f1_runner(N, H, cf), S, np.concatenate([ks] * len(cf)), stack([c[2] for c in cf for _ in range(n)]),
              stack([c[1] for c in cf for _ in range(n)]), chunk(N, w))
    return _split(o, n, len(cf))


# ---------------------------------------------------------------------------------------------------- R0 on F1
_R0 = {}


def r0_runner(N):
    """IAMSAR sweep (f0/sweep.sweep_policy, unchanged) driven through the F1 env (same loop as f1/rollout)."""
    if N in _R0:
        return _R0[N]
    import jax
    from optsearch.f1 import env as E, rollout as RO
    from optsearch.f0 import sweep as SW

    def episode(S, key, flags, prm):
        st = E.reset(key, S, N, flags)
        ps = SW.init_spstate(N)

        def body(carry, _):
            st, ps = carry
            obs = E.observe(S, E.public_view(st))
            (typ, reg, alt), ps = SW.sweep_policy(prm, S, obs, ps)
            st, info = E.step(S, st, E.Act(typ, reg, alt))
            return (st, ps), info["reward"]

        (st, ps), rew = jax.lax.scan(body, (st, ps), None, length=H)
        out = RO._summary(st)
        out["ret"] = rew.sum(0)
        return out
    _R0[N] = jax.jit(jax.vmap(episode, in_axes=(None, 0, 0, 0)))
    return _R0[N]


def r0_cfgs(w, N):
    """24 configs = f0/sweep.GRID (pattern x coverage x altitude) x confirm count m in {2, 3} (as C2 held-out)."""
    from optsearch.f0 import sweep as SW
    from optsearch.f1.policies import to_f1_flags
    out = []
    for m in (2, 3):
        for gi, g in enumerate(SW.GRID):
            prm, fl = SW.make_sweep_config(g, w, N, SW.cell_area_km2(w))
            prm = prm._replace(base=prm.base._replace(m=np.asarray(m, np.int32)))
            out.append((f"R0:{gi}:m{m}", prm, to_f1_flags(fl, 1)))
    return out


def run_r0(S, w, N, ks, cf):
    from optsearch.f1.rollout import stack
    from optsearch.f1.claims import chunk
    n = len(ks)
    o = _exec(r0_runner(N), S, np.concatenate([ks] * len(cf)), stack([c[2] for c in cf for _ in range(n)]),
              stack([c[1] for c in cf for _ in range(n)]), chunk(N, w))
    return _split(o, n, len(cf))


# ---------------------------------------------------------------------------------------------------- clair / RTL
_CL = {}
CLAIR_MODES = (0, 1, 2)          # 0 = the rule itself (class containment), 1 = TRUE-chip clairvoyant, 2 = any chip
CHASE_MODES = (4,)               # chased silent drone: clair 4 = oracle (truth); the deployable chase is adapt's part 5
V_HOLDER = None                  # holder max speed, km per step = P.v_cruise * P.dt (set lazily; f0 params)
R_ORBIT_MAX = 1.0                # km: largest orbit radius of a deployable chaser inside the holder's uncertainty disc
# observable-only arm (REDESIGN_PLAN section 4 + red-team 4/9): modes 0 (= the rule), 2 (drone-side return-to-report),
# 5 (base-side chase), 52 (both), with base silence k in {1, 3} for the chase (mode + 100 * k); tuned over the rule's
# selected config x these modes, keep-alive adapt0.
ADAPT_MODES_WITH_CHASE = (0, 2, 105, 305, 152, 352)
ADAPT_MODES = (0, 2)             # D0205: POS-C failed (chasetest 4aec532) -> chase modes 4/5 dropped from screen + pilot


def mode_parts(mode):
    """runner mode -> (return part 0-3, chase part 0/4/5). 0-3 and 4/5 as documented in clair_runner; a combined mode is
    10 * chase + return (e.g. 52 = chase 5 + return 2)."""
    if mode >= 10:
        return mode % 10, mode // 10
    return (mode, 0) if mode < 4 else (0, mode)


def chase_override(S, st, typ, reg, chase, N):
    """Chased silent drone, ORACLE (clair mode 4; Amendment C1, OP-158). Targets: drones that hold the TRUE candidate
    (c.true) whose chip is not yet at the base and that are disconnected and airborne (truth: holder chip state, true link
    graph). Each target gets its nearest airborne, unforced peer with no candidate, commanded RELAY with Act.goto = the
    holder's TRUE current position (not the 1 km region centre: the first test's weakness, C1). Returns (typ, reg, goto);
    goto rows are NaN for every drone not chasing, so a mode without chase leaves the action unchanged (env: a RELAY
    drone follows goto only where the row is finite)."""
    import jax.numpy as jnp
    from optsearch.f1 import env as E
    nan = jnp.full((N, 2), jnp.nan, jnp.float32)
    if S.radio is None:
        return typ, reg, nan
    ar = jnp.arange(N)
    air = ~st.landed
    disc = ~st.reach[:N, N]
    short = st.img < S.radio[2] - 0.5
    held = (st.img_id == st.c.id) & ~short
    tgt = (chase == 4) & (st.c.id > 0) & ~held & st.c.true & disc & air
    elig = air & ~st.forced & (st.c.id == 0) & (typ != E.RETURN) & ~tgt
    d = jnp.linalg.norm(st.xy[:, None, :] - st.xy[None, :, :], axis=-1)                    # (peer, target)
    d = jnp.where(elig[:, None] & tgt[None, :] & (ar[:, None] != ar[None, :]), d, jnp.inf)
    ch = jnp.argmin(d, axis=0)
    ok_t = tgt & jnp.isfinite(jnp.min(d, axis=0))
    mine = ok_t[None, :] & (ch[None, :] == ar[:, None])
    got = mine.any(1)
    hsel = jnp.argmin(jnp.where(mine, d, jnp.inf), axis=1)
    aim = st.xy[hsel].astype(jnp.float32)
    typ = jnp.where(got, E.RELAY, typ)
    reg = jnp.where(got, S.g2a[E.grid_idx(aim)], reg)
    return typ, reg, jnp.where(got[:, None], aim, nan)


def clair_runner(N):
    """Rule family + a delivery override that reads the TRUE env state (D0176 item 7: contains the rule class).
    mode 0: none (= the rule); 1: a drone the rule sends back to SEARCH while it holds the TRUE candidate, whose chip is
    not yet at the base, and is disconnected from the base, RETURNs instead (clairvoyant of truth + link + chip state);
    2: the same for any undelivered chip (ACK + no-link are observable: the deployable delivery-aware variant);
    3: RTL lost-link failsafe sensitivity (any disconnected airborne drone RETURNs; PX4 NAV_DLL_ACT = 2), not in the
    clair grid. 4 / 5: chased silent drone, oracle / deployable (chase_override); 10 * chase + return combines them.
    Needs the throughput layer (S.radio set) for modes 1, 2, 4, 5."""
    if N in _CL:
        return _CL[N]
    import jax, jax.numpy as jnp
    from optsearch.f1 import env as E, rollout as RO

    def episode(S, key, flags, prm, mode):
        st = E.reset(key, S, N, flags)
        ps = CI.init_ps(N, prm)

        def body(carry, _):
            st, ps = carry
            obs = E.observe(S, E.public_view(st))
            (typ, reg, alt), ps = CI.policy(prm, S, obs, ps, st)
            disc = ~st.reach[:N, N] & ~st.landed
            if S.radio is not None:
                dl = (st.img_id == st.c.id) & (st.img >= S.radio[2] - 0.5)
                pend = (st.c.id > 0) & ~dl
            else:
                pend = jnp.zeros(N, bool)
            rmode = jnp.where(mode >= 10, mode % 10, jnp.where(mode < 4, mode, 0))
            chase = jnp.where(mode >= 10, mode // 10, jnp.where(mode < 4, 0, mode))
            ov = jnp.where(rmode == 1, pend & st.c.true, jnp.where(rmode == 2, pend, False)) & disc & (typ == E.SEARCH)
            ov = ov | ((rmode == 3) & disc)
            typ = jnp.where(ov, E.RETURN, typ)
            typ, reg, goto = chase_override(S, st, typ, reg, chase, N)
            st, info = E.step(S, st, E.Act(typ, reg, alt, goto=goto))
            return (st, ps), info["reward"]

        (st, ps), rew = jax.lax.scan(body, (st, ps), None, length=H)
        out = RO._summary(st)
        out["ret"] = rew.sum(0)
        return out
    _CL[N] = jax.jit(jax.vmap(episode, in_axes=(None, 0, 0, 0, 0)))
    return _CL[N]


@CI.grouped
def run_clair(S, w, N, ks, cf):
    """cf entries (name, PolicyParams, Flags, mode)."""
    from optsearch.f1.rollout import stack
    from optsearch.f1.claims import chunk
    n = len(ks)
    md = np.repeat(np.asarray([c[3] for c in cf], np.int32), n)
    o = _exec(clair_runner(N), S, np.concatenate([ks] * len(cf)), stack([c[2] for c in cf for _ in range(n)]),
              stack([c[1] for c in cf for _ in range(n)]), chunk(N, w), extra=md)
    return _split(o, n, len(cf))


# ---------------------------------------------------------------------------------------------------- adapt (observable)
_AD = {}
_SCRAMBLE = ("subj_xy", "subj_in", "subj_st", "subj_s", "subj_blk", "subj_strat", "up", "zl", "e_field", "tau",
             "t_find", "t_conf", "t_deliv", "ver_pass", "n_true_hit", "sum_q_hit", "img", "img_id", "t_img",
             "img_wait", "img_unl")


def _garble(x):
    import jax.numpy as jnp
    return ~x if x.dtype == jnp.bool_ else (x + jnp.asarray(7, x.dtype))


def scramble_privileged(st):
    """State with every privileged (truth) field replaced by garbage of the same shape and dtype: subject, true links,
    shadowing, outcome times, candidate truth / human-check fields, the base's imagery byte counts. Used only as the
    INPUT to adapt's decision in the shuffle test (red-team amendment 4); the environment always steps the true state."""
    rep = {f: _garble(getattr(st, f)) for f in _SCRAMBLE if getattr(st, f, None) is not None}
    for f in ("c", "cp", "sbd"):
        cnd = getattr(st, f)
        rep[f] = cnd._replace(true=_garble(cnd.true), human=_garble(cnd.human))
    return st._replace(**rep)


def adapt_decide(S, pub, carry, typ, reg, mode, N):
    """Observable-only delivery overrides (red-team amendment 4). Reads ONLY the public view `pub`, static config and the
    runner-carried counters; never a truth field.
      drone side (mode return part 2): a drone holding its own candidate (pub.c_id) whose chip it does not yet believe
        sent, and that cannot hear the base (pub.conn_base), RETURNs instead of SEARCHing. 'Believes sent': its own
        estimate of bytes sent since the candidate id changed, g * dt per step heard by the base (optimistic: no hop or
        contention losses, so it under-triggers).
      base side (mode chase part 5): a source whose cue the base has acknowledged (pub.ack_id > 0), whose chip the base
        does not yet believe received (same optimistic byte estimate, reset when ack_id changes), and which the base has
        not heard for >= k steps (runner silence counter) is chased: the nearest peer the base can hear (not RETURNing,
        not forced, not itself pending) gets RELAY with Act.goto (Amendment C1, OP-158): it flies to the source's LAST
        POSITION HEARD BY THE BASE (runner-carried, updated only while the source is connected; never pub.c_xy of a
        silent drone); once within the source's uncertainty disc (radius = holder max speed x steps since that fix) it
        orbits the fix at rho = min(r / 2, R_ORBIT_MAX), advancing pi / 3 per step, until the base hears the source.
    mode = 100 * k + m, m in {0, 2, 5, 52} (k only matters for the chase part; k = 0 is read as 1)."""
    import jax.numpy as jnp
    from optsearch.f1 import env as E
    sil, last_xy, sent, cid, rcv, aid = carry
    k = jnp.maximum(mode // 100, 1)
    m = mode % 100
    rpart = jnp.where(m >= 10, m % 10, jnp.where(m < 4, m, 0))
    cpart = jnp.where(m >= 10, m // 10, jnp.where(m < 4, 0, m))
    conn = pub.conn_base
    gdt = S.radio[0] * S.radio[4]
    B = S.radio[2]
    sil = jnp.where(conn, 0, sil + 1)
    last_xy = jnp.where(conn[:, None], pub.xy, last_xy)
    sent = jnp.where(pub.c_id != cid, 0.0, sent)
    cid = pub.c_id
    sent = jnp.where(conn & (cid > 0), sent + gdt, sent)
    rcv = jnp.where(pub.ack_id != aid, 0.0, rcv)
    aid = pub.ack_id
    rcv = jnp.where(conn & (aid > 0), rcv + gdt, rcv)
    pend_d = (cid > 0) & (sent < B - 0.5)
    pend_b = (aid > 0) & (rcv < B - 0.5)
    ov = (rpart == 2) & pend_d & ~conn & ~pub.landed & (typ == E.SEARCH)
    typ = jnp.where(ov, E.RETURN, typ)
    ar = jnp.arange(N)
    tgt = (cpart == 5) & pend_b & (sil >= k)
    elig = conn & ~pub.landed & ~pub.forced & ~pend_b & ~tgt & (typ != E.RETURN)
    d = jnp.linalg.norm(pub.xy[:, None, :] - last_xy[None, :, :], axis=-1)
    d = jnp.where(elig[:, None] & tgt[None, :] & (ar[:, None] != ar[None, :]), d, jnp.inf)
    ch = jnp.argmin(d, axis=0)
    ok_t = tgt & jnp.isfinite(jnp.min(d, axis=0))
    mine = ok_t[None, :] & (ch[None, :] == ar[:, None])
    got = mine.any(1)
    hsel = jnp.argmin(jnp.where(mine, d, jnp.inf), axis=1)
    ctr = last_xy[hsel]
    r = E.P.v_cruise * E.P.dt * sil[hsel].astype(jnp.float32)                      # km: holder uncertainty radius
    rho = jnp.minimum(0.5 * r, R_ORBIT_MAX)
    phi = pub.t.astype(jnp.float32) * (jnp.pi / 3) + ar.astype(jnp.float32)
    orb = ctr + rho[:, None] * jnp.stack([jnp.cos(phi), jnp.sin(phi)], axis=1)
    inside = jnp.linalg.norm(pub.xy - ctr, axis=1) <= jnp.maximum(r, 1e-3)
    aim = jnp.where(inside[:, None], orb, ctr).astype(jnp.float32)
    typ = jnp.where(got, E.RELAY, typ)
    reg = jnp.where(got, S.g2a[E.grid_idx(aim)], reg)
    goto = jnp.where(got[:, None], aim, jnp.nan)
    return typ, reg, (sil, last_xy, sent, cid, rcv, aid), goto


def adapt_runner(N, shuffle=False):
    """Rule family + adapt_decide. shuffle=True: the decision (rule policy AND overrides) is computed from
    scramble_privileged(st); tau must equal the shuffle=False run bitwise (the no-truth test). Needs S.radio."""
    if (N, shuffle) in _AD:
        return _AD[(N, shuffle)]
    import jax, jax.numpy as jnp
    from optsearch.f1 import env as E, rollout as RO

    def episode(S, key, flags, prm, mode):
        st = E.reset(key, S, N, flags)
        ps = CI.init_ps(N, prm)
        ac = (jnp.zeros(N, jnp.int32), jnp.broadcast_to(S.base_xy, (N, 2)).astype(jnp.float32), jnp.zeros(N),
              jnp.zeros(N, st.c.id.dtype), jnp.zeros(N), jnp.zeros(N, st.ack_id.dtype))

        def body(carry, _):
            st, ps, ac = carry
            pub = E.public_view(scramble_privileged(st) if shuffle else st)
            obs = E.observe(S, pub)
            (typ, reg, alt), ps = CI.policy(prm, S, obs, ps, st)
            typ, reg, ac, goto = adapt_decide(S, pub, ac, typ, reg, mode, N)
            st, info = E.step(S, st, E.Act(typ, reg, alt, goto=goto))
            return (st, ps, ac), info["reward"]

        (st, ps, ac), rew = jax.lax.scan(body, (st, ps, ac), None, length=H)
        out = RO._summary(st)
        out["ret"] = rew.sum(0)
        return out
    _AD[(N, shuffle)] = jax.jit(jax.vmap(episode, in_axes=(None, 0, 0, 0, 0)))
    return _AD[(N, shuffle)]


@CI.grouped
def run_adapt(S, w, N, ks, cf, shuffle=False):
    """cf entries (name, PolicyParams, Flags, mode)."""
    from optsearch.f1.rollout import stack
    from optsearch.f1.claims import chunk
    assert S.radio is not None, "adapt needs the throughput layer (tier != t0)"
    n = len(ks)
    md = np.repeat(np.asarray([c[3] for c in cf], np.int32), n)
    o = _exec(adapt_runner(N, shuffle), S, np.concatenate([ks] * len(cf)), stack([c[2] for c in cf for _ in range(n)]),
              stack([c[1] for c in cf for _ in range(n)]), chunk(N, w), extra=md)
    return _split(o, n, len(cf))


# ---------------------------------------------------------------------------------------------------- arms
def arm_configs(w, N, clair_modes=CLAIR_MODES, confirm=None):
    """name -> [(cfg name, PolicyParams, Flags)]; rule family = F0's 20 configs x speed {7, 15} m/s (f1/claims).
    clair_modes: the clair grid's modes (default 0/1/2; OP-138 pilot adds 4). Speed stays tuned inside every arm
    (red-team amendment 1: no speed axis). adapt: filled by run_cell from the rule's selection (amendment 9).
    confirm: None (default) or a gcomms_ci spec (OP-150): rule / twin configs x confirm variants (branch, clair and
    chain / rtr follow the rule's); r0 unchanged."""
    from optsearch.f1 import claims as CL
    cf = CL.configs(w, N)
    rules = [c for c in cf if not c[0].startswith("oracle")]
    twins = [c for c in cf if c[0].startswith("oracle")]
    if confirm is not None:
        var = CI.parse_confirm(confirm)
        rules, twins = CI.expand(rules, var), CI.expand(twins, var)
    branch = [("branch:" + c[0], c[1], c[2]._replace(branch=np.asarray(True))) for c in rules]
    clair = [(f"clair{md}:" + c[0], c[1], c[2], md) for md in clair_modes for c in rules]
    return dict(rule=rules, chain=[c for c in rules if c[0].startswith("chain:")],
                rtr=[c for c in rules if c[0].startswith("rtr:")], twin=twins, branch=branch, r0=r0_cfgs(w, N),
                clair=clair)


def sh_schedule(K, budget):
    """successive halving at a fixed episode budget: R = ceil(log2 K) rounds, equal budget per round;
    round r keeps ceil(K / 2^r) configs on n_r = budget // (R * K_r) nested tuning keys."""
    R = max(1, math.ceil(math.log2(K)))
    out, k = [], K
    for r in range(R):
        out.append((k, max(1, budget // (R * k))))
        k = max(1, math.ceil(k / 2))
    return out


def successive_halving(S, w, N, kt, cfgs, budget, runner, keep=None, score="rmst"):
    """keep: a config name that stays alive in every round (clair: the rule's own tuned selection as mode 0, so the
    oracle's final round always contains the rule; review D0180 item 1). score: a SCORES key (per-episode loss);
    "rmst" (default) is J, so default selections are unchanged."""
    lossf = SCORES[score]
    alive, log = list(cfgs), []
    if keep is not None:
        alive = [c for c in alive if c[0] == keep] + [c for c in alive if c[0] != keep]
    for k, n in sh_schedule(len(cfgs), budget):
        if keep is not None and keep not in [c[0] for c in alive[:k]]:
            kc = [c for c in alive if c[0] == keep]
            alive = alive[:k - 1] + kc
        alive = alive[:k]
        res = runner(S, w, N, kt[:n], alive)
        sc = [float(lossf(r["tau"][:, RI]).mean()) for r in res]
        order = np.argsort(sc, kind="stable")
        log.append(dict(k=k, n=int(n), J={alive[i][0]: round(sc[i], 2) for i in range(len(alive))}))
        print(f'RC-PROGRESS {{"sh_round": "{alive[0][0].split(":")[0]} k={k} n={n}"}}', flush=True)
        alive = [alive[i] for i in order]
    return alive[0], log, sum(l["k"] * l["n"] for l in log)


def run_cell(out, site, tier, payload, area, N, canary=False, arms_run=ARMS, exp="G-COMMS-1", pos1=False, detect=None,
             roots=None, score="rmst", clair_modes=CLAIR_MODES, arm_div=None, rule_sel=None, confirm=None, keep_cue=False):
    """OP-138 redesign options (defaults reproduce the frozen behaviour: same world, configs, key roots, selection loss,
    budgets and record tag):
      detect: None/"nom" or "dense2"; roots: a ROOTS key; score: SH selection loss (SCORES key);
      clair_modes: the clair grid; arm_div: {arm: d}, that arm tunes on B_ARM[N] // d (e.g. clair 4 on the dev screen,
        red-team amendment 3; rule and twin stay at the full B_ARM);
      rule_sel: a fixed rule config name (screen stage B): the rule is not re-tuned, only evaluated in-job on the same
        eval keys (paired with clair / adapt), and clair / adapt keep it alive.
      confirm / keep_cue (OP-150, gcomms_ci): confirm-layer variants crossed into rule / twin / branch / clair (adapt
        inherits the rule's), env keep_cue flag; defaults None / False = unchanged."""
    from optsearch.f1 import claims as CL
    t0 = time.time()
    w, S = world(site, tier, payload, area, detect=detect, keep_cue=keep_cue)
    bud0 = B_ARM[N] // (CANARY_DIV if canary else 1)
    bud_of = lambda a: bud0 // int((arm_div or {}).get(a, 1))
    bud = bud0
    n_e = N_EVAL[N]                                  # canary too: full eval keys (prereg_pilot A1, OP-126; was 1/4, #358)
    rt, re_ = ROOTS[roots or ("canary" if canary else ("pilot" if exp == "G-COMMS-pilot" else "main"))]
    arms = arm_configs(w, N, clair_modes=clair_modes, confirm=confirm)
    if rule_sel is not None:
        assert any(c[0] == rule_sel for c in arms["rule"]), rule_sel
    # tuning-key count: exactly the frozen expression (CL.keys' stratified prefix depends on n, so the default keys must
    # not move), widened only when adapt needs more keys
    n_tmax = max(n for a in arms.values() for _, n in sh_schedule(len(a), bud))
    if "adapt" in arms_run:
        n_tmax = max(n_tmax, max(n for _, n in sh_schedule(len(ADAPT_MODES), bud_of("adapt"))))
    kt, ke = CL.keys(S, w.area_mass, rt, n_tmax), CL.keys(S, w.area_mass, re_, n_e)
    sel, logs, used = {}, {}, {}
    if rule_sel is not None:
        sel["rule"], logs["rule"], used["rule"] = rule_sel, "fixed (stage A selection)", 0
    for a in arms_run:
        if a == "rule" and rule_sel is not None:
            continue
        if a == "adapt":                             # amendment 9: the rule's selected config x ADAPT_MODES
            rc = [c for c in arms["rule"] if c[0] == sel["rule"]][0]
            arms["adapt"] = [(f"adapt{md}:" + rc[0], rc[1], rc[2], md) for md in ADAPT_MODES]
        runner = globals()[RUNNER.get(a, "run_cfgs")]
        keep = f"{a}0:{sel['rule']}" if (a in ("clair", "adapt") and "rule" in sel) else None
        best, log, u = successive_halving(S, w, N, kt, arms[a], bud_of(a), runner, keep=keep, score=score)
        sel[a], logs[a], used[a] = best[0], log, u
        progress()
    ev = {}
    for a in arms_run:
        cfg = [c for c in arms[a] if c[0] == sel[a]]
        ev[a] = globals()[RUNNER.get(a, "run_cfgs")](S, w, N, ke, cfg)[0]
        print(f'RC-PROGRESS {{"eval": "{a}"}}', flush=True)     # amendment 6: progress per eval arm
    progress()
    gates = canary_gates(S, w, N, ke, arms, sel, ev, tier, pos1) if canary else None
    opt = (f"_det{detect}" if detect not in (None, "nom") else "") + (f"_{score}" if score != "rmst" else "")
    opt += ("_kc" if keep_cue else "") + (f"_cf{confirm.replace(':', '-').replace(',', '+')}" if confirm else "")
    tag = ("gp_" if exp == "G-COMMS-pilot" else "gc_") + f"{site}_{tier}_{payload}_a{area}_N{N}" + opt + ("_canary" if canary else "")
    np.savez_compressed(os.path.join(out, tag + ".npz"), **{f"{a}|{f}": v[f] for a, v in ev.items() for f in v})
    Je = {a: float(J(v["tau"][:, RI]).mean()) for a, v in ev.items()}
    redesign = not (opt == "" and clair_modes == CLAIR_MODES and roots is None and not arm_div and rule_sel is None)
    rf_used = list(RF_ON) if not keep_cue else list(RF_ON[:3] + (True,) + RF_ON[4:])
    rec = dict(experiment=exp, label="exploratory" if exp == "G-COMMS-pilot" else "screen",
               prereg_sha256=PILOT_PREREG_SHA256 if exp == "G-COMMS-pilot" else PREREG_SHA256, arms=list(arms_run), site=site, tier=tier, payload=payload, area=area,
               N=N, motion=MOTION, base=BASE, rf=rf_used, canary=canary, n_e=len(ke), budget_per_arm=bud,
               used_per_arm=used, keys=dict(tune=rt, eval=re_), sel=sel, sh=logs, J_eval=Je, canary_gates=gates,
               secs=round(time.time() - t0, 1),
               **({} if not redesign else
                  dict(detect=detect or "nom", roots=roots, score=score, clair_modes=list(clair_modes),
                       budget_by_arm={a: bud_of(a) for a in arms_run}, rule_sel_fixed=rule_sel,
                       loss_eval={a: float(SCORES[score](v["tau"][:, RI]).mean()) for a, v in ev.items()})),
               **({} if confirm is None and not keep_cue else dict(confirm=confirm, keep_cue=keep_cue)))
    json.dump(rec, open(os.path.join(out, tag + ".json"), "w"), indent=1)
    print(tag, json.dumps({k: round(v, 1) for k, v in Je.items()}), f"{rec['secs']}s", flush=True)
    return rec


def canary_gates(S, w, N, ke, arms, sel, ev, tier, pos1):
    """canary validity gates (review D0180 items 1-2); any False makes the canary invalid (job exits 1)."""
    from optsearch.f1 import radio as RD
    g = {}
    fnd = lambda v: v["tau"][:, RI] >= 0
    gp = lambda name: print(f'RC-PROGRESS {{"gate": "{name}"}}', flush=True)     # amendment 6: progress per gate
    for a in ("rule", "twin"):
        if a in ev:
            g[f"J_{a}_lt_480"] = bool(J(ev[a]["tau"][:, RI]).mean() < H)
    g["finds_rule"] = int(fnd(ev["rule"]).sum())
    g["finds_ge_20"] = g["finds_rule"] >= 20
    if tier != "t0":
        g["tau_gt_timg_all_finds"] = bool(all(np.all(v["tau"][fnd(v), RI] > v["t_img"][fnd(v)])
                                              for a, v in ev.items() if a in ("rule", "clair") and "t_img" in v))
    if "clair" in ev:
        c0 = [c for c in arms["clair"] if c[0] == f"clair0:{sel['rule']}"]
        r0 = run_clair(S, w, N, ke, c0)[0]
        g["clair0_equals_rule_bitwise"] = bool(np.array_equal(r0["tau"], ev["rule"]["tau"]))
        gp("clair0")
        if 4 in {c[3] for c in arms["clair"]}:   # chase NEG at the canary shape: perfect comm -> mode 4 == mode 0
            g["chase_neg_perfect_bitwise"] = chase_neg_perfect(S, w, N, ke, arms, sel)
            gp("chase_neg")
    if "adapt" in ev:
        a0 = [c for c in arms["adapt"] if c[0] == f"adapt0:{sel['rule']}"]
        g["adapt0_equals_rule_bitwise"] = bool(np.array_equal(run_adapt(S, w, N, ke, a0)[0]["tau"], ev["rule"]["tau"]))
        gp("adapt0")
    if pos1:                                     # POS-1 rerun: chip 1e12 B (never by link), CL.keys eval keys
        S1 = S._replace(radio=np.asarray([RD.TIERS[tier].g_Bps, 1.0, 1e12, RD.B_TEL, RD.DT_S], np.float32))
        cfg = [c for c in arms["rule"] if c[0] == sel["rule"]]
        v = run_cfgs(S1, w, N, ke, cfg)[0]
        f = fnd(v)
        g["pos1_finds"] = int(f.sum())
        g["pos1_finds_ge_20"] = g["pos1_finds"] >= 20
        g["pos1_found_without_true_chip"] = int(np.sum(f & (v["t_img"] < 0)))
        g["pos1_tau_gt_timg"] = bool(np.all(v["tau"][f & (v["t_img"] >= 0), RI] > v["t_img"][f & (v["t_img"] >= 0)]))
        g["pos1_unload_share"] = float(np.mean(v["img_unl"][v["t_img"] >= 0] > 0)) if np.any(v["t_img"] >= 0) else None
        gp("pos1")
    g["ok"] = all(x for k, x in g.items() if isinstance(x, bool))
    print("CANARY-GATES", json.dumps(g), flush=True)
    return g

# ---------------------------------------------------------------------------------------------------- chase / adapt tests
TEST_RULE = "rtr:0:s1"                           # fixed rule config for the mechanism tests (no tuning)
TEST_ROOT = 7351                                 # test eval root (gcomms test keys)


def _perfect(c):
    return c[2]._replace(perfect=np.asarray(True), sbd=np.asarray(False))


def chase_neg_perfect(S, w, N, ks, arms, sel):
    """NEG: under flags.perfect nothing is ever pending, so chase modes 4 / 5 must give tau bitwise equal to mode 0."""
    rc = [c for c in arms["rule"] if c[0] == sel["rule"]][0]
    cf = [(f"p{md}", rc[1], _perfect(rc), md) for md in (0, 4)]
    r = run_clair(S, w, N, ks, cf)
    return bool(np.array_equal(r[1]["tau"], r[0]["tau"]))


def cmd_chasetest(a):
    """Cluster test job (Amendment C1 re-test, OP-158; red-team amendment 4). Exit 1 if any gate fails. Prints the
    per-mode img_wait / finds / J (test keys) to stdout BEFORE the gates (the first run's numbers were lost: failed jobs
    upload no artifacts).
      NEG-C2 t0 (no throughput layer): clair 4 == clair 0, tau bitwise.
      NEG-C1 perfect comm (lora9-frame N16): clair 4 == clair 0 and adapt 105 / 152 == adapt 0, tau bitwise.
      RULE0  clair 0 == the rule runner (run_cfgs), tau bitwise (the clair program now carries Act.goto).
      POS-C  lora9-frame N16 (dense2): clair 4 lowers summed img_wait vs clair 0, with img_wait(0) > 0.
      SHUF   adapt 2 / 105 / 152 with the decision computed from scrambled privileged fields == unscrambled, bitwise,
             and non-vacuous (adapt 152 differs from adapt 0 on some key).
      adapt0 == clair0 bitwise.
    Reported only: adapt 105 / 305 / 152 / 352 (deployable chase) img_wait, finds, J."""
    from optsearch.f1 import claims as CL
    os.makedirs(a.out, exist_ok=True)
    site, n = a.site, a.keys
    m, g = {}, {}
    tick = lambda s_: print(f'RC-PROGRESS {{"test": "{s_}"}}', flush=True)
    w0, S0 = world(site, "t0", "chip", 75)
    rc0 = [c for c in arm_configs(w0, 16)["rule"] if c[0] == TEST_RULE][0]
    k0 = CL.keys(S0, w0.area_mass, TEST_ROOT, n)
    r = run_clair(S0, w0, 16, k0, [(f"c{md}", rc0[1], rc0[2], md) for md in (0, 4)])
    g["NEG_C2_t0_chase_eq_rule"] = bool(np.array_equal(r[1]["tau"], r[0]["tau"]))
    tick("NEG-C2")
    NT = a.N                                              # D0208: POS-C cell from cmd_disccount (default C1's)
    w, S = world(site, a.tier, a.payload, 75, detect=a.detect)
    rc = [c for c in arm_configs(w, NT)["rule"] if c[0] == TEST_RULE][0]
    ks = CL.keys(S, w.area_mass, TEST_ROOT, n)
    rp = run_clair(S, w, NT, ks, [(f"p{md}", rc[1], _perfect(rc), md) for md in (0, 4)])
    ap_ = run_adapt(S, w, NT, ks, [(f"p{md}", rc[1], _perfect(rc), md) for md in (0, 105, 152)])
    g["NEG_C1_perfect_clair_chase_eq"] = bool(np.array_equal(rp[1]["tau"], rp[0]["tau"]))
    g["NEG_C1_perfect_adapt_eq"] = bool(np.array_equal(ap_[1]["tau"], ap_[0]["tau"]) and np.array_equal(ap_[2]["tau"], ap_[0]["tau"]))
    tick("NEG-C1")
    cm = (0, 4)
    rc_ = run_clair(S, w, NT, ks, [(f"c{md}", rc[1], rc[2], md) for md in cm])
    rr = run_cfgs(S, w, NT, ks, [rc])[0]
    g["RULE0_clair0_eq_rule_runner"] = bool(np.array_equal(rc_[0]["tau"], rr["tau"]))
    am = ADAPT_MODES_WITH_CHASE
    ra = run_adapt(S, w, NT, ks, [(f"a{md}", rc[1], rc[2], md) for md in am])
    for nm, res, mods in (("clair", rc_, cm), ("adapt", ra, am)):
        for md, v in zip(mods, res):
            m[f"{nm}{md}_img_wait_sum"] = int(v["img_wait"].sum())
            m[f"{nm}{md}_finds"] = int((v["tau"][:, RI] >= 0).sum())
            m[f"{nm}{md}_J"] = round(float(J(v["tau"][:, RI]).mean()), 2)
    print("CHASE-TEST-REPORT", json.dumps(m), flush=True)
    g["POS_C_nonvacuous"] = m["clair0_img_wait_sum"] > 0
    g["POS_C_mode4_cuts_img_wait"] = m["clair4_img_wait_sum"] < m["clair0_img_wait_sum"]
    dif = np.any(rc_[1]["tau"] != rc_[0]["tau"], axis=1) | (rc_[1]["img_wait"] != rc_[0]["img_wait"])
    m["mode4_differs_key_frac"] = round(float(np.mean(dif)), 4)
    void = m["mode4_differs_key_frac"] < 0.20                # D0208 non-vacuity: else the run is VOID
    g["adapt0_eq_clair0"] = bool(np.array_equal(ra[0]["tau"], rc_[0]["tau"]))
    tick("POS-C")
    sm = (2, 105, 152)
    rs = run_adapt(S, w, NT, ks, [(f"s{md}", rc[1], rc[2], md) for md in sm], shuffle=True)
    g["SHUF_adapt_tau_unchanged"] = bool(all(np.array_equal(rs[i]["tau"], ra[am.index(md)]["tau"])
                                             for i, md in enumerate(sm)))
    g["SHUF_nonvacuous"] = bool(not np.array_equal(ra[am.index(152)]["tau"], ra[0]["tau"])
                                or m["adapt152_img_wait_sum"] != m["adapt0_img_wait_sum"])
    tick("SHUF")
    g["ok"] = all(v for v in g.values() if isinstance(v, bool))
    g["status"] = "VOID" if void else ("PASS" if g["ok"] else "FAIL")
    print("CHASE-TEST-GATES", json.dumps(g), flush=True)
    import jax
    json.dump(dict(gates=g, report=m, site=site, keys=n, cell=dict(tier=a.tier, payload=a.payload, N=NT, detect=a.detect), rule=TEST_RULE, root=TEST_ROOT, device=str(jax.devices()[0]),
                   xla_flags=os.environ.get("XLA_FLAGS", "")),
              open(os.path.join(a.out, "gcomms_chasetest.metrics.json"), "w"), indent=1)
    if void:
        raise SystemExit("chase test VOID: mode 4 differs from mode 0 on < 20 % of keys (D0208)")
    if not g["ok"]:
        raise SystemExit("chase/adapt test gates failed")


# ---------------------------------------------------------------------------------------------------- D0208 POS-C cell choice
_DC = {}
MAIN_GRID_D0208 = [(t, p, N, d) for (t, p) in (("espnow", "chip"), ("sik", "chip"), ("sik", "frame"), ("lora9", "chip"),
                                              ("lora9", "frame"))
                   for (N, d) in ((4, "nom"), (16, "nom"), (16, "dense2"), (64, "nom"), (64, "dense2"))]
# t0 has no throughput layer: no chip is ever pending, so its holder-disconnect rate is 0 by definition (not run).


def disc_runner(N):
    """The rule (clair mode 0 path) with a per-step count of drones holding the TRUE candidate whose chip is not at the
    base (pend) while disconnected and airborne (disc): exactly clair mode 4's trigger. Outputs ONLY counts (no tau)."""
    if N in _DC:
        return _DC[N]
    import jax, jax.numpy as jnp
    from optsearch.f1 import env as E

    def episode(S, key, flags, prm):
        from optsearch.f1.policies import baseline_policy, init_pstate
        st = E.reset(key, S, N, flags)
        ps = init_pstate(N)

        def body(carry, _):
            st, ps, c_pd, c_hold, c_air = carry
            obs = E.observe(S, E.public_view(st))
            (typ, reg, alt), ps = baseline_policy(prm, S, obs, ps)
            air = ~st.landed
            disc = ~st.reach[:N, N]
            short = st.img < S.radio[2] - 0.5
            held = (st.img_id == st.c.id) & ~short
            hold = (st.c.id > 0) & ~held & st.c.true
            c_pd = c_pd + jnp.sum(hold & disc & air)
            c_hold = c_hold + jnp.sum(hold)
            c_air = c_air + jnp.sum(air)
            st, _ = E.step(S, st, E.Act(typ, reg, alt))
            return (st, ps, c_pd, c_hold, c_air), None

        z = jnp.int32(0)
        (st, ps, c_pd, c_hold, c_air), _ = jax.lax.scan(body, (st, ps, z, z, z), None, length=H)
        return dict(pend_disc=c_pd, pend_true=c_hold, air=c_air)
    _DC[N] = jax.jit(jax.vmap(episode, in_axes=(None, 0, 0, 0)))
    return _DC[N]


def cmd_disccount(a):
    """D0208 step 1: holder-disconnect rate per main-grid screen cell on TEST keys (root TEST_ROOT), rule TEST_RULE,
    site a.site. Rate = drone-steps (true candidate pending & disconnected & airborne) / (N x H x keys). Computes no J
    and reads no tau. Picks the max rate; ties -> larger N. Writes gcomms_disccount.metrics.json."""
    from optsearch.f1 import claims as CL
    from optsearch.f1.rollout import stack
    from optsearch.f1.claims import chunk
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for k, (t, pl, N, d) in enumerate(MAIN_GRID_D0208):
        w, S = world(a.site, t, pl, 75, detect=d)
        rc = [c for c in arm_configs(w, N)["rule"] if c[0] == TEST_RULE][0]
        n = a.keys if N < 64 else a.keys64
        ks = CL.keys(S, w.area_mass, TEST_ROOT, n)
        o = _exec(disc_runner(N), S, ks, stack([rc[2]] * n), stack([rc[1]] * n), chunk(N, w))
        pdisc, ptrue, air = (int(np.sum(o[f])) for f in ("pend_disc", "pend_true", "air"))
        rows.append(dict(tier=t, payload=pl, N=N, detect=d, keys=n, pend_disc=pdisc, pend_true=ptrue, air=air,
                         rate=pdisc / float(N * H * n)))
        print(f'RC-PROGRESS {{"done": {k + 1}, "total": {len(MAIN_GRID_D0208)}}}', flush=True)
        print("DISC", json.dumps(rows[-1]), flush=True)
    best = max(rows, key=lambda r: (r["rate"], r["N"]))
    json.dump(dict(rows=rows, choice=best, site=a.site, rule=TEST_RULE, root=TEST_ROOT,
                   xla_flags=os.environ.get("XLA_FLAGS", ""), counted=len(rows)),
              open(os.path.join(a.out, "gcomms_disccount.metrics.json"), "w"), indent=1)
    print("DISC-CHOICE", json.dumps(best), flush=True)



def cmd_run(a):
    os.makedirs(a.out, exist_ok=True)
    cells = [c.split(":") for c in a.cells.split(",")]
    arms_run = tuple(a.arms.split(",")) if a.arms else ARMS
    assert set(arms_run) <= set(ARMS + EXTRA_ARMS), arms_run
    cm = tuple(int(x) for x in a.clair_modes.split(",")) if a.clair_modes else CLAIR_MODES
    exp = "G-COMMS-pilot" if a.pilot else "G-COMMS-1"
    _prog[1] = (len(arms_run) + 1) * len(cells)
    import jax
    dev = str(jax.devices()[0])
    # cell = SITE:TIER:PAYLOAD:AREA:N[:DETECT]  (DETECT nom|dense2; OP-138)
    ad = {k: int(v) for k, v in (x.split("=") for x in a.arm_div.split(","))} if a.arm_div else None
    rs = dict(x.split("=", 1) for x in a.rule_sel.split(",")) if a.rule_sel else {}
    if rs:
        assert len({c[0] for c in cells}) == len(cells), "--rule-sel is keyed by site: one cell per site per job"
    recs = [run_cell(a.out, c[0], c[1], c[2], int(c[3]), int(c[4]), canary=a.canary, arms_run=arms_run, exp=exp,
                     pos1=a.pos1, detect=(c[5] if len(c) > 5 else None), roots=a.roots, score=a.score,
                     clair_modes=cm, arm_div=ad, rule_sel=rs.get(c[0]), confirm=a.confirm, keep_cue=a.keep_cue)
            for c in cells]
    gates_ok = all(r["canary_gates"]["ok"] for r in recs) if a.canary else None
    json.dump({"cells": len(recs), "device": dev, "secs": [r["secs"] for r in recs], "canary_gates_ok": gates_ok},
              open(os.path.join(a.out, "gcomms.metrics.json"), "w"))
    if a.canary and not gates_ok:
        raise SystemExit("canary gates failed (see CANARY-GATES lines)")


# ---------------------------------------------------------------------------------------------------- regime numbers
def dimless(sites=SITES, bases=(BASE, "clearing"), Ns=(4, 16, 64)):
    """Policy-independent regime numbers per (tier, site, base) from F1's own link tables (no rollouts):
      r50_dd   km, drone-drone distance at which the mean P(up) at the lower flight band falls below 0.5;
      D_N      = N pi r50^2 / A, mesh degree (continuum percolation of discs needs about 4.5);
      kappa    = r50 / R_eq, R_eq = sqrt(A / pi);   h_bar = max(1, 1 / kappa)  (framing Pi_L hop count);
      cov_base = share of blocks with mean P(up to base) >= 0.5 (direct reach of the base);
      Pi_img   = S / (g dt) per hop (chip, frame);  Pi_L = f N S h_bar / g (framing section 2)."""
    from scipy.special import ndtr
    from optsearch.f1 import radio as RD
    from optsearch.f1.params import P1
    from optsearch.f1.world import build_world
    out = {}
    tiers = dict(RD.TIERS, t0=None)
    for site in sites:
        for base in bases:
            for band in ("mesh", "hw"):
                w = build_world(site, 75, MOTION, base=base, rf=RF_ON, arm=band)
                v = np.asarray(w.blk_valid, bool)
                xy = np.asarray(w.blk_xy, float)[v]
                mass = np.asarray(w.ppub[0], float)[:len(v)][v]
                rb = np.hypot(*(xy - np.asarray(w.base_xy, float)[None, :]).T)
                o_ = np.argsort(rb)
                R95 = float(rb[o_][np.searchsorted(np.cumsum(mass[o_]) / mass.sum(), 0.95)])
                PiE = (P1.endurance_cruise_min / 2 + R95 / 0.9) / H     # (T_E/2 + R_95/v) / T_psi, v 15 m/s, T_psi 480
                pdd = np.asarray(w.pl_dd[0], np.float32)[np.ix_(v, v)]
                pdb = np.asarray(w.pl_db[0], np.float32)[v]
                d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
                A = v.sum() * 0.0625
                Req = math.sqrt(A / math.pi)
                bins = np.arange(0, d.max() + 0.25, 0.25)
                idx = np.digitize(d, bins)
                for tn, t in tiers.items():
                    tb = "mesh" if t is None else t.band
                    if tb != band:
                        continue
                    mapl = P1.mapl_mesh_db if t is None else t.mapl
                    p = ndtr((mapl - pdd) / w.sig_r)
                    pb = ndtr((mapl - pdb) / w.sig_r).mean(1)
                    mp = np.array([p[idx == i].mean() if (idx == i).any() else np.nan for i in range(1, len(bins))])
                    below = np.where(mp < 0.5)[0]
                    r50 = float(bins[below[0]]) if len(below) else float(d.max())
                    kap = r50 / Req
                    hb = max(1.0, 1.0 / max(kap, 1e-3))
                    rec = dict(mapl=mapl, r50_dd=r50, kappa=kap, h_bar=hb, cov_base=float((pb >= 0.5).mean()),
                               area_km2=A, R_eq=Req, R95_km=R95, Pi_E=PiE)
                    for N in Ns:
                        rec[f"D_N{N}"] = N * math.pi * r50 ** 2 / A
                        if t is not None:
                            for pl in RD.PAYLOADS:
                                rec[f"PiL_{pl}_N{N}"] = RD.pi_load(tn, N, hb, pl)
                    if t is not None:
                        for pl in RD.PAYLOADS:
                            rec[f"Piimg_{pl}"] = RD.pi_img(tn, pl)
                    out[f"{tn}|{site}|{base}"] = rec
                progress()
    return out


# ---------------------------------------------------------------------------------------------------- test job
DUMP = r'''
import os, sys, numpy as np, jax
from optsearch.campaign.run import repoint
repoint()
from optsearch.f1 import env as E
from optsearch.f1.world import build_world
from optsearch.f1.claims import configs
from optsearch.f1.rollout import run_batch, stack
out, n, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
keys = np.asarray(jax.random.split(jax.random.PRNGKey(7350), n))
RF = (True, True, True, False, False, False)
res = {}
for arm, N in (("mesh", 4), ("mesh", 16), ("hw", 4)):
    w = build_world("E2b_olympic", 75, "static", base="d200", rf=RF, arm=arm)
    S = E.to_static(w)
    if mode == "transparent":                       # planted negative control: infinite goodput, 1-byte chip
        S = S._replace(radio=np.asarray([1e12, 1.0, 1.0, 0.0, 60.0], np.float32))
    cf = {c[0]: c for c in configs(w, N)}
    for nm in ("rtr:0:s1", "sbd:1:s1", "decoupled:1:s0", "chain:1:s1", "oracle:rtr0:s1"):
        c = cf[nm]
        o = run_batch(S, N, keys, stack([c[2]] * n), stack([c[1]] * n), 480, chunk=n)
        for k, v in o.items():
            if k in ("t_img", "img_wait", "img_unl"):
                continue
            res[f"{arm}|{N}|{nm}|{k}"] = v
np.savez(out, **res)
print("dumped", len(res), "arrays", flush=True)
'''


def _dump(src, out, n, mode):
    import subprocess
    xf = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true").strip()
    env = dict(os.environ, PYTHONPATH=src, XLA_FLAGS=xf)
    r = subprocess.run([sys.executable, "-c", DUMP, out, str(n), mode], env=env, capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-3000:], flush=True)
    if r.returncode:
        raise SystemExit(f"dump failed ({src}, {mode})")
    progress()


def controls(m, n):
    """Planted controls on E2b_olympic static N 4 (rule rtr:0:s1 and sbd:1:s1, twin oracle:rtr0:s1), n keys.
    NEG-1 transparent radio == no radio (dump compare, in cmd_test). NEG-2 the perfect-comm twin's tau is identical
    under every 915 MHz tier / chip size and under no radio (perfect links + infinite throughput make them irrelevant).
    POS-1 'never by link' (chip 1e12 B): no found episode with a delivered true chip dispatched before it arrived
    (tau > t_img); the chip arrives by unload only (share reported); found episodes without a true chip are counted.
    POS-2 orderings: imagery never before the cue (t_img >= t_deliv); J(rule) under 'never by link' >= under T0.
    POS-3 dose: mean chip-after-cue lag is monotone in chip size, never-by-link >= 3 g dt >= 0.1 g dt, and strictly
    larger at 3 g dt than at 0.1 g dt (sik, rtr rule).
    """
    import jax
    from optsearch.f1 import radio as RD
    ks = np.asarray(jax.random.split(jax.random.PRNGKey(7351), n))
    res = {}
    for tag, tier, pl in (("t0", "t0", "chip"), ("sik", "sik", "chip"), ("lora9", "lora9", "frame"),
                          ("espnow", "espnow", "chip")):
        w, S = world("E2b_olympic", tier, pl)
        cf = {c[0]: c for c in arm_configs(w, 4)["rule"] + arm_configs(w, 4)["twin"]}
        res[tag] = run_cfgs(S, w, 4, ks, [cf["rtr:0:s1"], cf["sbd:1:s1"], cf["oracle:rtr0:s1"]])
        if tag == "sik":
            for k_, B in (("never", 1e12), ("k3", 3 * 8000.0 * 60), ("k01", 0.1 * 8000.0 * 60)):
                S2 = S._replace(radio=np.asarray([8000.0, 1.0, B, RD.B_TEL, 60.0], np.float32))
                res[k_] = run_cfgs(S2, w, 4, ks, [cf["rtr:0:s1"], cf["sbd:1:s1"], cf["oracle:rtr0:s1"]])
        progress()
    # NEG-2 on the 915 MHz tiers only: there the planner's link tables are F1's nominal 2.4 GHz ones in every tier, so a
    # perfect-comm twin sees identical inputs; ESP-NOW changes mapl_mesh_db, which also feeds the planner tables
    # (f1/world.py p_rr / p_rb), so its twin may legitimately differ (reported, not gated)
    m["NEG2_twin_tier_invariant"] = int(all(np.array_equal(res[t][2]["tau"], res["t0"][2]["tau"])
                                            for t in ("sik", "lora9", "never", "k3", "k01")))
    m["NEG2_espnow_twin_equal"] = int(np.array_equal(res["espnow"][2]["tau"], res["t0"][2]["tau"]))
    ok1, n_noimg = True, 0
    for r in res["never"][:2]:
        f = r["tau"][:, RI] >= 0
        g = f & (r["t_img"] >= 0)
        ok1 &= bool(np.all(r["tau"][g, RI] > r["t_img"][g]))
        n_noimg += int(np.sum(f & (r["t_img"] < 0)))
    m["POS1_no_dispatch_before_chip"] = int(ok1)
    m["POS1_found_without_true_chip"] = n_noimg          # correct dispatch on a false alarm within r_a (expected ~0)
    m["POS1_unload_share"] = round(float(np.mean([np.mean(r["img_unl"][r["t_img"] >= 0] > 0) if np.any(r["t_img"] >= 0)
                                                  else 1.0 for r in res["never"][:2]])), 3)
    ok2 = True
    for tag in ("sik", "lora9", "espnow", "never", "k3", "k01"):
        for r in res[tag][:2]:
            g = (r["t_img"] >= 0) & (r["t_deliv"] >= 0)
            ok2 &= bool(np.all(r["t_img"][g] >= r["t_deliv"][g]))
    m["POS2_img_after_cue"] = int(ok2)
    for i, nm in enumerate(("rtr", "sbd")):
        m[f"POS2_J_never_minus_t0_{nm}"] = round(float(J(res["never"][i]["tau"][:, RI]).mean()
                                                       - J(res["t0"][i]["tau"][:, RI]).mean()), 2)
    lag = lambda r: float(np.mean((r["t_img"] - r["t_deliv"])[(r["t_img"] >= 0) & (r["t_deliv"] >= 0)]))
    for k_ in ("never", "k3", "k01"):
        m[f"POS3_lag_{k_}"] = round(lag(res[k_][0]), 2)
    m["POS3_ok"] = int(m["POS3_lag_never"] >= m["POS3_lag_k3"] >= m["POS3_lag_k01"] and m["POS3_lag_k3"] > m["POS3_lag_k01"])
    for tag in ("t0", "sik", "lora9", "espnow", "never", "k3"):
        for i, nm in enumerate(("rtr", "sbd", "twin")):
            m[f"smoke_{tag}_{nm}_J8h"] = round(float(J(res[tag][i]["tau"][:, RI]).mean()), 1)
    return all(m[k] for k in ("NEG2_twin_tier_invariant", "POS1_no_dispatch_before_chip", "POS2_img_after_cue",
                              "POS3_ok"))


def timing(m):
    """one canary-size cell per N on the slowest tier (lora9 frame) and on t0: wall seconds -> price ratio."""
    for tier, pl in (("t0", "chip"), ("lora9", "frame")):
        for N in (16, 64):
            t0 = time.time()
            rec = run_cell("/tmp", "E2b_olympic", tier, pl, 75, N, canary=True)
            m[f"timing_{tier}_N{N}_s"] = round(time.time() - t0, 1)
            m[f"timing_{tier}_N{N}_eps"] = int(sum(rec["used_per_arm"].values()) + len(ARMS) * rec["n_e"])


def cmd_test(a):
    os.makedirs(a.out, exist_ok=True)
    new_src = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    po, pc, pn, pt = (os.path.join(a.out, f) for f in ("old.npz", "old2.npz", "new.npz", "transp.npz"))
    _prog[1] = 4 + 4 + 2 * 2 * len(SITES) + 1
    _dump(a.old_src, po, a.keys, "default")
    _dump(a.old_src, pc, a.keys, "default")
    _dump(new_src, pn, a.keys, "default")
    _dump(new_src, pt, a.keys, "transparent")
    x, c, y, z = np.load(po), np.load(pc), np.load(pn), np.load(pt)
    ctl = [k for k in x.files if not np.array_equal(x[k], c[k])]
    bad = sorted(set(x.files) ^ set(y.files)) + [k for k in x.files if k in y.files and not np.array_equal(x[k], y[k])]
    tdiff = sorted(set(y.files) ^ set(z.files)) + [k for k in y.files if k in z.files and not np.array_equal(y[k], z[k])]
    m = {"golden_ok": int(not bad and not ctl and len(x.files) > 0), "n_arrays": len(x.files), "n_mismatch": len(bad),
         "n_control_mismatch": len(ctl), "NEG1_transparent_mismatch": len(tdiff),
         "NEG1_transparent_tau_equal": int(all(np.array_equal(y[k], z[k]) for k in y.files if k.endswith("|tau")))}
    for p in (pc, pt):
        os.remove(p)
    m["controls_ok"] = int(controls(m, a.keys) and m["NEG1_transparent_tau_equal"])
    json.dump(m, open(os.path.join(a.out, "gcomms_test.metrics.json"), "w"), indent=1)
    import traceback
    try:
        dl = dimless()
        json.dump(dl, open(os.path.join(a.out, "gcomms_dimless.json"), "w"), indent=1)
        m["n_dimless"] = len(dl)
    except Exception as e:                       # reported; does not mask the golden / controls verdict
        m["dimless_error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    try:
        timing(m)
    except Exception as e:
        m["timing_error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    progress()
    json.dump(m, open(os.path.join(a.out, "gcomms_test.metrics.json"), "w"), indent=1)
    print("golden:", json.dumps({k: m[k] for k in ("golden_ok", "n_arrays", "n_mismatch", "n_control_mismatch",
                                                    "NEG1_transparent_mismatch", "controls_ok")}),
          "new-vs-old:", bad[:6], "control:", ctl[:6], "transparent:", tdiff[:6], flush=True)
    if not (m["golden_ok"] and m["controls_ok"]):
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------- score
def boot_site(per_site, B=2000, seed=0, alpha=0.05):
    """mean over sites, two-sided (1 - 2 alpha) site-bootstrap interval [mean, LB, UB] (LB = alpha quantile)."""
    v = np.asarray(per_site, float)
    rng = np.random.default_rng(seed)
    bs = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)])
    return [float(v.mean()), float(np.percentile(bs, 100 * alpha)), float(np.percentile(bs, 100 * (1 - alpha)))]


N_SETS = 34                                       # cell sets (tier, payload, area, N): Bonferroni for the breach check


def cell_stats(npz, loss="rmst"):
    """loss: a SCORES key; "rmst" (default) = J in minutes. psi120 / adams rescore the saved tau (scoring-only; the
    differences are then in probability units, not minutes)."""
    z = np.load(npz)
    have = [a for a in ARMS + EXTRA_ARMS if f"{a}|tau" in z.files]
    Jx = {a: SCORES[loss](z[f"{a}|tau"][:, RI]) for a in have}
    st = {f"J_{a}": float(Jx[a].mean()) for a in have}
    d = lambda a, b: st[f"J_{a}"] - st[f"J_{b}"] if f"J_{a}" in st and f"J_{b}" in st else None
    for k, v in (("CC", d("rule", "twin")), ("coupled", d("rule", "clair")), ("breach", d("clair", "rule")),
                 ("CC_post", d("rule", "branch")), ("rule_minus_r0", d("rule", "r0")),
                 ("chain_minus_rule", d("chain", "rule")), ("rtr_minus_rule", d("rtr", "rule")),
                 ("adapt_gain", d("rule", "adapt"))):
        if v is not None:
            st[k] = v
    st["Pfound_rule_minus_twin"] = float((z["rule|tau"][:, RI] >= 0).mean() - (z["twin|tau"][:, RI] >= 0).mean())
    st["contact_rule"] = float(z["rule|conn_steps"].sum() / max(z["rule|fly_steps"].sum(), 1))
    if "rule|t_img" in z.files:
        tc, ti = z["rule|t_conf"], z["rule|t_img"]
        conf = tc >= 0
        lag = np.where(ti >= 0, ti, H) - tc
        st["binding_share"] = float(np.mean(lag[conf] >= 5)) if conf.any() else 0.0
        st["img_wait"] = float(z["rule|img_wait"].mean())
        got = ti >= 0
        st["unload_share"] = float(np.mean(z["rule|img_unl"][got] > 0)) if got.any() else 0.0
    return st


def cmd_score(a):
    from optsearch.f1 import radio as RD
    pilot = a.pilot
    n_sets = 6 if pilot else N_SETS
    by = {}
    for f in sorted(glob.glob(os.path.join(a.dir, "**", ("gp_*.json" if pilot else "gc_*.json")), recursive=True)):
        r = json.load(open(f))
        if r.get("canary"):
            continue
        k = (r["tier"], r["payload"], r["area"], r["N"]) + ((r.get("detect", "nom"), r.get("score", "rmst"))
                                                          if a.by_options else ())
        by.setdefault(k, {})[r["site"]] = cell_stats(f[:-5] + ".npz", loss=a.loss)
    out = {}
    for k, d in sorted(by.items()):
        sites = sorted(d)
        row = {s: boot_site([d[x][s] for x in sites]) for s in d[sites[0]]}
        if all("breach" in d[x] for x in sites):
            br = boot_site([d[x]["breach"] for x in sites], alpha=0.05 / n_sets)
            row["clair_void"] = bool(br[0] > 2.0 and br[1] > 0)
        else:                                     # screen stage A (rule + twin only): no clair in the cell
            row["clair_void"] = None
        row.update(n_sites=len(sites), per_site=d)
        tier, pl, area, N = k[:4]
        cc, cp = row["CC"], row.get("coupled", [float("nan")] * 3)
        if a.loss != "rmst" or a.by_options:
            row["gate"] = f"report ({a.loss})"
        elif pilot:
            row["gate"] = "exploratory"
            row["scarce"] = bool(tier != "t0" and cc[0] >= 10 and cc[1] > 0)
            row["coupled_scarce"] = bool(row["scarce"] and cp[0] >= 10 and cp[1] > 0 and not row["clair_void"])
        elif area == 75 and N == 64:
            if cc[0] >= 20 and cc[1] > 0 and cp[0] >= 20 and cp[1] > 0 and not row["clair_void"]:
                row["gate"] = "PASS"
            elif cc[0] >= 20 and cc[1] > 0:
                row["gate"] = "CC-ONLY"
            else:
                row["gate"] = "CLOSED"
        else:
            row["gate"] = "report"
        bs = row.get("binding_share", [0])[0]
        if cc[0] <= 0:
            route = "none"
        elif bs >= 0.2 and ("CC_post" not in row or row["CC_post"][0] >= 0.5 * cc[0]):
            route = "(ii)"
            if tier != "t0" and RD.pi_load(tier, N, 2.0, pl) >= 0.3:
                route = "(v)x(ii)"
        elif row["Pfound_rule_minus_twin"][0] < 0:
            route = "(i)"
        else:
            route = "unattributed"
        row["route"] = route
        out["|".join(map(str, k))] = row
    # N16 concordance for the gate (same sign of CC - 10)
    for k, row in out.items():
        t, p, ar, N = k.split("|")
        if a.by_options or a.loss != "rmst":
            continue
        if row["gate"] not in ("report", "exploratory"):
            o = out.get(f"{t}|{p}|{ar}|16")
            row["n16_concordant"] = None if o is None else bool((o["CC"][0] >= 10) == (row["CC"][0] >= 10))
            if row["gate"] in ("PASS", "CC-ONLY") and row["n16_concordant"] is False:
                row["gate"] += " (N16 discordant)"
    for k, row in out.items():
        if a.by_options:
            break
        t, p, ar, N = k.split("|")
        b = by.get(("t0", p, int(ar), int(N)))
        if t != "t0" and b is not None and set(b) == set(row["per_site"]):
            row["CC_minus_T0"] = boot_site([row["per_site"][x]["CC"] - b[x]["CC"] for x in sorted(b)])
    if pilot:
        out["_answer"] = dict(scarce_half_exists=any(v.get("scarce") for k, v in out.items() if not k.startswith("_")),
                              coupled_scarcity=any(v.get("coupled_scarce") for k, v in out.items() if not k.startswith("_")))
    json.dump(out, open(a.out, "w"), indent=1)
    for k, v in out.items():
        if k.startswith("_"):
            print(k, v)
            continue
        print(k, "CC", [round(x, 1) for x in v["CC"]], "coupled", [round(x, 1) for x in v["coupled"]], v["gate"],
              v["route"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("test"); t.add_argument("out"); t.add_argument("--old-src", required=True)
    t.add_argument("--keys", type=int, default=32)
    r = sp.add_parser("run"); r.add_argument("out"); r.add_argument("--cells", required=True)
    r.add_argument("--canary", action="store_true")
    r.add_argument("--arms", default=None, help="comma list (default: all phase-1 arms)")
    r.add_argument("--pilot", action="store_true", help="G-COMMS pilot (prereg_pilot.md): records gp_*, exploratory")
    r.add_argument("--pos1", action="store_true", help="canary: also the POS-1 rerun (chip 1e12 B, CL.keys)")
    r.add_argument("--roots", default=None, choices=sorted(ROOTS), help="key roots (default: canary/pilot/main by mode)")
    r.add_argument("--score", default="rmst", choices=sorted(SCORES), help="successive-halving selection loss")
    r.add_argument("--clair-modes", default=None, help="comma list of clair modes (default 0,1,2; e.g. 0,1,2,4)")
    r.add_argument("--arm-div", default=None, help="per-arm tuning budget divisor, e.g. clair=4 (default none)")
    r.add_argument("--rule-sel", default=None, help="SITE=CFG,...: fixed rule selection (screen stage B), no re-tune")
    r.add_argument("--confirm", default=None, help="OP-150 confirm variants (gcomms_ci): e.g. ci3:1:50 | rule,ci3 (default: the rule's)")
    r.add_argument("--keep-cue", action="store_true", help="OP-150: env keep_cue on (rf[3]; default off)")
    c = sp.add_parser("chasetest"); c.add_argument("out"); c.add_argument("--site", default="E2b_olympic")
    c.add_argument("--keys", type=int, default=256)
    c.add_argument("--tier", default="lora9"); c.add_argument("--payload", default="frame")
    c.add_argument("--N", type=int, default=16); c.add_argument("--detect", default="dense2")
    dc = sp.add_parser("disccount"); dc.add_argument("out"); dc.add_argument("--site", default="E2b_olympic")
    dc.add_argument("--keys", type=int, default=128); dc.add_argument("--keys64", type=int, default=64)
    s = sp.add_parser("score"); s.add_argument("dir"); s.add_argument("--out", required=True)
    s.add_argument("--pilot", action="store_true")
    s.add_argument("--loss", default="rmst", choices=sorted(SCORES), help="rescore saved tau (scoring-only for != rmst)")
    s.add_argument("--by-options", action="store_true", help="group cells also by detect / selection score")
    a = ap.parse_args()
    {"test": cmd_test, "run": cmd_run, "score": cmd_score, "chasetest": cmd_chasetest, "disccount": cmd_disccount}[a.cmd](a)


if __name__ == "__main__":
    main()
