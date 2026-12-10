"""G-SCHED `opt` scheduler arm (Docs/Research/optsearch/experiments/G-SCHED/OPT_DESIGN.md v3; OP-71 / D0171, D0179).

A one-step rollout over an auction proposal (not MCTS), plugged into the FROZEN G-SCHED hook (refs/optsearch/frozen/
gsched 19bc1c11): gsched.register(mode, fn), fn(sp, view: SchedView, priv) -> (perm int32[N+K] involution, drop bool[N]).
fn reads only `view` (public) and its own PRNG stream (fixed seed + t + a hash of view; never the episode key, never
priv). SchedParams of an `opt` config carry greedy's tuned point (mode = OPT_MODE): fn's default IS greedy's plan
(gsched.rule_sched at sp), so a failed gate / no trigger is bitwise ci3g.

Per step (vmapped: computed every step; the output is selected):
  trigger   any open cue (held or parked) AND (a cue fixed in the last minute, a holder whose reserve at its cue is below
            th_E + 1, a parked cue, or greedy proposing a move). Stateless (the hook has no scheduler state).
  proposal  Jacobi epsilon-auction over cue rows (holders, parked cues) x columns (drones, slots): benefit of drone d
            resolving cue i = v_i - travel - look_i (v_i = P_i R(t), R(t) = (H - t)/2, P_i = sigmoid(llr_i); -inf if the
            reserve after travel + look + home is negative or the pair is illegal); park / stay parked = 0; a holder
            keeping an unreachable cue = 0. Candidates (K_c = 6): auction optimum, 3 single-swap perturbations (next-best
            free column for the 3 highest-value cues), greedy's plan, identity. Every candidate passes the dispatch
            legality mask before evaluation (so the evaluated plan is the executed plan).
  surrogate per candidate (particle-independent): each moved/kept cue's resolve time T_i (travel + look) or 'lost'
            (reserve < 0) or 'parked'; the free-drone count n(tau) over the remaining minutes. Particles (CRN across
            candidates): the subject is cue i w.p. ~ P_i or 'elsewhere' w.p. w_else = max(0.05, 1 - max P); a uniform u.
            Elsewhere / lost / parked subjects are found by search: effective fleet time te(tau) = t + cumsum(n / N),
            found at the first tau with U(te) >= U(t) + u (1 - U(t)), U = the world's L3 search-only curve at the
            config's speed (f1/bound_tight + f1/bound.curve_bound; a MODEL here, not a bound). J = min(found, H).
            Continuation = no further moves (greedy's plan beyond this step is not re-simulated: stated simplification
            of "greedy rollout to H" for a stateless surrogate without cue arrivals).
  gate      selection on M1 = 64 particles, comparison against greedy on M2 = 64 disjoint particles (CRN); use the plan
            iff the one-sided LCB (z for alpha_d = 0.05 / 5) of the surrogate advantage > 0. Ties (|diff| < 0.1 min in the
            selection mean) prefer greedy. alpha_d controls surrogate MC noise only; the real-env guarantee is E2 + T4.

Look model (derived, D0188 review): from the env's own p_conf / q_conf and the F1 fix visibility, exactly as CI-3's
table: per vfix bin vb (21 bins) pce = p_conf vb, a positive look moves llr by Lc = log(pce / q_conf), a negative by
Lcf = log((1 - pce) / (1 - q_conf)); a look takes t_conf min. Under the base config's own CI-3 table (LOOK / ACCEPT /
RELEASE on the (vfix bin, llr) grid) we solve, per grid state, E[looks | real], E[looks | false] and P(accept | real)
(Markov chain on the llr grid, linear interpolation, as bayes_table). A cue's vfix = S.visb at the fix block (as
ci_policy). Busy time of the resolving drone = travel + t_conf (P E_T + (1 - P) E_F); a real subject cue is found at
t + travel + t_conf E_T w.p. P(accept | real) (CRN uniform), else by search. Delivery after ACCEPT is not modelled.

  python -m optsearch.learn.gsched_opt test OUT          (box only: T1, T2, T3, T6, T7 timing incl. unbatched branching)
"""
import argparse, functools, json, math, os, time
import numpy as np

from . import gsched as GS
from . import hpair_f1 as HF
from . import g0_confirm as G0

H = 480
OPT_MODE = 3
SEED = 20261206
K_C, M1, M2 = 6, 64, 64
ALPHA_D = 0.05 / (K_C - 1)
Z_D = 2.5758                         # one-sided z for 0.05 / 5 = 0.01 (norm.ppf(0.99) = 2.326; 0.005 -> 2.576: rounded up)
W_ELSE_MIN, TIE = 0.05, 0.1
AUC_EPS = 0.05


def speed_curve(w, N, spd):
    """U(t), t = 0..H: L3 search-only curve at episode speed spd (model input for the surrogate)."""
    from optsearch.f1 import bound_tight as BT
    from optsearch.f1 import bound as BF
    F, p, _ = BT.region_detection_tight(w, N, [spd, 2 + spd], mix=True)
    return np.asarray(BF.curve_bound(w, N, H, F, p), np.float32)


def view_hash(v):
    import jax.numpy as jnp
    q = lambda x, s: jnp.sum((jnp.asarray(x, jnp.float32) * s).astype(jnp.int32) * (1 + jnp.arange(jnp.size(x)).reshape(jnp.shape(x))))
    return (q(v.xy, 997.0) + 31 * q(v.cue_llr * v.hold, 1009.0) + 17 * q(v.cue_xy, 101.0) + 13 * q(v.pool_llr * v.pool_active, 103.0)
            + 7 * q(v.energy, 10.0) + 5 * q(v.hold, 1.0) + 3 * q(v.pool_active, 1.0)).astype(jnp.uint32)


def legal_mask(v, perm):
    """Exactly gsched.dispatch's legality mask (involution guard + base-coordinated pairs)."""
    import jax.numpy as jnp
    N, K = v.xy.shape[0], v.pool_xy.shape[0]
    ar = jnp.arange(N + K, dtype=jnp.int32)
    ok = jnp.all(perm[perm] == ar) & jnp.all((perm >= 0) & (perm < N + K))
    perm = jnp.where(ok, perm, ar)
    row_ok = jnp.concatenate([v.conn_base & ~v.relay, jnp.ones(K, bool)])
    legal = row_ok & row_ok[perm] & ~((ar >= N) & (perm >= N))
    return jnp.where((perm != ar) & ~legal, ar, perm).astype(jnp.int32)


def look_tables(tab, it_max=5000, tol=1e-9):
    """CI-3 table (NV, NL) -> E[looks | real], E[looks | false], P(accept | real), each (NV, NL) float32."""
    from optsearch.f0.params import F0Params
    P = F0Params()
    lg = G0.LG0 + G0.LGD * np.arange(G0.NL)
    tab = np.asarray(tab)
    ET, EF, PA = (np.zeros(tab.shape) for _ in range(3))
    for vi in range(tab.shape[0]):
        look = tab[vi] == 0
        PA[vi] = (tab[vi] == 1).astype(float)
        pce = P.p_conf * vi / (G0.NV - 1)
        if pce <= P.q_conf + 1e-9 or not look.any():
            continue
        Lc, Lcf = math.log(pce / P.q_conf), math.log((1 - pce) / (1 - P.q_conf))
        xu, xd = np.clip(lg + Lc, lg[0], lg[-1]), np.clip(lg + Lcf, lg[0], lg[-1])
        et, ef, pa = np.zeros(len(lg)), np.zeros(len(lg)), PA[vi].copy()
        for _ in range(it_max):
            et_n = np.where(look, 1 + pce * np.interp(xu, lg, et) + (1 - pce) * np.interp(xd, lg, et), 0.0)
            ef_n = np.where(look, 1 + P.q_conf * np.interp(xu, lg, ef) + (1 - P.q_conf) * np.interp(xd, lg, ef), 0.0)
            pa_n = np.where(look, pce * np.interp(xu, lg, pa) + (1 - pce) * np.interp(xd, lg, pa), PA[vi])
            d = max(np.abs(et_n - et).max(), np.abs(ef_n - ef).max(), np.abs(pa_n - pa).max())
            et, ef, pa = et_n, ef_n, pa_n
            if d < tol:
                break
        ET[vi], EF[vi], PA[vi] = et, ef, pa
    return ET.astype(np.float32), EF.astype(np.float32), PA.astype(np.float32)


def geometry(v, W):
    """W: per-world closure dict (S, look tables). -> act, P, look (expected), trav, res, lookT, pacc."""
    import jax.numpy as jnp
    from optsearch.f0.params import F0Params
    from optsearch.f1.env import blk_of
    t_conf = float(F0Params().t_conf)
    N, K = v.xy.shape[0], v.pool_xy.shape[0]
    act = jnp.concatenate([v.hold, v.pool_active])                                   # cue rows (C = N + K)
    cxy = jnp.concatenate([v.cue_xy, v.pool_xy])
    llr = jnp.concatenate([v.cue_llr, v.pool_llr])
    P = jnp.where(act, 1 / (1 + jnp.exp(-llr)), 0.0)
    S = W["S"]
    vfix = S.visb[jnp.maximum(blk_of(S, cxy, exact=False), 0)]
    vi = jnp.clip(jnp.round(vfix * (G0.NV - 1)), 0, G0.NV - 1).astype(jnp.int32)
    li = jnp.clip(jnp.round((llr - G0.LG0) / G0.LGD), 0, G0.NL - 1).astype(jnp.int32)
    lookT = t_conf * jnp.asarray(W["ET"])[vi, li]
    lookF = t_conf * jnp.asarray(W["EF"])[vi, li]
    pacc = jnp.asarray(W["PA"])[vi, li]
    look = P * lookT + (1 - P) * lookF
    trav = jnp.linalg.norm(v.xy[None] - cxy[:, None], axis=2) / v.v_cruise            # (cue row, drone)
    home = jnp.linalg.norm(cxy - v.base_xy, axis=1) / v.v_cruise
    res = v.energy[None] - trav - look[:, None] - home[:, None] - v.rtb_margin           # reserve after resolving
    return act, P, look, trav, res, lookT, pacc


def auction(v, P, look, trav, res, act, t, PACC):
    """Jacobi epsilon-auction; returns assigned column per cue row (C,) and the benefit matrix."""
    import jax
    import jax.numpy as jnp
    N, K = v.xy.shape[0], v.pool_xy.shape[0]
    C, D = N + K, N + K
    rows = jnp.arange(C)
    free = ~v.hold & ~v.relay & v.conn_base
    base_ok = v.conn_base & ~v.relay
    R = (H - t) / 2.0
    val = P * PACC * R
    ben_d = val[:, None] - trav - look[:, None]
    ben_d = jnp.where(res >= 0, ben_d, -jnp.inf)                                         # (C, N) drone columns
    holder = rows < N
    give_ok = jnp.where(holder, base_ok[jnp.clip(rows, 0, N - 1)], True)                 # holder linked (parked: base)
    to_free = free[None] & give_ok[:, None] & act[:, None]
    self_d = rows[:, None] == jnp.arange(N)[None]                                         # holder keeps (dense, no scatter)
    bd = jnp.where(to_free, ben_d, -jnp.inf)
    bd = jnp.where(self_d & act[:, None], jnp.maximum(jnp.where(self_d, ben_d, -jnp.inf), 0.0), bd)
    empty = ~v.pool_active
    park = holder[:, None] & act[:, None] & give_ok[:, None] & empty[None]                # (C, K)
    stay = (rows[:, None] == (N + jnp.arange(K))[None]) & act[:, None]
    bs = jnp.where(park | stay, 0.0, -jnp.inf)
    B = jnp.concatenate([bd, bs], 1)                                                      # (C, D)
    B = jnp.where(act[:, None], B, -jnp.inf)

    def it(carry, _):
        price, owner, assign = carry
        un = act & (assign < 0)
        net = B - price[None]
        j1 = jnp.argmax(net, 1)
        v1 = jnp.take_along_axis(net, j1[:, None], 1)[:, 0]
        v2 = jnp.max(jnp.where(jnp.arange(D)[None] == j1[:, None], -jnp.inf, net), 1)
        v2 = jnp.where(jnp.isfinite(v2), v2, v1 - 1.0)
        bid = jnp.where(un & jnp.isfinite(v1), price[j1] + v1 - v2 + AUC_EPS, -jnp.inf)
        # dense one-hot reductions instead of scatter-max/min/set (identical values; XLA deterministic-ops safe)
        oh = jnp.arange(D)[:, None] == j1[None]                                            # (D, C)
        best_bid = jnp.max(jnp.where(oh, bid[None], -jnp.inf), 1)
        win = un & jnp.isfinite(bid) & (bid >= best_bid[j1])
        win = win & (rows == jnp.min(jnp.where(oh & win[None], rows[None], C), 1)[j1])
        ohw = oh & win[None]
        took = ohw.any(1)
        prev = jnp.where(took, owner, -1)
        assign = jnp.where(jnp.isin(rows, jnp.where(prev >= 0, prev, -2)), -1, assign)
        assign = jnp.where(win, j1, assign)
        owner = jnp.where(took, jnp.max(jnp.where(ohw, rows[None], -1), 1), owner)
        price = jnp.where(took, best_bid, price)
        return (price, owner, assign), None

    init = (jnp.zeros(D), jnp.full(D, -1), jnp.full(C, -1))
    (price, owner, assign), _ = jax.lax.scan(it, init, None, length=4 * C)
    selfcol = jnp.where(rows < N, rows, rows)                                             # self = own drone / own slot
    assign = jnp.where(act & (assign < 0), selfcol, assign)
    return assign, B


def assign_to_perm(assign, act, N, K):
    import jax.numpy as jnp
    C = N + K
    ar = jnp.arange(C, dtype=jnp.int32)
    perm = ar

    # One-hot selects instead of dynamic indexing: perm[clip(assign[i])] / .at[].set inside the loop gave XLA a
    # dynamic-slice offset that depends on loop-carried data, and compiling the opt rollout failed with
    # FAILED_PRECONDITION "Failed to evaluate instruction (min.*)" (test-1/2/4, with and without deterministic ops).
    # Same integer semantics as GS.transpose(perm, i, clip(c), mv).
    asg = assign.astype(jnp.int32)

    def pick(x, oh):
        return jnp.sum(jnp.where(oh, x, 0))

    def body(i, perm):
        oh_i = ar == i
        c = pick(asg, oh_i)
        cc = jnp.clip(c, 0, C - 1)
        oh_c = ar == cc
        mv = jnp.any(oh_i & act) & (c >= 0) & (c != i) & (pick(perm, oh_i) == i) & (pick(perm, oh_c) == cc)
        p1 = jnp.where(oh_i, jnp.where(mv, cc, pick(perm, oh_i)), perm)
        return jnp.where(oh_c, jnp.where(mv, i, pick(p1, oh_c)), p1).astype(perm.dtype)

    import jax
    return jax.lax.fori_loop(0, C, body, perm).astype(jnp.int32)


def _sel(x, i):
    """x[i] for a traced scalar i, as a one-hot select (no dynamic slice). Inside the frozen runner's scan a dynamic
    slice whose offset depends on carried data made XLA fail to compile the opt rollout (FAILED_PRECONDITION
    'Failed to evaluate instruction (min.*)', test-1/2/4/5). Exact: one nonzero term."""
    import jax.numpy as jnp
    oh = (jnp.arange(x.shape[0]) == i).reshape((-1,) + (1,) * (x.ndim - 1))
    if x.dtype == jnp.bool_:
        return jnp.any(oh & x, 0)
    return jnp.sum(jnp.where(oh, x, jnp.zeros((), x.dtype)), 0)


def _interp_grid(x, U):
    """jnp.interp(x, arange(len(U)), U) on the unit grid without searchsorted (its default 'scan' method indexes the
    grid with a loop-carried scalar). Vector x: clipped floor index + gather; scalar x: hat-function weights."""
    import jax.numpy as jnp
    n = U.shape[0]
    xc = jnp.clip(x, 0.0, n - 1.0)
    if jnp.ndim(x) == 0:
        w = jnp.maximum(0.0, 1.0 - jnp.abs(xc - jnp.arange(n, dtype=jnp.float32)))
        return jnp.sum(w * U)
    i0 = jnp.clip(jnp.floor(xc).astype(jnp.int32), 0, n - 2)
    f = xc - i0
    return jnp.take(U, i0) * (1 - f) + jnp.take(U, i0 + 1) * f


def perturb(assign, B, act, P, k):
    """Single-swap perturbation: the k-th highest-value open cue takes its next-best unused column (else itself)."""
    import jax.numpy as jnp
    C, D = B.shape
    order = jnp.argsort(-jnp.where(act, P, -1.0))
    i = order[k]
    used = ((jnp.arange(D)[:, None] == assign[None]) & (act & (assign >= 0))[None]).any(1)
    a_i = _sel(assign, i)
    alt = jnp.where(used | (jnp.arange(D) == a_i), -jnp.inf, _sel(B, i))
    j = jnp.argmax(alt)
    return jnp.where(jnp.arange(C) == i, jnp.where(_sel(act, i) & jnp.isfinite(_sel(alt, j)), j, a_i), assign)


# --- reference scatter versions (snap-81), used ONLY by scatter_compare (D: dense == scatter bitwise) ---
def _auction_scatter(v, P, look, trav, res, act, t, PACC):
    """[reference] pre-12-05 scatter version, kept only for the in-job bitwise comparison. Jacobi epsilon-auction; returns assigned column per cue row (C,) and the benefit matrix."""
    import jax
    import jax.numpy as jnp
    N, K = v.xy.shape[0], v.pool_xy.shape[0]
    C, D = N + K, N + K
    rows = jnp.arange(C)
    free = ~v.hold & ~v.relay & v.conn_base
    base_ok = v.conn_base & ~v.relay
    R = (H - t) / 2.0
    val = P * PACC * R
    ben_d = val[:, None] - trav - look[:, None]
    ben_d = jnp.where(res >= 0, ben_d, -jnp.inf)                                         # (C, N) drone columns
    holder = rows < N
    give_ok = jnp.where(holder, base_ok[jnp.clip(rows, 0, N - 1)], True)                 # holder linked (parked: base)
    to_free = free[None] & give_ok[:, None] & act[:, None]
    self_d = jnp.zeros((C, N), bool).at[rows[:N], rows[:N]].set(True)                     # holder keeps
    bd = jnp.where(to_free, ben_d, -jnp.inf)
    bd = jnp.where(self_d & act[:, None], jnp.maximum(jnp.where(self_d, ben_d, -jnp.inf), 0.0), bd)
    empty = ~v.pool_active
    park = holder[:, None] & act[:, None] & give_ok[:, None] & empty[None]                # (C, K)
    stay = jnp.zeros((C, K), bool).at[N + jnp.arange(K), jnp.arange(K)].set(True) & act[:, None]
    bs = jnp.where(park | stay, 0.0, -jnp.inf)
    B = jnp.concatenate([bd, bs], 1)                                                      # (C, D)
    B = jnp.where(act[:, None], B, -jnp.inf)

    def it(carry, _):
        price, owner, assign = carry
        un = act & (assign < 0)
        net = B - price[None]
        j1 = jnp.argmax(net, 1)
        v1 = jnp.take_along_axis(net, j1[:, None], 1)[:, 0]
        v2 = jnp.max(jnp.where(jnp.arange(D)[None] == j1[:, None], -jnp.inf, net), 1)
        v2 = jnp.where(jnp.isfinite(v2), v2, v1 - 1.0)
        bid = jnp.where(un & jnp.isfinite(v1), price[j1] + v1 - v2 + AUC_EPS, -jnp.inf)
        best_bid = jnp.full(D, -jnp.inf).at[j1].max(bid)
        win = un & jnp.isfinite(bid) & (bid >= best_bid[j1])
        win = win & (jnp.arange(C) == jnp.full(D, C).at[jnp.where(win, j1, D)].min(jnp.arange(C), mode="drop")[j1])
        took = jnp.zeros(D, bool).at[jnp.where(win, j1, D)].set(True, mode="drop")
        prev = jnp.where(took, owner, -1)
        assign = jnp.where(jnp.isin(rows, jnp.where(prev >= 0, prev, -2)), -1, assign)
        assign = jnp.where(win, j1, assign)
        owner = jnp.where(took, jnp.full(D, -1).at[jnp.where(win, j1, D)].set(jnp.arange(C), mode="drop"), owner)
        price = jnp.where(took, best_bid, price)
        return (price, owner, assign), None

    init = (jnp.zeros(D), jnp.full(D, -1), jnp.full(C, -1))
    (price, owner, assign), _ = jax.lax.scan(it, init, None, length=4 * C)
    selfcol = jnp.where(rows < N, rows, rows)                                             # self = own drone / own slot
    assign = jnp.where(act & (assign < 0), selfcol, assign)
    return assign, B


def _perturb_scatter(assign, B, act, P, k):
    """Single-swap perturbation: the k-th highest-value open cue takes its next-best unused column (else itself)."""
    import jax.numpy as jnp
    C, D = B.shape
    order = jnp.argsort(-jnp.where(act, P, -1.0))
    i = order[k]
    used = jnp.zeros(D, bool).at[jnp.where(act & (assign >= 0), assign, D)].set(True, mode="drop")
    alt = jnp.where(used | (jnp.arange(D) == assign[i]), -jnp.inf, B[i])
    j = jnp.argmax(alt)
    return assign.at[i].set(jnp.where(act[i] & jnp.isfinite(alt[j]), j, assign[i]))


def evaluate(v, perms, U, act, P, look, trav, res, key, t, M, lookT, pacc):
    """Surrogate J (n_cand, M) for candidate perms (n_cand, C) with common random numbers."""
    import jax
    import jax.numpy as jnp
    N, K = v.xy.shape[0], v.pool_xy.shape[0]
    C = N + K
    tt = jnp.arange(H + 1, dtype=jnp.float32)                                             # remaining minutes grid
    d = jax.vmap(jnp.argsort)(perms)                                                      # old cue row o -> new row d[o]
    drone = d < N
    dcl = jnp.clip(d, 0, N - 1)
    Tres = trav[jnp.arange(C)[None], dcl] + look[None]                                   # (n, C) minutes from now
    ok = drone & act[None] & (res[jnp.arange(C)[None], dcl] >= 0)                         # resolved
    lost = drone & act[None] & ~ok
    busy_until = jnp.where(ok, Tres, jnp.where(lost, v.energy[dcl], 0.0))                 # (n, C) per carrying drone
    base_free = (~v.relay).sum()
    carrying = act[None] & drone                                                          # drones busy with a cue
    n_busy = (carrying[:, :, None] & (tt[None, None] < busy_until[:, :, None])).sum(1)  # (n, H+1)
    n_free = jnp.maximum(base_free - n_busy, 0).astype(jnp.float32)
    te = t + jnp.concatenate([jnp.zeros((perms.shape[0], 1)), jnp.cumsum(n_free[:, :-1], 1)], 1) / N
    Ut = _interp_grid(te, U)                                                              # (n, H+1)
    U0 = _interp_grid(jnp.float32(t), U)
    k1, k2, k3 = jax.random.split(key, 3)
    w = jnp.concatenate([P, jnp.maximum(W_ELSE_MIN, 1 - jnp.max(P))[None]])
    s = jax.random.categorical(k1, jnp.log(jnp.maximum(w, 1e-12)), shape=(M,))            # subject index (C = elsewhere)
    u = jax.random.uniform(k2, (M,))
    ua = jax.random.uniform(k3, (M,))                                                     # accept draw (real cue)
    thr = U0 + u * (1 - U0)
    hit = Ut[:, None, :] >= thr[None, :, None]                                            # (n, M, H+1)
    t_search = jnp.where(hit.any(2), jnp.argmax(hit, 2).astype(jnp.float32), jnp.inf)
    sc = jnp.clip(s, 0, C - 1)
    is_cue = s < C
    res_ok = ok[:, sc] & is_cue[None] & (ua < pacc[sc])[None]
    t_cue = (trav[jnp.arange(C)[None], dcl] + lookT[None])[:, sc]
    T = jnp.where(res_ok, t_cue, t_search)
    return jnp.minimum(t + T, H)


def make_fn(worlds, alpha=True, impl="dense", stage=None):
    """worlds: {N: dict(U=(H+1,), S=Static, ET, EF, PA)} (closure constants; one site per process).
    alpha=False: gate never passes (T1 golden). impl="scatter": the snap-81 scatter auction/perturb/ties (comparison only).
    stage=k (compile bisection only): stop after stage k and return greedy, data-dependent on that stage's outputs."""
    AUC, PER = (auction, perturb) if impl == "dense" else (_auction_scatter, _perturb_scatter)
    import jax
    import jax.numpy as jnp

    def plan(sp, v):
        N, K = v.xy.shape[0], v.pool_xy.shape[0]
        W = worlds[N]
        U = jnp.asarray(W["U"])
        t = jnp.asarray(v.t, jnp.float32)
        g_perm, g_drop = GS.greedy_sched(sp, v, None)
        g_perm = legal_mask(v, g_perm)
        ar_ = jnp.arange(N + K, dtype=jnp.int32)

        def cut(*xs):                          # bisection: greedy, but kept data-dependent on xs
            dep = sum(jnp.sum(jnp.where(jnp.isfinite(x.astype(jnp.float32)), x.astype(jnp.float32), 0.0)) for x in xs)
            return jnp.where(dep > 1e30, ar_, g_perm).astype(jnp.int32), g_drop, jnp.bool_(False), jnp.bool_(False)
        act, P, look, trav, res, lookT, pacc = geometry(v, W)
        if stage == 1:
            return cut(P, look, trav, res, lookT, pacc)
        assign, B = AUC(v, P, look, trav, res, act, t, pacc)
        if stage == 2:
            return cut(assign, B)
        cands = [assign] + [PER(assign, B, act, P, k) for k in range(3)]
        if stage == 3:
            return cut(*cands)
        perms = [legal_mask(v, assign_to_perm(a, act, N, K)) for a in cands]
        perms = jnp.stack(perms + [g_perm, jnp.arange(N + K, dtype=jnp.int32)])            # greedy = index 4
        if stage == 4:
            return cut(perms)
        key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(SEED), jnp.asarray(v.t, jnp.int32)),
                                 view_hash(v))
        ka, kb = jax.random.split(key)
        J1 = evaluate(v, perms, U, act, P, look, trav, res, ka, t, M1, lookT, pacc).mean(1)
        if stage == 5:
            return cut(J1)
        if impl == "dense":
            J1g = J1[4]
            J1 = jnp.where(jnp.abs(J1 - J1g) < TIE, J1g + TIE, J1)
            J1 = jnp.where(jnp.arange(J1.shape[0]) == 4, J1g, J1)                           # ties prefer greedy
            best = jnp.argmin(J1)
            p2 = jnp.stack([perms[4], _sel(perms, best)])
        else:
            J1 = jnp.where(jnp.abs(J1 - J1[4]) < TIE, J1[4] + TIE, J1).at[4].set(J1[4])
            best = jnp.argmin(J1)
            p2 = perms[jnp.array([4, 0])].at[1].set(perms[best])
        J2 = evaluate(v, p2, U, act, P, look, trav, res, kb, t, M2,
                      lookT, pacc)
        if stage == 6:
            return cut(J2)
        adv = J2[0] - J2[1]
        lcb = adv.mean() - Z_D * adv.std() / math.sqrt(M2)
        hold_low = v.hold & ((v.energy - trav[jnp.arange(N), jnp.arange(N)] - look[:N]
                              - jnp.linalg.norm(v.cue_xy - v.base_xy, axis=1) / v.v_cruise - v.rtb_margin) < sp.th_E + 1)
        newc = v.hold & (v.cue_fix_t >= t - 1)
        trig = (act.any() & (newc.any() | hold_low.any() | v.pool_active.any()
                             | jnp.any(g_perm != jnp.arange(N + K))))
        use = trig & (best != 4) & (lcb > 0) & alpha
        perm = jnp.where(use, _sel(perms, best), g_perm)
        return perm.astype(jnp.int32), g_drop, trig, use

    def fn(sp, v, priv):                       # priv is never read
        p, d, _, _ = plan(sp, v)
        return p, d

    fn.plan = plan
    return fn


# ------------------------------------------------------------------------------------------------ diagnostics runner
@functools.lru_cache(maxsize=None)
def count_runner(N, branching, batched, opt=True):
    """Copy of the frozen gsched.make_runner body with the `opt` plan called directly (not via dispatch) to count
    triggers / gate passes / dispatch-masked pairs; branching=True runs the lookahead only on triggers (lax.cond).
    Used for diagnostics and the deployed (unbatched) timing only; scored rollouts use the frozen runner."""
    import jax
    import jax.numpy as jnp
    from optsearch.f1 import env as E
    from optsearch.f1.rollout import _summary
    from optsearch.f0.policies import init_pstate
    K = GS.n_pool(N)
    fn = _FN[0]

    def episode(S, key, flags, prm):
        st = E.reset(key, S, N, flags)
        ps = (init_pstate(N), G0.init_cistate(N))
        pool = GS.pool_init(st, ps, K)
        pp, ci, sp = prm

        def body(carry, _):
            st, ps, pool, cnt = carry
            obs = E.observe(S, E.public_view(st))
            v = GS.make_view(S, obs, pool, pp)
            if not opt:
                g_perm, drop = GS.greedy_sched(sp, v, None)
                perm, trig, use = legal_mask(v, g_perm), jnp.bool_(False), jnp.bool_(False)
            elif branching:
                g_perm, g_drop = GS.greedy_sched(sp, v, None)
                g_perm = legal_mask(v, g_perm)
                act = jnp.concatenate([v.hold, v.pool_active])
                trig0 = act.any()
                perm, drop, trig, use = jax.lax.cond(trig0, lambda: fn.plan(sp, v),
                                                     lambda: (g_perm, g_drop, jnp.bool_(False), jnp.bool_(False)))
            else:
                perm, drop, trig, use = fn.plan(sp, v)
            raw = perm
            ar = jnp.arange(N + K)
            perm = legal_mask(v, perm)
            masked = jnp.sum(perm != raw)
            drop = drop & v.hold & v.conn_base
            cnt = cnt + jnp.array([trig, use, masked, jnp.sum(perm != ar)]).astype(jnp.int32)
            st, ps, pool = GS.apply_perm(st, ps, pool, perm, drop)
            obs = E.observe(S, E.public_view(st))
            out, ps = G0.ci_policy((pp, ci), S, obs, ps, st.c.true & st.c.active)
            st, info = E.step(S, st, E.Act(*out))
            return (st, ps, pool, cnt), info["reward"]

        (st, ps, pool, cnt), rew = jax.lax.scan(body, (st, ps, pool, jnp.zeros(4, jnp.int32)), None, length=H)
        out = _summary(st)
        out.update(n_trig=cnt[0], n_use=cnt[1], n_masked=cnt[2], n_moved_rows=cnt[3])
        return out

    f = jax.vmap(episode, in_axes=(None, 0, 0, 0)) if batched else episode
    return jax.jit(f)


_FN = [None]



# --- D: dense reductions == snap-81 scatter versions, bitwise (coordinator 12-05; before test-3 scores) ---
def _beq(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


def synth_views(N, n, seed):
    import jax.numpy as jnp
    K = GS.n_pool(N)
    rng = np.random.default_rng(seed)
    vs = []
    for i in range(n):
        vs.append(GS.SchedView(t=float(rng.integers(0, 400)), xy=jnp.asarray(rng.random((N, 2)) * 5, jnp.float32),
                               energy=jnp.asarray(rng.random(N) * 40, jnp.float32),
                               hear=jnp.asarray(rng.random((N, N)) < 0.7), conn_base=jnp.asarray(rng.random(N) < 0.8),
                               relay=jnp.asarray(rng.random(N) < 0.1), hold=jnp.asarray(rng.random(N) < 0.3),
                               cue_xy=jnp.asarray(rng.random((N, 2)) * 5, jnp.float32),
                               cue_llr=jnp.asarray(rng.normal(0, 2, N), jnp.float32),
                               cue_nconf=jnp.zeros(N), cue_fix_t=jnp.asarray(rng.integers(0, 400, N), jnp.float32),
                               pool_active=jnp.asarray(rng.random(K) < 0.3),
                               pool_xy=jnp.asarray(rng.random((K, 2)) * 5, jnp.float32),
                               pool_llr=jnp.asarray(rng.normal(0, 2, K), jnp.float32), pool_fix_t=jnp.zeros(K),
                               base_xy=jnp.zeros(2), v_cruise=0.9, rtb_margin=2.0))
    return vs


def scatter_compare(worlds, gsm, w=None, S=None, cfgs=None, keys=None):
    """Bitwise dense vs scatter (same process, same shapes): unit (auction assign/B, 3 perturbations, full plan output)
    on synthetic views, and with cfgs={N: (o_cfg, nk)} the full opt rollouts (tau) on the test keys."""
    import jax
    import jax.numpy as jnp
    out = dict(xla_flags=os.environ.get("XLA_FLAGS", ""))
    sp = GS.sched_from(dict(gsm, mode=OPT_MODE))
    fd, fs = make_fn(worlds), make_fn(worlds, impl="scatter")
    for N in sorted(worlds):
        W = worlds[N]

        def unit(AUC, PER):
            def f(v):
                t = jnp.asarray(v.t, jnp.float32)
                act, P, look, trav, res, lookT, pacc = geometry(v, W)
                a_, B = AUC(v, P, look, trav, res, act, t, pacc)
                return (a_, B) + tuple(PER(a_, B, act, P, k) for k in range(3))
            return jax.jit(f)
        ud, us = unit(auction, perturb), unit(_auction_scatter, _perturb_scatter)
        pd, ps = jax.jit(fd.plan), jax.jit(fs.plan)
        mis = dict(auction_assign=0, auction_B=0, perturb=0, plan=0)
        n_use = 0
        vs = synth_views(N, 64 if N == 16 else 32, 7)
        for v in vs:
            A, Bs = ud(v), us(v)
            mis["auction_assign"] += not _beq(A[0], Bs[0])
            mis["auction_B"] += not _beq(A[1], Bs[1])
            mis["perturb"] += sum(not _beq(A[i], Bs[i]) for i in (2, 3, 4))
            od, os_ = pd(sp, v), ps(sp, v)
            mis["plan"] += not all(_beq(x, y) for x, y in zip(od, os_))
            n_use += int(od[3])
        r = dict(n_views=len(vs), mismatches=mis, gate_passes=n_use, unit_bitwise=all(x == 0 for x in mis.values()))
        if cfgs and N in cfgs:
            o_cfg, nk = cfgs[N]
            taus = {}
            for name, f in (("dense", fd), ("scatter", fs)):
                _rereg(OPT_MODE, f)
                GS.make_runner.cache_clear()
                try:
                    taus[name] = np.asarray(GS.rollouts(S, w, N, [o_cfg], keys[:nk])[0])[0]  # (nk, ...) tau
                except Exception as e:                              # noqa: BLE001
                    r[f"rollout_{name}_error"] = repr(e)[:300]
                    taus[name] = np.full((1,), np.nan)
            r.update(rollout_n_ep=int(nk), rollout_bitwise=_beq(taus["dense"], taus["scatter"]),
                     rollout_n_ep_diff=int((taus["dense"] != taus["scatter"]).reshape(taus["dense"].shape[0], -1)
                                           .any(1).sum()) if taus["dense"].shape == taus["scatter"].shape else -1)
            r["_tau_dense"] = taus["dense"]
        out[f"N{N}"] = r
    return out


def _test_setup():
    """cmd_test's site / keys / world / configs (shared with cmd_scatcmp so both run the same shapes)."""
    import jax
    site = "E2b_olympic"
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(GS.ROOTS["test"][0]), 128))
    w, S = HF.world(site)
    ci3 = G0.ci_from("ci3", dict(c=1.0, C_L=50.0))
    gsm = dict(th_E=8.0, recv=0, th_T=2.0, pre=0, park=(0.15, 0.5), th_p=0.0)
    return site, keys, w, S, ci3, gsm


def cmd_scatcmp(a):
    """Subprocess (XLA default flags, i.e. without deterministic ops): dense vs scatter unit + rollouts."""
    site, keys, w, S, ci3, gsm = _test_setup()
    ET, EF, PA = look_tables(ci3.tab)
    worlds, cfgs = {}, {}
    for N in (16, 64):
        m0, pp0, fl0 = HF.pool(w, N, 1234, m1=False)[0]
        worlds[N] = dict(U=speed_curve(w, N, int(np.asarray(fl0.spd))), S=S, ET=ET, EF=EF, PA=PA)
        cfgs[N] = ((m0, (pp0, ci3, GS.sched_from(dict(gsm, mode=OPT_MODE))), fl0), 128 if N == 16 else 32)
    r = scatter_compare(worlds, gsm, w, S, cfgs, keys)
    for N in (16, 64):
        r[f"N{N}"].pop("_tau_dense", None)
    json.dump(r, open(os.path.join(a.out, "gsopt_scatcmp_nondet.json"), "w"), indent=1, default=float)


def _rereg(mode_id, fn):
    """Replace an already registered plug-in (test diagnostics only: D and the compile bisection). The frozen
    GS.register refuses a mode already in the registry; the registry dict itself is what dispatch reads at trace time."""
    assert mode_id >= 3
    GS._REG[mode_id] = fn


def bisect_compile(worlds, S, w, N, o_cfg, keys, out):
    """Only when the opt rollout fails to compile: compile the runner with plan cut after each stage (1 geometry,
    2 auction, 3 perturb, 4 assign_to_perm+legal, 5 evaluate J1, 6 evaluate J2) and record which stage first fails."""
    res = {}
    for st in (1, 2, 3, 4, 5, 6):
        _rereg(OPT_MODE, make_fn(worlds, stage=st))
        GS.make_runner.cache_clear()
        try:
            GS.rollouts(S, w, N, [o_cfg], keys[:2])
            res[st] = "ok"
        except Exception as e:                                      # noqa: BLE001
            res[st] = repr(e)[:300]
    json.dump(res, open(os.path.join(out, f"gsopt_bisect_N{N}.json"), "w"), indent=1)
    print("BISECT", N, json.dumps(res), flush=True)
    return res


def cmd_test(a):
    import jax
    import jax.numpy as jnp
    from optsearch.f1.rollout import stack
    from .c3a_screen import progress
    os.makedirs(a.out, exist_ok=True)
    rep = {}
    site, keys, w, S, ci3, gsm = _test_setup()
    res_N = {}
    for N in (16, 64):
        base = HF.pool(w, N, 1234, m1=False)
        m0, pp0, fl0 = base[0]
        spd = int(np.asarray(fl0.spd))
        g_cfg = (m0, (pp0, ci3, GS.sched_from(dict(gsm, mode=1))), fl0)
        o_cfg = (m0, (pp0, ci3, GS.sched_from(dict(gsm, mode=OPT_MODE))), fl0)
        z_cfg = (m0, (pp0, ci3, GS.sched_from(dict(gsm, mode=OPT_MODE + 1))), fl0)
        nk = 128 if N == 16 else 32
        # (1) greedy timing BEFORE registering (the frozen runner traces every registered fn)
        GS.make_runner.cache_clear()
        GS.rollouts(S, w, N, [g_cfg], keys[:nk])                                         # compile (same shapes)
        t_ = time.time(); tg, dg = GS.rollouts(S, w, N, [g_cfg], keys[:nk]); ms_g = 1000 * (time.time() - t_) / nk
        U = speed_curve(w, N, spd)
        res_N[N] = dict(U=U, ms_g=ms_g, tg=tg, cfgs=(g_cfg, o_cfg, z_cfg), nk=nk)
    ET, EF, PA = look_tables(ci3.tab)
    worlds = {N: dict(U=res_N[N]["U"], S=S, ET=ET, EF=EF, PA=PA) for N in res_N}
    rep["look_model"] = dict(E_looks_real_at_llr0=[float(ET[vb, int(round(-G0.LG0 / G0.LGD))]) for vb in (5, 10, 15, 20)],
                             E_looks_false_at_llr0=[float(EF[vb, int(round(-G0.LG0 / G0.LGD))]) for vb in (5, 10, 15, 20)],
                             P_accept_real_at_llr0=[float(PA[vb, int(round(-G0.LG0 / G0.LGD))]) for vb in (5, 10, 15, 20)],
                             vfix_bins=[0.25, 0.5, 0.75, 1.0])
    fn = make_fn(worlds)
    _FN[0] = fn
    GS.register(OPT_MODE, fn)                     # ONLY opt registered while timing (dispatch traces every fn)
    progress(1, 5, "registered")
    for N in (16, 64):
        r = res_N[N]
        g_cfg, o_cfg, z_cfg = r["cfgs"]
        nk = r["nk"]
        GS.make_runner.cache_clear()
        try:
            GS.rollouts(S, w, N, [o_cfg], keys[:nk])                                     # compile (same shapes)
        except Exception:
            bisect_compile(worlds, S, w, N, o_cfg, keys, a.out)
            raise
        t_ = time.time(); to, do = GS.rollouts(S, w, N, [o_cfg], keys[:nk]); ms_o = 1000 * (time.time() - t_) / nk
        r.update(to=to, ms_o=ms_o)
    GS.register(OPT_MODE + 1, make_fn(worlds, alpha=False))                            # T1: gate never passes
    for N in (16, 64):
        r = res_N[N]
        g_cfg, o_cfg, z_cfg = r["cfgs"]
        nk, to, ms_o = r["nk"], r["to"], r["ms_o"]
        GS.make_runner.cache_clear()
        tz, dz = GS.rollouts(S, w, N, [z_cfg], keys[:nk])
        # greedy with opt registered (dispatch computes every fn): same tau as without (selection by mode)
        tg2, _ = GS.rollouts(S, w, N, [g_cfg], keys[:nk])
        # diagnostics (copy runner): triggers, gate passes, masked pairs
        fb = count_runner(N, False, True)
        pr = stack([o_cfg[1]] * nk); fl = stack([o_cfg[2]] * nk)
        oc = fb(S, keys[:nk], fl, pr)
        ntrig, nuse, nmask = (float(np.mean(np.asarray(oc[k]))) for k in ("n_trig", "n_use", "n_masked"))
        rep_tau_copy = bool(np.array_equal(np.asarray(oc["tau"]), to[0]))
        # deployed base cost: one unbatched episode with a branching cond (lookahead only on triggers) vs greedy
        fu = count_runner(N, True, False)
        one = lambda cfg, k: fu(S, jnp.asarray(keys[k]), cfg[2], cfg[1])
        jax.block_until_ready(one(o_cfg, 0)["tau"])
        t_ = time.time()
        for k in range(1, 5):
            ou = one(o_cfg, k)
        jax.block_until_ready(ou["tau"]); ms_unb = 1000 * (time.time() - t_) / 4
        fg = count_runner(N, True, False, opt=False)
        jax.block_until_ready(fg(S, jnp.asarray(keys[0]), g_cfg[2], g_cfg[1])["tau"])
        t_ = time.time()
        for k in range(1, 5):
            og = fg(S, jnp.asarray(keys[k]), g_cfg[2], g_cfg[1])
        jax.block_until_ready(og["tau"]); ms_unb_g = 1000 * (time.time() - t_) / 4
        rep[f"N{N}"] = dict(
            ms_ep_ci3g=r["ms_g"], ms_ep_opt=ms_o, X=ms_o / r["ms_g"], n_ep=nk,
            trig_per_ep=ntrig, use_per_ep=nuse, masked_pairs_per_ep=nmask,
            ms_per_decision=(ms_o - r["ms_g"]) / max(ntrig, 1e-9),
            ms_ep_unbatched_branching_opt=ms_unb, ms_ep_unbatched_ci3g=ms_unb_g,
            ms_per_decision_unbatched=(ms_unb - ms_unb_g) / max(float(ou["n_trig"]), 1e-9),
            trig_unbatched=float(ou["n_trig"]),
            J_ci3g=float(HF.J_of(r["tg"]).mean()), J_opt=float(HF.J_of(to).mean()),
            T1_golden_alpha0=bool(np.array_equal(tz, r["tg"])),
            greedy_unchanged_by_registration=bool(np.array_equal(tg2, r["tg"])),
            copy_runner_matches_frozen=rep_tau_copy,
            T6_legal=bool(nmask == 0.0))
        progress(2 + (N == 64), 5, f"N{N}")
    # T2: no privilege / no episode key. fn has no key argument; outputs must not change with priv; same view -> same
    # output under different batch positions / call sites.
    N = 16; K = GS.n_pool(N)
    rng = np.random.default_rng(0)
    vs = []
    for i in range(64):
        hold = rng.random(N) < 0.3
        vs.append(GS.SchedView(t=float(rng.integers(0, 400)), xy=jnp.asarray(rng.random((N, 2)) * 5, jnp.float32),
                               energy=jnp.asarray(rng.random(N) * 40, jnp.float32),
                               hear=jnp.asarray(rng.random((N, N)) < 0.7), conn_base=jnp.asarray(rng.random(N) < 0.8),
                               relay=jnp.asarray(rng.random(N) < 0.1), hold=jnp.asarray(hold),
                               cue_xy=jnp.asarray(rng.random((N, 2)) * 5, jnp.float32),
                               cue_llr=jnp.asarray(rng.normal(0, 2, N), jnp.float32),
                               cue_nconf=jnp.zeros(N), cue_fix_t=jnp.asarray(rng.integers(0, 400, N), jnp.float32),
                               pool_active=jnp.asarray(rng.random(K) < 0.3),
                               pool_xy=jnp.asarray(rng.random((K, 2)) * 5, jnp.float32),
                               pool_llr=jnp.asarray(rng.normal(0, 2, K), jnp.float32), pool_fix_t=jnp.zeros(K),
                               base_xy=jnp.zeros(2), v_cruise=0.9, rtb_margin=2.0))
    sp = GS.sched_from(dict(gsm, mode=OPT_MODE))
    jf = jax.jit(fn)
    same_priv = same_call = True
    moved = used = 0
    for v in vs:
        p1 = dict(hold=jnp.asarray(rng.random(N) < 0.5), pool=jnp.asarray(rng.random(K) < 0.5))
        p2 = dict(hold=~p1["hold"], pool=~p1["pool"])
        a1, b1 = jf(sp, v, p1)
        a2, b2 = jf(sp, v, p2)
        a3, b3 = jax.jit(lambda s_, v_: fn(s_, v_, None))(sp, v)
        same_priv &= bool(jnp.array_equal(a1, a2) & jnp.array_equal(b1, b2))
        same_call &= bool(jnp.array_equal(a1, a3))
        _, _, tr, us = jax.jit(fn.plan)(sp, v)
        used += int(us)
        legal = legal_mask(v, a1)
        moved += int(jnp.sum(legal != a1))
    import inspect
    src = inspect.getsource(make_fn)
    rep["T2_priv_invariant"] = same_priv
    rep["T2_no_episode_key"] = same_call and ("priv[" not in src) and ("key" not in str(inspect.signature(fn)))
    rep["T6_synthetic_masked_pairs"] = moved
    rep["synthetic_gate_passes"] = used
    json.dump(rep, open(os.path.join(a.out, "gsopt_test.partial.json"), "w"), indent=1, default=float)   # T1/T6/cost kept
    # D: dense == scatter bitwise. (i) in this process (deterministic ops; the scatter rollout may fail to compile,
    # which is why the dense form exists), incl. dense rollout == the timing run (same job, same shape); (ii) a
    # subprocess with XLA default flags (scatter compiles there).
    progress(4, 5, "dense vs scatter")
    cfgs = {N: (res_N[N]["cfgs"][1], res_N[N]["nk"]) for N in res_N}
    try:
        dd = scatter_compare(worlds, gsm, w, S, cfgs, keys)
        for N in (16, 64):
            td = dd[f"N{N}"].pop("_tau_dense", None)
            if td is not None:
                dd[f"N{N}"]["dense_rollout_equals_timing_run"] = _beq(td, np.asarray(res_N[N]["to"])[0])
    except Exception as e:                                          # noqa: BLE001
        dd = dict(error=repr(e)[:600])
    finally:
        _rereg(OPT_MODE, fn)
        GS.make_runner.cache_clear()
    rep["D_dense_vs_scatter_det"] = dd
    import subprocess, sys
    env = dict(os.environ)
    env["XLA_FLAGS"] = " ".join(f for f in env.get("XLA_FLAGS", "").split() if f != "--xla_gpu_deterministic_ops=true")
    env.pop("CRANE_RUN_DIR", None)
    try:
        cp = subprocess.run([sys.executable, "-m", "optsearch.campaign.run", "optsearch.learn.gsched_opt", "scatcmp",
                             a.out], env=env, timeout=2400, capture_output=True, text=True)
        rep["D_dense_vs_scatter_nondet"] = json.load(open(os.path.join(a.out, "gsopt_scatcmp_nondet.json")))
    except Exception as e:                                          # noqa: BLE001
        rep["D_dense_vs_scatter_nondet"] = dict(error=repr(e)[:300], stderr=(locals().get("cp").stderr[-600:]
                                                if locals().get("cp") is not None else ""))
    _dd, _dn = rep["D_dense_vs_scatter_det"], rep["D_dense_vs_scatter_nondet"]
    rep["D_pass"] = bool(all(_dn.get(f"N{n}", {}).get(k) for n in (16, 64) for k in ("unit_bitwise", "rollout_bitwise"))
                         and all(_dd.get(f"N{n}", {}).get("unit_bitwise") for n in (16, 64)))
    rep["T3_decoy"] = "greedy plan is candidate 4; a candidate equal to greedy has advantage 0 per particle (CRN) so " \
                      "LCB = 0 and never passes; ties prefer greedy"
    rep["pass"] = bool(rep["T2_priv_invariant"] and rep["T2_no_episode_key"] and moved == 0 and
                       all(rep[f"N{n}"][k] for n in (16, 64) for k in ("T1_golden_alpha0", "T6_legal",
                                                                       "greedy_unchanged_by_registration")))
    json.dump(rep, open(os.path.join(a.out, "gsopt_test.metrics.json"), "w"), indent=1, default=float)
    progress(5, 5, "done")
    print(json.dumps(rep, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "scatcmp"])
    ap.add_argument("out")
    a = ap.parse_args()
    {"test": cmd_test, "scatcmp": cmd_scatcmp}[a.cmd](a)


if __name__ == "__main__":
    main()
