"""R0 field-practice comparator: IAMSAR-style fixed search patterns (IAMSAR Manual Vol. II), tuned over two patterns.

Search layer, pattern 'parallel' (PS): the search area's 1 km cells are put in serpentine order (west to east,
alternating north/south within each cell column) and the order is split into N contiguous sectors of equal effort.
Pattern 'sector' (datum-centred, the multi-aircraft form of the sector / expanding-square patterns): the area is split
into N angular wedges of equal effort around the initial planning point, and each drone sweeps its wedge from the IPP
outwards, ring by 1 km ring, alternating direction across the wedge. One sector per drone in both patterns. Each drone flies its sector cell by cell and repeats it. It spends coverage * A_k / W minutes on cell k, where A_k
is the cell area and W the nominal sweep rate at the chosen altitude: coverage factor C = 1 is the IAMSAR default. The
sweep uses no belief and no teammate information.

Candidate and delivery layer: identical to the rule family (policies.baseline_policy with the 'rtr' settings: confirm m
times, then return to report). So the comparison against the tuned rules isolates the search layer.

The env is untouched. This file adds a policy, its parameter and state types, and a runner (make_runner only knows
init_pstate).
"""
import functools
from typing import NamedTuple
import numpy as np
import jax
import jax.numpy as jnp
from . import env as E
from .env import SEARCH, P
from .policies import PolicyParams, PState, init_pstate, baseline_policy, make_config
from . import rollout as RO


class SweepParams(NamedTuple):
    base: PolicyParams
    nxt: jnp.ndarray      # (Rp,) int32: next cell of the same sector (cyclic); -1 off-area
    start: jnp.ndarray    # (N,) int32: first cell of each drone's sector
    dwell: jnp.ndarray    # (Rp,) int32: on-cell minutes per pass


class SPState(NamedTuple):
    base: PState
    tgt: jnp.ndarray      # (N,) current sweep cell (-1 before launch)
    left: jnp.ndarray     # (N,) on-cell minutes left on the current cell


def init_spstate(N):
    return SPState(init_pstate(N), -jnp.ones(N, jnp.int32), jnp.zeros(N, jnp.int32))


def sweep_policy(prm: SweepParams, S, obs, ps: SPState):
    (typ, reg, alt), bps = baseline_policy(prm.base, S, obs, ps.base)
    first = ps.tgt < 0
    tgt = jnp.where(first, prm.start, ps.tgt)
    left = jnp.where(first, prm.dwell[tgt], ps.left)
    here = S.g2a_exact[E.grid_idx(obs.xy)]
    searching = typ == SEARCH
    left = left - (searching & (here == tgt) & ~obs.landed).astype(jnp.int32)   # count only time spent on the cell
    adv = left <= 0
    tgt = jnp.where(adv, prm.nxt[tgt], tgt)
    left = jnp.where(adv, prm.dwell[tgt], left)
    reg = jnp.where(searching, tgt, reg)
    return (typ, jnp.asarray(reg, jnp.int32), alt), SPState(bps, tgt, left)


# ------------------------------------------------------------------------------------------------------------------
# numpy-side configuration
def serpentine(reg_xy):
    """Order of cells: by 1 km column west to east, alternating south->north / north->south."""
    col = np.floor(reg_xy[:, 0] + E.GX0).astype(int)
    cols = np.unique(col)
    rank = {c: i for i, c in enumerate(cols)}
    key = [(rank[c], (y if rank[c] % 2 == 0 else -y)) for c, y in zip(col, reg_xy[:, 1])]
    return np.array(sorted(range(len(col)), key=lambda i: key[i]), int)


def ring_order(reg_xy, cells):
    """Cells of one wedge from the IPP outwards: by 1 km ring, alternating angular direction within each ring."""
    xy = reg_xy[cells]
    ring = np.floor(np.hypot(*xy.T)).astype(int)
    ang = np.arctan2(xy[:, 1], xy[:, 0])
    rr = {r: i for i, r in enumerate(np.unique(ring))}
    key = [(rr[r], (a if rr[r] % 2 == 0 else -a)) for r, a in zip(ring, ang)]
    return cells[np.array(sorted(range(len(cells)), key=lambda i: key[i]), int)]


def sectors(order, eff, N):
    """Split the serpentine order into N contiguous sectors of (near) equal total effort.
    Returns a list of N index arrays into `order` (a drone shares a cell sequence when N exceeds the cell count)."""
    R = len(order)
    if N >= R:                                   # more drones than cells: each drone sweeps the whole order, offset
        return [np.roll(np.arange(R), -int(i * R / N)) for i in range(N)]
    cum = np.cumsum(eff[order]) / eff.sum()
    cuts = [0] + [int(np.searchsorted(cum, (i + 1) / N - 1e-9) + 1) for i in range(N - 1)] + [R]
    for i in range(1, N):                        # every sector gets at least one cell
        cuts[i] = min(max(cuts[i], cuts[i - 1] + 1), R - (N - i))
    return [np.arange(cuts[i], cuts[i + 1]) for i in range(N)]


def cell_area_km2(w):
    from . import world as W
    z = W._load(w.site)
    return z["reg_area_m2"][w.area_grid].astype(np.float64) / 1e6


# 12-point grid (pattern x coverage factor x altitude): three times the tuning budget of each rule arm, in the
# baseline's favour
GRID = [dict(pat=p, cov=c, alt_s=a) for p in ("parallel", "sector") for c in (0.5, 1.0, 2.0) for a in (0, 1)]


def make_sweep_config(cfg, w, N, area_km2=None):
    """-> (SweepParams as numpy, Flags as numpy). Candidate layer = the 'rtr' arm at m = 3."""
    pp, fl = make_config("rtr", dict(m=3, alt_s=cfg["alt_s"]), w, N, w.mobile)
    R, Rp = w.R, w.Rp
    A = cell_area_km2(w) if area_km2 is None else np.asarray(area_km2, float)
    W_sweep = P.sweep60 if cfg["alt_s"] == 0 else P.sweep120
    d = np.maximum(1, np.ceil(cfg["cov"] * A / W_sweep)).astype(np.int32)
    dwell = np.ones(Rp, np.int32)
    dwell[:R] = d
    pat = cfg.get("pat", "parallel")
    xy = w.reg_xy[:R]
    if pat == "parallel":
        order = serpentine(xy)
    elif pat == "sector":
        order = np.argsort(np.arctan2(xy[:, 1], xy[:, 0]), kind="stable")
    else:
        raise KeyError(pat)
    nxt = -np.ones(Rp, np.int32)
    start = np.zeros(N, np.int32)
    secs = sectors(order, d.astype(float), N)
    if N >= R:
        if pat == "sector":
            order = ring_order(w.reg_xy, np.arange(R))
            secs = sectors(order, d.astype(float), N)
        nxt[order] = np.roll(order, -1)
        for i, s in enumerate(secs):
            start[i] = order[s[0]]
    else:
        for i, s in enumerate(secs):
            cells = order[s]
            if pat == "sector":
                cells = ring_order(w.reg_xy, cells)
            nxt[cells] = np.roll(cells, -1)
            start[i] = cells[0]
    return SweepParams(pp, nxt, start, dwell), fl


@functools.lru_cache(maxsize=None)
def make_sweep_runner(N, H):
    def episode(S, key, flags, prm):
        st = E.reset(key, S, N, flags)
        ps = init_spstate(N)

        def body(carry, _):
            st, ps = carry
            obs = E.observe(S, E.public_view(st))
            (typ, reg, alt), ps = sweep_policy(prm, S, obs, ps)
            st, info = E.step(S, st, E.Act(typ, reg, alt))
            return (st, ps), info["reward"]

        (st, ps), rew = jax.lax.scan(body, (st, ps), None, length=H)
        out = RO._summary(st)
        out["ret"] = rew.sum(0)
        return out

    return jax.jit(jax.vmap(episode, in_axes=(None, 0, 0, 0)))


def run_sweep_batch(S, N, keys, flags, prms, H, chunk=None):
    fn = make_sweep_runner(N, H)
    B = keys.shape[0]
    chunk = chunk or B
    outs = []
    for s in range(0, B, chunk):
        sl = slice(s, min(B, s + chunk))
        o = fn(S, keys[sl], jax.tree.map(lambda x: x[sl], flags), jax.tree.map(lambda x: x[sl], prms))
        outs.append(jax.tree.map(np.asarray, o))
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
