"""Rule ladder rungs (D0111/D0112): configurations of the shared rule family that add one component at a time.

  R0o  the tuned IAMSAR pattern (f0/sweep.py, cell's selected grid point) with the ladder's floor delivery
  R1   fleet greedy search (policies.baseline_policy search block: sequential assignment, claim discount exp(-claims*rho)
       from heard / last-heard teammate targets) with the floor delivery
  R1s  variant, not a rung: greedy restricted to fixed pre-assigned sectors (the IAMSAR parallel-pattern strips,
       sweep.sectors at coverage 1), i.e. no overlap without any links
  R2   + return to report on detection
  R3   + confirm before return (= the rtr arm and its 4-point grid)
  R4   + keep cue (world flag rf[3])
  R5   + side channel (= the sbd arm, keep cue on)
  R6   + relay (chain and decoupled arms, SBD flag and keep cue on; 8 configs)
  R7   = the cell's best tuned X4 rule (unchanged H1 comparator), and its perfect-link twin, evaluated by sweep_r0

Floor delivery ("no deliberate communication actions"): no extra confirmation (m = m_max = 1: the env's single
confirming look, without which a hit carries no detection evidence and the base never dispatches; m = 0 gives
J8h = 480 everywhere) and hold-and-track on the
candidate indefinitely (deliver = 2, hold_W = 10**6); the detection reaches the base only through an opportunistic link
or the forced battery return. Rungs R1, R1s, R2 are tuned over altitude (2 configs); R3-R6 over their arm grids, on the
same tuning block as every other arm. The env is untouched; this file adds configs, a sector-masked wrapper of
baseline_policy, and its runner.
"""
from typing import NamedTuple
import numpy as np
import jax
import jax.numpy as jnp
from .policies import PolicyParams, baseline_policy, make_config, arm_grid
from .env import Flags
from . import rollout as RO

HOLD_FOREVER = 10 ** 6


class SectorParams(NamedTuple):
    base: PolicyParams
    mask: jnp.ndarray      # (N, Rp+1) float32: 1 inside the drone's sector (outside-cell column 0)


def sector_policy(prm: SectorParams, S, obs, ps):
    return baseline_policy(prm.base, S, obs._replace(belief=obs.belief * prm.mask), ps)


def run_sector_batch(S, N, keys, flags, prms, H, chunk=None):
    fn = RO.make_runner(N, H, sector_policy)
    B = keys.shape[0]
    chunk = chunk or B
    outs = []
    for s in range(0, B, chunk):
        sl = slice(s, min(B, s + chunk))
        o = fn(S, keys[sl], jax.tree.map(lambda x: x[sl], flags), jax.tree.map(lambda x: x[sl], prms))
        outs.append(jax.tree.map(np.asarray, o))
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def floor_delivery(pp):
    return pp._replace(m=np.asarray(1, np.int32), m_max=np.asarray(1, np.int32), deliver=np.asarray(2, np.int32),
                       hold_W=np.asarray(HOLD_FOREVER, np.int32))


def sector_mask(w, N):
    from . import sweep as SW
    R, Rp = w.R, w.Rp
    A = SW.cell_area_km2(w)
    eff = np.asarray(A, float)                                # equal-area strips (coverage-1 effort is prop. to area)
    order = SW.serpentine(w.reg_xy[:R])
    m = np.zeros((N, Rp + 1), np.float32)
    for i, s in enumerate(SW.sectors(order, eff, N)):
        m[i, order[s]] = 1.0
    return m


def rung_configs(w, N):
    """-> list of (rung, gi, prm, flags, world, runner) with world in {'base', 'kc'} (kc = keep cue on) and runner in
    {'rule', 'sector'}. Paired: every config is run on the cell's tuning and evaluation keys."""
    out = []
    nos = Flags(perfect=np.asarray(False), sbd=np.asarray(False))
    for a in (0, 1):
        pp, _ = make_config("rtr", dict(m=1, alt_s=a), w, N, w.mobile)
        out.append(("R1", a, floor_delivery(pp), nos, "base", "rule"))
        out.append(("R1s", a, SectorParams(floor_delivery(pp), sector_mask(w, N)), nos, "base", "sector"))
        r2 = pp._replace(m=np.asarray(1, np.int32), m_max=np.asarray(1, np.int32))      # rtr: deliver 0 = return
        out.append(("R2", a, r2, nos, "base", "rule"))
    for gi, g in enumerate(arm_grid("rtr", w.mobile)):
        pp, fl = make_config("rtr", g, w, N, w.mobile)
        out.append(("R3", gi, pp, fl, "base", "rule"))
        out.append(("R4", gi, pp, fl, "kc", "rule"))
    for gi, g in enumerate(arm_grid("sbd", w.mobile)):
        pp, fl = make_config("sbd", g, w, N, w.mobile)
        out.append(("R5", gi, pp, fl, "kc", "rule"))
    gi = 0
    for arm in ("chain", "decoupled"):
        for g in arm_grid(arm, w.mobile):
            pp, _ = make_config(arm, g, w, N, w.mobile)
            out.append(("R6", gi, pp, Flags(perfect=np.asarray(False), sbd=np.asarray(True)), "kc", "rule"))
            gi += 1
    return out
