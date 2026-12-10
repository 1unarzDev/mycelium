"""Shared policy helpers: energy-to-return, path generators. Policies may only read world.know[...] (what a node
knows), drone *believed* positions, energies (own telemetry) and static site layers; never truth."""
import math

import numpy as np

from optsearch.world import flight as F, site as S
from optsearch.sim import engine as E


def team_radio_name(world, i=None):
    """radio key of drone i (DroneSpec.radio), or of the team (its most common radio; teams are single-radio)."""
    if i is not None and i < len(world.team):
        return world.team[i].radio
    rs = [sp.radio for sp in world.team]
    return max(sorted(set(rs)), key=rs.count) if rs else "halow"


def team_radio(world, i=None):
    """the world/radio.Radio of drone i or of the team (team_radio_name): every planner link prediction uses it (W23 F2:
    several defaulted to HaLow whatever the team flew)."""
    from optsearch.world import radio as R
    return R.RADIOS[team_radio_name(world, i)]


def _af(world, x):
    """airframe of drone x (index or Drone); worlds without class accessors: the default airframe."""
    f = getattr(world, "af_of", None)
    return f(x) if f is not None else world.af


def _vsafe(world, x, det_on):
    f = getattr(world, "vsafe_of", None)
    return f(x, det_on) if f is not None else world.vsafe[det_on]


def transit_cost(world, d, new_band):
    """World.transit_cost evaluated at the drone's BELIEVED position (policy-side: no truth read). Same rule, per class:
    multirotor: horizontal flight to the nearest canopy gap (under canopy at the class's v_safe / TORTUOSITY when
    climbing out, above at 8 m/s when descending), then the vertical leg at V_CLIMB; tether: time only (+ deploy from
    the ground), height capped at the tether; fixed wing: vertical leg (+ VTOL transition and half of e_vtol_j when
    leaving / reaching the ground). d.band / d.agl are the drone's own telemetry."""
    if not hasattr(world, "dist_gap"):        # duck-typed shim (rollout.ret_need: hypothetical drone, x = believed)
        return world.transit_cost(d, new_band)
    bx, by = d.believed
    r, c = S.Site.xy_cell(bx, by)
    r, c = min(max(r, 0), S.N - 1), min(max(c, 0), S.N - 1)
    af = _af(world, d)
    h = world.agl_for(new_band, bx, by)
    if af.tether is not None and new_band == "above":
        h = min(h, af.tether.h_max_m)
    dh = abs(h - d.agl)
    t_v = dh / E.V_CLIMB
    if af.tether is not None:
        return t_v + (af.tether.setup_s if d.band == "ground" else 0.0), 0.0
    if af.fw is not None:
        if (d.band == "ground") != (new_band == "ground"):
            return t_v + af.fw.t_transition_s, 0.5 * af.fw.e_vtol_j
        return t_v, 0.0
    e = F.climb_j(dh if new_band != "under" else 0.0, af) + float(F.power_w(0.0, af)) * t_v
    if d.band in ("under", "above") and new_band in ("under", "above"):
        dg = float(world.dist_gap[r, c])
        v_h = float(_vsafe(world, d, 0.0)[r, c]) / E.TORTUOSITY if d.band == "under" else 8.0
        t_h = dg / max(v_h, 0.3)
        return t_v + t_h, e + float(F.power_w(v_h, af)) * t_h
    return t_v, e


def return_energy(world, i, v=8.0, margin=1.3):
    """energy (J) of the standard return: climb out (if under canopy), fly home above the canopy at v, land; with a
    margin and 30 s of holding reserve (hover; a fixed wing loiters). Uses the believed position plus 3 drift sd.
    Per class: a fixed wing flies home at airspeed v clamped to [v_min, v_max] (cruise if v < v_min) and pays the
    landing half of e_vtol_j; a tether never returns (0)."""
    d = world.drones[i]
    af = _af(world, i)
    if af.tether is not None:
        return 0.0
    bx, by = d.believed
    dist = math.hypot(bx, by) + 3 * d.drift_sd
    wind = world.cond.wind_band("above")                       # observed at the base; plan for a headwind home
    if af.fw is not None:
        fw = af.fw
        va = min(v if v >= fw.v_min else fw.v_cruise, fw.v_max)
        g = max(va - wind, 0.5)
        e = dist / g * float(F.power_w(va, af)) + 0.5 * fw.e_vtol_j
        return margin * e + F.hover_w(af, wind) * 30.0
    g = max(min(v, af.v_max - wind), 0.5)                     # airspeed capped: a headwind costs ground speed
    p = float(F.power_w(g + wind, af))
    if af.p_above_mult != 1.0:
        p *= af.p_above_mult
    e = dist / g * p
    if d.band == "under":
        e += transit_cost(world, d, "above")[1]
    return margin * e + float(F.power_w(wind, af)) * 30.0


def boustrophedon(x0, y0, x1, y1, spacing, vertical=False):
    wps = []
    if not vertical:
        ys = np.arange(y0 + spacing / 2, y1, spacing)
        for k, y in enumerate(ys):
            wps += [(x0, y), (x1, y)] if k % 2 == 0 else [(x1, y), (x0, y)]
    else:
        xs = np.arange(x0 + spacing / 2, x1, spacing)
        for k, x in enumerate(xs):
            wps += [(x, y0), (x, y1)] if k % 2 == 0 else [(x, y1), (x, y0)]
    return [(float(a), float(b)) for a, b in wps]


def sectors(n, half, cx=0.0, cy=0.0):
    """n equal-area tiles covering the square [cx - half, cx + half] x [cy - half, cy + half] (the mow area around the
    IPP): round(sqrt(n)) rows, tiles spread over the rows as evenly as possible, each row's height proportional to its
    tile count. (The old grid of ceil(sqrt(n))^2 tiles cut to n left a quarter of the square unassigned for n = 3.)
    For n = 1, 2, 4, 6, 9, 16 this is the old grid."""
    if n <= 0:
        return []
    gy = max(1, int(round(math.sqrt(n))))
    per = [n // gy + (1 if r < n % gy else 0) for r in range(gy)]
    out, y = [], cy - half
    for k in per:
        h = 2 * half * k / n
        xs = np.linspace(cx - half, cx + half, k + 1)
        for j in range(k):
            out.append((float(xs[j]), float(y), float(xs[j + 1]), float(y + h)))
        y += h
    return out
