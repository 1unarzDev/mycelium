"""Coverage bound: an upper bound on the SAR probability of success POS(t) that any plan can reach by time t with a
team's airtime, under the same pass model the planner and the engine's POS record use (SYSTEM.md §10.2).

What is bounded
---------------
The engine's evaluation record (`World._record_pos`, blank missions) is

    POS(t) = 1 - sum_c p_c exp(M_c(t)),     M_c(t) = sum of look-log credits to cell c by time t  (<= 0),

with p = the true in-grid prior `w.prior_true` (normalised; = `w.prior` unless World(truth=...)) and the credits
written by `belief/passlog.py` for every 1 s segment a sensing drone flies in band under / above: cell c at lateral
offset o from the segment (projection inside the segment, o <= reach) gets f(o) = -sum_cam log(1 - cell-mean POD),
from `under_table` (extinction of c, table speed v' = vbin(min(plan.speed, v_safe at the segment midpoint))) or
`above_credit` (visible fraction of c, flight height of the track point abeam c, v' = vbin(min(plan.speed, v_max))),
for the current contrast classes / day-night.

The relaxation (what any realisable plan must satisfy, with travel between cells, links, exclusivity, hazard,
weather recalls, review and pack waits dropped)
-----------------------------------------------------------------------------------------------------------------
1. Credit per metre. Along a straight run, the cells a segment credits sit on the 25 m lattice. For a run in lattice
   direction (p, q) the cells' lateral offsets form a 1-D lattice of spacing h = 25 / sqrt(p^2 + q^2), each offset
   class once per 25 sqrt(p^2 + q^2) m of run, so the credit per metre is h sum_k f(phi + k h) / 625. Its supremum
   over the alignment phi is computed numerically for every direction with p^2 + q^2 <= 50 (phi grid + Lipschitz
   slack); for all finer directions (h <= 25 / sqrt 50) the Poisson-summation bound for a continuous piecewise-linear
   f, |h sum_k f(phi + k h) - int f| <= sum |slope jumps| h^2 / 12, is used. The larger of the two is W_eff (m), the
   effective credit width: credit per metre <= W_eff / 625 for a homogeneous strip.
   Heterogeneous strips (cells with different extinction / visibility / camera mix credited by the same metre): with
   per-cell normalisers W_eff(c), sum_c f_c(o_c) / W_eff(c) <= sum_c E(o_c), E = the envelope of the normalised
   profiles over the parameter range present in the world (a linearly interpolated profile is a mediant of two table
   rows, so its ratio is below the larger row's). The lattice supremum of E is the factor H >= 1 applied to every
   rate. Under the canopy the rows are the extinction rows spanning the world's forest; above, the profile is bounded
   by convexity, -log(1 - P frac) <= frac (-log(1 - P)), so per camera it is frac_cam(o, h) l_cam(c), and the envelope
   is over the cameras' mix l_rgb / l_thermal (its extremes) at each flight height.
2. Credit per second and per joule. The believed-frame path advances at most min(plan.speed, v_safe)/TORTUOSITY x
   (1 + DRIFT_FRAC TORTUOSITY) m/s under the canopy (true step plus drift increment) and at most min(plan.speed, v_max)
   above (ground speed is capped at the commanded speed). The table speed and the flown speed share plan.speed; the
   flown cell's v_safe and the midpoint cell's v_safe are taken over the neighbourhood that can credit c (11 x 11
   cells: 57.5 m reach + drift + half diagonal), so for each cell rho_T(c) = max over table-speed bins v' and bands of
   (credit per metre at v') x (largest believed speed consistent with that bin). Per joule: the same numerator over
   the smallest electrical power at any airspeed consistent with that speed in the mission's largest wind of the band
   (Zeng power; airspeed = |ground velocity - wind|). Every drone of a class (relays and anchors too) is allowed to
   search with the union of its class's cameras (heterogeneous teams: see CoverageBound); rates are the maximum over the mission's weather states (contrast
   classes / night from the ERA5 window replayed with `Conditions.advance`). Hence for any plan, per second of
   crediting flight sum_c (credit to c) / rho_T(c) <= 1 (and per joule with rho_E).
3. Logistics (`world/conditions.py` Logistics, engine `_swap_pack`). The team holds N x packs_per_drone packs, full
   at t = 0, worth at most pack_j = usable_j x max capacity factor over the mission's temperatures; K charger ports
   (None = one per airframe) restore at most K x charge_w x charge_eff J/s from t = 0. So energy flown by t is at most
   E(t) = N packs pack_j + K charge_w charge_eff t: per pack, every sortie except its last one before t is followed by a
   recharge of exactly the energy it used, completed before the pack's next launch (the engine waits for it), and the
   last sortie uses at most pack_j; temperature changes of the capacity factor do not add to this. Each sortie flies
   at most one pack. Crediting seconds per sortie <= pack_j / P_floor (P_floor = least power at any airspeed); per drone, crediting time by t is at most the airtime of
   back-to-back full sorties separated by the swap time; team airtime A(t) = min(N x that, E(t) / P_floor).
4. Unavoidable transit. A drone can credit cell c only while its believed position is within R (= the largest credit
   offset) of c, so before the first credit of a cell at distance >= r from the base it has flown >= r - R believed
   metres without crediting cells beyond r, and >= r - R - 70 m (landing tolerance 30 m + drift) after the last one if it
   lands. Only the final sortie of a drone may skip the return. With the cheapest believed metre e_min (J/m, any band,
   largest wind) or the fastest believed speed v_fast (s/m), the resource for cells at distance >= r in one sortie is
   <= max(0, U - o (out(r) + back(r))) with o the overhead per metre. Summed over sorties with total resource fixed and
   each sortie <= one pack, the maximum is reached with full sorties (the function is convex in the split), so
   C(r) = n1 max(0, U - out) + n2 max(0, U - out - back) + max(0, rem - out) with n1 = min(n, N), n2 = n - n1.
   Constraints are kept only at ring edges r_j = 100 j m (dropping constraints relaxes): sum over rings >= j of the
   resource <= C(r_j).

The bound is the value of   max sum_c p_c (1 - exp(-rho_c u_c))   s.t. the nested ring constraints   (u_c >= 0 the
resource spent on c), solved once with time (rho_T, airtime capacities) and once with energy (rho_E, energy
capacities); both are relaxations of the same plan set, so their minimum is a valid upper bound. The problem is a
separable concave maximisation over a polymatroid (nested constraints), so water-filling with freezing (lower the
marginal-rate threshold lambda; when a ring-suffix constraint becomes tight, freeze those rings) is optimal; the
reported value is the Lagrangian dual at the multipliers it produces (lambda nondecreasing outward), which is an upper
bound whatever the numerical accuracy of the primal (primal and dual are both returned; they agree to ~1e-9).

Scope of validity (stated, and measured by `resource_used` and the tests): item 1 is per metre of *straight* run. The look log
credits each 1 s segment separately, so a cell on the inner side of a turn can be credited by both segments and an
orbit's centre is credited once per chord although a forward camera never sees it; tiny back-and-forth moves are
credited as independent passes. Paths made of long straight runs (every policy in plan/) are inside the bound; plans
that exploit turn over-credit are not, and that is a look-log/truth mismatch to fix in passlog, not a property of the
search. `resource_used(w)` expresses a finished mission's credit in the bound's resource (tests/test_coverage_bound.py
checks straight runs, the rule's boustrophedon blocks and every speed bin against the rates).
"""
import copy
import math
from functools import lru_cache

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from optsearch.belief import passlog as PL
from optsearch.plan import model as M
from optsearch.sim import engine as E
from optsearch.world import detect as D, flight as F, site as S

RES = S.RES
RING_M = 100.0
_KEY = 1.0e4                        # ring separation in the sorted key (-log q spans < 1e4)
DIR_P2Q2 = 50                       # directions with p^2 + q^2 <= this get the exact alignment supremum
H_FINE = RES / math.sqrt(DIR_P2Q2)  # largest lattice spacing among the remaining directions
PHI_STEP = 0.02                     # alignment grid (m); Lipschitz slack added
O_STEP = 0.05                       # offset grid for profiles (m)
LAND_TOL = 30.0 + 40.0              # landing radius + drift margin on the believed return path (m)
NBR_UNDER = 11                      # cells: neighbourhood whose v_safe can apply to a credit of c (radius 125 m)
NBR_ABOVE = 7                       # cells: track points abeam c (radius 75 m >= reach)


def _dirs():
    out = []
    for p in range(0, 8):
        for q in range(0, p + 1):
            if (p, q) != (0, 0) and math.gcd(p, q) == 1 and p * p + q * q <= DIR_P2Q2:
                out.append(RES / math.sqrt(p * p + q * q))
    return sorted(set(round(h, 9) for h in out), reverse=True)


DIRS = _dirs()


def lattice_width(o, f):
    """W_eff (m): sup over straight-run directions and alignments of h sum_k f(|phi + k h|) for a symmetric profile
    f(|o|) >= 0 sampled on the uniform grid o (from 0; f continuous, zero at the end). Credit per metre <= W_eff / RES^2."""
    o = np.asarray(o, float); f = np.maximum(np.asarray(f, float), 0.0)
    if f.max() <= 0:
        return 0.0
    if f[-1] > 0:                                   # continuous majorant: ramp to zero over one cell edge
        o = np.append(o, o[-1] + 2.5); f = np.append(f, 0.0)
    R = o[-1]
    slope = np.diff(f) / np.diff(o)
    lip = float(np.abs(slope).max())
    best = 0.0
    for h in DIRS:
        phi = np.arange(0.0, h, PHI_STEP)
        k = np.arange(-math.ceil(R / h) - 1, math.ceil(R / h) + 2)
        x = np.abs(phi[:, None] + k[None, :] * h)
        s = h * np.interp(x, o, f, right=0.0).sum(1)
        nk = int((x[0] <= R).sum()) + 1
        best = max(best, float(s.max()) + h * nk * lip * PHI_STEP / 2)
    integ = 2 * float(np.trapezoid(f, o))
    jumps = float(np.abs(np.diff(slope)).sum()) * 2 + 2 * abs(float(slope[0]))     # two-sided, kink at 0
    return max(best, integ + jumps * H_FINE ** 2 / 12)


# ---------------------------------------------------------------------------------------------------------------------
def weather_states(w):
    """distinct (b0 under, b0 above, night) over the mission horizon, the max pack capacity factor, the largest wind
    per band (m/s), from a copy of the mission's conditions advanced like the engine does."""
    c = copy.deepcopy(w.cond)
    states, cap, wu, wa = set(), 0.0, 0.0, 0.0
    for t in range(0, int(w.t_max) + E.WEATHER_DT, E.WEATHER_DT):
        if c.series:
            c.advance(float(t))
        states.add((c.b0("under"), c.b0("above"), bool(c.night)))
        cap = max(cap, c.cap_factor)
        wu = max(wu, c.wind_band("under")); wa = max(wa, c.wind_band("above"))
        if not c.series:
            break
    return sorted(states), cap, wu, wa


_AG = np.arange(0.0, 40.0, 0.01)


@lru_cache(maxsize=8)
def _pmin_table(af):
    return np.minimum.accumulate(F.power_w(_AG, af))


def _p_lo(a_hi, a_lo, af):
    """lower bound on the electrical power over airspeeds in [a_lo, a_hi]: least power at any airspeed <= a_hi
    (vectorised over a_hi)."""
    return np.interp(np.maximum(np.asarray(a_hi, float), 0.0) + 0.01, _AG, _pmin_table(af))


@lru_cache(maxsize=None)
def _under_rows(cams, b0u, vb, key):
    """per extinction row: summed-camera profile f(o) on the fine offset grid (credit per pass at offset o) and its
    W_eff."""
    oc = PL.OC
    T = sum(PL.under_table(cam, 0.0 if _is_rgb(cam) else b0u, vb) for cam in cams)     # (EXTS, OC), <= 0
    o = np.arange(0.0, oc[-1] + 1e-9, O_STEP)
    rows = np.array([np.interp(o, oc, -row) for row in T])
    return o, rows, np.array([lattice_width(o, r) for r in rows])


@lru_cache(maxsize=None)
def _under_H(cams, b0u, vb, key, e_lo, e_hi):
    """H under the canopy: lattice sup of the envelope of normalised extinction-row profiles e_lo..e_hi."""
    o, rows, W = _under_rows(cams, b0u, vb, key)
    sel = slice(e_lo, e_hi + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        env = np.max(np.where(W[sel, None] > 0, rows[sel] / np.where(W[sel, None] > 0, W[sel, None], 1.0), 0.0), axis=0)
    return max(lattice_width(o, env), 1.0)


@lru_cache(maxsize=None)
def _frac_width(wfoot):
    """W_eff of the above-canopy footprint fraction profile (cell-mean share inside a footprint of width wfoot)."""
    o = np.arange(0.0, wfoot / 2 + RES / 2 + 2.5, O_STEP)
    fr = np.clip(np.minimum(o + RES / 2, wfoot / 2) - np.maximum(o - RES / 2, -wfoot / 2), 0, None) / RES
    return lattice_width(o, fr), o, fr


def _fw(h, cam):
    """W_eff of the footprint profile at height h, on a 0.25 m width grid (slack for the grid: 2 x step)."""
    wf = float(M.footprint_w(h, cam))
    g = round(wf * 4) / 4
    return _frac_width(g)[0] + 0.5


def _is_rgb(cam):
    """visible-band camera (unusable at night): 'rgb' or a tier key of that modality (detect.mod_of)."""
    f = getattr(D, "mod_of", None)
    return (f(cam) if callable(f) else cam) == "rgb"


def _drone_af(w, i):
    f = getattr(w, "af_of", None)
    return f(i) if callable(f) else w.af


def _drone_cams(w, i):
    f = getattr(w, "cams_of", None)
    return tuple(f(i)) if callable(f) else tuple(w.team[i].cams)


def _drone_vsafe(w, i):
    f = getattr(w, "vsafe_of", None)
    return np.asarray(f(i, 1.0) if callable(f) else w.vsafe[1.0], float)


def _is_tether(w, i, af):
    f = getattr(w, "is_tether", None)
    return bool(f(i)) if callable(f) else getattr(af, "tether", None) is not None


def _bands(w, i, af):
    """altitude bands the drone may search in (engine bands_of: fixed wing above only); default both."""
    f = getattr(w, "bands_of", None)
    b = f(i) if callable(f) else getattr(af, "bands", None)
    return tuple(b) if b else ("under", "above")


def _vmax(w, i, af):
    """largest commanded airspeed of drone i (fixed wing: its own range)."""
    f = getattr(w, "v_range_of", None)
    return float(f(i)[1]) if callable(f) else float(af.v_max)


def _charge_rate(w, i):
    f = getattr(w, "charge_rate_of", None)
    lg = w.cond.logistics
    return float(f(i)) if callable(f) else lg.charge_w * lg.charge_eff


def team_classes(w):
    """searching classes of the team: drones grouped by (airframe label, airframe, cameras); tethered craft (no
    search) dropped. Returns [dict(label, idx, af, cams, bands)] in team order of first appearance."""
    groups = {}
    for i, sp in enumerate(w.team):
        af = _drone_af(w, i)
        if _is_tether(w, i, af):
            continue
        k = (str(getattr(sp, "airframe", None) or "A"), af, tuple(sorted(set(_drone_cams(w, i)))))
        groups.setdefault(k, dict(label=k[0], idx=[], af=af, cams=k[2], bands=_bands(w, i, af),
                                  vmax=_vmax(w, i, af)))["idx"].append(i)
    return list(groups.values())


class CoverageBound:
    """bound on POS(t) for world w (blank or not: only the prior, site, team, conditions and logistics are used).

    rates: rho_T (credit / s) and rho_E (credit / J) per cell; pos(t) / curve(ts) the bound; info the inputs.

    Heterogeneous teams (SYSTEM §13 I4). Drones are grouped into classes k (airframe, cameras): each class gets its
    own rates rho^k (its cameras, airframe speed / power, v_safe map, allowed bands: fixed wing above only), pack energy,
    sortie time, overhead per metre; tethered craft contribute no search. Relaxation: with u_c = total resource
    (crediting seconds or J, all classes) spent on c, credit_c <= max_k rho^k_c u_c, so rho = max_k rho^k; the ring
    capacity is C(r) = min(sum_k C_k(r, a_k^max), A_total(t)) where C_k is the single-class capacity of class k (item 4)
    given the most resource the class could have alone (a_k^max: its own airtime, or the whole shared charger energy)
    and A_total the team total (time: fractional knapsack of the shared energy over classes by least power, each
    class capped by its own airtime; energy: min(E(t), sum_k N_k t p_hi_k)). C_k is nondecreasing in the class's
    resource and every plan's per-class resource is at most a_k^max, so every plan stays feasible: still an upper bound.
    A team of one class takes exactly the single-class path (identical numbers; tests/test_coverage_bound.py)."""

    def __init__(self, w, ring_m=RING_M):
        self.w = w
        lg = w.cond.logistics
        states, cap, w_u, w_a = weather_states(w)
        self.states = states
        delta = F.DRIFT_FRAC * E.TORTUOSITY
        groups = team_classes(w)
        self.cls = []
        Hu_max = Ha_max = 1.0
        for g in groups:
            af = g["af"]
            vmax = g["vmax"]
            r = self._class_rates(w, af, g["cams"], _drone_vsafe(w, g["idx"][0]), g["bands"], states, w_u, w_a, vmax,
                                  vs_bin=np.asarray(w.vsafe[1.0], float), v_cap_bin=float(w.af.v_max))
            amax = vmax + max(w_u, w_a)
            gg = np.linspace(0.05, vmax, 400)
            wmax = max(w_u, w_a)
            k = dict(label=g["label"], idx=list(g["idx"]), N=len(g["idx"]), cams=g["cams"], bands=g["bands"],
                     rho_T=np.maximum(r["rT_u"], r["rT_a"]), rho_E=np.maximum(r["rE_u"], r["rE_a"]),
                     rT_u=r["rT_u"], rT_a=r["rT_a"],
                     pack_j=F.usable_j(af) * max(cap, w.cond.cap_factor),
                     p_floor=float(_p_lo(amax, 0.0, af)),
                     p_hi=float(np.max(F.power_w(np.linspace(0.0, amax, 400), af))),
                     e_min=float(np.min(_p_lo(gg + wmax, gg - wmax, af) / (gg * (1 + delta)))),   # J per believed metre
                     v_fast=vmax * (1 + delta))
            k["T_pack"] = k["pack_j"] / k["p_floor"]
            self.cls.append(k)
            Hu_max = max(Hu_max, r["Hu"]); Ha_max = max(Ha_max, r["Ha"])
        if not self.cls:
            raise ValueError("team has no searching drone")
        self.rho_T = self.cls[0]["rho_T"]; self.rho_E = self.cls[0]["rho_E"]
        rT_u, rT_a = self.cls[0]["rT_u"], self.cls[0]["rT_a"]
        for k in self.cls[1:]:
            self.rho_T = np.maximum(self.rho_T, k["rho_T"]); self.rho_E = np.maximum(self.rho_E, k["rho_E"])
            rT_u = np.maximum(rT_u, k["rT_u"]); rT_a = np.maximum(rT_a, k["rT_a"])
        self.band_T = np.where(rT_u >= rT_a, "under", "above")
        # ---- logistics and transit ------------------------------------------------------------------------------
        self.N = sum(k["N"] for k in self.cls)
        k0 = self.cls[0]
        self.pack_j, self.p_floor, self.p_hi = k0["pack_j"], k0["p_floor"], k0["p_hi"]        # single-class path
        self.e_min, self.v_fast, self.T_pack = k0["e_min"], k0["v_fast"], k0["T_pack"]
        self.reach = max(PL.OC[-1], w.passlog.reach_above - PL.HALF)
        self.packs = lg.packs_per_drone
        self.K = lg.charge_slots or sum(1 for i in range(len(w.team))     # engine World.slot_free: one port per
                                        if not _is_tether(w, i, _drone_af(w, i)))   # pack-flying airframe
        self.charge = lg.charge_w * lg.charge_eff
        for k in self.cls:                               # a class with its own faster charger: the largest port rate
            self.charge = max(self.charge, max(_charge_rate(w, i) for i in k["idx"]))
        self.swap_s = lg.swap_s
        # ---- cells and rings ------------------------------------------------------------------------------------
        p = np.asarray(getattr(w, "prior_true", w.prior), float).ravel(); p = p / p.sum()   # truth (World.truth)
        rr, cc = np.mgrid[0:S.N, 0:S.N]
        X, Y = S.Site.cell_xy(rr, cc)
        dist = np.hypot(X, Y).ravel()
        self.ring_m = ring_m
        self._cells = {}
        for name, rho in (("T", self.rho_T.ravel()), ("E", self.rho_E.ravel())):
            m = (p > 0) & (rho > 0)
            ring = (dist[m] // ring_m).astype(int)
            self._cells[name] = self._prep(p[m], rho[m], ring)
        self.n_rings = int(dist.max() // ring_m) + 1
        self.info = dict(states=[list(s) for s in states], H_under=round(Hu_max, 4), H_above=round(Ha_max, 4),
                         pack_j=self.pack_j, p_floor=self.p_floor, T_pack_s=self.T_pack, e_min_j_m=self.e_min,
                         v_fast=self.v_fast, reach_m=self.reach, N=self.N, packs=self.packs, K=self.K,
                         charge_w_eff=self.charge, swap_s=self.swap_s, wind_under=w_u, wind_above=w_a,
                         share_above=float(p[(self.band_T.ravel() == "above")].sum()))
        if len(self.cls) > 1:
            self.info["classes"] = [dict(label=k["label"], N=k["N"], cams="+".join(k["cams"]), bands="+".join(k["bands"]),
                                         pack_j=k["pack_j"], p_floor=k["p_floor"], T_pack_s=k["T_pack"],
                                         e_min_j_m=k["e_min"], v_fast=k["v_fast"],
                                         rho_T_share=float(p[(k["rho_T"].ravel() >= self.rho_T.ravel())
                                                             & (self.rho_T.ravel() > 0)].sum()))
                                    for k in self.cls]

    @classmethod
    def _class_rates(cls, w, af, cams, vs, bands, states, w_u, w_a, vmax=None, vs_bin=None, v_cap_bin=None):
        """per-cell crediting rates of one class (items 1-2): under (if allowed) and above, per second and per joule.

        vs: the class's v_safe map (flown speed), vmax its largest commanded airspeed. The look log may pick the
        table speed bin from another map / cap than the one the drone flies with (passlog uses the default class's
        v_safe and v_max until it is per drone): vs_bin / v_cap_bin are those; the rates hold for either choice (the
        bin-consistent speed is taken over both). For the default class both coincide and the numbers are unchanged."""
        delta = F.DRIFT_FRAC * E.TORTUOSITY
        tort = E.TORTUOSITY
        vmax = float(af.v_max) if vmax is None else float(vmax)
        ext = np.asarray(w.passlog.ext, float)
        rT_u = np.zeros(ext.shape); rE_u = np.zeros(ext.shape)
        Hu_max = 1.0
        # ---- under the canopy -----------------------------------------------------------------------------------
        if "under" in bands:
            vs_hi = maximum_filter(vs, size=NBR_UNDER, mode="nearest")
            vs_lo = minimum_filter(vs, size=NBR_UNDER, mode="nearest")
            vs_top = vs_hi                                   # bins span both maps
            if vs_bin is not None and not np.array_equal(vs_bin, vs):
                vs_lo = np.minimum(vs_lo, minimum_filter(vs_bin, size=NBR_UNDER, mode="nearest"))
                vs_top = np.maximum(vs_hi, maximum_filter(vs_bin, size=NBR_UNDER, mode="nearest"))
            ei = np.clip(np.interp(ext, PL.EXTS, np.arange(len(PL.EXTS))), 0, len(PL.EXTS) - 1)
            e_lo, e_hi = int(np.floor(ei.min())), int(np.ceil(ei.max()))
            vbins = np.arange(M.V_BIN, M.vbin(float(vs_top.max())) + 1e-9, M.V_BIN)
            key = M._state_key("rgb", "under") + M._state_key("thermal", "under")
            for b0u, _, night in states:
                cs = tuple(c for c in cams if not (night and _is_rgb(c))) or cams
                for vb in vbins:
                    o, rows, W = _under_rows(cs, b0u, float(vb), key)
                    Hu = _under_H(cs, b0u, float(vb), key, e_lo, e_hi)
                    Hu_max = max(Hu_max, Hu)
                    kap = np.interp(ei, np.arange(len(W)), W) * Hu / RES ** 2          # credit per believed metre
                    # raw (pre-tortuosity) speed consistent with table bin vb: plan.speed <= vb + V_BIN/2, unless the
                    # midpoint's v_safe set the bin, in which case the flown cell's v_safe caps it
                    vraw = np.where(vs_lo <= vb + M.V_BIN / 2, vs_hi, np.minimum(vb + M.V_BIN / 2, vs_hi))
                    mb = vraw / tort * (1 + delta)
                    rT_u = np.maximum(rT_u, kap * mb)
                    rE_u = np.maximum(rE_u, kap * mb / _p_lo(vraw + w_u, vraw - w_u, af))
        rT_a = np.zeros(ext.shape); rE_a = np.zeros(ext.shape)
        Ha_max = 1.0
        # ---- above the canopy -----------------------------------------------------------------------------------
        if "above" in bands:
            hmap = M.above_hgt(w)
            h_hi = maximum_filter(hmap, size=NBR_ABOVE, mode="nearest")
            h_lo = minimum_filter(hmap, size=NBR_ABOVE, mode="nearest")
            HG = M.H_GRID
            hi_lo = np.clip(np.floor((h_lo - HG[0]) / (HG[1] - HG[0])).astype(int), 0, len(HG) - 1)
            hi_hi = np.clip(np.ceil((h_hi - HG[0]) / (HG[1] - HG[0])).astype(int), 0, len(HG) - 1)
            rows_used = np.arange(hi_lo.min(), hi_hi.max() + 1)
            vis = np.asarray(w.vis_above, float)
            vi = np.clip(vis * (len(M.VIS_GRID) - 1), 0, len(M.VIS_GRID) - 1)
            v0 = np.minimum(np.floor(vi).astype(int), len(M.VIS_GRID) - 2)
            # footprint W_eff per metre per unit l; a track height between rows i and i+1 has the footprint of at most
            # row i+1, so row i carries max(Lam_i, Lam_i+1) (it is paired with row i's l by the bilinear lookup)
            Lam = {}
            for cam in cams:
                lw = np.array([_fw(HG[min(i, len(HG) - 1)], cam) for i in range(rows_used[0], rows_used[-1] + 2)]) / RES ** 2
                Lam[cam] = np.maximum(lw[:-1], lw[1:])
            caps = sorted({vmax} | ({float(v_cap_bin)} if v_cap_bin is not None else set()))
            vab = np.arange(M.V_BIN, M.vbin(max(caps)) + 1e-9, M.V_BIN)
            RT = np.zeros((len(rows_used), len(M.VIS_GRID))); RE = np.zeros_like(RT)
            for _, b0a, night in states:
                cs = tuple(c for c in cams if not (night and _is_rgb(c))) or cams
                ell = {}
                for cam in cs:
                    b0 = 0.0 if _is_rgb(cam) else b0a
                    ell[cam] = np.array([-np.log(np.maximum(1 - M.above_pod_table(cam, b0, vb)[rows_used], 1e-6))
                                         for vb in vab])                              # (V, H, VIS)
                Ha = cls._mix_envelope(cs, ell, rows_used, int(v0.min()), int(v0.max()) + 1)
                Ha_max = max(Ha_max, Ha)
                Q = sum(ell[c] * Lam[c][None, :, None] for c in cs) * Ha                # credit / believed metre
                g = np.minimum(vab + M.V_BIN / 2, vmax)
                for cap in caps:                              # the bin at the look log's cap: any speed up to vmax
                    g = np.where(np.abs(vab - M.vbin(cap)) < 1e-9, vmax, g)
                RT = np.maximum(RT, (Q * g[:, None, None]).max(0))
                pl = _p_lo(g + w_a, g - w_a, af)
                RE = np.maximum(RE, (Q * (g / pl)[:, None, None]).max(0))
            rT_a = cls._range_max(RT, hi_lo - rows_used[0], hi_hi - rows_used[0], v0)
            rE_a = cls._range_max(RE, hi_lo - rows_used[0], hi_hi - rows_used[0], v0)
        return dict(rT_u=rT_u, rE_u=rE_u, rT_a=rT_a, rE_a=rE_a, Hu=Hu_max, Ha=Ha_max)

    # ---------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _mix_envelope(cs, ell, rows_used, c_lo, c_hi):
        """H above the canopy: lattice sup of the envelope of the normalised camera-mix profiles
        P_r = (r f_a + f_b) / (r L_a + L_b) over the mix ratios r = l_a / l_b present (visible-fraction columns c_lo..c_hi,
        heights used, all speed bins). P_r is monotone in r at every offset, so the extremes suffice. Worst height."""
        if len(cs) == 1:
            return 1.0
        a, b = cs
        la, lb = ell[a][:, :, c_lo:c_hi + 1], ell[b][:, :, c_lo:c_hi + 1]
        ok = (la > 0) | (lb > 0)
        if not ok.any():
            return 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(lb[ok] > 0, la[ok] / np.where(lb[ok] > 0, lb[ok], 1.0), np.inf)
        rl, rh = float(r.min()), float(r.max())
        H = 1.0
        for i in sorted(set(rows_used[::4].tolist() + [int(rows_used[-1])])):
            h = M.H_GRID[i]
            wa, wb = float(M.footprint_w(h, a)), float(M.footprint_w(h, b))
            o = np.arange(0.0, max(wa, wb) / 2 + RES / 2 + 2.5, O_STEP)
            fa = np.clip(np.minimum(o + RES / 2, wa / 2) - np.maximum(o - RES / 2, -wa / 2), 0, None) / RES
            fb = np.clip(np.minimum(o + RES / 2, wb / 2) - np.maximum(o - RES / 2, -wb / 2), 0, None) / RES
            La, Lb = _fw(h, a), _fw(h, b)
            prof = lambda q: fa / La if not np.isfinite(q) else (q * fa + fb) / (q * La + Lb)
            H = max(H, lattice_width(o, np.maximum(prof(rl), prof(rh))))
        return H

    @staticmethod
    def _range_max(R, lo, hi, v0):
        """per cell: max of R[i, j] over rows lo..hi and columns v0, v0+1 (bilinear interpolation <= max corner)."""
        Rv = np.maximum(R[:, :-1], R[:, 1:])                       # (H, VIS-1): max over the two columns
        out = np.zeros(lo.shape)
        span = int((hi - lo).max())
        for k in range(span + 1):
            i = np.minimum(lo + k, hi)
            out = np.maximum(out, Rv[i, v0])
        return out

    @staticmethod
    def _prep(p, rho, ring):
        """cells grouped by ring, sorted by marginal value q = p rho (descending) inside each ring, with prefix sums, so
        that every ring's resource B(lam) and value V(lam) are one vectorised searchsorted."""
        q = p * rho
        G = int(ring.max()) + 1 if ring.size else 0
        key = ring * _KEY + (-np.log(q))
        o = np.argsort(key, kind="stable")
        key, q, p, rho, ring = key[o], q[o], p[o], rho[o], ring[o]
        z = lambda a: np.concatenate([[0.0], np.cumsum(a)])
        start = np.searchsorted(ring, np.arange(G), side="left")
        return dict(G=G, key=key, cA=z(np.log(q) / rho), cB=z(1.0 / rho), cP=z(p), start=start,
                    qmax=np.array([q[start[g]] if (g < G and start[g] < len(q) and ring[start[g]] == g) else 0.0
                                   for g in range(G)]))

    # ---------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _sorties(U, total, N, ov, out_m, back_m):
        """item 4: resource for cells beyond each ring edge from `total` resource in sorties of at most U (N drones)."""
        n = math.floor(total / U) if U > 0 else 0
        rem = total - n * U
        n1 = min(n, N); n2 = n - n1
        out = ov * out_m; both = ov * (out_m + back_m)
        return n1 * np.maximum(U - out, 0) + n2 * np.maximum(U - both, 0) + np.maximum(rem - out, 0)

    def capacity(self, t, kind):
        """C(r_j) for every ring edge: the resource (s or J) available by t for cells at distance >= r_j."""
        r = np.arange(self.n_rings) * self.ring_m
        out_m = np.maximum(r - self.reach, 0.0)
        back_m = np.maximum(r - self.reach - LAND_TOL, 0.0)
        if len(self.cls) > 1:
            return self._capacity_mixed(t, kind, out_m, back_m)
        Ecap = self.N * self.packs * self.pack_j + self.K * self.charge * t
        if kind == "T":
            U = self.T_pack
            per = self.T_pack + self.swap_s
            m_ = math.floor(t / per)
            a1 = m_ * self.T_pack + min(t - m_ * per, self.T_pack)
            total = min(self.N * a1, Ecap / self.p_floor)
            ov = 1.0 / self.v_fast
        else:
            U = self.pack_j
            total = min(Ecap, self.N * t * self.p_hi)   # crediting energy is spent in flight at <= p_hi per drone
            ov = self.e_min
        return self._sorties(U, total, self.N, ov, out_m, back_m)

    def _capacity_mixed(self, t, kind, out_m, back_m):
        """heterogeneous team (class docstring): min(sum_k C_k(r, a_k^max), team total)."""
        Ecap = sum(k["N"] * self.packs * k["pack_j"] for k in self.cls) + self.K * self.charge * t
        C = np.zeros(len(out_m))
        if kind == "T":
            own = []
            for k in self.cls:
                per = k["T_pack"] + self.swap_s
                m_ = math.floor(t / per)
                a1 = m_ * k["T_pack"] + min(t - m_ * per, k["T_pack"])
                own.append(k["N"] * a1)
                amax = min(k["N"] * a1, Ecap / k["p_floor"])
                C += self._sorties(k["T_pack"], amax, k["N"], 1.0 / k["v_fast"], out_m, back_m)
            total, e_left = 0.0, Ecap                       # fractional knapsack: least power first
            for j in sorted(range(len(self.cls)), key=lambda j: self.cls[j]["p_floor"]):
                a = min(own[j], max(e_left, 0.0) / self.cls[j]["p_floor"])
                total += a; e_left -= a * self.cls[j]["p_floor"]
        else:
            for k in self.cls:
                amax = min(Ecap, k["N"] * t * k["p_hi"])
                C += self._sorties(k["pack_j"], amax, k["N"], k["e_min"], out_m, back_m)
            total = min(Ecap, sum(k["N"] * t * k["p_hi"] for k in self.cls))
        return np.minimum(C, total)

    @staticmethod
    def _ring_BV(cells, lam):
        """per ring: resource B and value V at thresholds lam (one per ring)."""
        G = cells["G"]
        lam = np.asarray(lam, float)
        idx = np.searchsorted(cells["key"], np.arange(G) * _KEY + (-np.log(lam)), side="left")
        st = cells["start"]
        nB = cells["cB"][idx] - cells["cB"][st]
        B = (cells["cA"][idx] - cells["cA"][st]) - np.log(lam) * nB
        V = (cells["cP"][idx] - cells["cP"][st]) - lam * nB
        return B, V

    def _solve(self, t, kind):
        cells = self._cells[kind]
        G = cells["G"]
        if G == 0 or t <= 0:
            return 0.0, 0.0
        C = self.capacity(t, kind)[:G]
        qmax = float(cells["qmax"].max())
        if qmax <= 0:
            return 0.0, 0.0
        lam = np.full(G, np.nan)                     # frozen thresholds
        active = np.ones(G, bool)
        lo_all = qmax * 1e-30
        while active.any():
            def viol(l):
                L = np.where(active, l, lam)
                B, _ = self._ring_BV(cells, L)
                S_ = np.cumsum(B[::-1])[::-1]        # suffix sums: rings >= j
                act_suffix = np.cumsum(active[::-1])[::-1] > 0
                return np.where(act_suffix, S_ - C, -np.inf)
            hi, lo = qmax, lo_all
            if viol(lo).max() <= 0:                  # never binds (no capacity limit reached): allocate to lo
                lam[active] = lo; active[:] = False
                break
            for _ in range(200):
                mid = math.sqrt(hi * lo)
                if viol(mid).max() > 0:
                    lo = mid
                else:
                    hi = mid
                if hi / lo < 1 + 1e-12:
                    break
            v = viol(lo)
            tight = np.where(v >= -1e-9 * max(1.0, abs(C).max()))[0]
            j = int(tight.min()) if tight.size else int(np.argmax(v))
            sel = active & (np.arange(G) >= j)
            lam[sel] = hi
            active[sel] = False
        lam = np.maximum.accumulate(lam)             # nondecreasing outward (dual feasibility)
        B, V = self._ring_BV(cells, lam)
        primal = float(V.sum())
        mu = np.diff(np.concatenate([[0.0], lam]))
        dual = float((V - lam * B).sum() + (mu * C).sum())
        return primal, dual

    def pos(self, t):
        """upper bound on POS(t): min over the time and energy relaxations of the dual value."""
        pT, dT = self._solve(t, "T")
        pE, dE = self._solve(t, "E")
        return min(dT, dE, 1.0)

    def detail(self, t):
        pT, dT = self._solve(t, "T")
        pE, dE = self._solve(t, "E")
        return dict(t=t, time=dT, energy=dE, time_primal=pT, energy_primal=pE, bound=min(dT, dE, 1.0))

    def curve(self, ts):
        return np.array([self.pos(float(t)) for t in ts])

    def resource_used(self, w_done):
        """diagnostic for a finished mission on the same world: the look log's total credit expressed in the bound's
        resource, sum_c x_c / rho_T(c) (crediting seconds at the bound's best rates) and sum_c x_c / rho_E(c) (J), next
        to the team's capacities by the end. A plan inside the straight-run model has used_T <= its crediting seconds."""
        k = E.Knowledge(w_done.N, w_done.chunks)
        k.m[:] = [len(c) for c in w_done.chunks]
        x = -np.asarray(k.miss(), float).ravel()
        m = x > 0
        t = float(w_done.t)
        return dict(used_T=float((x[m] / np.maximum(self.rho_T.ravel()[m], 1e-12)).sum()),
                    used_E=float((x[m] / np.maximum(self.rho_E.ravel()[m], 1e-12)).sum()),
                    cap_T=float(self.capacity(t, "T")[0]), cap_E=float(self.capacity(t, "E")[0]))


def etd_bound(curve_t, curve_b, t_max):
    """lower bound on etd_rb = int_0^t_max (1 - POS) dt from a bound curve (POS <= b, b held flat after the last point,
    step from the left: POS(t) <= b(t_k) for t <= t_k since the bound is nondecreasing)."""
    t = np.concatenate([[0.0], np.asarray(curve_t, float), [float(t_max)]])
    b = np.concatenate([np.asarray(curve_b, float), [curve_b[-1] if len(curve_b) else 0.0]])
    b = np.maximum.accumulate(b)
    return float(np.sum(np.diff(t) * (1.0 - np.minimum(b, 1.0))))
