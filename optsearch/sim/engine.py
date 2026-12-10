"""Truth simulator, 1 s step (SYSTEM.md §3).

Drones execute *plans* (waypoint lists with altitude band, speed and camera use) issued by a policy. The policy only
sees what has reached the deciding node through the comms graph (`Knowledge`). Truth (subject position, true drone
positions, failures) never reaches a policy except through packets.

Information objects
  look log   per drone: miss log-likelihood per planning cell, sum log(1 - pd) of its looks since the last hand-off
             (exact negative information for a stationary subject); merged into a node's knowledge on contact.
  detection  packet {id, t, src, est_xy, conf, true, bytes}; travels store-and-forward to the base; the base review
             queue confirms; the clock stops at the first confirmed true detection (+ responder notice).
  status     last contact time / last reported plan per drone, for the teammate-status filter.
"""
import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.ndimage import distance_transform_edt

from optsearch.world import climate as CL
from optsearch.world import site as S, stems, flight as F, radio as R, detect as D, subject as SU, review as RV
from optsearch.world import geometry as GEO, conditions as CO

UNDER_AGL = 5.0          # searcher under-canopy flight height (REALITY: 3-8 m)
ABOVE_CLEAR = 15.0       # relay/above-canopy clearance over local p90 canopy (ASSUMED)
ALT_CAP = 120.0          # m AGL: FAA Part 107 (400 ft) / EU Open category; World asserts canopy + clearance stays below
C_FD_S = 60.0            # s charged per human-confirmed false dispatch (ground team sent to a false lead; a resource cost, the
                         # drone clock keeps running): ASSUMED, swept 0-300. Was 300: with ~7 false dispatches/h (one reviewer
                         # saturated, fa_h 0.05) it priced every search policy worse than an idle team (LOG 12-06 22:37Z)
V_MISS_S = 86400.0       # s charged per unit of probability not found by t_max (the wider operation finds the subject later;
                         # survival hazard rises after 17 h, Adams et al. 2007): ASSUMED, swept 6-72 h. Without it the
                         # objective is censored at t_max and a team that never flies beats every policy (LOG 12-06 22:37Z)
                         # 0-1800; the count is always reported
BASE_MAST = 6.0          # base antenna height AGL (ASSUMED)
V_CLIMB = 2.0            # m/s vertical through a canopy opening (ASSUMED; PX4 MPC_Z_VEL_MAX_UP default 3)
HOLE_RATIO = 0.6         # a cell is climbable if it has a 3x3 m opening below this share of local canopy p90 (ASSUMED,
                         # swept 0.3-0.8); the Meta CHM is smooth, so real small openings are under-resolved
TORTUOSITY = 1.1         # under-canopy path length / straight length (ASSUMED)
DEFAULT_KEY = ("A", None)  # default drone class: airframe "A" (World af / nav), no compute tier
SWAP_S = 120.0           # battery swap at base (ASSUMED); logistics live in world.conditions.Logistics
LKP_DELAY_MED_H, LKP_DELAY_SD = 4.0, 1.09   # last known point -> first drone: median 4 h, 90 % within 0.7-24 h (ASSUMED;
                                            # W9; Doke 2012 Yosemite time missing median 9 h incl. search)
WEATHER_DT = 60                # s between weather-cycle updates
FRAME_ASPECT = 512 / 640                     # along/cross-track frame ratio (640x512 sensors, CAMS)
P_CLIMB_FAIL = 2.5e-3   # hazard event per vertical transit through a canopy opening (no data; W6 §7 base, swept 1e-3-3e-2)
PERCH_S = 30.0           # time to perch on a crown top (no published value; ASSUMED, swept 10-120)
P_PERCH_W = 5.0          # perched draw: flight controller + radio + GNSS, compute and lidar off (ASSUMED)
ACT_RETURN_V = 8.0       # evaluation only (actionable time): straight return speed home for an unlinked carrier (m/s)
ACT_RECHIP_S = 600.0     # evaluation only: time to re-detect after a human rejection (next chip; ASSUMED, swept 120-1800)
ACT_P_AHEAD = 0.5        # evaluation only: P(a queued chip outranks a true chip) when no true-chip scores are known
# evaluation only: pooled true-chip review scores (responder score hook at submit; rule policy, 3+1, 3 h, seeds 774016,
# 774018, 774019; true chips ranked in the top 0-5 % of the queue). Mission scores are added; alone from 5 on.
ACT_TRUE_SCORES = (0.912, 0.98, 0.537, 0.958, 0.976, 0.683, 0.591, 0.486, 0.397, 0.044, 0.014)
# Persistent clutter (world v1.1; FLEET_2026-12-06 §12). Confirmed false alarms come from ground-fixed objects (stumps,
# rocks, logs, warm ground): > 98 % of confirmed clutter tracks re-hit the same registered ground point (coincidence
# bound, det_model_v1 / track_v1). A share CLUTTER_SHARE (s_p) of the fitted confirmed-FA rate per look
# (detect.fa_confirmed_per_look, unchanged in total) comes from a per-mission Poisson field of objects that re-confirm
# on later passes; 1 - s_p stays transient (fresh random position per look, as in paper-world-v1). s_p = 0 is
# paper-world-v1 bit for bit. Objects: candidates at density CLUTTER_RHO per cover class (forest = cell cover >= 0.5),
# each with a person-likeness rank u per modality; at a look, an object in the camera's view (sector under canopy,
# yawed nadir footprint above) is clutter for that camera/geometry if u < phi, phi = s_p fa / (rho w dx p_c) (w swath
# width, dx metres per look, p_c per-pass confirm), so new clutter tracks per look = s_p fa exactly in straight flight.
# Nested ranks: an object that is person-like at one height / tier stays so at any geometry with a larger phi.
# Each pass (new after detect.T_PASS s out of view) an eligible object confirms with p_c (one draw per drone, camera,
# object, pass). Only rho * phi is identified; rho bounds phi <= 1 (caps counted in w.clutter_stats["cap"]).
CLUTTER_SHARE = 0.8      # s_p: share of confirmed FAs from objects present on a repeat pass (FLEET §12: <= 0.98
                         # ground-fixed; discounted for animals / diurnal switch-off; ASSUMED 0.8, swept 0.5-0.95)
CLUTTER_PC = 0.7         # p_c: per-pass re-confirm of a persistent object (FLEET §12; swept 0.3-0.93); None = derive
                         # from CLUTTER_Q with the per-pass random effect (detect.pass_pod over the looks in view)
CLUTTER_Q = {"thermal": 0.74, "rgb": 0.35}   # per-look firing of a persistent object in view (AOS open; WiSARD)
CLUTTER_TAU_S = None     # optional decay of p_c with time since the object's first confirmed track, exp(-dt / tau)
                         # (diurnal heating; swept 1800-14400 s); None = off
CLUTTER_RHO = {"forest": 0.02, "open": 0.1}  # candidate objects / m^2 (bounds phi <= 1; not result-relevant below it)
CLUTTER_TURN_FILL = False  # False: objects that come into view only because the heading changed (by > CLUTTER_TURN_TOL
                         # since the last look step: a new sector / rotated footprint at a waypoint turn) start their pass
                         # without a draw, so the per-look rate stays the fitted (straight-flight) rate in any flight and
                         # s_p changes the FA structure, not the rate. True: they draw like any other object (a turning
                         # camera sees new ground: +11 % FA chips at s_p 0.8 on 3+1 rule, 3 h; a sensitivity)
CLUTTER_TURN_TOL = 0.05  # rad
CLUTTER_BLOCK = 4        # cells per side of a lazily generated object block
DT_LINK = 2              # link update cadence (s)
AIRTIME_SHARED = True    # chip delivery shares one channel per base component (W23 F6b); False = paper-world-v1
TRANSIT_ONCE = True      # a band transit is charged once (re-plan to the same pending band keeps it; a new target refunds
                         # the unflown share) (W23 F1); False = paper-world-v1 (every band-changing set_plan charges)
NEG_ENERGY_CLAMP = True  # a ground drone below empty is clamped to 0 and counted (w.neg_energy) (W23 F1); False = paper-world-v1
WX_HOLD_GUARD = True     # no launch while weather-held (W23 F1); False = paper-world-v1 (decide() at the weather minute
                         # could launch into the hold)
# Prior mismatch (plan audit item 6; World(truth=...), default None = the subject is drawn from the team's prior). The
# ISRID category rings are calibrated across many incidents, but per-incident and per-region misfit is large: the ISRID
# 50 % ring held the subject in only 17 % of Yosemite cases (REALITY.md §1; YOSAR vs ISRID rings; Koester 2008 rings).
# With truth set, the planners keep w.prior (ISRID / category prior) and the subject + every evaluation-only quantity
# (blank POS curve, etd, obj_act, coverage bound, coverage metrics) use w.prior_true. Both knobs are ASSUMED (no
# published per-incident misfit distribution to fit them to); swept / reported as a robustness cell, not tuned.
TRUTH_FLAT_M = 0.5       # "flat": true = (1 - m) prior + m uniform over the prior's support grid (ASSUMED; SOURCES row; dev only)
TRUTH_FAR_STRETCH = 1.5  # "far": true(r) = prior(r / s) around the IPP, renormalised over the grid (ASSUMED; SOURCES row; the finals use far)
TRUTH_KINDS = (None, "flat", "far")
POS_DT = 300             # evaluation only: cadence of the all-looks POS(t) record (not visible to any policy)
DELTA_VIEW = 1.0         # camera travel (m) that makes a new, independent detector look (ASSUMED, swept 0.5-3)
T_VIEW = 5.0             # or this many seconds at the same view (lighting/subject/pose change) (ASSUMED)
FPS_MAX = 10.0           # detector frames / s on the Orin (PENDING)
R_DET_UNDER = 40.0       # max detection range under canopy (m), beyond px < ~8
B_DET = 8192.0           # detection packet bytes (64x64 chip, 16 bit)
B_TEL = 600.0            # telemetry + look-log digest per hand-off (bytes, ASSUMED)
RESP_NOTICE_S = 0.0      # base -> responders notice (s)
RESP_V, RESP_TORT = 0.83, 1.3   # responder off-path speed: Tobler 1993 x 3/5 (5 km/h flat path); tortuosity
                                # ASSUMED; SAR load swept x 0.6-1.0 (W6 §6). Reported separately, not in cost
P_CRASH = 0.083          # share of hazard events that destroy the drone: Karhunen 2025 (arXiv 2512.14340) 12 foliage contacts,
                         # 1 loss (same source as F.H2_PER_M; W13 F2); ASSUMED transfer, swept 0.05-0.3; the rest trigger the failsafe (brake, climb
                         # out, return on GNSS)


@dataclass
class DroneSpec:
    role: str = "searcher"            # searcher | relay | anchor
    cams: tuple = ("rgb", "thermal")  # airframe A carries OAK-D Pro W + Boson 640 32° (SOURCES); ("rgb",) to ablate.
                                      # keys of detect.CAMS: sensor tiers e.g. ("rgb", "thermal_1280")
    radio: str = "halow"
    perch: bool = False
    airframe: str = "A"               # flight.CLASSES: A (default) | B | C | D | E fixed-wing VTOL | F tethered relay
    compute: str = None               # flight.COMPUTE tier (nav latency -> v_safe); None = the class's own stack


@dataclass
class Plan:
    wps: list                          # [(x, y), ...] believed coordinates
    band: str = "under"                # under | above
    speed: float = 2.0                 # commanded m/s (capped by v_safe under canopy)
    sense: bool = True
    on_arrival: str = "hover"          # hover | perch | land (at base: swap)
    tag: str = ""


@dataclass
class Drone:
    i: int
    spec: DroneSpec
    x: float = 0.0                     # true position
    y: float = 0.0
    band: str = "ground"
    agl: float = 0.0
    err: np.ndarray = field(default_factory=lambda: np.zeros(2))   # true - believed
    drift_sd: float = 0.0
    energy: float = 0.0
    alive: bool = True
    perched: bool = False
    plan: Plan = None
    wp_i: int = 0
    transit_s: float = 0.0             # remaining vertical transit time
    swap_until: float = 0.0
    held: list = field(default_factory=list)                     # detection packets held
    miss: dict = field(default_factory=dict)                     # cell -> sum log(1-pd) not yet handed off
    seen_view: float = 0.0
    bias: np.ndarray = field(default_factory=lambda: np.zeros(2))
    bias_left: float = 0.0
    leg_drift: float = 0.0            # drift sd accumulated on the current correlated leg (F.DRIFT_CORR_M)
    drift_var: float = 0.0            # sum of squared drift of completed legs (legs independent: RMS, W13 F2)
    lost_cause: str = ""
    failsafe: bool = False
    turn_s: float = 0.0               # fixed wing: remaining turn time at a waypoint (no progress, no looks)
    landing: bool = False             # fixed wing: VTOL back-transition + descent in progress before touchdown
    tr_band: str = None               # target band of the transit charged in set_plan (None: none pending)
    tr_e: float = 0.0                 # its energy (J) and duration (s): refund of the unflown share on a new target
    tr_t: float = 0.0
    wx_hold: bool = False             # on the ground and held by the weather (no launch; set at the weather minute)

    @property
    def believed(self):
        return self.x - self.err[0], self.y - self.err[1]


_CHORD = {}


def _sector_chord(R, h):
    """mean along-track length (m) over which a straight-moving sector (radius R, half-angle h <= pi/2) keeps a ground
    point in view, averaged over the lateral offsets |y| < R sin h that enter it."""
    key = (R, h)
    if key not in _CHORD:
        y = np.linspace(0.0, R * math.sin(h), 401)[1:]
        _CHORD[key] = float(np.mean(np.maximum(np.sqrt(R * R - y * y) - y / math.tan(h), 0.0)))
    return _CHORD[key]


class _Far:                     # blank missions: a subject nobody can see
    x = y = 1e9


_FAR = _Far()


class Knowledge:
    """What one node (drone or base) knows. Looks: each drone's looks form an append-only chunk list; a node knows a
    prefix of each source's list (information about drone j originates at j and spreads as prefixes), so merging is
    exact: take the longer prefix per source. `miss()` materialises sum log(1-pd) incrementally."""

    def __init__(self, n_drones, chunks):
        self.chunks = chunks                       # shared reference: chunks[j] = list of (keys, vals)
        self.m = np.zeros(n_drones, int)           # known prefix length per source
        self._arr = np.zeros(S.N * S.N, np.float64)
        self._m_done = np.zeros(n_drones, int)
        self.dets = {}
        self.reviewed = {}                          # det id -> confirmed? (known only where the base result spread)
        self.last_contact = np.full(n_drones, -1.0)
        self.last_plan = [None] * n_drones
        self.last_pos = np.zeros((n_drones, 2))

    def miss(self):
        for j in range(len(self.m)):
            for kk, vv, _ in self.chunks[j][self._m_done[j]:self.m[j]]:
                np.add.at(self._arr, kk, vv)
            self._m_done[j] = self.m[j]
        return self._arr.reshape(S.N, S.N)

    def miss_since(self, t0):
        """sum log(1-pd) of known looks made at or after t0 (for the mobile-subject hypothesis)."""
        a = np.zeros(S.N * S.N)
        for j in range(len(self.m)):
            for kk, vv, tc in reversed(self.chunks[j][:self.m[j]]):
                if tc < t0:
                    break
                np.add.at(a, kk, vv)
        return a.reshape(S.N, S.N)


def category_prior(prior, bp, ipp=(0.0, 0.0)):
    """In-grid prior for subject category bp (docs/scouting/PRIOR_2026-12-06.md). Radial correction of the worldpack
    prior around the IPP: the worldpack's structure inside each IPP annulus (trails, drainages, water down-weight) is
    kept as a relative factor s = p / annulus mean(p), and each annulus gets the category ring's mass
    (behavior.ring_cell_mass, lognormal-tailed ISRID rings). Cells with p = 0 (vacated by shift_prior) get s = 1.
    Returns the conditional prior given that the subject is inside the grid (sums to 1); the mass outside the grid is
    behavior.p_out(bp, ipp, S.N * S.RES / 2): P(found) = P(found | in grid) x (1 - p_out)."""
    from optsearch.world import behavior as BH
    dt = np.asarray(prior).dtype
    p = np.asarray(prior, float)
    X, Y = S.Site.cell_xy(*np.indices((S.N, S.N)))
    r = np.hypot(X - ipp[0], Y - ipp[1])
    edges = [0.0]                                    # annuli: one cell wide near the IPP, 5 % of r further out
    while edges[-1] <= r.max():
        edges.append(edges[-1] + max(S.RES, 0.05 * edges[-1]))
    ai = (np.searchsorted(np.asarray(edges), r, side="right") - 1).ravel()
    na = int(ai.max()) + 1
    nz = (p > 0).ravel()
    pr = p.ravel()
    mean_nz = np.bincount(ai, pr * nz, na) / np.maximum(np.bincount(ai, nz.astype(float), na), 1)
    s = np.where(nz, pr / np.maximum(mean_nz[ai], 1e-300), 1.0)
    tgt = np.asarray(BH.ring_cell_mass(bp, (float(ipp[0]), float(ipp[1])), S.N, S.RES)).ravel()
    w = tgt * s
    w *= (np.bincount(ai, tgt, na) / np.maximum(np.bincount(ai, w, na), 1e-300))[ai]   # annulus totals = ring mass
    tot = w.sum()
    if not tot > 0:
        return prior
    return (w / tot).reshape(p.shape).astype(dt)


def shift_prior(prior, dx, dy):
    """rigid shift of the prior grid by (dx, dy) metres (x east = +col, y north = -row); vacated cells get 0.
    The ISRID ring keeps its shape but no longer follows the terrain it was built on (noted in BENCHMARKS)."""
    p = np.asarray(prior, float)
    dc, dr = int(round(dx / S.RES)), int(round(-dy / S.RES))
    out = np.zeros_like(p)
    rs, rd = (slice(0, S.N - dr), slice(dr, S.N)) if dr >= 0 else (slice(-dr, S.N), slice(0, S.N + dr))
    cs, cd = (slice(0, S.N - dc), slice(dc, S.N)) if dc >= 0 else (slice(-dc, S.N), slice(0, S.N + dc))
    out[rd, cd] = p[rs, cs]
    return out * (p.sum() / out.sum())


def true_prior(prior, kind, ipp=(0.0, 0.0), m=None, stretch=None):
    """EVALUATION ONLY: the true subject distribution under a prior mismatch (see TRUTH_*). prior: the team's in-grid
    prior. kind None -> prior itself (same object). "flat" -> (1 - m) prior/sum + m uniform over cells with prior > 0.
    "far" -> the prior resampled at IPP + (x - IPP) / stretch (bilinear, cells off the grid read 0), renormalised over the
    grid (mass pushed past the edge is dropped, as with the in-grid prior). Never read by a planner."""
    if kind is None:
        return prior
    p = np.asarray(prior, float)
    p = p / p.sum()
    if kind == "flat":
        m = TRUTH_FLAT_M if m is None else float(m)
        sup = p > 0
        out = (1.0 - m) * p + m * sup / sup.sum()
    elif kind == "far":
        from scipy.ndimage import map_coordinates
        st = TRUTH_FAR_STRETCH if stretch is None else float(stretch)
        rr, cc = np.indices(p.shape).astype(float)
        X, Y = S.Site.cell_xy(rr, cc)
        xs, ys = ipp[0] + (X - ipp[0]) / st, ipp[1] + (Y - ipp[1]) / st
        r0, c0 = S.C0 - ys / S.RES, xs / S.RES + S.C0                    # fractional inverse of Site.cell_xy
        out = np.maximum(map_coordinates(p, [r0, c0], order=1, mode="constant", cval=0.0), 0.0)
    else:
        raise ValueError(f"truth {kind!r}: one of {TRUTH_KINDS}")
    return out / out.sum()


class World:
    """Truth world of one mission.

    Heterogeneous fleets (SYSTEM.md §13 I1/I2). Each DroneSpec names an airframe class (flight.CLASSES), an optional
    compute tier (flight.COMPUTE) and camera keys (detect.CAMS, incl. sensor tiers). w.af / w.nav / w.pack_j / w.vsafe
    stay the DEFAULT class's values (airframe "A" with the World's af / nav, no compute tier), so code that has not
    migrated keeps working for default fleets. Per-drone accessors (x = drone index, a Drone or a DroneSpec):
      cls_of(x)            flight.DroneClass (name, af, nav); traits on the airframe: af.bands, af.fw, af.tether
      af_of(x), nav_of(x)  airframe (F.power_w / climb_j / usable_j / v_safe are class-correct for it) and nav stack
      pack_j_of(x)         usable pack energy now (J; conditions capacity factor applied; inf for a tether)
      vsafe_of(x, det_on)  braking-rule safe-speed map (cached per class: width and latency differ)
      cams_of(x)           camera keys; detect.mod_of(cam) gives the detector modality ('rgb' | 'thermal')
      bands_of(x)          bands the class may fly; a plan in another band is clamped to bands[0] and counted
                           (stats['clamps'], event 'clamp'); fixed wing: above only
      v_range_of(x)        (v_min, v_max) commanded airspeed (fixed wing: v_min > 0, no hover; it loiters)
      hover_w_of(x, wind)  holding power (fixed wing: loiter power); power_w_of(x, v, band) power at airspeed v
                           (band "above": x af.p_above_mult)
      charge_rate_of(x)    W into one pack while charging (generic port charge_w x charge_eff, or the class's own
                           charger: battery_wh / af.charge_s_full)
      pack_eta_of(x)       time the next charged pack of this drone's airframe is ready
      is_fixed_wing(x), is_tether(x)
      wind_limits_of(x)    (launch, recall) wind limits; classes with their own limits are recalled / held per class
      role_now[i], set_role(i, role)  planner-assigned role (initially spec.role); store-and-forward reads role_now
    Packs are airframe-specific: spare-pack pools per airframe (w.packs_ready is the default airframe's pool); charger
    ports (w.slot_free) are shared. Tethered relays (F) stay at the base, height <= tether limit, unlimited energy,
    relay/anchor role only (set_plan pins them; requested moves are clamped and counted). Fixed wing (E): airspeed held
    in [v_min, v_max]; at an intermediate waypoint it spends R * dpsi / v s turning (no progress, no looks); at the
    last waypoint it loiters at loiter power; half of fw.e_vtol_j at launch (+ transition time) and half at landing
    (+ back-transition and descent). A tiled camera (detect.CAMS 'load') multiplies the class's detector compute load
    (v_safe latency); an infeasible load raises at World()."""

    def __init__(self, site_id="E1a_smokies", team=None, seed=0, t_max=3 * 3600, radio_cache=None,
                 subj_prm=None, review=None, af=F.AF, nav=F.NAV, time_of_day=None, contrast_c=10.0,
                 c_loss_s=600.0, c_fd_s=C_FD_S, v_miss_s=V_MISS_S, inject=None, ipp_offset=None, cond=None, cond_kw=None, comm="real", blank=False,
                 clutter_share=None, truth=None):
        self.rng = np.random.default_rng(seed)
        if truth not in TRUTH_KINDS:
            raise ValueError(f"truth {truth!r}: one of {TRUTH_KINDS}")
        self.truth = truth                               # prior mismatch (TRUTH_*); None = subject ~ team prior
        self._prior_true = None                          # EVALUATION ONLY (see prior_true); never read by a planner
        self.clutter_share = float(CLUTTER_SHARE if clutter_share is None else clutter_share)   # s_p (see CLUTTER_*)
        if not 0.0 <= self.clutter_share <= 1.0:
            raise ValueError(f"clutter_share {self.clutter_share}: must be in [0, 1]")
        self._seed = int(seed)
        self._clut_blocks = {}                           # (block r, block c) -> object arrays (lazy, own PRNG per cell)
        self._clut_pass = {}                             # (drone, cam) -> {object id: t last in view (eligible)}
        self._clut_first = {}                            # object id -> t of its first confirmed track (decay)
        self._clut_hd = {}                               # (drone, cam) -> heading at the last look step
        self._clut_rng = np.random.default_rng([int(seed), 19])   # per-pass draws + chip noise of clutter tracks
        self.clutter_obj = {}                            # evaluation only: packet id -> clutter object id
        self.clutter_stats = dict(tracks=0, objects=0, cap=0)
        self.neg_energy = 0                              # ground drones found below empty (clamped; must stay 0)
        self._dlv = []                                   # evaluation only: chip delivery latencies (s)
        ckw = dict(cond_kw or {})
        if time_of_day is not None:
            ckw.setdefault("time_of_day", time_of_day)
        sid = site_id if isinstance(site_id, str) else getattr(site_id, "id", None)
        # weather jointly from a real ERA5 hour of this site's climatology (world/climate.py; W7); own PRNG stream
        ckw.setdefault("cycle_hours", min(t_max / 3600.0 + 0.5, 48.0))       # weather cycle over the mission (site climatology)
        # time from the last known point to search start (team knows it; ASSUMED lognormal median 4 h, swept 1-24 h)
        rng_l = np.random.default_rng([int(seed), 13])
        self.delay_h = int(round(min(max(math.exp(math.log(LKP_DELAY_MED_H) + LKP_DELAY_SD * rng_l.normal()), 0.5), 36.0)))
        ckw.setdefault("pre_hours", self.delay_h)
        self.cond = cond or CL.draw(np.random.default_rng([int(seed), 7]), site_id=sid, **ckw)
        self.kappa_nom = D.KAPPA_CROWN * (1.0 if self.cond.season == "leaf_on" else 0.25)
        self.pack_j = F.usable_j(af) * self.cond.cap_factor
        self.site = S.load(site_id) if isinstance(site_id, str) else site_id
        s = self.site
        self.n_t, self.d_t = stems.cell_obstacles(s.cells, rd=stems.rd_for(s.meta))
        self.af, self.nav = af, nav
        self.vsafe = {1.0: F.v_safe(self.n_t, self.d_t, af, nav, 1.0), 0.0: F.v_safe(self.n_t, self.d_t, af, nav, 0.0)}
        self._cls = {DEFAULT_KEY: F.resolve_class("A", None, af=af, nav=nav)}     # (airframe, compute) -> DroneClass
        self._vs = {DEFAULT_KEY: self.vsafe}                                   # per-class v_safe maps (lazy)
        self.vis_above = D.vis_above_cell(s.cells, kappa=self.kappa_nom)   # team's model: nominal crown extinction
        self.kappa_true = D.kappa_field((S.N, S.N), seed=int(self.rng.integers(1 << 31)), kappa=self.kappa_nom)
        self.canopy_top = np.asarray(s.cells["h_p90"])
        assert float(self.canopy_top.max()) + ABOVE_CLEAR <= ALT_CAP, "relay altitude would exceed the regulatory cap"
        gapmask = (s.cells["hole_min"] <= HOLE_RATIO) | (s.cells["h_p90"] < 5.0)
        self.open_mask = (s.cells["gap"] > 0.3) | (s.cells["h_p90"] < 5.0)       # openings a person can stand in
        self.dist_gap = distance_transform_edt(~gapmask) * S.RES
        self.links = R.LinkModel(s)
        from optsearch.belief.passlog import PassLog
        self.passlog = None                               # built after conditions/visibility (below)
        self.trunks = GEO.Trunks(self.n_t, self.d_t, site_seed=0)
        self.pl_cache = radio_cache if radio_cache is not None else {}
        self.team = team or [DroneSpec(), DroneSpec()]
        self.N = len(self.team)
        self._tkeys = [self._ckey_spec(sp) for sp in self.team]
        for i, sp in enumerate(self.team):                 # class checks (unknown names raise in resolve_class)
            a = self.af_of(sp)
            if sp.role not in a.roles:
                raise ValueError(f"drone {i}: airframe {a.name} cannot take role {sp.role!r} (roles {a.roles})")
            if sp.perch and not a.perch_ok:
                raise ValueError(f"drone {i}: airframe {a.name} cannot perch")
            for c in sp.cams:
                if c not in D.CAMS:
                    raise ValueError(f"drone {i}: unknown camera {c!r}; known: {sorted(D.CAMS)}")
                if a.cams_ok is not None and c not in a.cams_ok and a.tether is None:
                    raise ValueError(f"drone {i}: airframe {a.name} carries {a.cams_ok}, not {c!r}")
        self.role_now = [sp.role for sp in self.team]      # planner-assigned roles (set_role); store-and-forward reads them
        self.passlog = PassLog(self)
        self.drones = [Drone(i, sp, energy=self.pack_j_of(sp)) for i, sp in enumerate(self.team)]
        lg = self.cond.logistics
        self.pack_pools = {}                               # airframe name -> spare packs (ready times), full at t = 0
        for sp in self.team:
            if not self.is_tether(sp):
                npk = self.af_of(sp).packs if self.af_of(sp).packs is not None else lg.packs_per_drone
                self.pack_pools.setdefault(self.af_of(sp).name, []).extend([0.0] * max(npk - 1, 0))
        self.packs_ready = self.pack_pools.setdefault(self.af.name, [])         # default airframe's pool
        self._class_wind = any(self.af_of(sp).wind_launch_ms is not None or self.af_of(sp).wind_recall_ms is not None
                               for sp in self.team)                     # per-class wind limits in this team
        self.slot_free = [0.0] * (lg.charge_slots or sum(1 for sp in self.team if not self.is_tether(sp)))
        self.prior = s.wp["prior"]                       # the team's prior (scenarios may replace it)
        if ipp_offset is not None:                       # remote base: base stays at the origin, IPP moved by (dx, dy) m
            self.prior = shift_prior(self.prior, *ipp_offset)
        self.ipp = tuple(map(float, ipp_offset)) if ipp_offset is not None else (0.0, 0.0)   # category prior + reporting
        sp = subj_prm or SU.SubjectParams()
        self.category = None
        pre = []
        if sp.behavior:
            from optsearch.world import behavior as BH
            self.category = BH.draw_category(np.random.default_rng([int(seed), 11]), lam=BH.site_lambda(sid))
            self.prior = category_prior(self.prior, BH.CATS[self.category], self.ipp)   # team knows who is lost
            S_ = self.cond.series
            if S_ and S_.get("k0", 0) > 0:
                pre = [BH.Hour.from_series(S_, k, self.cond.season, CO.WIND_UNDER_FRAC) for k in range(S_["k0"])]
        if truth is not None:                            # the planners keep self.prior; the subject is drawn from the truth
            self._prior_true = true_prior(self.prior, truth, self.ipp)
        self.subject = SU.Subject(s, self.rng, sp, prior=self.prior_true, category=self.category, pre_hours=pre)
        self.conceal = self.rng.uniform(0.5, 1.0)        # persistent concealment of this subject (ASSUMED)
        self.review = review or RV.Review()
        self._chip_p = {}                                # evaluation only: true packet id -> p_look (review.REV_RECALL_B)
        self.review.chip_p = self._chip_p
        self.chunks = [[] for _ in range(self.N)]
        self.know = [Knowledge(self.N, self.chunks) for _ in range(self.N + 1)]    # index N = base
        self.t = 0
        self.t_max = t_max
        self.contrast = contrast_c
        self.night = self.cond.night
        self.c_loss_s = c_loss_s
        self.c_fd_s = c_fd_s
        self.v_miss_s = v_miss_s
        self.blank = blank    # EVALUATION ONLY: the true subject can never be detected, so the mission runs the full horizon
                              # and pos_curve / etd_rb measure the search plan itself (the trajectory before a first true
                              # detection is identical to this counterfactual). Never a world assumption.
        self.comm = comm      # DIAGNOSTIC: 'real' (world) | 'perfect' (all airborne nodes + base linked) | 'none' (base contact on the ground only)
        self.inject = dict(inject or {})                 # {t: drone index}: silent mid-flight failure (B4)
        self.fade_bad = {}
        self.shadow = {}
        self.adj = np.zeros((self.N + 1, self.N + 1), bool)
        self.gput = np.zeros((self.N + 1, self.N + 1))
        self.done = False
        self.t_found = None
        self.false_dispatch = 0
        self._god = None                                 # evaluation only: all looks of all drones (POS(t) record)
        self.pos_curve = []
        self._act = []                                   # evaluation only: (t, latency, wait, dropped) per POS record
        self._act_m = None
        self._act_true_scores = []
        self.pkt_id = 0
        self.events = []
        self.stats = dict(dist_under=0.0, dist_above=0.0, lost=0, dets_true=0, dets_false=0, delivered=0)

    @property
    def prior_true(self):
        """EVALUATION ONLY (never read by a planner; tests/test_prior_truth.py greps plan/ and belief/): the subject's
        true in-grid distribution. truth None -> self.prior itself (read live, so a scenario that replaces w.prior keeps
        scoring against it, as before); else true_prior(team prior, truth) fixed at construction."""
        return self.prior if self._prior_true is None else self._prior_true

    # ---- per-drone class accessors (see the class docstring) ----------------------------------------------------
    def _spec_of(self, x):
        if isinstance(x, (int, np.integer)):
            return self.team[int(x)]
        return getattr(x, "spec", x)                      # Drone -> its spec; DroneSpec as is; other objects -> default

    def _ckey(self, x):
        if isinstance(x, (int, np.integer)):
            return self._tkeys[int(x)]
        if isinstance(x, Drone):
            return self._tkeys[x.i]
        return self._ckey_spec(getattr(x, "spec", x))

    def _ckey_spec(self, sp):
        k = (getattr(sp, "airframe", "A") or "A", getattr(sp, "compute", None))
        ld = D.det_load(getattr(sp, "cams", ()))
        return k if ld == 1.0 else k + (ld,)                # tiled cameras load the computer (v_safe latency)

    def cls_of(self, x):
        k = self._ckey(x)
        c = self._cls.get(k)
        if c is None:
            c = self._cls[k] = F.resolve_class(k[0], k[1], af=self.af if k[0] == "A" else None,
                                               nav=self.nav if k[0] == "A" else None,
                                               det_load=k[2] if len(k) > 2 else 1.0)
        return c

    def af_of(self, x):
        return self.cls_of(x).af

    def nav_of(self, x):
        return self.cls_of(x).nav

    def is_fixed_wing(self, x):
        return self.af_of(x).fw is not None

    def is_tether(self, x):
        return self.af_of(x).tether is not None

    def bands_of(self, x):
        return self.af_of(x).bands

    def cams_of(self, x):
        return tuple(self._spec_of(x).cams)

    def v_range_of(self, x):
        a = self.af_of(x)
        return (a.fw.v_min, a.fw.v_max) if a.fw is not None else (0.0, a.v_max)

    def pack_j_of(self, x):
        k = self._ckey(x)
        if k == DEFAULT_KEY:
            return self.pack_j
        a = self.cls_of(x).af
        return F.usable_j(a) * self.cond.cap_factor if a.tether is None else float("inf")

    def vsafe_of(self, x, det_on=1.0):
        k = self._ckey(x)
        vs = self._vs.get(k)
        if vs is None:
            c = self.cls_of(x)
            vs = self._vs[k] = {1.0: F.v_safe(self.n_t, self.d_t, c.af, c.nav, 1.0),
                                0.0: F.v_safe(self.n_t, self.d_t, c.af, c.nav, 0.0)}
        return vs[det_on]

    def hover_w_of(self, x, wind=0.0):
        return F.hover_w(self.af_of(x), wind)

    def power_w_of(self, x, v, band=None):
        """flight power at airspeed v; band 'above' applies the class's above-canopy multiplier (af.p_above_mult)."""
        a = self.af_of(x)
        p = F.power_w(v, a)
        return p * a.p_above_mult if band == "above" and a.p_above_mult != 1.0 else p

    def charge_rate_of(self, x):
        lg, a = self.cond.logistics, self.af_of(x)
        return lg.charge_w * lg.charge_eff if a.charge_s_full is None else a.battery_wh * 3600.0 / a.charge_s_full

    def pack_eta_of(self, x):
        pool = self.pack_pools.get(self.af_of(x).name, [])
        return min(pool) if pool else float("inf")

    def set_role(self, i, role):
        """planner-assigned role (searcher | relay | anchor); store-and-forward reads it. Must be legal for the
        airframe (af.roles), else clamped and counted. Perching still needs spec.perch."""
        if role not in self.af_of(i).roles:
            self._clamp(i, "role")
            return
        self.role_now[i] = role

    def _agl_d(self, d, band):
        """flight height of drone d in band (agl_for; a tether caps it at its length)."""
        h = self.agl_for(band, d.x, d.y)
        t = self.af_of(d).tether
        return min(h, t.h_max_m) if t is not None and band == "above" else h

    def _clamp(self, i, what):
        self.stats["clamps"] = self.stats.get("clamps", 0) + 1
        self.events.append((self.t, "clamp", i, what))

    # ------------------------------------------------------------------------------------------------------------
    def agl_for(self, band, x, y):
        if band == "under":
            return UNDER_AGL
        if band == "above":
            r, c = S.Site.xy_cell(x, y)
            return float(self.canopy_top[r, c]) + ABOVE_CLEAR
        return 0.5 if band == "ground" else BASE_MAST

    def transit_cost(self, d, new_band):
        """time (s) and energy (J) to change band at the drone's position: horizontal flight to the nearest canopy gap
        (under canopy at v_safe when climbing out, above at cruise when descending in; none if the cell has a gap or
        the drone is on the ground at the base clearing), then the vertical leg."""
        r, c = S.Site.xy_cell(d.x, d.y)
        af = self.af_of(d)
        dh = abs(self._agl_d(d, new_band) - d.agl)
        t_v = dh / V_CLIMB
        if af.tether is not None:                                # ground power: time only (+ deploy from the ground)
            return t_v + (af.tether.setup_s if d.band == "ground" else 0.0), 0.0
        if af.fw is not None:                                    # VTOL launch: vertical climb + transition, half of
            fw = af.fw                                           # the take-off + landing energy (landing: step())
            if (d.band == "ground") != (new_band == "ground"):
                return t_v + fw.t_transition_s, 0.5 * fw.e_vtol_j
            return t_v, 0.0
        e = F.climb_j(dh if new_band != "under" else 0.0, af) + float(F.power_w(0.0, af)) * t_v
        if d.band in ("under", "above") and new_band in ("under", "above"):
            dg = float(self.dist_gap[r, c])
            v_h = float(self.vsafe_of(d, 0.0)[r, c]) / TORTUOSITY if d.band == "under" else 8.0
            t_h = dg / max(v_h, 0.3)
            return t_v + t_h, e + float(F.power_w(v_h, af)) * t_h
        return t_v, e

    def set_plan(self, i, plan):
        d = self.drones[i]
        if not d.alive or self.t < d.swap_until or (d.failsafe and plan.tag != "failsafe"):
            return
        if WX_HOLD_GUARD and d.band == "ground" and d.wx_hold:  # weather hold: no launch (W23 F1: the hold re-arms
            return                                             # swap_until at the minute, after decide() ran)
        af = self.af_of(i)
        if af.tether is not None:                              # pinned at the base, above, relay only
            land = plan.on_arrival == "land"
            pin = Plan([(0.0, 0.0)], band="above", speed=1.0, sense=False, on_arrival="land" if land else "hover",
                       tag=plan.tag)
            if plan.band != "above" or plan.sense or any(math.hypot(x, y) > 1.0 for x, y in plan.wps):
                self._clamp(i, "tether")
            plan = pin
        else:
            if plan.band in ("under", "above") and plan.band not in af.bands:
                self._clamp(i, f"band:{plan.band}")
                plan = replace(plan, band=af.bands[0])
            if plan.on_arrival == "perch" and not af.perch_ok:
                self._clamp(i, "perch")
                plan = replace(plan, on_arrival="hover")
        if d.perched and (plan.on_arrival != "perch" or plan.wps[-1] != d.plan.wps[-1]):
            d.perched = False; d.perch_t = 0.0
            if d.band == "above":
                d.agl = self._agl_d(d, "above")
        elif not d.perched:
            d.perch_t = 0.0
        new_band = plan.band
        pend = TRANSIT_ONCE and d.transit_s > 0 and d.tr_band is not None   # an earlier plan's unfinished transit
        if pend and new_band == d.tr_band:
            pass                                               # same target: keep its progress, no second charge
        elif d.band != new_band:
            if pend and d.tr_t > 0:                            # new target: refund the unflown share of the old one
                d.energy += d.tr_e * min(d.transit_s / d.tr_t, 1.0)
            t_tr, e_tr = self.transit_cost(d, new_band)
            d.transit_s = t_tr
            d.energy -= e_tr
            d.tr_band, d.tr_e, d.tr_t = new_band, e_tr, t_tr
        d.plan, d.wp_i = plan, 0
        self.know[i].last_plan[i] = plan
        self.events.append((self.t, "plan", i, plan.tag))

    # ------------------------------------------------------------------------------------------------------------
    def _move(self, d):
        if not d.alive or d.plan is None or self.t < d.swap_until:
            return 0.0
        p = d.plan
        if d.transit_s > 0:
            d.transit_s -= 1.0
            if d.transit_s <= 0:
                d.tr_band = None
                if {d.band, p.band} == {"under", "above"} and self.rng.random() < P_CLIMB_FAIL:
                    if self.rng.random() < P_CRASH:
                        self._lose(d, "climb")
                        return 0.0
                    self.stats["aborts"] = self.stats.get("aborts", 0) + 1
                d.band = p.band
                d.agl = self._agl_d(d, p.band)
                if p.band == "above":                           # open sky: GNSS fix resets drift (PENDING sd)
                    d.err[:] = self.rng.normal(0, 2.0, 2); d.drift_sd = 2.0; d.drift_var = 4.0; d.leg_drift = 0.0; d.bias_left = 0.0
            return 0.0
        af = self.af_of(d)
        if af.tether is not None:                                # pinned at the base: no horizontal motion
            d.wp_i = len(p.wps)
            return 0.0
        if d.turn_s > 0:                                         # fixed wing turning onto the next leg
            d.turn_s -= 1.0
            d.energy -= float(F.power_w(min(max(p.speed, af.fw.v_min), af.fw.v_max), af))
            return 0.0
        if d.wp_i >= len(p.wps):
            if p.on_arrival == "perch" and d.spec.perch and not d.perched:
                d.perch_t = getattr(d, "perch_t", 0.0) + 1.0
                if d.perch_t >= PERCH_S:
                    d.perched = True
                    r, c = S.Site.xy_cell(d.x, d.y)
                    d.agl = float(self.canopy_top[r, c])          # antenna at crown top
                    self.events.append((self.t, "perched", d.i))
            return 0.0
        bx, by = d.believed
        tx, ty = p.wps[d.wp_i]
        r, c = S.Site.xy_cell(d.x, d.y)
        if d.band == "under":
            vs = float(self.vsafe_of(d, 1.0 if p.sense else 0.0)[r, c])
            v = min(p.speed, vs)                                 # commanded (capped): sets the hazard
            v_fly = float(F.realized_speed(p.speed, vs))         # flown along the path (Karhunen Table 3, W13 F2)
            v_eff = v_fly / TORTUOSITY
        dx, dy = tx - bx, ty - by
        dist = math.hypot(dx, dy)
        wx, wy = self.cond.wind_vec(d.band)
        if af.fw is not None:                                    # fixed wing: airspeed held in [v_min, v_max]
            v_air_fw = min(max(p.speed, af.fw.v_min), af.fw.v_max)
            vs = af.fw.v_max
            v = F.ground_speed(v_air_fw + math.hypot(wx, wy), dx / max(dist, 1e-9), dy / max(dist, 1e-9), wx, wy,
                               v_air_fw)
            v_eff = v
        elif d.band != "under":                                  # airspeed capped at v_max: wind costs ground speed
            vs = af.v_max
            v = F.ground_speed(min(p.speed, af.v_max), dx / max(dist, 1e-9), dy / max(dist, 1e-9), wx, wy,
                               af.v_max)
            v_eff = v
        step = min(v_eff, dist)
        if dist > 1e-6:
            mx, my = dx / dist * step, dy / dist * step
        else:
            mx = my = 0.0
        if step >= dist - 1e-6:
            d.wp_i += 1
            if af.fw is not None and d.wp_i < len(p.wps) and dist > 1e-6:   # turn onto the next leg (radius R)
                nx_, ny_ = p.wps[d.wp_i]
                h0, h1 = math.atan2(dy, dx), math.atan2(ny_ - ty, nx_ - tx)
                dpsi = abs((h1 - h0 + math.pi) % (2 * math.pi) - math.pi)
                d.turn_s = float(round(af.fw.turn_radius(v_air_fw) * dpsi / v_air_fw))   # arc time, whole steps
        # drift under canopy: bias-like growth (ForVis/Liu: % of path)
        if d.band == "under" and step > 0:
            if d.bias_left <= 0:
                a = self.rng.uniform(0, 2 * np.pi); d.bias = np.array([math.cos(a), math.sin(a)])
                d.bias_left = F.DRIFT_CORR_M                       # direction persists ~1 km (Zhou logs, Liu loop; W13)
                d.drift_var += d.leg_drift ** 2; d.leg_drift = 0.0
            d.err += F.DRIFT_FRAC * step * TORTUOSITY * d.bias
            d.bias_left -= step
            d.leg_drift += F.DRIFT_FRAC * step * TORTUOSITY
            d.drift_sd = math.sqrt(d.drift_var + d.leg_drift ** 2)
        nx, ny = d.x + mx, d.y + my
        lim = (S.C0 - 1) * S.RES
        d.x, d.y = float(np.clip(nx, -lim, lim)), float(np.clip(ny, -lim, lim))
        if d.band == "above" and not d.perched:
            d.agl = self._agl_d(d, "above")
        # energy: rotor power at airspeed (ground velocity minus the wind in this band); fixed wing: at its airspeed
        v_air = v_fly if d.band == "under" else v
        if step > 0 and dist > 1e-6:
            vgx, vgy = dx / dist * v_air, dy / dist * v_air
        else:
            vgx = vgy = 0.0
        if af.fw is not None:
            d.energy -= float(F.power_w(v_air_fw, af))
        elif af.p_above_mult != 1.0 and d.band == "above":
            d.energy -= float(F.power_w(math.hypot(vgx - wx, vgy - wy), af)) * af.p_above_mult
        else:
            d.energy -= float(F.power_w(math.hypot(vgx - wx, vgy - wy), af))
        # collision hazard
        if d.band == "under" and step > 0:
            h = float(F.hazard_per_m(v, vs)) * step * TORTUOSITY
            if self.rng.random() < h:
                if self.rng.random() < P_CRASH:
                    self._lose(d, "collision")
                else:
                    self.events.append((self.t, "abort", d.i))
                    self.stats["aborts"] = self.stats.get("aborts", 0) + 1
                    d.failsafe = False
                    self.set_plan(d.i, Plan([(0.0, 0.0)], band="above", speed=8.0, sense=False, on_arrival="land",
                                            tag="failsafe"))
                    d.failsafe = True
        if d.band == "under":
            self.stats["dist_under"] += step * TORTUOSITY
        else:
            self.stats["dist_above"] += step
        return v_fly if d.band == "under" else v              # camera travel per step: blur and looks (_sense)

    def _lose(self, d, cause):
        d.alive = False
        d.lost_cause = cause
        self.stats["lost"] += 1
        self.events.append((self.t, "lost", d.i, cause))

    # ------------------------------------------------------------------------------------------------------------
    def _sense(self, d, v):
        if (not d.alive or d.plan is None or not d.plan.sense or d.transit_s > 0 or d.band not in ("under", "above")
                or d.turn_s > 0):
            return
        d.seen_view += v
        d.view_age = getattr(d, "view_age", 0.0) + 1.0
        if d.seen_view >= DELTA_VIEW:              # whole looks per DELTA_VIEW of camera travel; the fraction carries over
            k = math.floor(d.seen_view / DELTA_VIEW)
            n_looks = float(min(k, FPS_MAX))       # frames beyond FPS_MAX per step are not taken
            d.seen_view -= k * DELTA_VIEW
            d.view_age = 0.0
        elif d.view_age >= T_VIEW:                 # hovering / slow: a new look after T_VIEW s at the same view
            n_looks = 1.0
            d.view_age = 0.0
        else:
            return
        sb = _FAR if self.blank else self.subject
        for cam in d.spec.cams:
            if self.night and D.mod_of(cam) == "rgb":
                continue
            if d.band == "under":
                self._look_under(d, v, cam, n_looks, sb)
            else:
                self._look_above(d, v, cam, n_looks, sb)

    def _heading(self, d):
        p = d.plan
        if p and d.wp_i < len(p.wps):
            bx, by = d.believed
            tx, ty = p.wps[d.wp_i]
            return math.atan2(ty - by, tx - bx)
        return 0.0

    def _look_under(self, d, v, cam, n_looks, sb):
        hfov = math.radians(D.CAMS[cam]["hfov"])
        hd = self._heading(d)
        # truth: subject
        dx, dy = sb.x - d.x, sb.y - d.y
        rng_ = math.hypot(dx, dy)
        if 1.0 < rng_ < R_DET_UNDER + v and abs((math.atan2(dy, dx) - hd + math.pi) % (2 * math.pi) - math.pi) < hfov / 2:
            k = int(round(n_looks))
            for j in range(k):                       # each look from its own camera position along this step
                back = v * (k - 1 - j) / max(k, 1)
                cx, cy = d.x - back * math.cos(hd), d.y - back * math.sin(hd)
                rj = math.hypot(sb.x - cx, sb.y - cy)
                if not (1.0 < rj < R_DET_UNDER):
                    self._track_look(d, cam, False, 0.0)
                    continue
                vis = self.trunks.vis_under(cx, cy, sb.x, sb.y) * self._conceal()
                p = float(D.p_frame(D.px_on_target(rj, cam), vis, D.blur_px(v, rj, cam), cam, self.contrast, b0_off=self.cond.b0("under") + self.subject.thermal_offset(),
                                    band="under"))
                p = self._pass_p(d, cam, p)
                if self._track_look(d, cam, self.rng.random() < p, p):
                    self._detect(d, sb.x, sb.y, True, p, cam)
                    break
        else:
            self._track_look(d, cam, False, 0.0, n=int(round(n_looks)))
        # false alarms that survive track confirmation: transient share (fresh position per look) + persistent objects
        fa = D.fa_confirmed_per_look(cam, "under", 1.0) * n_looks
        if self.clutter_share > 0.0:
            fa = fa * (1.0 - self.clutter_share)
            self._clutter_look(d, v, cam, n_looks, "under", hd, hfov)
        if self.rng.random() < fa:
            a = hd + self.rng.uniform(-hfov / 2, hfov / 2); rr = self.rng.uniform(5, R_DET_UNDER)
            self._detect(d, d.x + rr * math.cos(a), d.y + rr * math.sin(a), False, 0.0, cam)
        # look log: pass-level, written in step() (belief/passlog.py)

    def _look_above(self, d, v, cam, n_looks, sb):
        hfov = math.radians(D.CAMS[cam]["hfov"])
        bx, by = d.believed
        hgt = d.agl
        if hgt < 3.0:                                   # perched on an opening / near the ground: no nadir footprint
            return
        w = 2 * hgt * math.tan(hfov / 2)               # cross-track footprint (640 px across track)
        la = D.aspect(cam, FRAME_ASPECT) * w / 2       # along-track half-length (512 px along track; tiers: own aspect)
        if math.hypot(sb.x - d.x, sb.y - d.y) < math.hypot(w / 2, la) + v:
            hd = self._heading(d)
            ux, uy = math.cos(hd), math.sin(hd)
            k = int(round(n_looks))
            for j in range(k):
                back = v * (k - 1 - j) / max(k, 1)
                cx, cy = d.x - back * ux, d.y - back * uy
                ex, ey = sb.x - cx, sb.y - cy           # footprint yaws with the airframe (nadir, gimbal-locked yaw)
                if not (abs(-ex * uy + ey * ux) < w / 2 and abs(ex * ux + ey * uy) < la):
                    self._track_look(d, cam, False, 0.0)
                    continue
                sr, sc = S.Site.xy_cell(sb.x, sb.y)
                vis = GEO.vis_above(self.site, (cx, cy, hgt), sb.x, sb.y,
                                    kappa=float(self.kappa_true[sr, sc])) * self._conceal()
                p = float(D.p_frame(D.px_on_target(hgt, cam), vis, D.blur_px(v, hgt, cam), cam, self.contrast, b0_off=self.cond.b0("above") + self.subject.thermal_offset(),
                                    band="above"))
                p = self._pass_p(d, cam, p)
                if self._track_look(d, cam, self.rng.random() < p, p):
                    self._detect(d, sb.x, sb.y, True, p, cam)
                    break
        else:
            self._track_look(d, cam, False, 0.0, n=int(round(n_looks)))
        r0, c0 = S.Site.xy_cell(d.x, d.y)
        fa = D.fa_confirmed_per_look(cam, "above", float(self.site.cells["cover"][r0, c0])) * n_looks
        if self.clutter_share > 0.0:
            fa = fa * (1.0 - self.clutter_share)
            self._clutter_look(d, v, cam, n_looks, "above", self._heading(d), hfov, w=w, la=la)
        if self.rng.random() < fa:
            hd = self._heading(d); a, b = self.rng.uniform(-la, la), self.rng.uniform(-w / 2, w / 2)
            self._detect(d, d.x + a * math.cos(hd) - b * math.sin(hd), d.y + a * math.sin(hd) + b * math.cos(hd),
                         False, 0.0, cam)
        # look log: pass-level, written in step() (belief/passlog.py)

    def _log_miss(self, d, cr, cc, lm):
        k = (cr * S.N + cc).ravel()
        for kk, val in zip(k.tolist(), lm.ravel().tolist()):
            d.miss[kk] = d.miss.get(kk, 0.0) + val

    def _pass_p(self, d, cam, p_marg):
        """correlated looks within one pass over the subject: a per-pass logit random effect z ~ N(0, SIGMA_PASS^2)
        (AOS forest thermal sequences: P(>= 1 hit in 6 looks) 0.72 vs 0.94 independent; sigma 2 reproduces 0.72 / 0.88
        at 6 / 16 looks). The fitted p_frame is the marginal, so the conditional logit is scaled by sqrt(1 + 0.346 s^2).
        A new pass starts after T_PASS s out of view."""
        if D.SIGMA_PASS <= 0:
            return p_marg
        ps = d.__dict__.setdefault("pass", {})
        z, t_last = ps.get(cam, (0.0, -1e9))
        if self.t - t_last > D.T_PASS:
            z = float(self.rng.normal(0.0, D.SIGMA_PASS))
        ps[cam] = (z, self.t)
        pm = min(max(p_marg, 1e-9), 1 - 1e-9)
        eta = math.log(pm / (1 - pm)) * math.sqrt(1 + 0.346 * D.SIGMA_PASS ** 2) + z
        return 1.0 / (1.0 + math.exp(-eta))

    def _track_look(self, d, cam, hit, p, n=1):
        """onboard tracker on the true subject: a hit confirms if another hit came within the last M_CONFIRM looks."""
        tr = d.__dict__.setdefault("trk", {})
        left = tr.get(cam, 0)
        if hit:
            if left > 0:
                tr[cam] = 0
                return True
            tr[cam] = D.M_CONFIRM
            return False
        tr[cam] = max(0, left - n)
        return False

    # ---- persistent clutter (world v1.1; see CLUTTER_*) --------------------------------------------------------
    def _clutter_block(self, br, bc):
        blk = self._clut_blocks.get((br, bc))
        if blk is not None:
            return blk
        xs, ys, us, ids, cov, rho = [], [], [], [], [], []
        cover = self.site.cells["cover"]
        for r in range(br * CLUTTER_BLOCK, min((br + 1) * CLUTTER_BLOCK, S.N)):
            for c in range(bc * CLUTTER_BLOCK, min((bc + 1) * CLUTTER_BLOCK, S.N)):
                g = np.random.default_rng([self._seed, 17, r, c])          # own stream per cell: order-free
                cv = float(cover[r, c])
                rh = CLUTTER_RHO["forest" if cv >= 0.5 else "open"]
                n = int(g.poisson(rh * S.RES * S.RES))
                if n == 0:
                    continue
                x0, y0 = (c - S.C0) * S.RES, (S.C0 - r) * S.RES
                xs.append(x0 + (g.random(n) - 0.5) * S.RES)
                ys.append(y0 + (g.random(n) - 0.5) * S.RES)
                us.append(g.random((n, 2)))                               # rank per modality: thermal, rgb
                ids.append((r * S.N + c) * 100000 + np.arange(n))
                cov.append(np.full(n, cv))
                rho.append(np.full(n, rh))
        if xs:
            blk = tuple(np.concatenate(a) for a in (xs, ys, us, ids, cov, rho))
        else:
            blk = (np.zeros(0), np.zeros(0), np.zeros((0, 2)), np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0))
        self.clutter_stats["objects"] += len(blk[0])
        self._clut_blocks[(br, bc)] = blk
        return blk

    def clutter_objects(self, x0, y0, rad):
        """evaluation only: candidate clutter objects in the blocks covering the square of half-size rad around
        (x0, y0): (x, y, u[:, thermal|rgb], id, cell cover, rho)."""
        r_lo, c_lo = S.Site.xy_cell(x0 - rad, y0 + rad)
        r_hi, c_hi = S.Site.xy_cell(x0 + rad, y0 - rad)
        bl = [self._clutter_block(br, bc) for br in range(r_lo // CLUTTER_BLOCK, r_hi // CLUTTER_BLOCK + 1)
              for bc in range(c_lo // CLUTTER_BLOCK, c_hi // CLUTTER_BLOCK + 1)]
        if len(bl) == 1:
            return bl[0]
        return tuple(np.concatenate([b[k] for b in bl]) for k in range(6))

    _CLUT_PP = {}

    def _clutter_pc(self, cam, n_view):
        """per-pass confirm probability of an eligible object: CLUTTER_PC, or (None) P(>= 2 hits) over the looks in
        view at per-look firing CLUTTER_Q with the per-pass random effect (detect.pass_pod)."""
        if CLUTTER_PC is not None:
            return CLUTTER_PC
        mod = D.mod_of(cam)
        n = int(min(max(round(n_view), 2), 60))
        key = (mod, n, D.SIGMA_PASS, CLUTTER_Q[mod])
        if key not in World._CLUT_PP:
            World._CLUT_PP[key] = float(D.pass_pod(np.full(n, CLUTTER_Q[mod])))
        return World._CLUT_PP[key]

    def _clutter_look(self, d, v, cam, n_looks, band, hd, hfov, w=None, la=None):
        """persistent clutter seen by one look step (see CLUTTER_*). Draws only from self._clut_rng."""
        dx = max(DELTA_VIEW, v / max(n_looks, 1.0))            # metres of camera travel per look this step
        if band == "under":
            h = min(hfov / 2, math.pi / 2)
            width = 2 * R_DET_UNDER * math.sin(h)
            n_view = _sector_chord(R_DET_UNDER, h) / dx
            X, Y, U, I, C, RH = self.clutter_objects(d.x, d.y, R_DET_UNDER + 1.0)
            ex, ey = X - d.x, Y - d.y
            rr = np.hypot(ex, ey)
            ok = (rr > 1.0) & (rr < R_DET_UNDER)
            bearing = np.arctan2(ey, ex)

            def view(hh):
                return ok & (np.abs((bearing - hh + math.pi) % (2 * math.pi) - math.pi) < hfov / 2)
        else:
            width = w
            n_view = 2 * la / dx
            X, Y, U, I, C, RH = self.clutter_objects(d.x, d.y, math.hypot(w / 2, la) + v + 1.0)
            ex, ey = X - d.x, Y - d.y

            def view(hh):
                ux, uy = math.cos(hh), math.sin(hh)
                al = ex * ux + ey * uy
                return (np.abs(-ex * uy + ey * ux) < w / 2) & (al < la) & (al > -la - v)   # footprint swept this step
        hd0 = self._clut_hd.get((d.i, cam))
        self._clut_hd[(d.i, cam)] = hd
        m = view(hd)
        if not m.any():
            return
        pc = self._clutter_pc(cam, n_view)
        fa_f = D.fa_confirmed_per_look(cam, band, 1.0)
        fa_o = D.fa_confirmed_per_look(cam, band, 0.0)
        cv = C[m]
        wf = np.ones_like(cv) if band == "under" else np.clip((cv - 0.3) / 0.4, 0.0, 1.0)   # as fa_confirmed_per_look
        phi = self.clutter_share * (wf * fa_f + (1 - wf) * fa_o) / (RH[m] * width * dx * pc)
        el = U[m, 0 if D.mod_of(cam) == "thermal" else 1] < phi
        if not el.any():
            return
        self.clutter_stats["cap"] += int(np.sum(el & (phi > 1.0)))
        if (not CLUTTER_TURN_FILL and hd0 is not None
                and abs((hd - hd0 + math.pi) % (2 * math.pi) - math.pi) > CLUTTER_TURN_TOL):
            rot = ~view(hd0)[m][el]                            # in view only because the heading changed
        else:
            rot = np.zeros(int(el.sum()), dtype=bool)
        st = self._clut_pass.setdefault((d.i, cam), {})
        for ox, oy, oid, ro in zip(X[m][el].tolist(), Y[m][el].tolist(), I[m][el].tolist(), rot.tolist()):
            t_last = st.get(oid)
            st[oid] = self.t
            if t_last is not None and self.t - t_last <= D.T_PASS:
                continue                                       # same pass: the tracker already decided
            if ro:
                continue                                       # rotation fill: pass starts without a draw
            p = pc
            if CLUTTER_TAU_S and oid in self._clut_first:
                p *= math.exp(-(self.t - self._clut_first[oid]) / CLUTTER_TAU_S)
            if self._clut_rng.random() < p:
                self._clut_first.setdefault(oid, self.t)
                self.clutter_obj[self.pkt_id] = oid
                self.clutter_stats["tracks"] += 1
                self._detect(d, ox, oy, False, 0.0, cam, rng=self._clut_rng)

    def _detect(self, d, x, y, true, p, cam="rgb", rng=None):
        rng = self.rng if rng is None else rng
        sd = max(d.drift_sd, 2.0)
        est = (x - d.err[0] + rng.normal(0, 3.0), y - d.err[1] + rng.normal(0, 3.0))
        conf = float(rng.beta(2 + 6 * p, 3)) if true else float(rng.beta(2, 4))
        if true:
            self._chip_p[self.pkt_id] = float(p)
        pkt = dict(id=self.pkt_id, t=self.t, src=d.i, est=est, sd=sd, conf=conf, true=true, bytes=B_DET, sent=0.0,
                   cam=cam, band=d.band, pos=d.believed)     # reporter's believed position (responder FA cover)
        self.pkt_id += 1
        d.held.append(pkt)
        self.know[d.i].dets[pkt["id"]] = pkt
        self.stats["dets_true" if true else "dets_false"] += 1
        self.events.append((self.t, "det", d.i, true, round(conf, 2)))

    # ------------------------------------------------------------------------------------------------------------
    def _node_pos(self, k):
        if k == self.N:
            return 0.0, 0.0, BASE_MAST
        d = self.drones[k]
        return d.x, d.y, max(d.agl, 0.5)

    def _pl(self, a, b):
        ka = self._key(a); kb = self._key(b)
        key = (ka, kb) if ka <= kb else (kb, ka)
        v = self.pl_cache.get(key)
        if v is None:
            (xa, ya, ha), (xb, yb, hb) = self._node_pos(a), self._node_pos(b)
            v = float(self.links.path_loss([[xa, ya]], ha, [[xb, yb]], hb)[0])
            self.pl_cache[key] = v
        return v

    def _key(self, k):
        x, y, h = self._node_pos(k)
        r, c = S.Site.xy_cell(x, y)
        return (int(r), int(c), int(round(h / 5.0)))

    def _links(self):
        nodes = [k for k in range(self.N) if self.drones[k].alive and self.drones[k].transit_s <= 0
                 and self.drones[k].band != "ground"] + [self.N]
        # drones at the base (ground / swapping) are connected to it by cable/near field
        self.adj[:] = False; self.gput[:] = 0
        for k in range(self.N):
            d = self.drones[k]
            if d.alive and (d.band == "ground" or self.t < d.swap_until) and math.hypot(d.x, d.y) < 30:
                self.adj[k, self.N] = self.adj[self.N, k] = True; self.gput[k, self.N] = self.gput[self.N, k] = 1e6
        if self.comm == "perfect":
            for a in nodes:
                for b in nodes:
                    if a != b:
                        self.adj[a, b] = True; self.gput[a, b] = 1e6
            return
        if self.comm == "none":
            return
        for ii, a in enumerate(nodes):
            for b in nodes[ii + 1:]:
                xa, ya, _ = self._node_pos(a); xb, yb, _ = self._node_pos(b)
                if math.hypot(xa - xb, ya - yb) > 4000:
                    continue
                rad = R.RADIOS[self.team[a].radio if a < self.N else self.team[b].radio]
                pl = self._pl(a, b)
                key = (a, b)
                bad = self.fade_bad.get(key, False)
                bad = (self.rng.random() < rad.p_gb * DT_LINK) if not bad else (self.rng.random() > rad.p_bg * DT_LINK)
                self.fade_bad[key] = bad
                sk = (self._key(a), self._key(b))
                sh = self.shadow.get(sk)
                if sh is None:
                    sh = self.shadow[sk] = self.rng.normal(0, rad.sigma_db)
                plt = pl + sh + self.rng.normal(0, rad.step_fade_db) + (rad.burst_db if bad else 0.0)
                g = float(rad.goodput(plt))
                if g > 0:
                    self.adj[a, b] = self.adj[b, a] = True
                    self.gput[a, b] = self.gput[b, a] = g

    def _components(self):
        n = self.N + 1
        comp = -np.ones(n, int); c = 0
        for s0 in range(n):
            if comp[s0] >= 0:
                continue
            st = [s0]; comp[s0] = c
            while st:
                u = st.pop()
                for v in np.nonzero(self.adj[u])[0]:
                    if comp[v] < 0:
                        comp[v] = c; st.append(v)
            c += 1
        return comp

    def _close_chunks(self):
        for k, d in enumerate(self.drones):
            if d.miss:
                self.chunks[k].append((np.fromiter(d.miss.keys(), int), np.fromiter(d.miss.values(), float), self.t))
                d.miss.clear()
            self.know[k].m[k] = len(self.chunks[k])

    def _exchange(self):
        self._close_chunks()
        comp = self._components()
        for cid in set(comp.tolist()):
            members = [k for k in range(self.N + 1) if comp[k] == cid and (k == self.N or self.drones[k].alive)]
            if len(members) <= 1:
                continue
            m = np.max([self.know[k].m for k in members], axis=0)
            dets = {}
            lc = np.max([self.know[k].last_contact for k in members], axis=0)
            src = np.argmax([self.know[k].last_contact for k in members], axis=0)
            rev = {}
            for k in members:
                dets.update(self.know[k].dets); rev.update(self.know[k].reviewed)
            for k in members:
                kn = self.know[k]
                kn.m[:] = m
                kn.dets.update(dets); kn.reviewed.update(rev)
                for j in range(self.N):
                    if j in members:
                        kn.last_contact[j] = self.t
                        kn.last_plan[j] = self.drones[j].plan
                        kn.last_pos[j] = self.drones[j].believed
                    elif lc[j] > kn.last_contact[j]:
                        o = self.know[members[src[j]]]
                        kn.last_contact[j] = lc[j]; kn.last_plan[j] = o.last_plan[j]; kn.last_pos[j] = o.last_pos[j]
            # detection packets: to the base if in this component (bottleneck goodput), else to a relay/anchor
            if self.N in members:
                budgets = self._airtime_budgets(members)
                for k in members:
                    if k == self.N:
                        continue
                    d = self.drones[k]
                    budget = budgets.get(k, 0.0)
                    while d.held and budget > 0:
                        pk = d.held[0]
                        need = pk["bytes"] - pk["sent"]
                        if need <= budget:
                            budget -= need; d.held.pop(0)
                            self.review.submit(self.t, pk); self.stats["delivered"] += 1
                            self._dlv.append(self.t - pk["t"])        # evaluation only: delivery latency
                            if pk["true"]:                         # evaluation only: true-chip scores (act metric)
                                self._act_true_scores.append(self.review.queue[-1][2])
                            self.events.append((self.t, "deliver", k, pk["true"]))
                        else:
                            pk["sent"] += budget; budget = 0
            else:
                holders = [k for k in members if k < self.N and self.role_now[k] in ("relay", "anchor")]
                if holders:
                    h = holders[0]
                    for k in members:
                        if k < self.N and k != h and self.role_now[k] == "searcher" and self.drones[k].held:
                            self.drones[h].held.extend(self.drones[k].held); self.drones[k].held.clear()

    def _route(self, k, members):
        """widest path from k to the base: list of hop goodputs (bit/s), [] if none (same search as _bottleneck)."""
        best = {k: float("inf")}; prev = {}; todo = [k]; seen = set()
        while todo:
            u = max(todo, key=lambda z: best[z]); todo.remove(u); seen.add(u)
            for v in members:
                if v not in seen and self.adj[u, v]:
                    w = min(best[u], self.gput[u, v])
                    if w > best.get(v, 0):
                        best[v] = w; prev[v] = u
                        if v not in todo:
                            todo.append(v)
        if self.N not in best:
            return []
        hops, v = [], self.N
        while v != k:
            u = prev[v]; hops.append(float(self.gput[u, v])); v = u
        return hops

    def _airtime_budgets(self, members):
        """bytes each sender in the base component may deliver this DT_LINK slot (W23 F6b). The component shares one
        channel (single-channel radios in one collision domain; spatial reuse ignored, ASSUMED): a byte sent over a
        path costs sum_h 8 / g_h s of airtime (every hop retransmits it), and the slot's DT_LINK s of airtime are
        shared max-min fair among the drones holding chips (a sender that needs less frees the rest). A lone
        sender on one hop gets g / 8 x DT_LINK bytes, as before; airtime of telemetry / belief exchange is not
        charged (B_TEL bytes, small)."""
        if not AIRTIME_SHARED:                                 # paper-world-v1: full bottleneck goodput per drone
            return {k: self._bottleneck(k, members) / 8.0 * DT_LINK for k in members
                    if k != self.N and self.drones[k].held}
        need, cost = {}, {}
        for k in members:
            if k == self.N or not self.drones[k].held:
                continue
            hops = self._route(k, members)
            if not hops or min(hops) <= 0:
                continue
            cost[k] = sum(8.0 / g for g in hops)
            need[k] = sum(pk["bytes"] - pk["sent"] for pk in self.drones[k].held) * cost[k]
        if not need:
            return {}
        if len(need) == 1:
            (k, nd), = need.items()
            hops = self._route(k, members)
            if len(hops) == 1:
                return {k: hops[0] / 8.0 * DT_LINK}           # lone sender, one hop: paper-world-v1 budget
            return {k: float("inf") if nd <= DT_LINK else DT_LINK / cost[k]}
        out, left, ks = {}, float(DT_LINK), sorted(need, key=lambda z: need[z])
        for n_left, k in zip(range(len(ks), 0, -1), ks):
            a = min(need[k], left / n_left)
            out[k] = float("inf") if a >= need[k] else a / cost[k]   # fully served: all held chips go
            left -= a
        return out

    def _bottleneck(self, k, members):
        # widest path to the base (small graphs: simple Dijkstra-like max-min)
        best = {k: float("inf")}; todo = [k]; seen = set()
        while todo:
            u = max(todo, key=lambda z: best[z]); todo.remove(u); seen.add(u)
            for v in members:
                if v not in seen and self.adj[u, v]:
                    w = min(best[u], self.gput[u, v])
                    if w > best.get(v, 0):
                        best[v] = w
                        if v not in todo:
                            todo.append(v)
        return best.get(self.N, 0.0)

    # ------------------------------------------------------------------------------------------------------------
    def step(self):
        if self.t % WEATHER_DT == 0:
            c = self.cond
            if c.series:                                            # weather cycle (real ERA5 window)
                c.advance(float(self.t))
            if self.subject.bs is not None:                         # subject behaviour under the current weather
                from optsearch.world import behavior as BH
                self.subject.behave(BH.Hour(temp_c=c.temp_c, sun_elev=c.sun_elev, precip_mm_h=c.precip_mm_h,
                                            wind_local_ms=c.wind_band("under"), rh=c.rh, season=c.season),
                                    WEATHER_DT / 60.0)
        if self.t % WEATHER_DT == 0 and self.cond.series:
            self.night = self.cond.night
            self.pack_j = F.usable_j(self.af) * self.cond.cap_factor   # packs charged/flown at the current temperature
            if self._class_wind:                                       # per-class wind limits (launch / recall)
                self._weather_by_class()
            else:
                for d in self.drones:
                    d.wx_hold = False
            if not self._class_wind and self.cond.grounded:            # weather recall: land everyone, hold launches
                self.stats["grounded_s"] = self.stats.get("grounded_s", 0) + WEATHER_DT
                for d in self.drones:
                    if not d.alive:
                        continue
                    if d.band in ("under", "above") and not d.perched and not d.failsafe:
                        self.set_plan(d.i, Plan([(0.0, 0.0)], band="above", speed=8.0, sense=False,
                                                on_arrival="land", tag="failsafe"))
                        d.failsafe = True
                        self.stats["weather_recalls"] = self.stats.get("weather_recalls", 0) + 1
                    elif d.band == "ground":
                        d.swap_until = max(d.swap_until, self.t + WEATHER_DT)
                        d.wx_hold = True
        if self.t in self.inject:
            d = self.drones[self.inject[self.t]]
            if d.alive and d.band in ("under", "above") and self.t >= d.swap_until:
                self._lose(d, "injected")
            elif d.alive:
                self.inject[self.t + 30] = d.i                # on the ground/swapping: retry 30 s later
        for d in self.drones:
            if not d.alive:
                continue
            if self.t < d.swap_until:
                continue
            if d.band == "ground" and d.plan is None:
                continue
            p0, band0, tr0 = d.believed, d.band, d.transit_s
            v = self._move(d)
            self._sense(d, v)
            if (d.alive and d.plan is not None and d.plan.sense and tr0 <= 0 and d.transit_s <= 0 and d.band == band0
                    and band0 in ("under", "above") and not d.perched and d.agl >= (3.0 if band0 == "above" else 0.0)):
                self.passlog.credit(d, p0, d.believed, band0,
                                    [c for c in d.spec.cams if not (D.mod_of(c) == "rgb" and self.night)])
            if d.perched:
                d.energy -= P_PERCH_W
            elif (d.band in ("under", "above") and d.plan is not None and d.wp_i >= len(d.plan.wps) and v == 0
                  and not d.landing):
                d.energy -= F.hover_w(self.af_of(d), math.hypot(*self.cond.wind_vec(d.band)))   # hover in wind / loiter
            if d.energy <= 0 and d.band != "ground":
                self._lose(d, "battery")
            elif NEG_ENERGY_CLAMP and d.energy < 0:            # on the ground below empty: a bookkeeping bug (W23 F1)
                self.neg_energy += 1
                self.events.append((self.t, "neg_energy", d.i, round(d.energy)))
                d.energy = 0.0
            # arrival at base with land: swap (fixed wing: VTOL back-transition and descent first)
            if d.plan is not None and d.plan.on_arrival == "land" and d.wp_i >= len(d.plan.wps) and d.transit_s <= 0:
                if math.hypot(d.x, d.y) < 30:
                    fw = self.af_of(d).fw
                    if fw is not None and not d.landing and d.band != "ground":
                        d.landing = True
                        d.transit_s = fw.t_transition_s + d.agl / V_CLIMB
                        d.energy -= 0.5 * fw.e_vtol_j
                        continue
                    d.landing = False
                    d.band, d.agl, d.plan = "ground", 0.0, None
                    d.failsafe = False
                    d.wx_hold = WX_HOLD_GUARD and self._wx_holds(d)
                    d.swap_until = self._swap_pack(d)
                    d.energy = self.pack_j_of(d)
                    d.err[:] = 0; d.drift_sd = 0.0; d.drift_var = 0.0; d.leg_drift = 0.0; d.bias_left = 0.0
        sb = self.subject
        if sb.responsive and sb.target is None and not sb.signalling:
            fl = [math.hypot(d.x - sb.x, d.y - sb.y) for d in self.drones
                  if d.alive and d.band in ("under", "above") and self.t >= d.swap_until]
            if fl and min(fl) < sb.p.hear_m:
                sb.respond(self._nearest_opening(sb.x, sb.y, sb.p.r_open_m))
        self.subject.step(1.0)
        if self.t % DT_LINK == 0:
            self._links()
            self._exchange()
            if self.t % POS_DT == 0:
                self._record_pos()
        for t_done, pk, ok in self.review.step(self.t, self.rng):
            self.events.append((self.t, "review", pk["src"], pk["true"], ok))
            self.know[self.N].reviewed[pk["id"]] = ok
            if ok and pk["true"] and self.t_found is None:
                self.t_found = t_done + RESP_NOTICE_S
                self.done = True
            elif ok and not pk["true"]:
                self.false_dispatch += 1
        self.t += 1
        if self.t >= self.t_max or not any(d.alive for d in self.drones):
            self.done = True

    def wind_limits_of(self, x):
        """(launch, recall) wind limits (m/s at flight altitude, compared with WIND_ABOVE_FRAC x u100 as the world's
        limit is); a class without its own values uses conditions.WIND_LIMIT for both."""
        a = self.af_of(x)
        return (CO.WIND_LIMIT if a.wind_launch_ms is None else a.wind_launch_ms,
                CO.WIND_LIMIT if a.wind_recall_ms is None else a.wind_recall_ms)

    def _wx_holds(self, d):
        """would the current weather hold this drone on the ground (launch limit / rain; world limit without classes)?"""
        if not self.cond.series:
            return False
        if not self._class_wind:
            return bool(self.cond.grounded)
        ll, _ = self.wind_limits_of(d)
        return bool(self.cond.precip_mm_h > CO.RAIN_LIMIT_MM_H or CO.WIND_ABOVE_FRAC * self.cond.wind_ms > ll)

    def _weather_by_class(self):
        """the weather recall of step() with per-class limits: airborne drones over their recall limit return and land,
        drones on the ground over their launch limit are held; rain over RAIN_LIMIT_MM_H grounds every class."""
        c = self.cond
        u = CO.WIND_ABOVE_FRAC * c.wind_ms
        rain = c.precip_mm_h > CO.RAIN_LIMIT_MM_H
        any_g = False
        for d in self.drones:
            if not d.alive:
                continue
            ll, lr = self.wind_limits_of(d)
            d.wx_hold = False
            if d.band in ("under", "above"):
                if (rain or u > lr) and not d.perched and not d.failsafe:
                    self.set_plan(d.i, Plan([(0.0, 0.0)], band="above", speed=8.0, sense=False,
                                            on_arrival="land", tag="failsafe"))
                    d.failsafe = True
                    self.stats["weather_recalls"] = self.stats.get("weather_recalls", 0) + 1
                any_g |= rain or u > lr
            elif d.band == "ground" and (rain or u > ll):
                d.swap_until = max(d.swap_until, self.t + WEATHER_DT)
                d.wx_hold = True
                any_g = True
        if any_g:
            self.stats["grounded_s"] = self.stats.get("grounded_s", 0) + WEATHER_DT

    def _etd_rb(self):
        """evaluation only: expected detection time censored at t_max under the POS(t) record, int_0^t_max (1 - POS) dt
        (POS held flat after the last record; a mission that ends early keeps its last POS to t_max)."""
        if not self.pos_curve:
            return float(self.t_max)
        t = np.array([0.0] + [a for a, _ in self.pos_curve] + [float(self.t_max)])
        q = np.array([0.0] + [b for _, b in self.pos_curve] + [self.pos_curve[-1][1]])
        return float(np.sum(np.diff(t) * (1.0 - q[:-1])))

    def _record_pos(self):
        """evaluation only (never read by a policy): SAR probability of success of every pass flown so far, against the
        true prior (prior_true), with the planner's calibrated pass model (calib_pod.py): POS(t) = 1 - sum prior * exp(M_all). A
        stationary-subject Rao-Blackwellisation of P(detected by t); lower variance than found / not found."""
        if self._god is None:
            self._god = Knowledge(self.N, self.chunks)
            p = np.asarray(self.prior_true, np.float64); self._god_prior = p / p.sum()
        self._god.m[:] = [len(c) for c in self.chunks]
        self.pos_curve.append((self.t, float(1.0 - (self._god_prior * np.exp(self._god.miss())).sum())))
        self._act.append((self.t,) + self._act_state())

    # ---- evaluation only: actionable time (never read by a policy; no RNG; no state change) ------------------------
    def _act_state(self):
        """(delivery latency L, review wait W0, dropped) for a hypothetical true chip detected now by the drones that
        gained POS since the previous record (weights: first-order credit sum prior x -log(1 - pd) of their new looks).
        L per drone: linked to the base -> chip bytes / bottleneck goodput; else its route home (climb-out transit +
        straight flight at RETURN_V). W0: expected wait from delivery now to the end of its review (Review queue state
        now, priority rule, 2 h drop); see _act_wait."""
        m_now = [len(c) for c in self.chunks]
        m_prev = self._act_m or [0] * self.N
        self._act_m = m_now
        p = self._god_prior.ravel()
        wts = np.zeros(self.N)
        for j in range(self.N):
            for kk, vv, _ in self.chunks[j][m_prev[j]:m_now[j]]:
                wts[j] += float(-(p[kk] * vv).sum())
        lat = 0.0
        if wts.sum() > 0:
            comp = self._components()
            members = [k for k in range(self.N + 1) if comp[k] == comp[self.N]]
            for j in np.nonzero(wts)[0]:
                d = self.drones[j]
                if j in members:
                    lj = B_DET * 8.0 / max(self._bottleneck(j, members), 1.0)
                else:
                    t_up = self.transit_cost(d, "above")[0] if d.band == "under" else 0.0
                    lj = t_up + math.hypot(d.x, d.y) / ACT_RETURN_V
                lat += wts[j] * lj
            lat /= wts.sum()
        w0, dropped = self._act_wait(float(self.t))
        return lat, w0, dropped

    def _act_wait(self, t):
        """expected time from a true chip's delivery at t to the end of its first review, and whether it would be
        dropped (waits over max_wait_s). Queued chips are taken in the queue's priority order (score desc, older
        first); with a score hook each counts as ahead with probability F_true(score) (empirical CDF of the scores of
        true chips submitted so far, else ACT_TRUE_SCORES, else ACT_P_AHEAD); FIFO: all are ahead. Arrivals after t
        are ignored (state at t)."""
        rv = self.review
        q = sorted(rv.queue, key=lambda e: (-e[2], e[0]))
        ts = self._act_true_scores if len(self._act_true_scores) >= 5 else list(self._act_true_scores) + list(ACT_TRUE_SCORES)
        s = max(rv.busy_until, t)
        for t0, _, sc in q:
            if s - t0 > rv.max_wait_s:                   # dropped before its turn: costs no operator time
                continue
            if rv.score is None:
                pa = 1.0
            elif ts:
                pa = float(np.mean(np.asarray(ts) <= sc))
            else:
                pa = ACT_P_AHEAD
            s += pa * rv.t_review_s
        return s + rv.t_review_s - t, bool(s - t > rv.max_wait_s)

    def _act_metrics(self):
        """etd_act_rb / obj_act_rb (see result()); per record k: a_k = t_k + L_k + D_k with
        D = W0 + (1 - r) / r x (ACT_RECHIP_S + W0) (expected review rounds, recall_h = r), and c_k = P(confirmed by
        t_max) = 1 - (1 - r)^(1 + n_k), n_k = retries that fit before t_max (0 if dropped or a first review ends after
        t_max: c_k = 0). Zero queue / latency (L = W0 = 0, r = 1) reduces exactly to etd_rb / obj_rb."""
        T = float(self.t_max)
        r = self.review.recall_h
        q_prev, tot, conf, w_sum, l_sum = 0.0, 0.0, 0.0, 0.0, 0.0
        for (t, q), (_, lat, w0, dropped) in zip(self.pos_curve, self._act):
            dq = q - q_prev
            q_prev = q
            if dq == 0.0:
                continue
            first = t + lat + w0
            if dropped or first > T:
                c = 0.0
            else:
                n = int((T - first) // (ACT_RECHIP_S + w0)) if r < 1.0 else 0
                c = 1.0 - (1.0 - r) ** (1 + n)
            a = t + lat + w0 + ((1.0 - r) / r * (ACT_RECHIP_S + w0) if r < 1.0 else 0.0)
            tot += dq * c * min(a, T)
            conf += dq * c
            w_sum += dq * w0
            l_sum += dq * lat
        q_T = self.pos_curve[-1][1] if self.pos_curve else 0.0
        etd = tot + (1.0 - conf) * T
        return dict(etd_act_rb=etd, pos_act_T=conf, act_wait_mean_s=(w_sum / q_T if q_T > 0 else None),
                    act_lat_mean_s=(l_sum / q_T if q_T > 0 else None))

    def _nearest_opening(self, x, y, rmax):
        r0, c0 = S.Site.xy_cell(x, y)
        k = int(rmax // S.RES) + 1
        rr, cc = np.mgrid[max(r0 - k, 0):min(r0 + k + 1, S.N), max(c0 - k, 0):min(c0 + k + 1, S.N)]
        m = self.open_mask[rr, cc]
        if not m.any():
            return (x, y)                               # nowhere to go: signals where it is
        X, Y = S.Site.cell_xy(rr[m], cc[m])
        j = int(np.argmin(np.hypot(X - x, Y - y)))
        return (float(X[j]), float(Y[j]))

    def _subj_state(self, T):
        b = self.subject.bs
        if b is None:
            return None
        from optsearch.world import behavior as BH
        return dict(moving=b.moving, sheltered=b.sheltered, immobile=b.immobile, unresp=b.unresponsive, dead=b.dead,
                    wet=b.wet, cold=round(b.cold_dose, 3),
                    p_alive_koester=BH.p_alive(self.subject.bp, self.delay_h + T / 3600.0))

    def _conceal(self):
        sb = self.subject
        return 1.0 if sb.signalling else self.conceal * sb.vis_factor()

    def _swap_pack(self, d):
        """battery logistics: the landed pack goes on the earliest free charger slot (charge time from energy used and
        slot power); the drone takes the earliest-ready spare. Returns the time it can fly again."""
        if self.is_tether(d):                         # tethered: no pack; relaunch at once
            return float(self.t)
        lg = self.cond.logistics
        used = max(self.pack_j_of(d) - max(d.energy, 0.0), 0.0)
        k = int(np.argmin(self.slot_free))
        start = max(self.t, self.slot_free[k])
        ready = start + used / self.charge_rate_of(d)       # default: used / (charge_w x charge_eff), as before
        self.slot_free[k] = ready
        pool = self.pack_pools.setdefault(self.af_of(d).name, [])     # packs are airframe-specific
        pool.append(ready)
        j = int(np.argmin(pool))
        t_pack = pool.pop(j)
        if t_pack > self.t:
            self.stats["pack_wait_s"] = self.stats.get("pack_wait_s", 0.0) + (t_pack - self.t)
        sw = self.af_of(d).swap_s
        return max(self.t, t_pack) + (lg.swap_s if sw is None else sw)

    def pack_eta(self):
        """base knowledge: time the next charged pack is available."""
        return min(self.packs_ready) if self.packs_ready else float("inf")

    def run(self, policy, decide_every=10):
        policy.reset(self)
        while not self.done:
            if self.t % decide_every == 0:
                policy.decide(self)
            self.step()
        return self.result()

    def result(self):
        T = self.t_found if self.t_found is not None else self.t_max
        lost = self.stats["lost"]
        sx, sy = self.subject.x, self.subject.y
        t_resp = math.hypot(sx, sy) * RESP_TORT / RESP_V                     # reported separately, not in cost
        return dict(found=self.t_found is not None, T=T, lost=lost, cost=T + self.v_miss_s * (self.t_found is None) + self.c_loss_s * lost + self.c_fd_s * self.false_dispatch,
                    obj_rb=self._etd_rb() + self.v_miss_s * (1.0 - (self.pos_curve[-1][1] if self.pos_curve else 0.0))
                    + self.c_loss_s * lost + self.c_fd_s * self.false_dispatch, t_responder=t_resp,
                    cond=self.cond.summary(),
                    false_dispatch=self.false_dispatch, pos_T=self.pos_curve[-1][1] if self.pos_curve else 0.0,
                    etd_rb=self._etd_rb(), **{k: v for k, v in self.stats.items() if k != "lost"},
                    subj_strategy=self.subject.strategy, subj_mobile0=None, category=self.category,
                    delay_h=self.delay_h, subj_state=self._subj_state(T), **self._act_result(lost),
                    clutter_share=self.clutter_share, dets_clutter=self.clutter_stats["tracks"],
                    neg_energy=self.neg_energy, dlv_lat_mean_s=float(np.mean(self._dlv)) if self._dlv else None,
                    dlv_lat_p90_s=float(np.percentile(self._dlv, 90)) if self._dlv else None)

    def _act_result(self, lost):
        """evaluation only: actionable-time objective. etd_act_rb = sum_k dPOS_k c_k min(a_k, t_max) + (1 - sum_k dPOS_k
        c_k) t_max; obj_act_rb = etd_act_rb + v_miss (1 - pos_act_T) + c_loss lost + c_fd FD (pos_act_T = sum dPOS c:
        POS that is also confirmed by t_max). Equal to etd_rb / obj_rb when every chip is confirmed at once."""
        m = self._act_metrics()
        m["obj_act_rb"] = (m["etd_act_rb"] + self.v_miss_s * (1.0 - m["pos_act_T"]) + self.c_loss_s * lost
                           + self.c_fd_s * self.false_dispatch)
        return m
