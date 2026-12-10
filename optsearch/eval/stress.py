"""Adversarial stress scenarios (REALITY §5; W23, 12-07). Each scenario is a deterministic modification of one mission
world (seed -> same draws as the evaluation harness) designed to provoke one failure of the search system. Every knob is
a value from docs/SOURCES.md (a source or the upper / lower end of its stated sweep) or from a cited public source; the
`sources` field says which. Nothing here is a world assumption: scenarios are evaluation-only conditions.

Two kinds of change:
  known  (`glob`, world kwargs, links)   module state / world inputs the planner reads too (the team knows the regime:
                                        season, time of day, measured radio statistics, its own computer load)
  truth  (`truth_sense`, `truth_move`)  applied only inside World._sense / World._move (the physics of a look or a
                                        flight step); the planner keeps the nominal model (the world is not what it
                                        believes: detector shifted on held-out imagery, hazard level mis-specified)
Subject placement and failure injection are truth-side constructors (`post`, `hook`), seeded from the mission seed with
their own PRNG streams, so blank / real twins and policies see the same draws.

Use:  SCENARIOS[name]; run_mission(name, seed, make_policy, pol_name) -> result row (dict); a crash becomes an error row
in the suite script (results/scripts/stress_suite.py)."""
import contextlib
import dataclasses
import importlib
import math
import time
from dataclasses import dataclass, field

import numpy as np

DEV_FOREST = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia"]
# site list: dev forests by default; env STRESS_SITES="a,b,..." (stress_suite.py --sites heldout: eval_final's 12 finals
# sites, held-out set A forest classes + set B) -> site = SITES[seed % n], remote base = (seed // n) % 2 (eval_final)
SITES = [x for x in __import__("os").environ.get("STRESS_SITES", "").split(",") if x] or list(DEV_FOREST)
BASE_DX = 1500.0          # remote base distance (eval_final REG_DEFAULTS base_dx; F_*_far3k uses 3000)


# ---- dynamic hazard function: F.hazard_per_m binds H2_PER_M / K_SPEED as default args at definition, so module patches
# would not reach it. This wrapper is identical to the original while the module values are unchanged.
def _install_dynamic_hazard():
    from optsearch.world import flight as F
    if getattr(F.hazard_per_m, "_stress_dynamic", False):
        return
    orig = F.hazard_per_m

    def hazard_per_m(v, vs, h2=None, k=None):
        return orig(v, vs, h2=F.H2_PER_M if h2 is None else h2, k=F.K_SPEED if k is None else k)
    hazard_per_m._stress_dynamic = True
    F.hazard_per_m = hazard_per_m


def _resolve(path):
    mod, attr = path.split(":")
    return importlib.import_module(mod), attr


@contextlib.contextmanager
def patched(patches):
    """set module attributes {'pkg.mod:ATTR': value} for the duration; restores exactly."""
    saved = []
    try:
        for path, val in (patches or {}).items():
            m, a = _resolve(path)
            saved.append((m, a, getattr(m, a)))
            setattr(m, a, val)
        yield
    finally:
        for m, a, v in reversed(saved):
            setattr(m, a, v)


# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Scenario:
    name: str
    family: str
    mechanism: str
    failure: str
    sources: str
    tmax: int = 10800
    team: str = "N3R1"
    radio: str = "halow"
    base: object = "alt"                 # "alt" (eval_final), "ridge" (terrain-shadowed IPP direction), "ipp"
    cond_kw: dict = field(default_factory=dict)
    world_kw: dict = field(default_factory=dict)   # clutter_share etc.
    nav: dict = field(default_factory=dict)        # NavStack overrides (known: World(nav=) -> w.vsafe)
    subj: dict = field(default_factory=dict)       # SubjectParams overrides
    foliage: dict = field(default_factory=dict)    # radio.Foliage overrides (known: w.links)
    radios: dict = field(default_factory=dict)     # radio name -> Radio field overrides (known, global)
    glob: dict = field(default_factory=dict)       # module patches, whole mission (planner + truth)
    truth_sense: dict = field(default_factory=dict)
    truth_move: dict = field(default_factory=dict)
    post: tuple = ()                               # names of subject constructors (POST)
    hook: str = None                               # failure-injection hook (HOOKS)
    weather: str = None                            # "recall": real ERA5 window crossing a recall limit in the mission
    glimpse: bool = False                          # #20 constructor: subject on the policy's own blank-run path
    onpath: bool = False                           # encounter-conditioned variant: stationary subject at a uniformly
                                                   # drawn point of the policy's own blank-run under-canopy track
    claims: str = None                             # "leak": current shared claim dict (instrumented); "fixed": each
                                                   # node sees a teammate's claim only as of its last contact with it
    stagger: bool = False                          # constructor: drone 1 held on the pad until drone 0 is out of its
                                                   # contact and has claimed a block it cannot know (cap 3600 s)
    pols: tuple = None                             # policies the scenario applies to (None: all)


S_ = {}


def _sc(**kw):
    s = Scenario(**kw)
    S_[s.name] = s
    return s


NG_HI = dict(near_ground_db=18.0, am_db=30.4)
_sc(name="nominal", family="control", mechanism="the evaluation world unchanged (eval_final core3 draw)",
    failure="none: paired control for every scenario", sources="SOURCES.md defaults")
# 1. ridge and burst link loss ---------------------------------------------------------------------------------------
_RIDGE_SRC = ("base 1.5 km from the IPP (eval_final base_dx) in the direction with the most Deygout terrain loss "
              "(ITU-R P.526-16, real 3DEP/GLO-30 DEM); near-ground penalty 18 dB = top of SOURCES sweep 6-18 "
              "(Bianco 2023 refit); P.833 A_m 30.4 dB = top of SOURCES sweep 21.6-30.4")
_sc(name="ridge_halow", family="link", base="ridge", foliage=NG_HI,
    mechanism="IPP behind terrain from the base: above-canopy climbs to report do not reach the base, relays must "
              "chain over the ridge; foliage loss at the top of its sourced range",
    failure="chips held for long times; relay placement / climb-to-report decisions wrong; T_actionable >> T_detect",
    sources=_RIDGE_SRC)
_sc(name="ridge_lora", family="link", base="ridge", foliage=NG_HI, radio="lora",
    mechanism="as ridge_halow with the LoRa radio (SX1262: +24.5 dB budget, 0.5-4 kbit/s: an 8 KB chip takes "
              "16-135 s of link time); the planners' link models are built for HaLow",
    failure="planner mis-predicts links and delivery time (radio hard-coded 'halow' in Responder / TeamStatus / "
            "LinkTables / RelayTables); chips stuck in slow transfers", sources=_RIDGE_SRC + "; SX1261/2 DS Table 3-8")
_BURST_SRC = ("burst depth 20.75 dB = Bianco 2023 Table IV 99 % Nakagami fade (SOURCES radio); mean burst 10 s "
              "(p_bg 0.1/s) is NOT sourced: SOURCES lists the burst chain as ASSUMED with no range and no sub-GHz "
              "burst-duration measurement exists (P.833 bursts are 38-42 GHz) -> sensitivity only; near-ground 18 dB")
_sc(name="burst_halow", family="link", foliage=dict(near_ground_db=18.0), radios={"halow": dict(burst_db=20.75, p_bg=0.1)},
    mechanism="deep, long burst outages on every link on top of the worst sourced foliage loss",
    failure="relay mesh flaps; store-and-forward stalls; teammates go stale; silent-drone filter false positives",
    sources=_BURST_SRC)
_sc(name="burst_lora", family="link", radio="lora", foliage=dict(near_ground_db=18.0),
    radios={"lora": dict(burst_db=20.75, p_bg=0.1), "halow": dict(burst_db=20.75, p_bg=0.1)},
    mechanism="burst_halow with LoRa: links survive more often but each chip needs 16-135 s of contiguous link",
    failure="partial chip transfers interrupted by bursts; delivery time explodes", sources=_BURST_SRC)
# 2. #20 glimpse / lost link -----------------------------------------------------------------------------------------
_sc(name="glimpse_lost", family="glimpse", tmax=7200, glimpse=True, base="ridge", foliage=NG_HI,
    mechanism="subject (stationary, unresponsive) placed on the policy's own blank-run under-canopy track at the point "
              "with the densest cover and no predicted link to the base; concealment 0.3 (low end of the #20 family "
              "U(0.3, 0.6)); base terrain-shadowed; 2 h cap",
    failure="weak glimpse not confirmed (tracker needs 2 hits), or confirmed but never delivered: the searcher "
            "continues, the chip waits for a link; or the drone fails / the operator rejects it (recall 0.69)",
    sources="SOURCES: concealment #20 family U(0.3, 0.6); mission cap #20 family 2 h; " + _RIDGE_SRC)
_sc(name="glimpse_lost_fail", family="glimpse", tmax=7200, glimpse=True, base="ridge", foliage=NG_HI, hook="fail_after_det",
    mechanism="glimpse_lost + the detecting drone fails 30 s after its first true detection (chip held, not delivered)",
    failure="the only evidence dies with the drone; teammates must infer silent-vs-dead and re-search the spot",
    sources="as glimpse_lost; injection time is a scenario choice (worst case), no rate claimed")
# 3. failures and stale teammate beliefs ------------------------------------------------------------------------------
_sc(name="fail_rate", family="failure", hook="fail_poisson",
    mechanism="silent mid-flight failures at the planner's own baseline rate 1 / 20 flight-h per drone "
              "(belief/team.py BASE_FAIL_PER_S); the truth world has no baseline failures at all otherwise",
    failure="planner keeps excluding blocks claimed by a dead teammate / waits for its chips; relay loss",
    sources="belief/team.py BASE_FAIL_PER_S (ASSUMED, swept); truth rate = planner's prior")
_sc(name="fail_after_det", family="failure", hook="fail_after_det",
    mechanism="the first drone that makes a true detection fails 30 s later (any position, any link state)",
    failure="evidence lost with the drone; area marked searched in teammates' knowledge only up to last hand-off",
    sources="injection timing = worst case by construction (no rate claimed)")
_sc(name="fail_relay", family="failure", hook="fail_relay",
    mechanism="the relay-role drone fails on station at its first relay hover after 20 min",
    failure="searchers keep routing via a dead relay; stale relay position in link predictions; chips stuck",
    sources="injection timing = worst case by construction (no rate claimed)")
# 4. subjects ---------------------------------------------------------------------------------------------------------
_sc(name="walker", family="subject", subj=dict(u_net=0.15), post=("force_moving",),
    mechanism="subject moving at search start at net displacement 0.15 m/s (top of SOURCES sweep 0.03-0.15; "
              "Hashimoto 2022 median 0.064); the belief assumes P_STAT 0.8 stationary",
    failure="negative information on searched cells is wrong (walks into cleared cells); POS(t) over-states",
    sources="SOURCES subject: net displacement speed 0.064 swept 0.03-0.15; P_STAT 0.8 swept 0.5-0.9")
_sc(name="far_tail", family="subject", post=("far_tail", "unresponsive"),
    mechanism="subject (stationary, unresponsive) drawn from the in-grid prior restricted beyond its 75 % radial "
              "quantile from the IPP: the prior is right on average but wrong for this person",
    failure="planner concentrates on high-mass rings near the IPP; far cells never reached in 3 h",
    sources="REALITY §1: ISRID 50 % ring held only 17 % of Yosemite cases; SOURCES prior check vs YOSAR")
_sc(name="responsive_far", family="subject", subj=dict(hear_m=130.0, r_open_m=150.0), post=("responsive",),
    mechanism="responsive subject (acts on hearing a drone) with hearing 130 m and walk-to-opening 150 m (tops of "
              "SOURCES sweeps 60-130 / 25-150): it relocates into openings, possibly into cells already cleared",
    failure="stationary belief invalidated by the response; detection in openings by above-canopy looks only",
    sources="SOURCES subject: responsive share swept 0-0.44 (here conditional: the responsive variant), hearing range "
            "95 swept 60-130, walk to opening 50 swept 25-150")
# 5. detector operating point -----------------------------------------------------------------------------------------
_sc(name="thermal_poor", family="detector", cond_kw=dict(thermal="poor"),
    mechanism="thermal contrast class 'poor' in both bands (logit -4; midday / warm-background missions)",
    failure="thermal recall near zero above canopy; RGB under canopy carries the search; POD tables optimistic?",
    sources="SOURCES: class offset -4 (AOS low-contrast -4.01, det_model_v1); Burke 2018 afternoon recall 13 %")
_sc(name="contrast_edges_hi", family="detector", truth_sense={"optsearch.world.conditions:DT_GOOD": 7.5,
                                                              "optsearch.world.conditions:DT_POOR": 3.0},
    mechanism="truth contrast class edges +50 % (good >= 7.5 K, poor < 3 K) while the planner keeps 5 / 2 K",
    failure="planner over-estimates thermal POD: it declares blocks searched that were not (unknown shift)",
    sources="SOURCES: contrast class edges good >= 5 K, poor < 2 K ASSUMED, swept +-50 %")
_sc(name="night_no_rgb", family="detector", cond_kw=dict(time_of_day="night"),
    mechanism="night mission: RGB off, thermal only (25 % of missions in the time-of-day mix)",
    failure="half the sensor suite gone; under-canopy thermal narrow FOV (32 deg)",
    sources="SOURCES: time of day mix 0.6/0.15/0.25 (ASSUMED, swept)")
_sc(name="leaf_off", family="detector", cond_kw=dict(season="leaf_off"),
    mechanism="leaf-off season: crown extinction x0.25 (above-canopy sees through), cold packs (cap factor), cold air",
    failure="planner keeps going under when above pays; cold-derated endurance; real ERA5 leaf-off weather",
    sources="SOURCES: crown extinction leaf-off 0.03 (AOS F7); cold derate P42A curve; ERA5 leaf-off hours")
_sc(name="px_flat", family="detector", truth_sense={"optsearch.world.detect:PX_MODEL": "flat"},
    mechanism="truth thermal recall flat in px-on-target (within-HIT-UAV slope 0.08) while the planner uses the "
              "fitted slope 1.27: far / high looks are better than predicted, near looks worse",
    failure="planner's band choice and POD tables mis-ranked; negative information wrong in both directions",
    sources="SOURCES W19: within-HIT-UAV slope 0.08 [-0.52, 0.58]; sensitivity 'flat'")
_sc(name="px_sat", family="detector", truth_sense={"optsearch.world.detect:PX_MODEL": "sat",
                                                   "optsearch.world.detect:PX_SAT": 16.0},
    mechanism="truth thermal recall saturating above 16 px (top of the sweep 8-16), fitted slope below; planner "
              "keeps the fit",
    failure="above-canopy (few px) looks much worse than the planner thinks if px < 16; over-claimed POS",
    sources="SOURCES W19: saturating variant flat above 10 px, sweep 8-16")
_sc(name="clutter_hi", family="detector", world_kw=dict(clutter_share=0.95),
    glob={"optsearch.sim.engine:CLUTTER_PC": 0.93},
    mechanism="persistent clutter share 0.95 and per-pass re-confirm 0.93 (tops of SOURCES sweeps 0.5-0.95 / 0.3-0.93)",
    failure="the same stumps re-confirm on every pass: review queue saturates, false dispatches, confirm detours",
    sources="SOURCES: s_p 0.8 swept 0.5-0.95; p_c 0.7 swept 0.3-0.93")
# 6. going under costs ------------------------------------------------------------------------------------------------
_sc(name="dense_under", family="under", nav=dict(n_under=0.4),
    mechanism="understorey obstacles 0.4 /m^2 (top of SOURCES sweep 0-0.4): v_safe and free path collapse",
    failure="under-canopy search slow and hazardous; planner should go above; lawnmower under is stuck",
    sources="SOURCES: understorey obstacles 0.07 /m^2 swept 0-0.4 (FIA saplings 0.026-0.109)")
_HAZ = {"optsearch.world.flight:H2_PER_M": 5.4e-3, "optsearch.world.flight:K_SPEED": 6.0,
        "optsearch.sim.engine:P_CRASH": 0.3}
_sc(name="hazard_hi", family="under", glob=dict(_HAZ),
    mechanism="hazard 5.4e-3 /m at 2 m/s, speed exponent 6, crash share 0.3 (tops of SOURCES sweeps 2e-4-5.4e-3, "
              "2.32-6, 0.05-0.3); the planner knows",
    failure="drones lost (600 s each); failsafe aborts truncate sorties; risk pricing (price_aborts) tested",
    sources="SOURCES W13: H2 swept 2e-4-5.4e-3 (Karhunen incl. leaf-cloud aborts 5.4e-3), K 2.32-6, P_CRASH 0.05-0.3")
_sc(name="hazard_hi_unknown", family="under", truth_move=dict(_HAZ),
    mechanism="hazard_hi in the truth world only; the planner keeps the nominal 2e-3 / 2.32 / 0.083",
    failure="planner under-prices risk: loses drones it believes safe; status filter calls dead drones alive",
    sources="as hazard_hi")
_sc(name="compute_sat", family="under", nav=dict(rho_nav=0.67, rho_det=0.30),
    mechanism="Orin utilisation saturated (nav 0.67 + detector 0.30 = 0.97 cap): latency -> braking-rule v_safe drops",
    failure="under-canopy speed halves (SOURCES: saturated 3.8 -> 2.3 m/s); search rate and endurance per area fall",
    sources="SOURCES: Orin utilisation 0.45/0.30 ASSUMED, swept; compute load -> safe speed saturated 3.8 -> 2.3 m/s "
            "(Karhunen 2025; owner #21)")
# 7. weather ----------------------------------------------------------------------------------------------------------
_sc(name="weather_recall", family="weather", weather="recall",
    mechanism="real ERA5 window (site climatology) flyable at launch whose rain (> 1 mm/h) or relay-altitude wind "
              "(> 10 m/s) crosses the recall limit during the mission: every airborne drone is recalled",
    failure="sorties interrupted mid-block, chips held under canopy at recall, packs and time lost",
    sources="SOURCES: rain limit 1.0 mm/h (swept 0.5-4), wind limit 10 m/s (Gao 2021); ERA5 2015-2024 per IPP")
_sc(name="weather_tight", family="weather", weather="recall",
    glob={"optsearch.world.conditions:RAIN_LIMIT_MM_H": 0.5, "optsearch.world.conditions:WIND_LIMIT": 8.0},
    mechanism="weather_recall with the tightest sourced limits (rain 0.5 mm/h, wind 8 m/s; bottoms of the sweeps)",
    failure="repeated recalls / launch holds; the planner's endurance and coverage plans never complete",
    sources="SOURCES: rain limit swept 0.5-4, wind limit swept 8-14")
# 9. shared-claims leak (F4b): coordination without communication --------------------------------------------------------
_CL = ("2 searchers, no relay, base on the terrain-shadowed bearing 1.5 km from the IPP (ridge): searchers are out of "
       "each other's contact while they search the high-mass blocks near the IPP. ")
_sc(name="claims_leak", family="claims", team="N2R0", base="ridge", stagger=True, claims="leak",
    pols=("rule_x", "rule", "ro_*"),
    mechanism=_CL + "Constructor: drone 1 stays on the pad until drone 0 is out of contact (60 s) and flies a block "
              "claim drone 1 has not heard; then drone 1 plans with every teammate's CURRENT claim (the pre-fix shared "
              "dict; on fixed code (greedy.ClaimBook) seen_by is overridden with this oracle view). Instrumented: reads "
              "where the oracle and the contact-limited views differ are counted",
    failure="drone 1 avoids drone 0's current block with information it cannot have: coordination that bypasses the "
            "comms graph (leak_reads > 0); duplicate-coverage cost hidden",
    sources="constructor (deterministic, no physics knob); team / base as eval_final N2R0 + ridge base; claim_disc = "
            "policy knob")
_sc(name="claims_fixed", family="claims", team="N2R0", base="ridge", stagger=True, claims="fixed",
    pols=("rule_x", "rule", "ro_*"),
    mechanism=_CL + "Same constructor; each node sees a teammate's claim only as of its last contact with it "
              "(fixed code: greedy.ClaimBook.seen_by as is; pre-fix code: an equivalent contact-limited view), i.e. "
              "the leak fixed. oracle_reads counts direct global reads of the book in decide() (a remaining leak)",
    failure="both searchers pick the same high-mass block(s): duplicate coverage (dup_s, blocks_both) that connection "
            "management is supposed to prevent; cost vs claims_leak = what the leak hides",
    sources="as claims_leak")
_sc(name="claims_free_leak", family="claims", team="N2R0", base="ridge", claims="leak", pols=("rule_x", "rule", "ro_*"),
    mechanism=_CL + "No constructor (both launch at t=0): how often the leak is read in an ordinary mission",
    failure="leak reads in ordinary missions (after pack swaps the searchers desynchronise)",
    sources="as claims_leak")
_sc(name="claims_free_fixed", family="claims", team="N2R0", base="ridge", claims="fixed", pols=("rule_x", "rule", "ro_*"),
    mechanism=_CL + "No constructor; claims fixed to contact-limited knowledge",
    failure="natural duplicate coverage once claims travel only over links",
    sources="as claims_leak")
# 8. encounter-conditioned (on-path) variants: the subject is met, so truth-side detector / subject shifts act ----------
_OP = "subject stationary at a uniform point of the policy's own blank-run under-canopy track (600-2700 s); "
for _b in ("nominal", "thermal_poor", "contrast_edges_hi", "px_flat", "px_sat", "clutter_hi", "night_no_rgb",
           "leaf_off", "responsive_far", "fail_after_det", "fail_relay", "hazard_hi_unknown", "ridge_lora"):
    _s = dataclasses.replace(S_[_b], name=_b + "_op", onpath=True, post=tuple(p for p in S_[_b].post if p != "force_moving"),
                             mechanism=_OP + S_[_b].mechanism)
    S_[_s.name] = _s
SCENARIOS = S_


# ---------------------------------------------------------------------------------------------------------------------
_RIDGE = {}


def ridge_offset(site, dist=BASE_DX):
    """(dx, dy) IPP offset from the base (origin) at `dist` m, over 16 bearings, maximising the mean terrain-diffraction
    loss (radio.LinkModel parts 'diff_terrain', ITU-R P.526 Deygout minus the smooth-earth part) from the base mast to
    above-canopy relay points within 300 m of the IPP. Deterministic per site."""
    from optsearch.world import radio as R, site as S
    from optsearch.sim import engine as E
    if site.id in _RIDGE:
        return _RIDGE[site.id]
    lm = R.LinkModel(site)
    best = None
    rr = np.array([0.0, 150.0, 300.0])
    for a in np.linspace(0, 2 * math.pi, 17)[:-1]:
        cx, cy = dist * math.cos(a), dist * math.sin(a)
        pts = np.array([(cx + r * math.cos(b), cy + r * math.sin(b)) for r in rr
                        for b in (np.linspace(0, 2 * math.pi, 9)[:-1] if r > 0 else [0.0])])
        r_, c_ = S.Site.xy_cell(pts[:, 0], pts[:, 1])
        h = np.asarray(site.cells["h_p90"])[r_, c_] + E.ABOVE_CLEAR
        _, parts = lm.path_loss(pts, h, [[0.0, 0.0]], E.BASE_MAST, return_parts=True)
        sc = float(np.mean(parts["diff_terrain"]))
        if best is None or sc > best[0]:
            best = (sc, (float(round(cx, 1)), float(round(cy, 1))))
    _RIDGE[site.id] = best[1]
    _RIDGE[site.id + ":db"] = best[0]
    return best[1]


def recall_cond(site_id, seed, tmax, pre_hours, season="leaf_on"):
    """Conditions from a real ERA5 window (as climate.sample_window) whose start hour is flyable and in which some hour
    in [0.5 h, t_max - 0.25 h] exceeds the rain or relay-wind recall limit (conditions.RAIN_LIMIT_MM_H / WIND_LIMIT,
    read now so glob patches apply). Start hour drawn uniformly over all such windows with PRNG [seed, 23]."""
    from optsearch.world import climate as CL, conditions as CO
    d = CL._hours()[0][site_id]
    hours = int(math.ceil(min(tmax / 3600.0 + 0.5, 48.0)))
    n = len(d["hour"])
    month_ok = np.isin(d["month"], CL.SEASON_MONTHS[season])
    fly = (CO.WIND_ABOVE_FRAC * d["u100"] <= CO.WIND_LIMIT) & (d["precip"] <= CO.RAIN_LIMIT_MM_H)
    bad = ~fly
    hr = d["hour"].astype(np.int64)
    k_hi = max(int(math.floor(tmax / 3600.0 - 0.25)), 1)
    cand = []
    for i0 in np.nonzero(month_ok & fly)[0]:
        i, j = i0 - pre_hours, i0 + hours + 1
        if i < 0 or j > n or int(hr[j - 1] - hr[i]) != hours + pre_hours:
            continue
        if bad[i0 + 1:i0 + 1 + k_hi].any():
            cand.append(int(i0))
    if not cand:
        raise ValueError(f"no recall window for {site_id}")
    rng = np.random.default_rng([int(seed), 23])
    i0 = cand[int(rng.integers(len(cand)))]
    i, j = i0 - pre_hours, i0 + hours + 1
    sl = slice(i, j)
    frm = d["dir100_from"][sl].astype(float)
    S = dict(temp_c=d["temp_c"][sl].astype(float), cloud=d["cloud"][sl].astype(float) / 100.0,
             u100=d["u100"][sl].astype(float), wind_dir=np.radians((90.0 - (frm + 180.0)) % 360.0),
             sun_elev=d["sun_elev"][sl].astype(float), sw=d["sw"][sl].astype(float),
             morning=d["morning"][sl].astype(int), hour0=int(d["hour"][i0]), k0=int(pre_hours),
             rh=d["rh"][sl].astype(float), precip=d["precip"][sl].astype(float))
    e = float(d["sun_elev"][i0])
    tod = "night" if e < 0 else ("day" if e > CL.DAY_ELEV else "dawn")
    c = CO.Conditions(time_of_day=tod, season=season, series=S, sun_mag=float(rng.uniform(*CO.DT_SUN)))
    c.advance(0.0); c.version = 0
    return c, dict(i0=i0, n_cand=len(cand), bad_hours=int(bad[i0 + 1:i0 + 1 + k_hi].sum()))


# ---- subject constructors (truth side; own PRNG streams) ---------------------------------------------------------------
def _place(w, x, y):
    w.subject.x, w.subject.y = float(x), float(y)


def post_force_moving(w, scn, seed):
    s = w.subject
    if s.bs is not None:
        s.bs.moving, s.bs.exhausted, s.bs.immobile, s.bs.pause = True, False, False, ""
        s.bs.sheltered = False
        s.bs.moving_h = min(s.bs.moving_h, 0.5)
    s.mobile, s.lying = True, False


def post_unresponsive(w, scn, seed):
    s = w.subject
    if s.bs is not None:
        s.bs.moving, s.bs.exhausted, s.bs.unresponsive = False, True, True
    s.mobile, s.lying = False, True
    s.responsive = False
    s.responsive_trait = False


def post_responsive(w, scn, seed):
    s = w.subject
    if s.bs is not None:
        s.bs.responsive, s.bs.evading, s.bs.unresponsive, s.bs.asleep = True, False, False, False
    s.responsive_trait = True
    s.responsive = True


def post_far_tail(w, scn, seed):
    """subject cell drawn prop. to the in-grid prior among cells beyond the prior's 75 % radial quantile (from the IPP)."""
    from optsearch.world import site as S
    p = np.asarray(w.prior, float); p = p / p.sum()
    X, Y = S.Site.cell_xy(*np.indices((S.N, S.N)))
    r = np.hypot(X - w.ipp[0], Y - w.ipp[1]).ravel()
    o = np.argsort(r)
    cum = np.cumsum(p.ravel()[o])
    r75 = float(r[o][np.searchsorted(cum, 0.75)])
    m = (r > r75) & (p.ravel() > 0)
    q = np.where(m, p.ravel(), 0.0); q /= q.sum()
    g = np.random.default_rng([int(seed), 29])
    k = int(g.choice(q.size, p=q))
    rr, cc = divmod(k, S.N)
    x, y = S.Site.cell_xy(rr, cc)
    _place(w, x + g.uniform(-S.RES / 2, S.RES / 2), y + g.uniform(-S.RES / 2, S.RES / 2))
    w._stress_info["r75_m"] = round(r75)
    w._stress_info["prior_mass_beyond"] = round(float(p.ravel()[m].sum()), 4)


POST = {"force_moving": post_force_moving, "unresponsive": post_unresponsive, "responsive": post_responsive,
        "far_tail": post_far_tail}


# ---- failure hooks (run before each World.step) ---------------------------------------------------------------------
def hook_fail_poisson(w, st):
    if "times" not in st:
        from optsearch.belief.team import BASE_FAIL_PER_S
        g = np.random.default_rng([w._seed, 31])
        st["times"] = {}
        for i in range(w.N):
            t = float(g.exponential(1.0 / BASE_FAIL_PER_S))
            if t < w.t_max:
                st["times"][int(round(t))] = i
        for t, i in st["times"].items():
            w.inject[max(t, 1)] = i
        w._stress_info["inject_plan"] = dict(st["times"])


def hook_fail_after_det(w, st):
    if st.get("done"):
        return
    k0 = st.get("k", 0)
    for e in w.events[k0:]:
        if e[1] == "det" and e[3]:
            w.inject[w.t + 30] = e[2]
            st["done"] = True
            w._stress_info["inject_det"] = dict(t_det=int(e[0]), drone=int(e[2]), t_fail=int(w.t + 30))
            break
    st["k"] = len(w.events)


def hook_fail_relay(w, st):
    if st.get("done") or w.t < 1200:
        return
    for i in range(w.N):
        d = w.drones[i]
        # the drone serving as relay now: a relay plan flown to its station (role_now is not set by every planner:
        # ro_xcraq's role allocation flies relay plans with role_now unchanged, so the hook never fired on it, smoke 12-07)
        if (d.alive and d.band == "above" and d.transit_s <= 0 and d.plan is not None
                and d.plan.tag.startswith("relay") and d.wp_i >= len(d.plan.wps)):
            w.inject[w.t + 1] = i
            st["done"] = True
            w._stress_info["inject_relay"] = dict(t_fail=int(w.t + 1), drone=i)
            return


def hook_stagger(w, st):
    """claims constructor: drone 1 held on the pad until drone 0 (in the air) is out of drone 1's contact for 60 s and
    flies a block plan drone 1 has not heard (its tag differs from know[1].last_plan[0]); released at the next decision
    time (cap 3600 s). Drone 1 at the pad is a node like any other (it hears drone 0 whenever the base does)."""
    d1 = w.drones[1]
    if st.get("done"):
        return
    d0, kn1 = w.drones[0], w.know[1]
    lp = kn1.last_plan[0]
    known_tag = lp.tag if lp is not None else None
    if (w.t >= 3600 or (d0.alive and d0.band in ("under", "above") and d0.plan is not None
                        and d0.plan.tag.startswith("blk") and d0.plan.tag != known_tag
                        and kn1.last_contact[0] < w.t - 60)):
        d1.swap_until = float(int(math.ceil((w.t + 1) / 10.0)) * 10)
        st["done"] = True
        w._stress_info["stagger"] = dict(t_release=int(d1.swap_until), d0_tag=d0.plan.tag if d0.plan else None,
                                         known_tag=known_tag, lc=float(kn1.last_contact[0]), capped=bool(w.t >= 3600))


HOOKS = {"fail_poisson": hook_fail_poisson, "fail_after_det": hook_fail_after_det, "fail_relay": hook_fail_relay,
         "stagger": hook_stagger}


# ---- claim view (F4b): GreedyRate.claim is one dict for all nodes --------------------------------------------------------
class ClaimView(dict):
    """drop-in for the planner's shared claim dict. Writes keep a history (t, claim). With a viewer node set (wrapped
    planner methods with (w, i) / (w, kn) arguments set it), a teammate's claim is the latest one made at or before
    the viewer's last contact with it. mode 'fixed' returns that view; mode 'leak' returns the true dict and counts reads
    where the two differ (information the viewer cannot have)."""

    def __init__(self, w, mode):
        super().__init__()
        self.w, self.mode, self.viewer = w, mode, None
        self.hist = {}
        self.leak_reads, self.reads = 0, 0
        self.leak_keys = set()          # (t, viewer) with a differing view

    def __setitem__(self, k, v):
        self.hist.setdefault(k, []).append((self.w.t, v))
        super().__setitem__(k, v)

    def pop(self, k, *a):
        if k in self.hist or dict.__contains__(self, k):
            self.hist.setdefault(k, []).append((self.w.t, None))
        return super().pop(k, *a)

    def _legit(self, v):
        kn = self.w.know[v]
        out = {}
        for j, h in self.hist.items():
            if j == v:
                if dict.__contains__(self, j):
                    out[j] = dict.__getitem__(self, j)
                continue
            lc = kn.last_contact[j] if j < len(kn.last_contact) else -1.0
            c = None
            for t, cl in h:
                if t <= lc:
                    c = cl
                else:
                    break
            if c is not None:
                out[j] = c
        return out

    def _view(self):
        true = dict(dict.items(self))
        if self.viewer is None:
            return true
        self.reads += 1
        leg = self._legit(self.viewer)
        if leg != true:
            self.leak_reads += 1
            self.leak_keys.add((int(self.w.t), int(self.viewer)))
        return leg if self.mode == "fixed" else true

    def items(self):
        return self._view().items()

    def keys(self):
        return self._view().keys()

    def values(self):
        return self._view().values()

    def __iter__(self):
        return iter(self._view())

    def get(self, k, default=None):
        return self._view().get(k, default)

    def __getitem__(self, k):
        return self._view()[k]

    def __contains__(self, k):
        return k in self._view()


_VIEW_I = ("_search", "_lead_for", "_pos_rate", "_base_mass", "_team_agents", "_agents")


class _ClaimStats:
    def __init__(self, kind, mode):
        self.kind, self.mode = kind, mode
        self.leak_reads, self.reads, self.leak_keys, self.oracle_reads = 0, 0, set(), 0


def _install_on_claimbook(pol, w, mode):
    """fixed planner (greedy.ClaimBook, F4b fix): 'fixed' = the code as is (seen_by); 'leak' = the pre-fix oracle
    counterfactual (seen_by returns every teammate's current claim). Counts seen_by reads where the two views differ,
    and direct global reads of the book during decide() (oracle_reads: a remaining leak, should be 0)."""
    cb = pol.claim
    st = _ClaimStats("claimbook", mode)
    orig = cb.seen_by

    def seen_by(i):
        leg = orig(i)
        true = {j: c for j, c in dict.items(cb) if j != i}
        st.reads += 1
        if leg != true:
            st.leak_reads += 1
            st.leak_keys.add((int(w.t), int(i)))
        return true if mode == "leak" else leg
    cb.seen_by = seen_by
    base = type(cb)
    flag = {"on": False}

    def counted(name):
        f = getattr(base, name)

        def g(self, *a, **kw):
            if flag["on"]:
                st.oracle_reads += 1
            return f(self, *a, **kw)
        return g
    cls = type("CountingClaimBook", (base,), {n: counted(n) for n in
                                               ("items", "keys", "values", "get", "__iter__", "__getitem__",
                                                "__contains__")})
    cb.__class__ = cls
    dec = pol.decide

    def decide(w_):
        flag["on"] = True
        try:
            return dec(w_)
        finally:
            flag["on"] = False
    pol.decide = decide
    return st


def install_claim_view(pol, w, mode):
    """claims scenarios. Planner with greedy.ClaimBook (leak fixed): see _install_on_claimbook. Planner with a plain
    shared dict (pre-fix): replace it by a ClaimView ('fixed' = contact-limited, 'leak' = as is, instrumented) and wrap
    the planner methods that read it so the deciding node is the viewer. None when the policy has no claims."""
    c = getattr(pol, "claim", None)
    if c is not None and type(c).__name__ == "ClaimBook":
        return _install_on_claimbook(pol, w, mode)
    if not isinstance(c, dict) or type(c) is not dict:
        return None
    cv = ClaimView(w, mode)
    for k, v in pol.claim.items():
        cv[k] = v
    pol.claim = cv

    def wrap_i(fn):
        def g(w_, i, *a, **kw):
            prev = cv.viewer
            cv.viewer = int(i)
            try:
                return fn(w_, i, *a, **kw)
            finally:
                cv.viewer = prev
        return g

    def wrap_kn(fn):
        def g(w_, kn, *a, **kw):
            prev = cv.viewer
            v = next((k for k, x in enumerate(w_.know) if x is kn), prev)
            cv.viewer = v
            try:
                return fn(w_, kn, *a, **kw)
            finally:
                cv.viewer = prev
        return g
    for name in _VIEW_I:
        if hasattr(pol, name):
            setattr(pol, name, wrap_i(getattr(pol, name)))
    if hasattr(pol, "_teammate"):
        pol._teammate = wrap_kn(pol._teammate)
    return cv


# ---- the stress world --------------------------------------------------------------------------------------------------
def make_stress_world_class():
    from optsearch.sim import engine as E

    class StressWorld(E.World):
        """World with truth-only module patches around a look (_sense) and a flight step (_move), and a pre-step hook."""
        _truth_sense = {}
        _truth_move = {}
        _hook = None

        def _sense(self, d, v):
            if not self._truth_sense:
                return super()._sense(d, v)
            with patched(self._truth_sense):
                return super()._sense(d, v)

        def _move(self, d):
            if not self._truth_move:
                return super()._move(d)
            with patched(self._truth_move):
                return super()._move(d)

        def step(self):
            if self._hook is not None:
                self._hook(self, self._hook_state)
            super().step()
    return StressWorld


_SW = None
_SITES = {}


def load_site(sid):
    from optsearch.world import site as S
    if sid not in _SITES:
        _SITES.clear()                      # keep one site per worker (RAM; OPTSEARCH_KEEP_SITES=1 practice)
        _SITES[sid] = S.load(sid) if sid in DEV_FOREST else S.load(sid, split="heldout")
    return _SITES[sid]


def _clear_planner_link_caches():
    """planner link tables are cached per (site, radio) in-process (rollout.LinkTables / RelayTables, comms_baselines);
    scenarios change link physics, so every mission rebuilds them."""
    from optsearch.plan import rollout as RO, comms_baselines as CB
    RO.LinkTables._cache.clear()
    RO.RelayTables._cache.clear()
    CB._TABLES.clear()


def build_world(scn, seed, blank=False):
    """the stress world of (scenario, seed). Site = SITES[seed % n] (dev forests unless STRESS_SITES); base 'alt' as eval_final
    ((seed // 6) % 2 -> 1.5 km east), 'ridge' = ridge_offset(site)."""
    global _SW
    from optsearch.sim import engine as E
    from optsearch.world import flight as F, radio as R, subject as SU
    from optsearch.eval import fleet as FL
    if _SW is None:
        _SW = make_stress_world_class()
    sid = SITES[seed % len(SITES)]
    site = load_site(sid)
    if scn.base == "alt":
        off = (BASE_DX, 0.0) if (seed // len(SITES)) % 2 else None
    elif scn.base == "ridge":
        off = ridge_offset(site)
    else:
        off = None
    team = FL.make_team(scn.team, radio=scn.radio)
    kw = dict(t_max=int(scn.tmax), blank=blank, **scn.world_kw)
    if off is not None:
        kw["ipp_offset"] = off
    if scn.cond_kw:
        kw["cond_kw"] = dict(scn.cond_kw)
    if scn.nav:
        kw["nav"] = dataclasses.replace(F.NAV, **scn.nav)
    if scn.subj:
        kw["subj_prm"] = SU.SubjectParams(**scn.subj)
    info = dict(site=sid, ipp_offset=off)
    if scn.weather == "recall":
        rng_l = np.random.default_rng([int(seed), 13])           # World's delay_h stream (identical formula)
        delay_h = int(round(min(max(math.exp(math.log(E.LKP_DELAY_MED_H) + E.LKP_DELAY_SD * rng_l.normal()), 0.5), 36.0)))
        c, winfo = recall_cond(sid, seed, scn.tmax, delay_h)
        kw["cond"] = c
        info.update(weather=winfo)
    w = E.World(site, team, seed=seed, **kw)
    w.__class__ = _SW
    w._stress_info = info
    w._truth_sense, w._truth_move = dict(scn.truth_sense), dict(scn.truth_move)
    if scn.stagger:                       # held before the first decision (decide runs before the first step)
        w.drones[1].swap_until = 10 ** 9
    hook = scn.hook or ("stagger" if scn.stagger else None)
    w._hook = HOOKS[hook] if hook else None
    w._hook_state = {}
    if scn.foliage:
        w.links = R.LinkModel(site, R.Foliage(**scn.foliage))
    for name in scn.post:
        POST[name](w, scn, seed)
    if off is not None and scn.base == "ridge":
        info["ridge_diff_db"] = round(_RIDGE.get(sid + ":db", float("nan")), 1)
    return w


@contextlib.contextmanager
def scenario_env(scn):
    """process-wide (known) patches of a scenario: module globals and radio parameters; restores afterwards."""
    from optsearch.world import radio as R
    _install_dynamic_hazard()
    patches = dict(scn.glob)
    radios = dict(R.RADIOS)
    halow, lora = R.HALOW, R.LORA
    try:
        for name, ch in scn.radios.items():
            R.RADIOS[name] = dataclasses.replace(R.RADIOS[name], **ch)
        R.HALOW, R.LORA = R.RADIOS["halow"], R.RADIOS["lora"]
        if scn.radios or scn.foliage:     # disk caches of planner link tables keyed by MODEL_VERSION: keep them apart
            patches["optsearch.world.radio:MODEL_VERSION"] = R.MODEL_VERSION + "+stress-" + scn.name
        with patched(patches):
            _clear_planner_link_caches()
            yield
    finally:
        R.RADIOS.clear(); R.RADIOS.update(radios)
        R.HALOW, R.LORA = halow, lora
        _clear_planner_link_caches()


# ---- glimpse constructor ---------------------------------------------------------------------------------------------
def glimpse_point(scn, seed, make_policy, t_lo=600, t_hi=2700, t_gap=1200):
    """run the policy on the blank twin (identical trajectory and link draws until the subject first enters a camera's
    view) to t_hi + t_gap, sampling searcher positions every 5 s (under canopy, sensing, t in [t_lo, t_hi]) and every
    searcher's truth connectivity to the base's component. #20 glimpse (adversarial): choose the sample maximising
    cell cover x min(time until that drone is next connected to the base, t_gap) / t_gap x (0.25 + 0.75 min(distance
    to the nearest climbable gap / 50 m, 1)): the subject is met in dense cover just before the longest disconnection
    (relays included: their links are in the truth graph). onpath: a uniformly drawn sample. Returns (x, y, info) or
    None if the policy never flies under canopy while sensing in [t_lo, t_hi]."""
    from optsearch.world import radio as R, site as S
    from optsearch.sim import engine as E
    w = build_world(scn, seed, blank=True)
    _prep_subject(w, scn, seed)                     # same subject state as the real twin (behaviour RNG draws)
    pol = make_policy()
    pol.reset(w)
    pts, conn = [], {}
    t_end = t_hi + (t_gap if scn.glimpse else 0)
    while not w.done and w.t < t_end:
        if w.t % 10 == 0:
            pol.decide(w)
        w.step()
        if w.t % 5 == 0 and w.t >= t_lo:
            comp = w._components()
            for i, d in enumerate(w.drones):
                if w.team[i].role != "searcher":
                    continue
                conn.setdefault(i, []).append((w.t, bool(d.alive and comp[i] == comp[w.N])))
                if (w.t <= t_hi and d.alive and d.band == "under" and d.transit_s <= 0 and d.plan is not None
                        and d.plan.sense):
                    pts.append((d.x, d.y, w.t, i))
    if not pts:
        return None
    P = np.array([(x, y) for x, y, _, _ in pts])
    r_, c_ = S.Site.xy_cell(P[:, 0], P[:, 1])
    cov = np.asarray(w.site.cells["cover"])[r_, c_]
    gap = np.minimum(w.dist_gap[r_, c_] / 50.0, 1.0)
    dis = np.zeros(len(pts))
    for k, (_, _, t, i) in enumerate(pts):
        nxt = next((tt for tt, ok in conn.get(i, []) if tt >= t and ok), w.t)
        dis[k] = min(nxt - t, t_gap)
    if scn.glimpse:
        sc = cov * (dis / t_gap) * (0.25 + 0.75 * gap)
        k = int(np.argmax(sc))
    else:
        k = int(np.random.default_rng([int(seed), 37]).integers(len(pts)))
    rad = R.RADIOS[w.team[0].radio]
    pu = float(rad.p_up(w.links.path_loss(P[k:k + 1], E.UNDER_AGL, [[0.0, 0.0]], E.BASE_MAST))[0])
    x, y, t, i = pts[k]
    return x, y, dict(t_track=int(t), drone=int(i), cover=round(float(cov[k]), 3), p_up_base=round(pu, 4),
                      disconnected_s=int(dis[k]), dist_gap=round(float(w.dist_gap[r_[k], c_[k]]), 1), n_pts=len(pts))


def _prep_subject(w, scn, seed):
    """subject state for the on-path constructors: #20 glimpse = stationary, unresponsive, concealment 0.3; onpath =
    stationary (exhausted; responsiveness as the scenario's post constructors left it)."""
    if scn.glimpse:
        post_unresponsive(w, scn, seed)
        w.conceal = 0.3
    elif scn.onpath:
        s = w.subject
        if s.bs is not None:
            s.bs.moving, s.bs.exhausted = False, True
        s.mobile, s.lying = False, True


# ---- mission ---------------------------------------------------------------------------------------------------------
def _blk_of_tag(tag):
    """(r, c) of a GreedyRate / rollout block plan tag 'blk{r},{c}{band initial}'."""
    try:
        a, b = tag[3:].split(",")
        return int(a), int("".join(ch for ch in b if ch.isdigit()))
    except (ValueError, IndexError):
        return None


def _finite_check(row):
    bad = []
    for k, v in row.items():
        if isinstance(v, float) and not math.isfinite(v):
            bad.append(k)
    return bad


def run_mission(name, seed, make_policy, pol_name="?", decide_every=10):
    """one real mission of scenario `name` (subject present). Returns a flat result row incl. sanity flags."""
    from optsearch.world import behavior as BH
    scn = SCENARIOS[name]
    t0 = time.time()
    with scenario_env(scn):
        gp = None
        if scn.glimpse or scn.onpath:
            gp = glimpse_point(scn, seed, make_policy)
        w = build_world(scn, seed, blank=False)
        if scn.glimpse or scn.onpath:
            _prep_subject(w, scn, seed)
            if gp is not None:
                _place(w, gp[0], gp[1])
                w._stress_info["glimpse"] = gp[2]
            else:
                w._stress_info["glimpse"] = None
        sx0, sy0 = w.subject.x, w.subject.y
        pol = make_policy()
        pol.reset(w)
        cv = install_claim_view(pol, w, scn.claims) if scn.claims else None
        srch = [i for i in range(w.N) if w.team[i].role == "searcher"]
        dup_s, blk_by = 0, {}
        held_at_death = []
        alive0 = [True] * w.N
        e_min = [float("inf")] * w.N
        dec_t = []
        pos_prev, pos_nonmono = 0.0, 0
        sp_prev, subj_path = (w.subject.x, w.subject.y), 0.0
        while not w.done:
            if w.t % decide_every == 0:
                ts = time.perf_counter()
                pol.decide(w)
                dec_t.append(time.perf_counter() - ts)
            w.step()
            for i, d in enumerate(w.drones):
                if alive0[i] and not d.alive:
                    alive0[i] = False
                    held_at_death.append(dict(t=int(w.t), drone=i, cause=d.lost_cause, n_held=len(d.held),
                                              n_true=sum(1 for p in d.held if p["true"]), band=d.band))
                if d.alive and d.band in ("under", "above"):
                    e_min[i] = min(e_min[i], d.energy)
            if scn.claims:                      # concurrent duplicate coverage: >= 2 searchers sensing in one block
                inb = []
                for i in srch:
                    d = w.drones[i]
                    if (d.alive and d.plan is not None and d.plan.sense and d.band in ("under", "above")
                            and d.transit_s <= 0 and d.plan.tag.startswith("blk")):
                        rc = _blk_of_tag(d.plan.tag)
                        if rc is not None and abs(d.x - pol.BX[rc]) <= 50 and abs(d.y - pol.BY[rc]) <= 50:
                            inb.append(rc)
                            blk_by.setdefault(rc, set()).add(i)
                if len(inb) != len(set(inb)):
                    dup_s += 1
            subj_path += math.hypot(w.subject.x - sp_prev[0], w.subject.y - sp_prev[1])
            sp_prev = (w.subject.x, w.subject.y)
            if w.pos_curve and w.pos_curve[-1][1] < pos_prev - 1e-9:
                pos_nonmono += 1
            if w.pos_curve:
                pos_prev = w.pos_curve[-1][1]
        r = w.result()
    ev = w.events
    tdet = min([e[0] for e in ev if e[1] == "det" and e[3]], default=None)
    tdel = min([e[0] for e in ev if e[1] == "deliver" and e[3]], default=None)
    trev = [e for e in ev if e[1] == "review" and e[3]]
    causes = {}
    for e in ev:
        if e[1] == "lost":
            causes[e[3]] = causes.get(e[3], 0) + 1
    p_out = float(BH.p_out(BH.CATS[w.category], w.ipp)) if w.category else 0.0
    tags = {}
    for e in ev:
        if e[1] == "plan":
            k = "".join(ch for ch in str(e[3]) if ch.isalpha())[:12] or "-"
            tags[k] = tags.get(k, 0) + 1
    row = dict(scenario=name, family=scn.family, pol=pol_name, seed=int(seed), site=w._stress_info["site"],
               ipp=list(w.ipp), found=int(r["found"]), T=float(r["T"]), lost=int(r["lost"]),
               fd=int(r["false_dispatch"]), obj_rb=float(r["obj_rb"]), etd_rb=float(r["etd_rb"]),
               pos_T=float(r["pos_T"]), obj_act_rb=float(r["obj_act_rb"]), pos_act_T=float(r["pos_act_T"]),
               cost=float(r["cost"]), dets_true=int(r["dets_true"]), dets_false=int(r["dets_false"]),
               delivered=int(r.get("delivered", 0)), aborts=int(r.get("aborts", 0)),
               weather_recalls=int(r.get("weather_recalls", 0)), grounded_s=int(r.get("grounded_s", 0)),
               clamps=int(r.get("clamps", 0) or 0), pack_wait_s=float(r.get("pack_wait_s", 0.0)),
               dist_under=float(r["dist_under"]), dist_above=float(r["dist_above"]),
               t_first_true_det=tdet, t_first_true_deliver=tdel, n_true_reviews=len(trev),
               true_rejected=sum(1 for e in trev if not e[4]),
               lost_causes=causes, held_at_death=held_at_death,
               true_chips_lost=sum(h["n_true"] for h in held_at_death),
               subj_r_ipp=round(math.hypot(sx0 - w.ipp[0], sy0 - w.ipp[1])), subj_r_base=round(math.hypot(sx0, sy0)),
               subj_moved_m=round(math.hypot(w.subject.x - sx0, w.subject.y - sy0)), p_out=round(p_out, 4),
               subj_path_m=round(subj_path), subj_strategy=w.subject.strategy, plan_tags=tags,
               cond=r["cond"], category=w.category, subj_state=r.get("subj_state"),
               e_min_frac=[round(e / w.pack_j_of(i), 4) if math.isfinite(e) else None for i, e in enumerate(e_min)],
               pos_nonmono=pos_nonmono, dec_n=len(dec_t), dec_mean_s=float(np.mean(dec_t)) if dec_t else 0.0,
               dec_max_s=float(np.max(dec_t)) if dec_t else 0.0, info=w._stress_info,
               wall_s=round(time.time() - t0, 1))
    row["T_act"] = float(r["T"]) if r["found"] else None          # human-confirmed find + notice (engine t_found)
    if scn.claims:
        row.update(claims_mode=scn.claims, claim_view=cv is not None, dup_s=dup_s,
                   blocks_both=sum(1 for v in blk_by.values() if len(v) > 1), blocks_flown=len(blk_by),
                   leak_reads=(cv.leak_reads if cv else None), claim_reads=(cv.reads if cv else None),
                   leak_decisions=(len(cv.leak_keys) if cv else None),
                   claim_impl=("claimbook" if isinstance(cv, _ClaimStats) else "dict") if cv else None,
                   oracle_reads=getattr(cv, "oracle_reads", None))
    row["nonfinite"] = _finite_check(row)
    import resource
    row["rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    return row
