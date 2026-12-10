"""F0 constants. Every number here is an assumption of tier F0 (stated in experiments/MVE-A/summary.md).

Units: time in minutes (dt = 1 min), distance in km unless the name says _m.
"""
from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class F0Params:
    dt: float = 1.0                 # min per step
    H: int = 480                    # truncation (8 h land); 2 h reported by truncating the same rollouts
    # --- platform (2 kg-class multirotor; study-06 hardware class) ---
    v_cruise: float = 0.9           # km/min (15 m/s)
    endurance: float = 40.0         # min of flight per battery
    t_swap: int = 3                 # min on the ground for a battery swap
    rtb_margin: float = 2.0         # min reserve on top of the time to fly home
    # --- sensing (per 1-min search step inside a 1 km^2 region) ---
    sweep60: float = 0.045          # km^2/min effective sweep at 60 m AGL in the open (15 m/s x 50 m)
    sweep120: float = 0.070         # km^2/min at 120 m AGL (15 m/s x 78 m: wider swath, lower GSD)
    canopy_occl: float = 0.8        # vis = 1 - canopy_occl * tree_frac (FIELD_ROC canopy pd ~0.2 of open)
    vis120_exp: float = 1.6         # vis at 120 m = vis60 ** vis120_exp (more oblique, coarser GSD)
    fa_rate: float = 0.033          # false alarms per drone-minute of search (FIELD_ROC, study 06)
    p_conf: float = 0.85            # P(confirm positive | true object)          (descend + orbit, t_conf min)
    q_conf: float = 0.05            # P(confirm positive | false-alarm object)
    t_conf: int = 2                 # min per confirmation
    h_true: float = 0.95            # human imagery check at base: P(pass | true)
    h_false: float = 0.05           # P(pass | false alarm)
    sig_hit_m: float = 15.0         # geolocation error of a first hit (60 m AGL)
    sig_conf_m: float = 5.0         # geolocation error after confirm / while tracking
    p_track: float = 0.8            # P(re-fix per minute) while tracking an object within r_track
    r_track_m: float = 150.0        # a tracker / confirmer can re-find the object only within this distance of the fix
    # --- comm ---
    link_theta: float = 2.0         # min, temporal correlation time of each link's up/down Markov chain
    sbd_base: float = 0.95          # P(SBD session succeeds within a 1-min step) under open sky (10-60 s latency)
    sbd_slope0: float = 15.0        # deg: region mean slope at which terrain starts masking the sky
    sbd_slope_span: float = 30.0    # deg: P_sky falls linearly to sbd_floor over this span
    sbd_floor: float = 0.5
    # --- responders (goal.md 2, plan.md 3.1, D0018) ---
    alpha: float = 0.1
    r_a_m: tuple = (25.0, 50.0, 100.0, 200.0)
    primary_r: int = 1              # index of r_a used for the RL reward (50 m)
    delta_fa: int = 30              # min responders are blocked after a false dispatch

    @property
    def rho_link(self):
        return math.exp(-self.dt / self.link_theta)


@dataclass(frozen=True)
class MotionParams:
    """regime 'static' (never moves), 'hashimoto' (net ~0.064 m/s blended), 'fast' (responsive/active walker)."""
    mobile: bool = False
    v_move_m: float = 36.0          # m/min while moving (0.6 m/s)
    heading_sd: float = 0.6         # rad per min heading diffusion
    p_move_rest: float = 1 / 20.0   # per min
    p_rest_move: float = 1 / 60.0
    p_stop: float = 1 / 360.0       # per min hazard of stopping for good. Net speed 0.072 m/s at 1 h, 0.056 at 2 h
                                    # (Hashimoto 2022 blended net speed 0.064 m/s)
    p_start_moving: float = 0.25


MOTION = {
    "static": MotionParams(mobile=False),
    "hashimoto": MotionParams(mobile=True),
    # 'fast': stays on the move (lower rest / stop hazards, 1 m/s): net 0.36 m/s at 1 h, 0.27 at 2 h (sensitivity)
    "fast": MotionParams(mobile=True, v_move_m=60.0, heading_sd=0.4, p_move_rest=1 / 40.0, p_rest_move=1 / 20.0,
                         p_stop=1 / 720.0, p_start_moving=0.5),
}

# C4 behaviour-profile presets (HANDOFF_6H §4 C4; fit by scripts/c4_profiles.py fit, table in
# Docs/Research/optsearch/experiments/C4-profiles/presets_fit.csv). Final-location rings (25/50/75/95 %) per Koester 2008
# LPB: dementia = Dementia chapter p.164 (primary); hiker = repo ISRID rings; child 10-12 / hunter / runner = IGT4SAR
# transcription (25/50/75 only). _tm = temperate mountain (E1/E2/E3/E5), _dm = dry mountain (E6). Rest rates are the
# 'hashimoto' defaults; p_stop from the mobility table where one exists (dementia, hiker), else fitted to the rings.
# Additive only: 'static' / 'hashimoto' / 'fast' above are unchanged (golden test tests/test_c4_profiles.py).
PROFILES = {
    "dementia_tm": MotionParams(mobile=True, v_move_m=38.76, heading_sd=0.05, p_stop=0.00916, p_start_moving=1.0),
    "dementia_dm": MotionParams(mobile=True, v_move_m=81.1, heading_sd=0.4, p_stop=0.002564, p_start_moving=0.25),
    "hiker_tm": MotionParams(mobile=True, v_move_m=80.53, heading_sd=0.05, p_stop=0.003843, p_start_moving=0.25),
    "hiker_dm": MotionParams(mobile=True, v_move_m=84.0, heading_sd=0.05, p_stop=0.003843, p_start_moving=0.25),
    "child10_12_tm": MotionParams(mobile=True, v_move_m=21.9, heading_sd=0.1, p_stop=0.001389, p_start_moving=0.25),
    "child10_12_dm": MotionParams(mobile=True, v_move_m=69.27, heading_sd=0.05, p_stop=0.004167, p_start_moving=0.25),
    "hunter_tm": MotionParams(mobile=True, v_move_m=21.75, heading_sd=0.05, p_stop=0.001389, p_start_moving=0.25),
    "hunter_dm": MotionParams(mobile=True, v_move_m=59.05, heading_sd=0.1, p_stop=0.001389, p_start_moving=0.25),
    "runner": MotionParams(mobile=True, v_move_m=81.39, heading_sd=0.7, p_stop=0.000694, p_start_moving=0.25),
}
MOTION.update(PROFILES)
