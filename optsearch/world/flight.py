"""Fast-tier flight model for a 2 kg searcher (SYSTEM.md §2 "Flight"). Every constant is a row in docs/SOURCES.md.

Safe speed (owner #19, "visible free distance should cover delay travel plus braking"):
    v * t_d + v^2 / (2 a) = d_free
  d_free = mean free path along the flight corridor among trunks and understorey obstacles (Poisson obstacle field):
    d_free = 1 / sum_k n_k (w + d_k + 2 m),  capped by the perception range R_sense.
  t_d = t_sense + t_track + t_proc / (1 - rho)  (M/M/1-style latency growth with onboard compute utilisation rho;
  owner #21), plus a / (2 j) for the jerk-limited onset of braking (PX4 MPC_JERK_AUTO). Validated 12-06 (W13, F2)
  against Karhunen et al. 2025 (arXiv 2512.14340 Table 3-4: 1.9 kg lidar quad, 2 m/s fine at ~1000 trees/ha, fails at
  ~2200) and the speed/density survey in its Table 1; see optsearch/tests/test_flight_validation.py.
Loss/abort hazard per metre: h = h2 * (v * V_SAFE_REF / v_safe / 2)^k, fitted to Karhunen et al. 2025 Table 4.
Power: rotary-wing momentum/Zeng et al. 2019 form (blade profile + induced + parasite) + avionics.
Odometry drift: position error sd grows as delta * path length under canopy; reset by GNSS above the canopy.
"""
import math
from dataclasses import dataclass, replace

import numpy as np

G = 9.81


@dataclass(frozen=True)
class Airframe:
    """Option A of docs/scouting/PARAMS_2026-12-06.md §2: AOS 7 EVO, T-Motor F90 1300 KV + GF7042 on 6S, Orin Nano
    (15 W), OAK-D Pro W, Unitree L2, Cube Orange, Boson 640, MM8108 HaLow; Tattu 6S 5000 mAh LiPo. AUW 1.973 kg.
    Zeng et al. 2019 Eq. 6 parameters are battery-side (fitted to the F90 thrust table, §3)."""
    mass_kg: float = 1.973
    width_m: float = 0.45           # AOS 7 EVO 293 mm wheelbase + 7-inch props (PENDING owner CAD)
    p0_w: float = 77.0              # blade profile power (sweep 61-91)
    pi_w: float = 237.0             # induced hover power (sweep 223-253)
    v0: float = 8.9                 # mean induced velocity in hover (m/s)
    u_tip: float = 95.0             # rotor tip speed (m/s)
    s_fp_m2: float = 0.025          # flat-plate drag area (sweep 0.01-0.05; UNVERIFIED estimate)
    eta: float = 0.80               # drive efficiency for the parasite term
    rho_air: float = 1.225
    p_avionics_w: float = 37.8      # at the battery (Orin 15 W mode; 25 W mode adds 11 W)
    battery_wh: float = 111.0
    kappa: float = 0.957            # rate-capacity factor (Bauersfeld & Scaramuzza 2022 Eq. 21)
    reserve: float = 0.20           # landing reserve (operational, swept 0.1-0.3)
    cold: float = 1.0               # cold derate (P42A curve: 0.93 at 0 C, 0.81-0.86 at -20 C)
    eta_climb: float = 0.55         # electrical FM x eta at hover (172.6 W ideal / 314 W measured)
    a_brake: float = 3.0            # PX4 MPC_ACC_HOR default, autonomous modes (m/s^2); MPC_ACC_HOR_MAX 5.0 applies to
                                    # manual position mode only (PX4 parameter reference, checked 12-06). Was 5.0.
    j_brake: float = 4.0            # PX4 MPC_JERK_AUTO default (m/s^3): braking reaches a_brake after a / j = 0.75 s
    v_max: float = 12.0
    # class traits (heterogeneous fleets, SYSTEM.md §13 I1; defaults = airframe A, a multirotor)
    name: str = "A"
    bands: tuple = ("under", "above")           # altitude bands the class may fly (engine clamps others)
    roles: tuple = ("searcher", "relay", "anchor")
    fw: "FixedWing" = None                      # fixed-wing VTOL parameters (above only, min speed, turn radius)
    tether: "Tether" = None                     # tethered relay at the base (unlimited energy, height-limited)
    perch_ok: bool = True
    cams_ok: tuple = None                       # camera keys the class can carry (None = any)
    charge_s_full: float = None                 # datasheet full-charge time of one pack set (s) on the class's own
                                                # charger; None = the base's generic port (Logistics.charge_w)
    hover_min_ds: float = None                  # datasheet hover endurance to 0 % (min): 10 % model check
    flight_min_ds: float = None                 # datasheet max flight time to 0 % (min): best speed (fixed wing:
                                                # cruise incl. VTOL)
    price_usd: float = None
    p_above_mult: float = 1.0                   # above-canopy flight power multiplier (sweep: C 1.00-1.06, FLEET §11.1)
    wind_launch_ms: float = None                # no launch above this wind at flight altitude (m/s); None = the world's
    wind_recall_ms: float = None                # recall above this; None = conditions.WIND_LIMIT (both, as before)
    swap_s: float = None                        # land + swap + preflight (s); None = Logistics.swap_s
    packs: int = None                           # packs per airframe in rotation; None = Logistics.packs_per_drone

    @property
    def usable_frac(self):
        return self.kappa * (1 - self.reserve) * self.cold


AIRFRAME_B = None   # set below: 6S2P Molicel P42A pack (AUW 2.151 kg, 186 Wh, 21.8 min hover)


@dataclass(frozen=True)
class NavStack:
    t_sense_s: float = 0.18         # Unitree L2 full 360 deg refresh (5.55 Hz)
    t_track_s: float = 0.22         # position-controller tracking delay: PX4 CP_DELAY default 0.4 s = range-sensor delay
                                    # + controller tracking delay; minus the L2 scan time above (W13 F2, 12-06)
    t_proc_s: float = 0.042         # sensing-to-plan, Loquercio et al. 2021 (TX2), at nominal load
    rho_nav: float = 0.45           # Orin Nano utilisation from the nav stack (ASSUMED, swept; no Orin Nano study)
    rho_det: float = 0.30           # added utilisation from onboard detection (ASSUMED, swept)
    r_sense_m: float = 15.0         # L2 range at 10 % reflectivity (datasheet); OAK-D depth 0.7-12 m
    margin_m: float = 0.5           # clearance each side (ASSUMED)
    n_under: float = 0.07           # understorey obstacles per m^2: FIA saplings 2.5-12.7 cm, site means 0.026-0.109 (W7); swept 0-0.4
    d_under: float = 0.063          # their mean width (m): FIA sapling QMD 6.0-7.6 cm (W7)


AF = Airframe(price_usd=7500.0)  # BOM central, FLEET §8: Orin Nano $249, Unitree L2 $419, OAK-D Pro W $529, Cube Orange+
                                 # set $451, Boson 640 32 deg $3.75-6.35k (src); frame + motors + ESC + props + GNSS
                                 # $0.7-1.2k, 2 packs $250, HaLow $50-150 (ASSUMED); range 6.4-9.2k. Loss cost stays
                                 # 600 s (priced as an enterprise thermal drone, ~$22k; FLEET §8)
AIRFRAME_B = replace(AF, name="B", price_usd=7600.0,  # A + 6S2P P42A pack instead of Tattu (ASSUMED +$100)
                      mass_kg=2.151, p0_w=89.0, pi_w=270.0, v0=9.3, battery_wh=186.0, kappa=0.969)
NAV = NavStack()


def latency(nav=NAV, det_on=1.0):
    """perception-to-command delay (s): sensing + controller tracking + processing inflated by compute load."""
    rho = min(nav.rho_nav + det_on * nav.rho_det, 0.97)
    return nav.t_sense_s + nav.t_track_s + nav.t_proc_s / (1.0 - rho)


def stop_delay(af=AF, nav=NAV, det_on=1.0):
    """effective delay of the braking rule: latency + a / (2 j). A jerk-limited stop from v covers
    v (t_d + a/2j) + v^2/2a - a^3/24j^2; the last term (0.07 m) is dropped (conservative)."""
    return latency(nav, det_on) + af.a_brake / (2.0 * af.j_brake)


def free_path(n_trunk, d_trunk, af=AF, nav=NAV):
    """mean free path (m) along the corridor; arrays OK."""
    w = af.width_m + 2 * nav.margin_m
    lam = np.asarray(n_trunk) * (w + np.asarray(d_trunk)) + nav.n_under * (w + nav.d_under)
    return np.minimum(1.0 / np.maximum(lam, 1e-9), nav.r_sense_m)


def v_safe(n_trunk, d_trunk, af=AF, nav=NAV, det_on=1.0):
    """largest v with v t_d + v^2/(2a) <= d_free (t_d = stop_delay); capped at af.v_max."""
    d = free_path(n_trunk, d_trunk, af, nav)
    td, a = stop_delay(af, nav, det_on), af.a_brake
    v = a * (-td + np.sqrt(td * td + 2 * d / a))
    return np.minimum(v, af.v_max)


H2_PER_M = 2.0e-3     # loss/abort events per metre at 2 m/s commanded in the reference forest (v_safe = V_SAFE_REF).
                      # MLE (W13 F2, 12-06) on Karhunen et al. 2025 (arXiv 2512.14340v3) Table 4 + per-flight tables,
                      # optimized system (1.9 kg quad, Mid-360 lidar, 1-1.5 m AGL): tree hits + NaN motor cuts +
                      # unstable flight = 6 events in 3.4 km at 1 and 2 m/s target in 1040 / 2220 trees/ha boreal
                      # plots, fitted with this function and the engine's cap v <= v_safe; 95 % CI 7.5e-4 - 4.4e-3.
                      # Including leaf-cloud aborts: 5.4e-3; their original system: 2.1e-2. ForVis under-canopy offline
                      # VIO failure 1 % of ~83 m runs (Table VII; 1.2e-4 /m) is the state-estimation part only.
                      # Was 1e-4 (ASSUMED). Sweep 2e-4 (10x better mature stack; no public data) - 5.4e-3.
K_SPEED = 2.32        # hazard ~ v^k: Loquercio et al. 2021 real forests, 2/10 failures at 7 m/s vs 4/10 at 10 m/s
                      # (-ln(1-p) ratio 2.29). Karhunen Table 4 profile likelihood favours steeper (k 4-6, +1.3-2.0 log-lik).
V_SAFE_REF = 2.63     # braking-rule v_safe of the Karhunen medium plot (1040 trees/ha, QMD 0.18 m ASSUMED; default
                      # understorey) = the forest where H2_PER_M applies; difficult plot (2220/ha, QMD 0.13) -> 1.77.
ETA_TRACK = 0.74      # realized mean flying speed / target speed under canopy: Karhunen Table 3 optimized system
                      # 0.80, 0.74, 0.74, 0.66 (1 and 2 m/s, medium and difficult; difficult 2 m/s = 0.75 x v_safe).
TORT_REAL = (1.04, 1.26)   # flying / point-to-point speed, same table (engine TORTUOSITY 1.1 lies inside)


def realized_speed(v_cmd, vs, eta=ETA_TRACK):
    """mean flying speed (along the path) for commanded v_cmd in a cell with safe speed vs (engine proposal, F2)."""
    return np.minimum(np.asarray(v_cmd, float), vs) * eta


def hazard_per_m(v, vs, h2=None, k=None):
    """per-metre loss/abort hazard at commanded speed v (engine: min(cmd, vs)) in a cell with braking-rule safe speed vs
    (denser forest -> lower vs -> higher hazard). H2_PER_M / K_SPEED are read at call time (module sweeps apply)."""
    h2 = H2_PER_M if h2 is None else h2
    k = K_SPEED if k is None else k
    v_eq = np.asarray(v) * V_SAFE_REF / np.maximum(vs, 0.3)
    return h2 * (v_eq / 2.0) ** k


def power_w(v, af=AF):
    """electrical power (W) at airspeed v: Zeng et al. 2019 Eq. 6 (battery-side fit) + avionics. Fixed wing: wing-borne
    power at max(v, v_min) (fw_power_w); tether: 0 drawn from a pack."""
    if af.fw is not None or af.tether is not None:
        return _class_power_w(v, af)
    v = np.asarray(v, float)
    ind = af.pi_w * np.sqrt(np.maximum(np.sqrt(1 + v ** 4 / (4 * af.v0 ** 4)) - v ** 2 / (2 * af.v0 ** 2), 0.0))
    par = 0.5 * af.rho_air * af.s_fp_m2 * v ** 3 / af.eta
    return af.p0_w * (1 + 3 * v ** 2 / af.u_tip ** 2) + ind + par + af.p_avionics_w


def ground_speed(v, ux, uy, wx, wy, v_air_max):
    """ground speed along unit (ux, uy) at commanded speed v in wind (wx, wy), with airspeed |g u - w| <= v_air_max.
    Largest g <= v solving g^2 - 2 g (u.w) + |w|^2 <= v_air_max^2 (0 if the crosswind exceeds v_air_max)."""
    uw = ux * wx + uy * wy
    disc = uw * uw - (wx * wx + wy * wy) + v_air_max * v_air_max
    if disc < 0:
        return 0.0
    return float(max(0.0, min(v, uw + math.sqrt(disc))))


def climb_j(dh_m, af=AF):
    if af.tether is not None:
        return 0.0 * np.maximum(dh_m, 0.0)
    return af.mass_kg * G * np.maximum(dh_m, 0.0) / af.eta_climb


def usable_j(af=AF):
    if af.tether is not None:
        return float("inf")
    return af.battery_wh * 3600.0 * af.usable_frac


DRIFT_FRAC = 0.006   # horizontal odometry drift, fraction of path, lidar+VIO class. Liu et al. RA-L 2022 Table I
                     # (1.1 km loop, XY column): 3.93 m = 0.36 % SLOAM+VIO, 7.92 m = 0.72 % VIO-only (0.92 % is 3D total).
                     # Camera-only VIO under canopy is worse: ForVis Table II 1.9-3.1 % (vs a meter-grade reference);
                     # Zhou et al. 2022 swarm logs, raw VIO vs swarm-corrected odometry, 21 forest flights of 57-111 m:
                     # 0.6-5.2 %, median 2.6 % (W13 F2); Liu Fig. 8 VIO-only 800 m mission ~60 m (7.5 %).
                     # Sweep 0.0036-0.026 (upper end = lidar degraded to camera VIO).
DRIFT_CORR_M = 1000.0  # path length over which the drift direction persists. Zhou logs: error grows linearly over
                       # 57-111 m flights (bias-like); with 1000 m, the engine process gives 0.60 % mean error at 1.1 km
                       # (Liu loop 0.36-0.72 %); the engine's current 100 m redraw gives 0.18 % (W13 F2 proposal).


def summary(af=AF):
    vs = np.linspace(0, 15, 1501)
    P = power_w(vs, af)
    E = usable_j(af)
    ibr = int(np.argmin(P[1:] / vs[1:])) + 1
    return dict(P_hover_W=float(P[0]), endurance_hover_min=E / P[0] / 60, v_min_power=float(vs[np.argmin(P)]),
                endurance_max_min=E / P.min() / 60, v_best_range=float(vs[ibr]), range_best_km=E / P[ibr] * vs[ibr] / 1e3,
                P_2ms_W=float(power_w(2.0, af)), endurance_2ms_min=E / float(power_w(2.0, af)) / 60)




# ---- airframe classes (heterogeneous fleets, SYSTEM.md §13 I1; W20 12-06) -------------------------------------------
# An Airframe carries its class traits (bands, roles, fixed-wing / tether parameters), so F.power_w / climb_j / usable_j
# / v_safe are class-correct for any airframe a planner gets from World.af_of(i). The engine resolves DroneSpec.airframe
# through CLASSES (+ NavStack, + optional compute tier). Class "A" is the default airframe above (World(af=, nav=)
# overrides it, as before). Class values: W19 interim scouting relayed by the lead 12-06 ~23:00Z (full sources in
# docs/scouting/FLEET_2026-12-06.md); PENDING marks values still to be confirmed there. Endurance convention: the
# engine's mission endurance = Wh x kappa x (1 - reserve) / P, ~20 % below datasheet "to 0 %" figures.

@dataclass(frozen=True)
class FixedWing:
    """fixed-wing VTOL. Wing-borne power P(v) = k3 v^3 + k1 / v + avionics (parabolic drag polar: k3 = rho S CD0 /
    (2 eta), k1 = 2 W^2 / (rho pi e AR S eta); Beard & McLain 2012 ch. 4), fitted to two published power points.
    Multirotor (VTOL) mode only at launch / landing: fixed energy e_vtol_j per take-off + landing pair."""
    k3: float
    k1: float
    v_min: float = 14.0             # minimum commanded airspeed (stall x margin)
    v_max: float = 25.0
    v_cruise: float = 17.0
    bank_deg: float = 30.0          # coordinated turn bank: R = v^2 / (g tan(bank))
    e_vtol_j: float = 80e3          # VTOL take-off + landing (both), J
    t_transition_s: float = 15.0    # hover <-> wing-borne transition, each way

    @staticmethod
    def from_points(v1, p1, v2, p2, p_av):
        """k3, k1 from wing-borne power p1 at v1 and p2 at v2 (W, incl. avionics p_av)."""
        a = np.array([[v1 ** 3, 1 / v1], [v2 ** 3, 1 / v2]])
        k3, k1 = np.linalg.solve(a, np.array([p1 - p_av, p2 - p_av]))
        return float(k3), float(k1)

    def turn_radius(self, v):
        return float(v) ** 2 / (G * math.tan(math.radians(self.bank_deg)))


@dataclass(frozen=True)
class Tether:
    """tethered relay at the base: ground power over the tether (unlimited energy), height-limited."""
    h_max_m: float = 45.0           # Fotokite Sigma (W19); Elistair Orion 2.2 TE 100 m (class "F100")
    setup_s: float = 30.0           # Fotokite < 30 s (Orion < 15 min); not charged yet (launch = climb time)


@dataclass(frozen=True)
class DroneClass:
    """resolved class of one drone: airframe (with traits) + navigation stack."""
    name: str
    af: Airframe
    nav: NavStack = NAV

    @property
    def bands(self):
        return self.af.bands

    @property
    def fw(self):
        return self.af.fw

    @property
    def tether(self):
        return self.af.tether


def make_multirotor(name, mass_kg, prop_d_m, n_rotors, battery_wh, width_m, fm_el=AF.eta_climb, kappa=0.96,
                    s_fp_m2=None, p_avionics_w=AF.p_avionics_w, v_max=AF.v_max, **kw):
    """Zeng et al. 2019 parameters from momentum theory when no class fit exists (sweeps, new classes), scaled like
    airframe A's fit: ideal hover power (m g)^1.5 / sqrt(2 rho A_disk), battery-side rotor power = ideal / fm_el, split
    into blade profile and induced in A's ratio (77 / 237), v0 = sqrt(m g / (2 rho A)). Reproduces A (172 W ideal,
    314 W, v0 8.9) from its own mass and 7-inch props. Flat-plate area scales with width^2 from A unless given."""
    a_disk = n_rotors * math.pi * (prop_d_m / 2) ** 2
    w = mass_kg * G
    ideal = w ** 1.5 / math.sqrt(2 * AF.rho_air * a_disk)
    p_rot = ideal / fm_el
    f0 = AF.p0_w / (AF.p0_w + AF.pi_w)
    return Airframe(name=name, mass_kg=mass_kg, width_m=width_m, p0_w=f0 * p_rot, pi_w=(1 - f0) * p_rot,
                    v0=math.sqrt(w / (2 * AF.rho_air * a_disk)),
                    s_fp_m2=s_fp_m2 if s_fp_m2 is not None else AF.s_fp_m2 * (width_m / AF.width_m) ** 2,
                    battery_wh=battery_wh, kappa=kappa, eta_climb=fm_el, p_avionics_w=p_avionics_w, v_max=v_max, **kw)


def scale_mass(af, mass_kg, p_avionics_w=None, name=None):
    """same airframe at another mass (payload / compute kit): momentum theory, rotor power ~ m^1.5, v0 ~ m^0.5
    (FLEET §2, §7). Multirotors only."""
    k = mass_kg / af.mass_kg
    return replace(af, name=name or af.name, mass_kg=mass_kg, p0_w=af.p0_w * k ** 1.5, pi_w=af.pi_w * k ** 1.5,
                   v0=af.v0 * k ** 0.5, p_avionics_w=af.p_avionics_w if p_avionics_w is None else p_avionics_w)


# Values: docs/scouting/FLEET_2026-12-06.md (W19, final 12-06) §2 (C, C2, D fields), §3 (E), §4 (F), §9 (rows).
# hover_min_ds / flight_min_ds: datasheet "to 0 %" figures the model is checked against at reserve 0 (tests/test_fleet).
# C: compact long-endurance multirotor, Skydio X10 + VT300-Z (Boson+ 640): P_hover 256 W, mission hover 28.0 min
# (reserve 0.2); datasheet 35 hover / 40 flight. Nav: 6 x 200 deg cameras, 20 m (never binds under canopy). Charge
# 60 min (230 W dual). Price central $22k (16.5-35.6k). eta_climb = fitted FM x eta. Nav latency: A's stack (Orin Nano
# class) unless a compute tier is given.
AIRFRAME_C = Airframe(name="C", mass_kg=2.11, width_m=0.65, p0_w=80.7, pi_w=145.4, v0=5.47, u_tip=100.0, s_fp_m2=0.052,
                      eta=0.8, p_avionics_w=30.0, battery_wh=154.0, kappa=0.97, v_max=16.0, eta_climb=0.50,
                      charge_s_full=3600.0, hover_min_ds=35.0, flight_min_ds=40.0, price_usd=22000.0,
                      wind_launch_ms=12.8, wind_recall_ms=12.8, swap_s=120.0)    # gust rating 12.8 (src); swap ASSUMED 30-180
NAV_C = replace(NAV, r_sense_m=20.0)
# C2 (C'): DJI Matrice 4T, 1.219 kg, 99.5 Wh, mission hover 33.6 min; datasheet 42 hover / 49 flight; ~$7.5k. No
# GPS-denied autonomy: above the canopy only (the cheap long-endurance above-canopy searcher). Its "1280" thermal is
# super-resolved 640: use "thermal" / "thermal_640". v_max 15 operational (ASSUMED; datasheet 21).
AIRFRAME_C2 = Airframe(name="C2", mass_kg=1.219, width_m=0.60, p0_w=33.1, pi_w=84.8, v0=4.55, u_tip=90.0,
                       s_fp_m2=0.050, eta=0.8, p_avionics_w=20.0, battery_wh=99.5, kappa=0.97, v_max=15.0,
                       eta_climb=0.46, bands=("above",), hover_min_ds=42.0, flight_min_ds=49.0, price_usd=7500.0,
                       wind_launch_ms=12.0, wind_recall_ms=12.0, swap_s=120.0)   # wind 12 (src); swap as A (ASSUMED)
# D: large multirotor, Matrice 350 RTK + H30T (native 1280 thermal gimbal, 28 W): 7.39 kg, 526.4 Wh, P_hover 842 W,
# mission hover 29.1 min (NOT the 45-55 min no-payload figure). Datasheet anchor (no payload, 6.47 kg, 40 W, 8 m/s):
# 55 min, model 50.1 (-8.9 %; tests). v_max 17 operational (datasheet 23); wind limit 12 m/s (not per class yet); hot
# swap 30-60 s (swap_s not per class yet); 2 packs per 60 min on 992 W. ~$23k. Under canopy: only where the stand is
# passable for 1.17 m (percolation, < ~2000 trunks/ha; F.passable) and 24 % slower; nav = A's stack (ASSUMED).
AIRFRAME_D = Airframe(name="D", mass_kg=7.39, width_m=1.17, p0_w=386.9, pi_w=386.9, v0=5.76, u_tip=75.0, s_fp_m2=0.12,
                      eta=0.8, p_avionics_w=68.0, battery_wh=526.4, kappa=0.97, v_max=17.0, eta_climb=0.54,
                      charge_s_full=3600.0, price_usd=23000.0,
                      wind_launch_ms=12.0, wind_recall_ms=12.0, swap_s=45.0)     # wind 12 (src); hot swap 30-60 s (ASSUMED 30-120)
D_NO_PAYLOAD = replace(scale_mass(AIRFRAME_D, 6.47, p_avionics_w=40.0, name="D0"), flight_min_ds=55.0)   # check only (8 m/s)
# DN: D + nav kit (Orin NX + Unitree L2 + mount, +0.5 kg, +30 W; ASSUMED): what D needs to search GNSS-denied under
# canopy with the study's stack. Mission hover 25.8 min.
AIRFRAME_DN = replace(AIRFRAME_D, name="DN", mass_kg=7.89, p0_w=426.9, pi_w=426.9, v0=5.95, p_avionics_w=98.0,
                      price_usd=24100.0)   # + Orin NX $650 + Unitree L2 $419 (FLEET §7-8)
# E: fixed-wing VTOL, Quantum Trinity F90+ (5.0 kg, span 2.394 m, 259 Wh 6S4P Li-ion). Drag polar with L/D 14 at
# 15 m/s (ASSUMED 10-16), eta_p fitted to 90 min: cruise 152 W @ 17 m/s, loiter 128 W @ v_min 14 (ASSUMED 12-17), dash
# v_max 20 (ASSUMED 17-22), turn radius 51 m @ 17 / 35 m @ 14 at 30 deg bank, VTOL 77 kJ per sortie (ASSUMED 50-150),
# kappa 0.95 (W19 fit). Mission 69 min cruise / 82 min loiter. Charge ~60 min. No integrated SAR thermal: thermal
# payload ASSUMED (640-class, +$5-12k) -> cams_ok includes the 320 / 640 tiers. $21-25k airframe (~32k with thermal).
_K3E, _K1E = FixedWing.from_points(17.0, 152.0, 14.0, 128.0, 25.0)
AIRFRAME_E = Airframe(name="E", mass_kg=5.0, width_m=2.394, battery_wh=259.0, kappa=0.95, v_max=20.0,
                      p_avionics_w=25.0, bands=("above",), perch_ok=False, charge_s_full=3600.0,
                      fw=FixedWing(k3=_K3E, k1=_K1E, v_min=14.0, v_max=20.0, v_cruise=17.0, bank_deg=30.0,
                                   e_vtol_j=77e3, t_transition_s=15.0),
                      cams_ok=("rgb", "thermal", "thermal_640", "thermal_320"), flight_min_ds=90.0, price_usd=32000.0,
                      wind_launch_ms=9.0, wind_recall_ms=12.0, swap_s=120.0, packs=1)
# E wind: VTOL (launch / landing) 9 m/s, cruise 12 m/s (F90+; Pro 11 / 14; src). One nose pack (charge-bound, ~60 min;
# packs ASSUMED 1, sweep 1-3); swap 120 s ASSUMED.
# F: tethered relay at the base, Fotokite Sigma: height <= 45 m, 24 h (unlimited for 3-6 h), deploy < 30 s, wind to
# 11.1 m/s (not per class yet), HaLow at mast height (ASSUMED third-party radio). ~$49k. Relay only, no search.
# F100: Elistair Orion 2.2 TE, 100 m tether, deploy < 15 min, price ASSUMED 100-200k.
AIRFRAME_F = Airframe(name="F", mass_kg=1.4, width_m=1.0, battery_wh=0.0, bands=("above",), roles=("relay", "anchor"),
                      perch_ok=False, tether=Tether(h_max_m=45.0, setup_s=30.0), price_usd=49000.0,
                      wind_launch_ms=11.1, wind_recall_ms=11.1)                   # operated to 11.1 m/s (src)
AIRFRAME_F100 = replace(AIRFRAME_F, name="F100", tether=Tether(h_max_m=100.0, setup_s=900.0), price_usd=150000.0,
                        wind_launch_ms=9.7, wind_recall_ms=9.7)                   # Orion 9.7 continuous (src)

CLASSES = {"A": AF, "B": AIRFRAME_B, "C": AIRFRAME_C, "C2": AIRFRAME_C2, "D": AIRFRAME_D, "DN": AIRFRAME_DN,
           "E": AIRFRAME_E, "F": AIRFRAME_F, "F100": AIRFRAME_F100}
CLASS_NAV = {"C": NAV_C}                        # class nav stacks (others: A's NavStack)

# compute tiers (FLEET §7, der from Ultralytics / Isaac ROS benchmarks; sweep there): NavStack overrides (latency ->
# braking-rule v_safe) plus the module's extra power / mass (applied with scale_mass). None = the class's own stack.
COMPUTE = {
    "orin_nano": dict(),                                                                       # A's stack
    "orin_nx": dict(rho_det=0.268, rho_nav=0.381, t_proc_s=0.0356, dp_w=10.0, dm_kg=0.0),      # conservative
    "orin_nx_opt": dict(rho_det=0.261, rho_nav=0.287, t_proc_s=0.0365, dp_w=10.0, dm_kg=0.0),
    "orin_agx": dict(rho_det=0.157, rho_nav=0.349, t_proc_s=0.0326, dp_w=35.0, dm_kg=0.5),     # conservative
    "orin_agx_opt": dict(rho_det=0.112, rho_nav=0.174, t_proc_s=0.022, dp_w=35.0, dm_kg=0.5),
}


def resolve_class(name="A", compute=None, af=None, nav=None, det_load=1.0):
    """DroneClass for a spec. af / nav replace the class's airframe / stack (World(af=, nav=) for the default class "A");
    compute applies a COMPUTE tier (nav latency; +power / +mass on multirotors); det_load multiplies the detector's
    compute utilisation (tiled cameras, detect.CAMS 'load'): infeasible (rho >= 0.97) raises."""
    if name not in CLASSES:
        raise ValueError(f"unknown airframe class {name!r}; known: {sorted(CLASSES)}")
    a = af if af is not None else CLASSES[name]
    n = nav if nav is not None else CLASS_NAV.get(name, NAV)
    if compute is not None:
        if compute not in COMPUTE:
            raise ValueError(f"unknown compute tier {compute!r}; known: {sorted(COMPUTE)}")
        ct = dict(COMPUTE[compute])
        dp, dm = ct.pop("dp_w", 0.0), ct.pop("dm_kg", 0.0)
        n = replace(n, **ct)
        if (dp or dm) and a.fw is None and a.tether is None:
            a = scale_mass(a, a.mass_kg + dm, a.p_avionics_w + dp)
        elif dp and a.tether is None:
            a = replace(a, p_avionics_w=a.p_avionics_w + dp)
    if det_load != 1.0:
        n = replace(n, rho_det=n.rho_det * det_load)
        if n.rho_nav + n.rho_det >= 0.97 and a.bands != ("above",):
            raise ValueError(f"class {name} compute {compute}: detector load x{det_load} saturates the computer "
                             f"(rho {n.rho_nav + n.rho_det:.2f}); use a faster compute tier")
    return DroneClass(name, a, n)


def passable(n_trunk, d_trunk, af=AF, nav=NAV):
    """continuum-percolation passability of a stand for the drone's clearance c = w + 2 margin (FLEET §5.2): Boolean
    disks of trunks + understorey, eta = sum n pi ((d + c) / 2)^2 < eta_c = 1.1281 (Mertens & Moore 2012). Arrays OK.
    Reported per class; the engine does not enforce it yet (dev forests are far below every class's threshold)."""
    c = af.width_m + 2 * nav.margin_m
    eta = (np.asarray(n_trunk) * np.pi * ((np.asarray(d_trunk) + c) / 2) ** 2
           + nav.n_under * np.pi * ((nav.d_under + c) / 2) ** 2)
    return eta < 1.1281


def fw_power_w(v, af):
    """fixed-wing electrical power (W) at airspeed v (wing-borne)."""
    fw = af.fw
    v = np.maximum(np.asarray(v, float), 1.0)
    return fw.k3 * v ** 3 + fw.k1 / v + af.p_avionics_w


def fw_loiter_speed(af):
    """minimum-power airspeed, kept within [v_min, v_max] (loiter speed)."""
    vs = np.linspace(af.fw.v_min, af.fw.v_max, 221)
    return float(vs[int(np.argmin(fw_power_w(vs, af)))])


def _class_power_w(v, af):
    if af.tether is not None:
        return 0.0 * np.asarray(v, float)
    return fw_power_w(np.maximum(np.asarray(v, float), af.fw.v_min), af)


def hover_w(af, wind=0.0):
    """power while holding position: multirotor hover in wind (power_w(wind)); fixed wing loiters at its loiter speed
    whatever the wind; tether 0 from a pack."""
    if af.tether is not None:
        return 0.0
    if af.fw is not None:
        return float(fw_power_w(fw_loiter_speed(af), af))
    return float(power_w(wind, af))


def class_summary(af):
    """endurance figures of a class (min). full_*: battery Wh x kappa, no reserve (datasheet-comparable); mission_*:
    with the landing reserve and cold derate (the engine's pack). Fixed wing: endurance at cruise after the VTOL
    take-off + landing energy (flight_full_min, the datasheet flight-time comparison) and loiter endurance."""
    if af.tether is not None:
        return dict(P_hover_W=0.0, hover_full_min=float("inf"), hover_mission_min=float("inf"))
    p = hover_w(af)
    full = af.battery_wh * 3600.0 * af.kappa
    out = dict(P_hover_W=p, hover_full_min=full / p / 60.0, hover_mission_min=usable_j(af) / p / 60.0)
    if af.fw is None:
        vs = np.linspace(0.0, af.v_max, 601)
        P = power_w(vs, af)
        out.update(P_min_W=float(P.min()), v_min_power=float(vs[np.argmin(P)]), flight_full_min=full / P.min() / 60.0,
                   flight_mission_min=usable_j(af) / P.min() / 60.0)
    if af.fw is not None:
        fw = af.fw
        vl = fw_loiter_speed(af)
        pc = float(fw_power_w(fw.v_cruise, af))
        vs = np.linspace(fw.v_min, fw.v_max, 221)
        P = fw_power_w(vs, af)
        ib = int(np.argmin(P / vs))
        out.update(v_loiter=vl, P_cruise_W=pc, flight_full_min=(full - fw.e_vtol_j) / pc / 60.0,
                   flight_mission_min=(usable_j(af) - fw.e_vtol_j) / pc / 60.0, v_best_range=float(vs[ib]),
                   range_full_km=float((full - fw.e_vtol_j) / P[ib] * vs[ib] / 1e3),
                   turn_radius_cruise_m=fw.turn_radius(fw.v_cruise))
    return out
