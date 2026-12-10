"""Mission conditions (SYSTEM.md §2): time of day, season, wind, air temperature, cloud, thermal contrast, and
battery logistics. One draw per mission; all are observable by the team (weather, clock, pack status at the base),
so planners may read `world.cond`. Sources: docs/scouting/WORLD2_2026-12-06.md (W6), rows in SOURCES.md. Every
value marked ASSUMED or derived-without-data is swept.

Effects:
  thermal contrast -> additive thermal logit offset by band (good 0 / moderate -2 / poor -4; AOS low-contrast -4.01,
      Burke 2018: 77-100 % morning, 28-73 % evening, 13 % mid-afternoon). Contrast is physical: clothed-person
      surface excess over air (Fanger, ISO 7730) minus the background's excess. Under canopy the background stays
      near air temperature; above canopy and in gaps the sunlit crown adds dT_sun (1 - cloud) sin(elev).
  season -> nominal crown extinction (W5: leaf-on 0.12, leaf-off 0.03 /m) and the air temperature range
  wind -> u100 draw; relay altitude by the log law, 5 m under canopy by the exponential canopy profile. Airspeed is
      capped at the airframe v_max, so the cost of wind is ground speed (W6 §3); power is Zeng at airspeed.
  temperature -> usable pack energy factor
  night -> RGB unusable
"""
import math
from dataclasses import dataclass, field

import numpy as np

THERMAL_B0 = {"good": 0.0, "moderate": -2.0, "poor": -4.0}     # poor = AOS low-contrast (-4.01); moderate midway
DT_GOOD, DT_POOR = 5.0, 2.0                                     # K effective contrast class edges (none -> swept +-50 %)
# clothed (1 clo) person surface minus air, shade, rest, 0.5 m/s (Fanger clothing-temperature eq.; W6 §4, derived)
_FANGER_T = [-10.0, 0.0, 10.0, 20.0, 25.0, 30.0, 35.0]
_FANGER_DT = [14.3, 10.9, 7.5, 4.3, 2.8, 1.2, 0.0]
DT_SUN = (5.0, 15.0)                                            # K sunlit crown excess over air (W6 §4, UNVERIFIED -> swept)
SIN_ELEV = {"day": (0.3, 0.95), "dawn": (0.0, 0.25), "night": (0.0, 0.0)}   # sun elevation sine by period (geometry)
P_TOD = {"day": 0.6, "dawn": 0.15, "night": 0.25}               # when missions fly (ASSUMED, swept)
TEMP_RANGE = {"leaf_on": (5.0, 32.0), "leaf_off": (-10.0, 15.0)}   # daytime air temperature, uniform (ASSUMED, swept)
DIURNAL_K = {"day": 0.0, "dawn": -5.0, "night": -5.0}           # night/dawn offset (~10 K diurnal range; ASSUMED, swept)
WIND_WEIBULL = (2.0, 6.15)      # u100 (m/s): k 2 assumed, c fitted to ERA5 7.1 % of land hours > 10 m/s (Gao 2021)
WIND_ABOVE_FRAC = 0.63          # u(h + 15 m)/u100, log law d = 2/3 h, z0 = 0.1 h, h 20 m (Nathan 2002 / Oke 1987)
WIND_UNDER_FRAC = 0.042         # u(5 m)/u100 = 0.32 u_h/u100 x exp(-2.7 (1 - 5/20)) (Cionco alpha 2.7; swept
                                # 0.01-0.13: alpha 4.4 .. open-understorey floor 0.4 u_h, Lee & Black 1993)
RAIN_LIMIT_MM_H = 1.0           # no launch / recall above this (no rain rating on the airframe; ASSUMED, swept 0.5-4;
                                # ERA5 hourly at the dev sites: > 1 mm/h in 1.4-5 % of leaf-on hours)
RAIN_CONTRAST_MM_H = 0.5        # rain at or above this lowers the thermal contrast class one step (wet clothing and
                                # surfaces converge to the wet-bulb temperature; ASSUMED pending W9, swept on/off)
WIND_LIMIT = 10.0               # m/s at relay altitude: no-fly above (Gao 2021 Table 1 median; swept 8-14)


def capacity_factor(temp_c):
    """usable pack energy vs pack temperature, Li-ion (P42A datasheet discharge-temperature curve with 50S cross-check,
    W6 §2): 0.83 at -20, 0.88 at -10, 0.93 at 0, 1.0 at >= 23 C. LiPo has no primary curve: swept 0.70-0.90 at -10.
    Packs are taken at air temperature (no pre-warming; conservative)."""
    return float(np.interp(temp_c, [-20.0, -10.0, 0.0, 23.0, 45.0], [0.83, 0.88, 0.93, 1.0, 1.0]))


def contrast_class(dt):
    return "good" if dt >= DT_GOOD else ("moderate" if dt >= DT_POOR else "poor")


@dataclass
class Logistics:
    packs_per_drone: int = 4          # packs per airframe in rotation (vendor blogs 3-6; swept 2-8)
    charge_slots: int | None = None   # parallel charge ports at the base; None = one per airframe (a 3+1 team = two
                                      # dual-port AC chargers = 4). Swept.
    charge_w: float = 100.0           # W per port: SkyRC D200neo AC 200 W shared by 2 ports (manual p.5); 1C for pack A
                                      # would draw 126 W, so AC-limited. Generator + DC: swept to 250 W
    charge_eff: float = 0.85          # charger efficiency incl. the CV tail (pack A ~75-90 min at 1C, W6 §1, derived)
    swap_s: float = 120.0             # land, swap, preflight (no timed study; swept 30-180)


@dataclass
class Conditions:
    time_of_day: str = "day"
    season: str = "leaf_on"
    wind_ms: float = 0.0              # u100
    wind_dir: float = 0.0             # direction the wind blows towards (rad, x east)
    temp_c: float = 20.0
    cloud: float = 0.5
    sun_excess: float = 0.0           # K, sunlit background excess over air (above canopy / gaps)
    thermal: str = None               # override class (both bands); None = physical
    logistics: Logistics = field(default_factory=Logistics)
    series: dict = None               # weather cycle: hourly arrays from a real ERA5 window (world/climate.py), t0 = 0 s
    sun_mag: float = 0.0              # K, this mission's sunlit-crown magnitude dT_sun (held over the window)
    sun_model: str = "cloud"
    precip_mm_h: float = 0.0
    sun_elev: float = 30.0
    rh: float = 70.0
    version: int = 0                  # bumped whenever a contrast class or day/night changes (planners re-read tables)

    def advance(self, t_s):
        """weather cycle: interpolate the hourly window to mission time t_s (s). Returns True if a thermal contrast class
        (either band) or day/night changed, i.e. sensing tables must be refreshed."""
        S = self.series
        if not S:
            return False
        before = (self.thermal_class("under"), self.thermal_class("above"), self.night, self.grounded)
        x = t_s / 3600.0 + S.get("k0", 0)                  # series starts at the last known point
        k = min(max(int(x), 0), len(S["temp_c"]) - 2); f = min(max(x - k, 0.0), 1.0)
        lin = lambda a: float(a[k] * (1 - f) + a[k + 1] * f)
        self.temp_c, self.cloud, self.wind_ms = lin(S["temp_c"]), lin(S["cloud"]), lin(S["u100"])
        self.wind_dir = float(S["wind_dir"][k] if f < 0.5 else S["wind_dir"][k + 1])
        elev = lin(S["sun_elev"]); self.sun_elev = elev
        if "rh" in S:
            self.rh = lin(S["rh"])
        self.time_of_day = "night" if elev < 0 else ("day" if elev > 15.0 else ("dawn" if S["morning"][k] else "dusk"))
        if self.sun_model == "sw":
            self.sun_excess = self.sun_mag * lin(S["sw"]) / 1000.0
        else:
            self.sun_excess = self.sun_mag * (1 - self.cloud) * max(math.sin(math.radians(elev)), 0.0)
        if "precip" in S:
            self.precip_mm_h = lin(S["precip"])
        changed = (self.thermal_class("under"), self.thermal_class("above"), self.night, self.grounded) != before
        if changed:
            self.version += 1
        return changed

    @property
    def night(self):
        return self.time_of_day == "night"

    def dt_eff(self, band):
        dt = float(np.interp(self.temp_c, _FANGER_T, _FANGER_DT))
        return dt - (self.sun_excess if band == "above" else 0.0)

    def thermal_class(self, band):
        if self.thermal:
            return self.thermal
        c = contrast_class(self.dt_eff(band))
        if self.precip_mm_h >= RAIN_CONTRAST_MM_H:
            c = {"good": "moderate", "moderate": "poor", "poor": "poor"}[c]
        return c

    @property
    def grounded(self):
        """weather outside the flight envelope: relay-altitude wind over the limit or rain over the airframe limit."""
        return WIND_ABOVE_FRAC * self.wind_ms > WIND_LIMIT or self.precip_mm_h > RAIN_LIMIT_MM_H

    def b0(self, band):
        """thermal logit offset for looks from this band (under canopy: the background is shaded air)."""
        return THERMAL_B0[self.thermal_class("under" if band == "under" else "above")]

    @property
    def thermal_b0(self):                       # above-canopy class (kept for reports)
        return self.b0("above")

    @property
    def kappa_nominal(self):
        return 0.12 if self.season == "leaf_on" else 0.03

    def wind_band(self, band):
        return {"under": WIND_UNDER_FRAC, "above": WIND_ABOVE_FRAC}.get(band, 0.0) * self.wind_ms

    def wind_vec(self, band):
        u = self.wind_band(band)
        return u * math.cos(self.wind_dir), u * math.sin(self.wind_dir)

    @property
    def cap_factor(self):
        return capacity_factor(self.temp_c)

    def summary(self):
        return dict(tod=self.time_of_day, season=self.season, u100=round(self.wind_ms, 1), temp=round(self.temp_c, 1),
                    th_under=self.thermal_class("under"), th_above=self.thermal_class("above"),
                    cycle=bool(self.series), changes=self.version, precip=round(self.precip_mm_h, 1))


def draw(rng, time_of_day=None, season="leaf_on", wind_ms=None, temp_c=None, thermal=None, logistics=None, cloud=None):
    """one flyable mission's conditions; any argument given is held fixed (for sweeps). thermal: force a class in both
    bands (calibration/regressions); None = physical from temperature, sun and cloud."""
    tod = time_of_day or str(rng.choice(list(P_TOD), p=list(P_TOD.values())))
    k, c = WIND_WEIBULL
    if wind_ms is None:
        while True:                             # missions only launch when the relay layer is flyable
            w = float(c * rng.weibull(k))
            if WIND_ABOVE_FRAC * w <= WIND_LIMIT:
                break
    else:
        w = float(wind_ms)
    t = float(rng.uniform(*TEMP_RANGE[season])) + DIURNAL_K[tod] if temp_c is None else float(temp_c)
    cl = float(rng.uniform(0.0, 1.0)) if cloud is None else float(cloud)
    se = float(rng.uniform(*DT_SUN)) * (1 - cl) * float(rng.uniform(*SIN_ELEV[tod]))
    return Conditions(time_of_day=tod, season=season, wind_ms=w, wind_dir=float(rng.uniform(0, 2 * math.pi)),
                      temp_c=t, cloud=cl, sun_excess=se, thermal=thermal, logistics=logistics or Logistics(),
                      sun_elev={"day": 40.0, "dawn": 7.0, "night": -10.0}[tod])


CALM = dict(time_of_day="day", wind_ms=0.0, temp_c=20.0, thermal="good")       # the pre-12-06 world, for regressions
