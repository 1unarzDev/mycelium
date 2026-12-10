"""Per-site climatology for mission conditions (W7, docs/scouting/WORLD3_2026-12-06.md; wired into sim/engine.World).

Instead of independent assumed draws (conditions.TEMP_RANGE uniform + DIURNAL_K, cloud U(0, 1), sun elevation sine
U(.) by period, one Weibull u100 for every site), `draw(..., site_id=...)` samples one real hour of ERA5 2015-2024 at
the site's IPP (Open-Meteo archive, models=era5) from the requested season and period, and takes temperature, total
cloud, u100, wind direction and sun elevation jointly from that hour. Only the sunlit-crown magnitude dT_sun
(conditions.DT_SUN, UNVERIFIED) stays an independent draw. Hours whose relay-altitude wind exceeds WIND_LIMIT are
rejected, as in conditions.draw (missions only launch when the relay layer is flyable).

Data: results/world/site_climate_hours.npz (built by results/scripts/w7_climate_parse.py; ~6 sites x 87.7k hours).
Season months: leaf_on May-Sep, leaf_off Nov-Mar (Apr / Oct are transition months, not sampled).
Periods: day = sun elevation > 15 deg; dawn = 0-15 deg before solar noon; night = below the horizon. Evening hours at
0-15 deg ("dusk") are not a conditions.py period and are not sampled.

Wiring: World draws conditions with climate.draw(rng, site_id=site.id, **cond_kw); held-out sites need the same download.
"""
import functools
import json
import math
import os

import numpy as np

from . import conditions as C

HOURS_NPZ = os.path.join(os.path.dirname(__file__), "..", "..", "results", "world", "site_climate_hours.npz")
SEASON_MONTHS = {"leaf_on": (5, 6, 7, 8, 9), "leaf_off": (11, 12, 1, 2, 3)}
DAY_ELEV = 15.0                   # deg: "day" above this, "dawn" 0-15 deg in the morning


def period_of(sun_elev, morning):
    """vectorised period label per hour: 'day' / 'dawn' / 'dusk' / 'night'."""
    e = np.asarray(sun_elev, float)
    out = np.where(e > DAY_ELEV, "day", np.where(e < 0.0, "night", np.where(np.asarray(morning) > 0, "dawn", "dusk")))
    return out


@functools.lru_cache(maxsize=None)
def _hours(path=None):
    z = np.load(path or HOURS_NPZ)
    meta = json.loads(str(z["meta_json"]))
    out = {}
    for sid in meta:
        d = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(sid + "/")}
        d = {k: (v.astype(np.float32) if v.dtype == np.float16 else v) for k, v in d.items()}
        d["period"] = period_of(d["sun_elev"], d["morning"])
        out[sid] = d
    return out, meta


def sites(path=None):
    return sorted(_hours(path)[0])


@functools.lru_cache(maxsize=None)
def _pool(site_id, season, tod, path=None):
    """indices of the flyable hours of this site/season/period."""
    hrs, _ = _hours(path)
    if site_id not in hrs:
        raise KeyError(f"no climatology for site {site_id!r} (have {sorted(hrs)})")
    d = hrs[site_id]
    m = np.isin(d["month"], SEASON_MONTHS[season]) & (d["period"] == tod)
    m &= C.WIND_ABOVE_FRAC * d["u100"] <= C.WIND_LIMIT
    if "precip" in d:                                   # missions launch only in flyable weather
        m &= d["precip"] <= C.RAIN_LIMIT_MM_H
    idx = np.nonzero(m)[0]
    if idx.size == 0:
        raise ValueError(f"no flyable {season}/{tod} hours for {site_id}")
    return idx


def sample_window(rng, site_id, season="leaf_on", time_of_day="day", hours=4, path=None, pre_hours=0):
    """weather cycle: a real contiguous run of `hours` + 1 ERA5 hours starting at a flyable hour of this season and
    period (start hours whose window crosses a data gap are redrawn). Arrays: temp_c, cloud (0-1), u100, wind_dir
    (rad, towards, x east), sun_elev, sw, morning (+ precip if the npz has it)."""
    idx = _pool(site_id, season, time_of_day, path)
    d = _hours(path)[0][site_id]
    n = len(d["hour"])
    for _ in range(50):
        i0 = int(idx[rng.integers(idx.size)])               # mission start hour (flyable, requested period)
        i = i0 - pre_hours                                   # window starts at the last known point
        j = i0 + hours + 1
        if i >= 0 and j <= n and int(d["hour"][j - 1]) - int(d["hour"][i]) == hours + pre_hours:
            break
    else:
        raise ValueError(f"no contiguous {hours} h window for {site_id}")
    sl = slice(i, j)
    frm = d["dir100_from"][sl].astype(float)
    out = dict(temp_c=d["temp_c"][sl].astype(float), cloud=d["cloud"][sl].astype(float) / 100.0,
               u100=d["u100"][sl].astype(float), wind_dir=np.radians((90.0 - (frm + 180.0)) % 360.0),
               sun_elev=d["sun_elev"][sl].astype(float), sw=d["sw"][sl].astype(float),
               morning=d["morning"][sl].astype(int), hour0=int(d["hour"][i0]), k0=int(pre_hours))
    if "rh" in d:
        out["rh"] = d["rh"][sl].astype(float)
    if "precip" in d:
        out["precip"] = d["precip"][sl].astype(float)
    return out


def sample_hour(rng, site_id, season="leaf_on", time_of_day="day", path=None):
    """one real flyable hour: dict(temp_c, cloud 0-1, u100 m/s, wind_dir rad (towards, x east), sun_elev deg, hour)."""
    idx = _pool(site_id, season, time_of_day, path)
    d = _hours(path)[0][site_id]
    i = int(idx[rng.integers(idx.size)])
    frm = float(d["dir100_from"][i])                   # meteorological: compass bearing the wind comes from
    towards = math.radians((90.0 - (frm + 180.0)) % 360.0)
    return dict(temp_c=float(d["temp_c"][i]), cloud=float(d["cloud"][i]) / 100.0, u100=float(d["u100"][i]),
                wind_dir=towards, sun_elev=float(d["sun_elev"][i]), sw=float(d["sw"][i]), hour=int(d["hour"][i]),
                precip=float(d["precip"][i]) if "precip" in d else 0.0)


def draw(rng, time_of_day=None, season="leaf_on", wind_ms=None, temp_c=None, thermal=None, logistics=None,
         cloud=None, site_id=None, path=None, sun_model="cloud", cycle_hours=None, pre_hours=0):
    """conditions.draw with the weather taken jointly from one real hour of the site's climatology.
    site_id None -> conditions.draw unchanged. Any argument given is held fixed (sweeps), as in conditions.draw.
    sun_model: "cloud" = conditions.py's dT_sun (1 - cloud) sin(elev); "sw" = dT_sun x ERA5 surface shortwave / 1000
    W m^-2 (sensitivity: ERA5 total cloud counts thin cloud that still lets most sun through; WORLD3 §A3)."""
    if site_id is None:
        return C.draw(rng, time_of_day=time_of_day, season=season, wind_ms=wind_ms, temp_c=temp_c, thermal=thermal,
                      logistics=logistics, cloud=cloud)
    tod = time_of_day or str(rng.choice(list(C.P_TOD), p=list(C.P_TOD.values())))
    if cycle_hours and wind_ms is None and temp_c is None and cloud is None:
        # weather cycle: the mission replays a real window; conditions advance with mission time (Conditions.advance)
        S = sample_window(rng, site_id, season, tod, int(math.ceil(cycle_hours)), path, pre_hours=int(pre_hours))
        c = C.Conditions(time_of_day=tod, season=season, thermal=thermal, logistics=logistics or C.Logistics(),
                         series=S, sun_mag=float(rng.uniform(*C.DT_SUN)), sun_model=sun_model)
        c.advance(0.0); c.version = 0
        return c
    h = sample_hour(rng, site_id, season, tod, path)
    w = h["u100"] if wind_ms is None else float(wind_ms)
    t = h["temp_c"] if temp_c is None else float(temp_c)
    cl = h["cloud"] if cloud is None else float(cloud)
    sin_e = max(math.sin(math.radians(h["sun_elev"])), 0.0)
    if sun_model == "sw" and cloud is None:
        se = float(rng.uniform(*C.DT_SUN)) * h["sw"] / 1000.0
    else:
        se = float(rng.uniform(*C.DT_SUN)) * (1 - cl) * sin_e
    return C.Conditions(time_of_day=tod, season=season, wind_ms=w, wind_dir=h["wind_dir"], temp_c=t, cloud=cl,
                        sun_excess=se, thermal=thermal, logistics=logistics or C.Logistics(), precip_mm_h=h["precip"],
                        sun_elev=h["sun_elev"])
