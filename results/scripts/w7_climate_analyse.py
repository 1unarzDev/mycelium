"""W7 step 2: per-site, per-season climatology from results/world/site_climate_hours.npz (built by
w7_climate_parse.py) -> results/world/site_climate.json, and a comparison with conditions.draw.
run: PYTHONPATH=. python results/scripts/w7_climate_analyse.py"""
import json
import os

import numpy as np
from scipy import stats

from optsearch.world import climate as K, conditions as C

OUT = os.path.join(os.path.dirname(__file__), "..", "world", "site_climate.json")
NOFLY_U100 = C.WIND_LIMIT / C.WIND_ABOVE_FRAC          # 15.87 m/s
QS = [5, 25, 50, 75, 95]
DEV = ("E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia")
PERIODS = ["day", "dawn", "dusk", "night"]
N_MC = 4                                               # dT_sun draws per hour


def r(x, n=2):
    return float(np.round(x, n))


def qtab(a):
    a = np.asarray(a, float)
    if a.size == 0:
        return None
    return dict(n=int(a.size), mean=r(a.mean()), sd=r(a.std()), **{f"p{q}": r(np.percentile(a, q)) for q in QS})


def weibull(u):
    u = np.asarray(u, float)
    u = np.maximum(u, 0.05)                            # ERA5 rounds calm hours to 0
    k, _, c = stats.weibull_min.fit(u, floc=0)
    return r(k, 3), r(c, 3)


def thermal_shares(temp, cloud, elev, rng, sw=None):
    """class shares for looks from under / above canopy, physics exactly as conditions.Conditions.dt_eff.
    sw given -> sensitivity variant: sun term dT_sun * SW / 1000 W m^-2 instead of (1 - cloud) sin(elev)."""
    t = np.repeat(temp, N_MC); cl = np.repeat(cloud, N_MC); e = np.repeat(elev, N_MC)
    dt = np.interp(t, C._FANGER_T, C._FANGER_DT)
    mag = rng.uniform(*C.DT_SUN, size=t.size)
    if sw is None:
        se = mag * (1 - cl) * np.maximum(np.sin(np.radians(e)), 0.0)
    else:
        se = mag * np.repeat(sw, N_MC) / 1000.0
    out = {}
    for band, x in (("under", dt), ("above", dt - se)):
        out[band] = dict(good=r(np.mean(x >= C.DT_GOOD), 3), moderate=r(np.mean((x >= C.DT_POOR) & (x < C.DT_GOOD)), 3),
                         poor=r(np.mean(x < C.DT_POOR), 3))
    return out


def current_draw(season, tod, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    cs = [C.draw(rng, time_of_day=tod, season=season) for _ in range(n)]
    t = np.array([c.temp_c for c in cs]); cl = np.array([c.cloud for c in cs])
    sh = {}
    for band in ("under", "above"):
        k = np.array([c.thermal_class(band) for c in cs])
        sh[band] = {g: r(np.mean(k == g), 3) for g in ("good", "moderate", "poor")}
    return dict(temp=qtab(t), cloud_mean=r(cl.mean()), thermal=sh,
                u100=qtab([c.wind_ms for c in cs]))


def mix(per):
    """P_TOD-weighted mixture of per-period thermal shares (dusk excluded, as in conditions.P_TOD)."""
    out = {}
    for band in ("under", "above"):
        out[band] = {g: r(sum(C.P_TOD[p] * per[p][band][g] for p in C.P_TOD), 3) for g in ("good", "moderate", "poor")}
    return out


def main():
    hrs, meta = K._hours()
    hrs = {k: v for k, v in hrs.items() if k in DEV}     # held-out sites (W18) stay out of every summary and the pool
    rng = np.random.default_rng(7)
    res = dict(source=dict(api="https://archive-api.open-meteo.com/v1/archive", model="era5 (0.25 deg reanalysis; "
                           "temperature downscaled by Open-Meteo to its 90 m DEM elevation)", years="2015-2024",
                           hourly="wind_speed_100m, wind_speed_10m, wind_direction_100m, temperature_2m, cloud_cover, "
                           "shortwave_radiation, is_day; sun elevation computed (NOAA general solar position)",
                           seasons=K.SEASON_MONTHS, periods="day elev > 15; dawn 0-15 morning; dusk 0-15 evening; "
                           "night < 0", nofly="0.63 u100 > 10 m/s  (u100 > %.2f)" % NOFLY_U100,
                           thermal="conditions.py physics: Fanger(T) - [under: 0 | above: U(5,15) (1-cloud) "
                           "sin(elev)], %d dT_sun draws per hour, flyable hours only" % N_MC),
               sites={}, current_draw={}, pooled={})
    pooled = {s: {p: [] for p in PERIODS} for s in K.SEASON_MONTHS}
    for sid in sorted(hrs):
        d = hrs[sid]
        # sanity: computed sun elevation vs ERA5/Open-Meteo is_day flag
        agree = float(np.mean((d["sun_elev"] > 0) == (d["is_day"] > 0)))
        site = dict(meta[sid], is_day_agreement=r(agree, 4), seasons={})
        for season, months in K.SEASON_MONTHS.items():
            m = np.isin(d["month"], months)
            u = d["u100"][m]
            k, c = weibull(u)
            per = d["period"][m]
            fly = C.WIND_ABOVE_FRAC * d["u100"][m] <= C.WIND_LIMIT
            s = dict(n_hours=int(m.sum()),
                     u100=dict(weibull_k=k, weibull_c=c, mean=r(u.mean()), p95=r(np.percentile(u, 95)),
                               p99=r(np.percentile(u, 99)), nofly_share=r(np.mean(u > NOFLY_U100), 4),
                               nofly_share_weibull=r(np.exp(-(NOFLY_U100 / c) ** k), 4),
                               nofly_share_day=r(np.mean(u[per == "day"] > NOFLY_U100), 4),
                               u10_mean=r(d["u10"][m].mean()),
                               ratio_u10_u100_median=r(np.median(d["u10"][m] / np.maximum(u, 0.5)), 3)),
                     period_share={p: r(np.mean(per == p), 3) for p in PERIODS},
                     temp={}, cloud={}, thermal={}, thermal_sw_variant={})
            for p in PERIODS:
                sel = per == p
                tp, clp, ep, swp = (d["temp_c"][m][sel], d["cloud"][m][sel] / 100.0, d["sun_elev"][m][sel],
                                    d["sw"][m][sel])
                s["temp"][p] = qtab(tp)
                s["cloud"][p] = dict(mean=r(clp.mean()), p25=r(np.percentile(clp, 25)), p50=r(np.median(clp)),
                                     p75=r(np.percentile(clp, 75)), clear_lt20=r(np.mean(clp < 0.2), 3),
                                     overcast_gt80=r(np.mean(clp > 0.8), 3))
                f = fly[sel]
                s["thermal"][p] = thermal_shares(tp[f], clp[f], ep[f], rng)
                s["thermal_sw_variant"][p] = thermal_shares(tp[f], clp[f], ep[f], rng, sw=swp[f])
                pooled[season][p].append((tp[f], clp[f], ep[f], swp[f]))
            s["thermal"]["P_TOD_mix"] = mix(s["thermal"])
            s["temp_day_minus_night_median"] = r(s["temp"]["day"]["p50"] - s["temp"]["night"]["p50"])
            s["temp_day_minus_dawn_median"] = r(s["temp"]["day"]["p50"] - s["temp"]["dawn"]["p50"])
            site["seasons"][season] = s
        res["sites"][sid] = site
    for season in K.SEASON_MONTHS:
        cur, pl = {}, {}
        for p in ("day", "dawn", "night"):
            cur[p] = current_draw(season, p)
            a = [np.concatenate(x) for x in zip(*pooled[season][p])]
            pl[p] = dict(temp=qtab(a[0]), thermal=thermal_shares(a[0], a[1], a[2], rng),
                         thermal_sw_variant=thermal_shares(a[0], a[1], a[2], rng, sw=a[3]))
        cur["P_TOD_mix"] = mix({p: cur[p]["thermal"] for p in C.P_TOD})
        pl["P_TOD_mix"] = mix({p: pl[p]["thermal"] for p in C.P_TOD})
        res["current_draw"][season] = cur
        res["pooled"][season] = pl
    # end-to-end check of the proposed module: climate.draw shares match the table (same physics)
    chk = {}
    for sid in sorted(hrs):
        g = np.random.default_rng(1)
        cs = [K.draw(g, season="leaf_on", time_of_day="day", site_id=sid) for _ in range(4000)]
        chk[sid] = {b: r(np.mean([c.thermal_class(b) == "poor" for c in cs]), 3) for b in ("under", "above")}
    res["climate_draw_check_leaf_on_day_poor"] = chk
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", OUT, os.path.getsize(OUT))


if __name__ == "__main__":
    main()
