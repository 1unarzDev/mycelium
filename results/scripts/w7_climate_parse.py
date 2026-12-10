"""W7 step 1 (run with python -I; reads untrusted raw downloads): Open-Meteo ERA5 JSON per site-year ->
results/world/site_climate_hours.npz, one compact record per hour 2015-2024 per dev site, plus solar elevation
computed here (NOAA general solar position, ~0.2 deg) at the IPP.
usage: python -I w7_climate_parse.py <raw_dir> <manifest.json> <out.npz>"""
import json, sys, glob, os
import numpy as np

SITES = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia"]
EPOCH = np.datetime64("2015-01-01T00:00")


def solar(t_utc, lat, lon):
    """t_utc datetime64[m] array -> (elevation deg, hour angle deg; < 0 = morning)."""
    doy = (t_utc.astype("datetime64[D]") - t_utc.astype("datetime64[Y]")).astype(int) + 1
    mins = (t_utc - t_utc.astype("datetime64[D]")).astype("timedelta64[m]").astype(float)
    g = 2 * np.pi / 365.0 * (doy - 1 + (mins / 60.0 - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
           - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    tst = mins + eqt + 4 * lon
    ha = tst / 4.0 - 180.0
    ha = (ha + 180) % 360 - 180
    la = np.radians(lat)
    cz = np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(np.radians(ha))
    return np.degrees(np.arcsin(np.clip(cz, -1, 1))), ha


def main(raw, manifest, out):
    m = json.load(open(manifest))
    ipp = {s["site_id"]: (float(s["ipp"]["lat"]), float(s["ipp"]["lon"])) for s in m["sites"]}
    arrs, meta = {}, {}
    for sid in SITES:
        files = sorted(glob.glob(os.path.join(raw, f"{sid}_20[12][0-9].json")))
        cols = {k: [] for k in ["time", "wind_speed_100m", "wind_speed_10m", "wind_direction_100m", "temperature_2m",
                                "cloud_cover", "shortwave_radiation", "is_day"]}
        for f in files:
            d = json.load(open(f))
            h = d["hourly"]
            for k in cols:
                cols[k].extend(h[k])
            meta[sid] = dict(era5_lat=float(d["latitude"]), era5_lon=float(d["longitude"]),
                             om_elevation_m=float(d["elevation"]), n_years=len(files))
        t = np.array(cols["time"], dtype="datetime64[m]")
        num = {k: np.array([np.nan if v is None else float(v) for v in cols[k]]) for k in cols if k != "time"}
        ok = np.all([np.isfinite(v) for v in num.values()], axis=0)
        lat, lon = ipp[sid]
        el, ha = solar(t, lat, lon)
        meta[sid].update(ipp_lat=lat, ipp_lon=lon, n_hours=int(ok.sum()), n_missing=int((~ok).sum()))
        p = sid + "/"
        arrs[p + "hour"] = ((t[ok] - EPOCH).astype("timedelta64[h]").astype(np.int32))
        arrs[p + "month"] = (t[ok].astype("datetime64[M]").astype(int) % 12 + 1).astype(np.int8)
        arrs[p + "temp_c"] = num["temperature_2m"][ok].astype(np.float16)
        arrs[p + "cloud"] = np.round(num["cloud_cover"][ok]).astype(np.uint8)          # %
        arrs[p + "u100"] = num["wind_speed_100m"][ok].astype(np.float16)
        arrs[p + "u10"] = num["wind_speed_10m"][ok].astype(np.float16)
        arrs[p + "dir100_from"] = np.round(num["wind_direction_100m"][ok]).astype(np.int16)  # deg, from, compass
        arrs[p + "sw"] = np.round(num["shortwave_radiation"][ok]).astype(np.int16)        # W/m2, preceding-hour mean
        arrs[p + "is_day"] = num["is_day"][ok].astype(np.int8)
        arrs[p + "sun_elev"] = el[ok].astype(np.float16)
        arrs[p + "morning"] = (ha[ok] < 0).astype(np.int8)
    np.savez_compressed(out, meta_json=json.dumps(meta), **arrs)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
