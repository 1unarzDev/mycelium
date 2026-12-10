"""ERA5 hourly 2015-2024 at each dev-site IPP from the Open-Meteo archive (free, no key), W7 variables + precipitation,
rain, snowfall, relative humidity, gusts and apparent temperature (weather cycles + subject behaviour). Sends only coordinates + variable names, generic User-Agent, one request per site-year, throttled.
Output: scratch/w7/raw/openmeteo/<site>_<year>.json (untrusted; parse with python -I)."""
import json, os, sys, time, urllib.request, urllib.parse

ROOT = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch")
OUT = f"{ROOT}/scratch/w7/raw/openmeteo2"   # adds precipitation, rain, snowfall, RH, gusts, apparent temperature
SITES = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia"]
VARS = "wind_speed_100m,wind_speed_10m,wind_direction_100m,temperature_2m,cloud_cover,shortwave_radiation,is_day,precipitation,rain,snowfall,relative_humidity_2m,wind_gusts_10m,apparent_temperature"
URL = "https://archive-api.open-meteo.com/v1/archive"


def ipps(manifest=f"{ROOT}/worldpacks/manifest.json", sites=SITES):
    m = json.load(open(manifest))
    return {s["site_id"]: (s["ipp"]["lat"], s["ipp"]["lon"]) for s in m["sites"] if s["site_id"] in sites}


def main(out=OUT, manifest=f"{ROOT}/worldpacks/manifest.json", sites=SITES):
    """defaults = the dev download; held-out: --sites a,b --manifest worldpacks_heldout/manifest.json --out DIR."""
    years = range(2015, 2025)
    got = ipps(manifest, sites)
    if set(got) != set(sites):
        sys.exit(f"no IPP in {manifest} for {sorted(set(sites) - set(got))}")
    os.makedirs(out, exist_ok=True)
    for sid, (lat, lon) in got.items():
        for y in years:
            f = f"{out}/{sid}_{y}.json"
            if os.path.exists(f) and os.path.getsize(f) > 1000:
                continue
            q = dict(latitude=f"{lat:.4f}", longitude=f"{lon:.4f}", start_date=f"{y}-01-01", end_date=f"{y}-12-31",
                     hourly=VARS, models="era5", wind_speed_unit="ms", timezone="GMT")
            req = urllib.request.Request(URL + "?" + urllib.parse.urlencode(q), headers={"User-Agent": "python-client"})
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(req, timeout=120) as r:
                        b = r.read()
                    break
                except Exception as e:  # rate limit / transient
                    print(sid, y, "retry", attempt, e, flush=True)
                    time.sleep(30 * (attempt + 1))
            else:
                sys.exit(f"failed {sid} {y}")
            with open(f + ".part", "wb") as fh:
                fh.write(b)
            os.replace(f + ".part", f)
            print(sid, y, len(b), flush=True)
            time.sleep(4)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", default=",".join(SITES))
    ap.add_argument("--manifest", default=f"{ROOT}/worldpacks/manifest.json")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    main(a.out, a.manifest, [x for x in a.sites.split(",") if x])
