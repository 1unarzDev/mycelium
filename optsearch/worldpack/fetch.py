"""Raw downloads (untrusted data) for one site: IPP trailhead + OSM features (Overpass, ODbL), Copernicus GLO-30 DEM
windows and ESA WorldCover 2021 v200 windows (COG range reads over HTTPS).  Run with `python -I -m` style isolation:
    python -I fetch.py <site_id>
Outputs under RAW/{osm,copdem,worldcover}/<site_id>/ (`python -I fetch.py --raw DIR <site_id>` for another root).  Each dir gets a sources.json with URLs and licences."""
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.windows import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import grid_for  # noqa: E402
from sites import ALT, HELDOUT, HELDOUT_B, ROOT_RUNS, SITES  # noqa: E402

RAW = Path(os.path.expanduser(ROOT_RUNS)) / "raw"
UA = {"User-Agent": "optsearch-worldpack/0.1 (research geodata fetch; generic client)"}
OVERPASS = ["https://maps.mail.ru/osm/tools/overpass/api/interpreter", "https://overpass-api.de/api/interpreter",
            "https://overpass.private.coffee/api/interpreter"]
OUTER_HALF_M = 20000.0
LIC = {
    "osm": "OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright)",
    "copdem": "Copernicus DEM GLO-30, (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018 provided "
              "under COPERNICUS by the European Union and ESA; free licence (Copernicus DEM licence)",
    "worldcover": "ESA WorldCover 2021 v200, (c) ESA WorldCover project / contains modified Copernicus Sentinel data "
                  "(2021) processed by ESA WorldCover consortium; CC BY 4.0",
}


def overpass(q, timeout=300):
    last = None
    for attempt in range(6):
        url = OVERPASS[attempt % len(OVERPASS)]
        try:
            r = requests.post(url, data={"data": q}, headers=UA, timeout=timeout)
            if r.status_code == 200:
                return r.json(), url
            last = f"{url} HTTP {r.status_code}"
        except requests.RequestException as e:
            last = f"{url} {e}"
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"overpass failed: {last}")


def find_ipp(site):
    lat, lon = site["approx"]
    # IPP rule (D0076, same as osm_extract.find_ipp): named highway=trailhead first; else nearest named 'trail'
    # parking or named recreation access point (visitor centre / day-use area), all within 8 km
    a = f"(around:8000,{lat},{lon})"
    q = (f'[out:json][timeout:60];(nwr[highway=trailhead]{a};nwr[amenity=parking][name~"[Tt]rail"]{a};'
         f'nwr[tourism=information][information=office][name]{a};'
         f'nwr[name~"[Vv]isitor [Cc]ent(er|re)|[Dd]ay[- ][Uu]se"]{a};);out center;')
    js, url = overpass(q, 90)
    best = None
    for el in js["elements"]:
        t = el.get("tags", {})
        if "name" not in t:
            continue
        if "center" in el:
            el = dict(el, lat=el["center"]["lat"], lon=el["center"]["lon"])
        is_th = t.get("highway") == "trailhead"
        is_pk = (t.get("amenity") == "parking" and "trail" in t["name"].lower()) or \
            (t.get("tourism") == "information" and t.get("information") == "office") or \
            bool(re.search(r"visitor cent(er|re)|day[- ]use", t["name"], re.I))
        if not (is_th or is_pk):
            continue
        d = math.hypot((el["lat"] - lat) * 111e3, (el["lon"] - lon) * 111e3 * math.cos(math.radians(lat)))
        rank = (0 if is_th else 1, d)
        if best is None or rank < best[0]:
            best = (rank, el)
    if best is None:
        raise RuntimeError(f"no named trailhead or recreation access point near {site['id']}")
    el = best[1]
    return dict(lat=el["lat"], lon=el["lon"], name=el["tags"]["name"], osm_id=f'{el["type"]}/{el["id"]}',
                snap_m=round(best[0][1], 1), tags=el["tags"]), url


def features_query(bb):
    w, s, e, n = bb
    b = f"({s:.5f},{w:.5f},{n:.5f},{e:.5f})"
    return (f'[out:json][timeout:300][maxsize:1073741824];('
            f'way[highway~"^(path|footway|track|bridleway|steps|cycleway)$"]{b};'
            f'way[highway~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|service|road|'
            f'living_street|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link)$"]{b};'
            f'way[waterway~"^(river|stream|canal|brook|creek|drain|ditch|tidal_channel)$"]{b};'
            f'way[natural=water]{b};relation[natural=water]{b};'
            f');out geom qt;')


def read_window(url, bb, out):
    """Windowed COG read of a lon/lat bbox; writes a GeoTIFF; returns False if the tile does not exist (ocean)."""
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                      GDAL_HTTP_USERAGENT=UA["User-Agent"]):
        try:
            src = rasterio.open("/vsicurl/" + url)
        except rasterio.errors.RasterioIOError:
            return False
        with src:
            w, s, e, n = bb
            l, b_, r, t = src.bounds
            w, s, e, n = max(w, l), max(s, b_), min(e, r), min(n, t)
            if w >= e or s >= n:
                return False
            win = from_bounds(w, s, e, n, src.transform).round_offsets().round_lengths()
            a = src.read(1, window=win)
            prof = dict(driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype=a.dtype, crs=src.crs,
                        transform=src.window_transform(win), compress="deflate", nodata=src.nodata)
            with rasterio.open(out, "w", **prof) as dst:
                dst.write(a, 1)
    return True


def fetch(site):
    sid = site["id"]
    od = RAW / "osm" / sid
    od.mkdir(parents=True, exist_ok=True)
    ipf = od / "ipp.json"
    if ipf.exists():
        ipp = json.loads(ipf.read_text())
    else:
        ipp, url = find_ipp(site)
        ipp["source"] = url
        ipf.write_text(json.dumps(ipp, indent=1))
        time.sleep(5)
    g, _ = grid_for(ipp["lat"], ipp["lon"], OUTER_HALF_M, 100.0)
    bb = g.lonlat_bbox(1500.0)
    srcs = {"bbox_lonlat": bb, "ipp": ipp}
    ff = od / "features.json"
    if not ff.exists():
        js, url = overpass(features_query(bb))
        ff.write_text(json.dumps(js))
        srcs["osm"] = dict(url=url, query=features_query(bb), licence=LIC["osm"],
                           timestamp=js.get("osm3s", {}).get("timestamp_osm_base"))
        (od / "sources.json").write_text(json.dumps(srcs, indent=1))
    # DEM: 1-degree tiles
    dd = RAW / "copdem" / sid
    dd.mkdir(parents=True, exist_ok=True)
    urls = []
    for la in range(math.floor(bb[1]), math.floor(bb[3]) + 1):
        for lo in range(math.floor(bb[0]), math.floor(bb[2]) + 1):
            nm = (f"Copernicus_DSM_COG_10_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_"
                  f"{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM")
            url = f"https://copernicus-dem-30m.s3.amazonaws.com/{nm}/{nm}.tif"
            out = dd / f"{nm}.tif"
            if out.exists() or read_window(url, bb, out):
                urls.append(url)
    (dd / "sources.json").write_text(json.dumps(dict(urls=urls, bbox=bb, licence=LIC["copdem"]), indent=1))
    # WorldCover: 3-degree tiles
    wd = RAW / "worldcover" / sid
    wd.mkdir(parents=True, exist_ok=True)
    urls = []
    for la in range(3 * math.floor(bb[1] / 3), math.floor(bb[3]) + 1, 3):
        for lo in range(3 * math.floor(bb[0] / 3), math.floor(bb[2]) + 1, 3):
            nm = f"ESA_WorldCover_10m_2021_v200_{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}_Map"
            url = f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/{nm}.tif"
            out = wd / f"{nm}.tif"
            if out.exists() or read_window(url, bb, out):
                urls.append(url)
    (wd / "sources.json").write_text(json.dumps(dict(urls=urls, bbox=bb, licence=LIC["worldcover"]), indent=1))
    print(sid, ipp["name"], ipp["lat"], ipp["lon"], "snap", ipp["snap_m"], flush=True)


def raw_arg(argv):
    """optional leading `--raw DIR`: raw-download root (default RAW); returns (root, remaining args)."""
    if argv[:1] == ["--raw"]:
        return Path(argv[1]), argv[2:]
    return RAW, argv


if __name__ == "__main__":
    RAW, args = raw_arg(sys.argv[1:])
    allsites = {s["id"]: s for s in SITES + list(ALT.values()) + HELDOUT + HELDOUT_B}
    for sid in args:
        fetch(allsites[sid])
