"""Fallback OSM source when the public Overpass servers are saturated: Geofabrik US-state PBF extracts (ODbL), read with
pyosmium.  Writes the same files as fetch.py (raw/osm/<site>/{ipp.json, features.json, sources.json}) so build.py is
unchanged.  Water multipolygon relations are not assembled (closed natural=water ways only; WorldCover water covers
large rivers/lakes).  Usage: python -I osm_extract.py [--raw DIR] <site_id> <pbf> [<pbf> ...]"""
import json
import math
import re
import sys
from pathlib import Path

import osmium

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch import LIC, OUTER_HALF_M, RAW, features_query, raw_arg  # noqa: E402,F401
from grid import grid_for  # noqa: E402
from sites import ALT, HELDOUT, HELDOUT_B, SITES  # noqa: E402

HW = {"path", "footway", "track", "bridleway", "steps", "cycleway", "motorway", "trunk", "primary", "secondary",
      "tertiary", "unclassified", "residential", "service", "road", "living_street", "motorway_link", "trunk_link",
      "primary_link", "secondary_link", "tertiary_link"}
WW = {"river", "stream", "canal", "brook", "creek", "drain", "ditch", "tidal_channel"}


REC_NAME = re.compile(r"visitor cent(er|re)|day[- ]use", re.I)


def is_rec_access(t):
    """D0076 (2026-12-02): named recreation access point = visitor centre (tourism=information + information=office,
    or a name containing 'visitor center/centre') or a day-use area (name containing 'day use'/'day-use')."""
    return "name" in t and ((t.get("tourism") == "information" and t.get("information") == "office")
                            or bool(REC_NAME.search(t.get("name", ""))))


def find_ipp(site, pbfs):
    """IPP rule (D0076): nearest named highway=trailhead within 8 km; if none, the nearest of a named parking whose name
    contains 'trail' or a named recreation access point (is_rec_access) within 8 km."""
    lat, lon = site["approx"]
    best = None
    for pbf in pbfs:
        fp = osmium.FileProcessor(str(pbf)).with_locations().with_filter(
            osmium.filter.KeyFilter("highway", "amenity", "tourism", "leisure", "building"))
        for o in fp:
            t = o.tags
            if "name" not in t:
                continue
            is_th = t.get("highway") == "trailhead"
            is_pk = (t.get("amenity") == "parking" and "trail" in t.get("name", "").lower()) or is_rec_access(t)
            if not (is_th or is_pk):
                continue
            if o.is_node():
                la, lo = o.location.lat, o.location.lon
            elif o.is_way():
                pts = [(n.lat, n.lon) for n in o.nodes if n.location.valid()]
                if not pts:
                    continue
                la, lo = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
            else:
                continue
            d = math.hypot((la - lat) * 111e3, (lo - lon) * 111e3 * math.cos(math.radians(lat)))
            if d > 8000:
                continue
            rank = (0 if is_th else 1, d)        # prefer highway=trailhead, then nearest
            if best is None or rank < best[0]:
                best = (rank, dict(lat=la, lon=lo, name=t["name"], osm_id=f"{o.type_str()}/{o.id}",
                                   snap_m=round(d, 1), tags=dict(t), source=f"geofabrik:{Path(pbf).name}"))
    if best is None:
        raise RuntimeError(f"no trailhead near {site['id']}")
    return best[1]


def extract(site, pbfs):
    sid = site["id"]
    od = RAW / "osm" / sid
    od.mkdir(parents=True, exist_ok=True)
    ipf = od / "ipp.json"
    if ipf.exists():
        ipp = json.loads(ipf.read_text())
    else:
        ipp = find_ipp(site, pbfs)
        ipf.write_text(json.dumps(ipp, indent=1))
    g, _ = grid_for(ipp["lat"], ipp["lon"], OUTER_HALF_M, 100.0)
    w, s, e, n = g.lonlat_bbox(1500.0)
    els, seen, stamps = [], set(), []
    for pbf in pbfs:
        stamps.append(osmium.io.Reader(str(pbf), osmium.osm.osm_entity_bits.NOTHING).header().get(
            "osmosis_replication_timestamp"))
        fp = (osmium.FileProcessor(str(pbf), osmium.osm.osm_entity_bits.NODE | osmium.osm.osm_entity_bits.WAY)
              .with_locations().with_filter(osmium.filter.KeyFilter("highway", "waterway", "natural")))
        for o in fp:
            if not o.is_way() or o.id in seen:
                continue
            t = o.tags
            keep = (t.get("highway") in HW) or (t.get("waterway") in WW) or (t.get("natural") == "water")
            if not keep:
                continue
            geom = [(n.lat, n.lon) for n in o.nodes if n.location.valid()]
            if len(geom) < 2:
                continue
            if not any(w <= lo <= e and s <= la <= n for la, lo in geom):
                continue
            seen.add(o.id)
            tags = {k: t[k] for k in ("highway", "waterway", "natural", "name") if k in t}
            els.append(dict(type="way", id=o.id, tags=tags, geometry=[dict(lat=la, lon=lo) for la, lo in geom]))
    (od / "features.json").write_text(json.dumps(dict(source="geofabrik", elements=els)))
    srcs = dict(bbox_lonlat=[w, s, e, n], ipp=ipp,
                osm=dict(url=[f"https://download.geofabrik.de/north-america/us/ ({Path(p).name})" for p in pbfs],
                         method="pyosmium extract of ways tagged highway/waterway/natural=water in bbox "
                                "(Overpass servers saturated on 2026-12-01)",
                         licence=LIC["osm"], timestamp=stamps))
    (od / "sources.json").write_text(json.dumps(srcs, indent=1))
    print(sid, ipp["name"], ipp["lat"], ipp["lon"], "snap", ipp["snap_m"], "ways", len(els), flush=True)


if __name__ == "__main__":
    RAW, args = raw_arg(sys.argv[1:])            # optional leading --raw DIR
    allsites = {s_["id"]: s_ for s_ in SITES + list(ALT.values()) + HELDOUT + HELDOUT_B}
    extract(allsites[args[0]], [Path(p) for p in args[1:]])
