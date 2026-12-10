"""Build one WorldPack .npz per site from the raw downloads (run: python -I build.py [--raw DIR] <site_id> ...).

Outer tile 40 x 40 km @ 100 m (400 x 400), inner 10 x 10 km @ 25 m (400 x 400), both UTM, IPP at the centre of cell
(200, 200).  Layers (outer, `in_` prefix for inner): dem, wc_class, tree_frac, water, canopy_h, slope, dist_trail,
dist_road, dist_drainage, dist_water, near_frac (area fraction within 100 m of trail/road/drainage), prior.
Region graphs: F0 outer 1 km regions (40 x 40) and inner 250 m regions (40 x 40); link up-probability region-region
(pairs <= 12 km, else NaN) and region-base at 60 and 120 m AGL (base 3 m AGL at the IPP).
Array licence tags in `licences` (OSM/ODbL-derived arrays are listed separately)."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "fleet"))
from grid import grid_for  # noqa: E402
from linkmodel import LinkModel  # noqa: E402
from sites import ALT, CLASS_PRIOR, HELDOUT, HELDOUT_B, RINGS, ROOT_RUNS, SITES  # noqa: E402

RUNS = Path(os.path.expanduser(ROOT_RUNS))
RAW = RUNS / "raw"
OUT = RUNS / os.environ.get("OPTSEARCH_WP_OUTDIR", "worldpacks")   # held-out packs: worldpacks_heldout
CANOPY_M, TREE_THR = 20.0, 0.5
NEAR_M = 100.0
WATER_W = 0.1           # prior down-weight on open-water cells (assumption)
ALTS = (60.0, 120.0)
BASE_AGL = 3.0
BASE_CLEAR_M = 100.0   # staging-base clearing radius (parking lot / launch area), assumption
PAIR_MAX_M = 12000.0
MAPL, SIGMA = 115.0, 3.0


# ------------------------------------------------------------------ ISRID ring CDF (same form as fleet/scenario.py)
class RingCDF:
    """F(r) piecewise linear in (ln r, logit F) through the ISRID quartiles; end slopes extrapolated
    (identical construction to fleet/scenario.RingCDF, with the table passed in)."""

    def __init__(self, km):
        self.q = np.array([0.25, 0.5, 0.75, 0.95])
        self.d = np.asarray(km, float) * 1000.0
        self.x, self.y = np.log(self.d), np.log(self.q / (1 - self.q))
        self.k = np.diff(self.y) / np.diff(self.x)

    def _i(self, lx):
        return np.clip(np.searchsorted(self.x, lx) - 1, 0, len(self.k) - 1)

    def F(self, r):
        lx = np.log(np.maximum(r, 1e-6)); i = self._i(lx)
        return 1 / (1 + np.exp(-(self.y[i] + self.k[i] * (lx - self.x[i]))))

    def density_area(self, r):
        r = np.maximum(r, 0.5); F = self.F(r)
        return F * (1 - F) * self.k[self._i(np.log(r))] / (2 * np.pi * r * r)

    def quantile(self, p):
        y = np.log(np.asarray(p) / (1 - np.asarray(p))); i = np.clip(np.searchsorted(self.y, y) - 1, 0, 2)
        return np.exp(self.x[i] + (y - self.y[i]) / self.k[i])


# ------------------------------------------------------------------ raster inputs
def _merged(dirpath, fill_gaps=False):
    """Mosaic the raw windows.  Adjacent Copernicus tiles do not share an exact edge (1-pixel gaps / different
    longitude spacing at high latitude), so for the DEM gaps are marked nodata and filled from the nearest valid pixel
    before resampling (otherwise a 0 m seam appears at whole-degree meridians/parallels)."""
    fs = sorted(Path(dirpath).glob("*.tif"))
    srcs = [rasterio.open(f) for f in fs]
    if fill_gaps:
        res = min(min(s.res) for s in srcs)
        arr, tr = merge(srcs, nodata=-32767.0, res=res)
        a = arr[0].astype(np.float32)
        bad = (a <= -32000) | ~np.isfinite(a)
        if bad.any():
            idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
            a = a[tuple(idx)]
        arr = a[None]
        nod = None
    else:
        arr, tr = merge(srcs)
        nod = srcs[0].nodata
    crs = srcs[0].crs
    for s in srcs:
        s.close()
    return arr[0], tr, crs, nod


def _warp(src, tr, crs, g, rs, nodata=None, dtype=np.float32, fill=0):
    dst = np.full((g.n, g.n), fill, dtype)
    reproject(src, dst, src_transform=tr, src_crs=crs, dst_transform=g.transform, dst_crs=g.crs, resampling=rs,
              src_nodata=nodata, dst_nodata=fill)
    return dst


def raster_layers(sid, g, dem_src, wc_src):
    dem, tr, crs, nod = dem_src
    rs = Resampling.average if g.res >= 60 else Resampling.bilinear
    out = {"dem": _warp(dem.astype(np.float32), tr, crs, g, rs, nodata=nod)}
    wc, wtr, wcrs, _ = wc_src
    out["wc_class"] = _warp(wc, wtr, wcrs, g, Resampling.mode, dtype=np.uint8, fill=0)
    out["tree_frac"] = _warp((wc == 10).astype(np.float32), wtr, wcrs, g, Resampling.average)
    out["wc_water_frac"] = _warp((wc == 80).astype(np.float32), wtr, wcrs, g, Resampling.average)
    gy, gx = np.gradient(out["dem"].astype(np.float64), g.res)
    out["slope"] = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
    out["canopy_h"] = np.where(out["tree_frac"] > TREE_THR, CANOPY_M, 0.0).astype(np.float32)
    return out


# ------------------------------------------------------------------ OSM
TRAIL = {"path", "footway", "track", "bridleway", "steps", "cycleway"}


def load_osm(sid, epsg):
    js = json.loads((RAW / "osm" / sid / "features.json").read_text())
    tf = Transformer.from_crs(4326, epsg, always_xy=True)
    feats = {"trail": [], "road": [], "drainage": [], "water_poly": [], "water_line": []}

    def proj(geom):
        lo = np.array([p["lon"] for p in geom if p]); la = np.array([p["lat"] for p in geom if p])
        x, y = tf.transform(lo, la)
        return np.c_[x, y]

    for el in js.get("elements", []):
        t = el.get("tags", {})
        if el["type"] == "way" and "geometry" in el:
            xy = proj(el["geometry"])
            if len(xy) < 2:
                continue
            if "highway" in t:
                feats["trail" if t["highway"] in TRAIL else "road"].append(xy)
            elif "waterway" in t:
                feats["drainage"].append(xy)
            elif t.get("natural") == "water":
                closed = el["geometry"][0] == el["geometry"][-1] and len(xy) >= 4
                feats["water_poly" if closed else "water_line"].append(xy)
        elif el["type"] == "relation":
            for m in el.get("members", []):
                if m.get("type") == "way" and m.get("geometry") and m.get("role", "outer") in ("outer", ""):
                    xy = proj(m["geometry"])
                    if len(xy) >= 2:
                        feats["water_line"].append(xy)
    return feats


def _lines_geo(lines):
    return [{"type": "LineString", "coordinates": xy.tolist()} for xy in lines]


def _fine_mask(lines, gf, polys=()):
    shapes = [(s, 1) for s in _lines_geo(lines)]
    shapes += [({"type": "Polygon", "coordinates": [xy.tolist()]}, 1) for xy in polys]
    if not shapes:
        return np.zeros((gf.n, gf.n), bool)
    return rasterize(shapes, out_shape=(gf.n, gf.n), transform=gf.transform, all_touched=True, dtype=np.uint8) > 0


def _edt(mask, res):
    if not mask.any():
        return np.full(mask.shape, 1e6, np.float32)
    return (distance_transform_edt(~mask) * res).astype(np.float32)


def length_per_cell(lines, g, spacing=5.0):
    """Line length (m) per cell, from points every `spacing` m along each polyline."""
    if not lines:
        return np.zeros((g.n, g.n))
    p0 = np.concatenate([xy[:-1] for xy in lines]); s = np.concatenate([np.diff(xy, axis=0) for xy in lines])
    L = np.hypot(*s.T)
    k = np.maximum(np.ceil(L / spacing).astype(int), 1)
    seg = np.repeat(np.arange(len(L)), k)
    start = np.cumsum(k) - k
    t = (np.arange(k.sum()) - start[seg] + 0.5) / k[seg]
    px, py = p0[seg, 0] + t * s[seg, 0], p0[seg, 1] + t * s[seg, 1]
    c = np.floor((px - g.x0) / g.res).astype(int); r = np.floor((g.y0 - py) / g.res).astype(int)
    ok = (c >= 0) & (c < g.n) & (r >= 0) & (r < g.n)
    acc = np.bincount(r[ok] * g.n + c[ok], (L / k)[seg][ok], g.n * g.n)
    return acc.reshape(g.n, g.n)


def osm_layers(feats, g, fine_f=5):
    from grid import Grid
    gf = Grid(g.epsg, g.x0, g.y0, g.res / fine_f, g.n * fine_f)
    c = fine_f // 2
    m_tr = _fine_mask(feats["trail"], gf); m_rd = _fine_mask(feats["road"], gf)
    m_dr = _fine_mask(feats["drainage"], gf)
    m_wa = _fine_mask(feats["water_line"], gf, feats["water_poly"]) | m_dr
    d = {k: _edt(m, gf.res) for k, m in (("trail", m_tr), ("road", m_rd), ("drainage", m_dr), ("water", m_wa))}
    near = (np.minimum(np.minimum(d["trail"], d["road"]), d["drainage"]) <= NEAR_M).astype(np.float32)
    blk = lambda a: a.reshape(g.n, fine_f, g.n, fine_f).mean(axis=(1, 3))  # noqa: E731
    wpoly = _fine_mask([], gf, feats["water_poly"]) if feats["water_poly"] else np.zeros_like(m_tr)
    out = {f"dist_{k}": v[c::fine_f, c::fine_f].copy() for k, v in d.items()}
    out["near_frac"] = blk(near).astype(np.float32)
    out["osm_water_frac"] = blk(wpoly.astype(np.float32)).astype(np.float32)
    out["lin_len"] = (length_per_cell(feats["trail"], g) + length_per_cell(feats["road"], g)
                      + length_per_cell(feats["drainage"], g)).astype(np.float32)
    return out


# ------------------------------------------------------------------ prior
def ring_mass(g, ipp_xy, rc, ss=5):
    X, Y = g.centres()
    o = ((np.arange(ss) + 0.5) / ss - 0.5) * g.res
    m = np.zeros((g.n, g.n))
    for a in o:
        for b in o:
            m += rc.density_area(np.hypot(X + a - ipp_xy[0], Y + b - ipp_xy[1]))
    return m / ss ** 2 * g.res ** 2


def make_prior(g, ipp_xy, rc, near_frac, water, share, ann_min):
    """Ring mass x per-annulus near/far raking (annulus totals = analytic ISRID CDF increments): in every IPP annulus the mass within 100 m of a linear feature is set to
    `share` of the annulus ring mass (all to the present side if a side is empty); water cells down-weighted."""
    ring = ring_mass(g, ipp_xy, rc)
    X, Y = g.centres()
    r = np.hypot(X - ipp_xy[0], Y - ipp_xy[1])
    edges = [0.0]
    while edges[-1] <= r.max():
        edges.append(edges[-1] + max(ann_min, 0.08 * edges[-1]))
    ai = np.searchsorted(np.asarray(edges), r, side="right") - 1
    w = ring * np.where(water, WATER_W, 1.0)
    na = ai.max() + 1
    # annulus masses from the analytic CDF (point-sampled density over-counts the 1/r core near the IPP); annuli that
    # cross the tile edge keep the covered fraction (cell area / annulus area); the rest is out-of-tile mass
    e = np.asarray(edges[:na + 1])
    cover = np.bincount(ai.ravel(), minlength=na) * g.res ** 2 / (np.pi * (e[1:] ** 2 - e[:-1] ** 2))
    half = g.n * g.res / 2
    cover = np.where(e[1:] <= half - g.res, 1.0, np.minimum(cover, 1.0))
    R = (rc.F(e[1:]) - rc.F(np.maximum(e[:-1], 1e-3))) * cover
    # cell density is uniform inside a cell, so a cell's near-feature mass is p * near_frac.  Per annulus solve
    # p = w (a f + b (1 - f)) with  sum p f = share R  and  sum p = R  (2 x 2); if infeasible (b < 0 or a < 0),
    # clip to the extreme achievable share.
    f = near_frac.astype(np.float64)
    bc = lambda v: np.bincount(ai.ravel(), v.ravel(), na)  # noqa: E731
    S1, S2, S3 = bc(w * f * f), bc(w * f * (1 - f)), bc(w * f)
    S4 = bc(w * (1 - f))
    det = S1 * S4 - S2 * S3
    ok = np.abs(det) > 1e-300
    a = np.where(ok, (share * R * S4 - S2 * R) / np.where(ok, det, 1), 0.0)
    b = np.where(ok, (S1 * R - S3 * share * R) / np.where(ok, det, 1), 0.0)
    clip_b = ok & (b < 0)                       # share too high for this annulus: all weight on near side
    a = np.where(clip_b, R / np.maximum(S3, 1e-300), a); b = np.where(clip_b, 0.0, b)
    clip_a = ok & (a < 0)
    b = np.where(clip_a, R / np.maximum(S4, 1e-300), b); a = np.where(clip_a, 0.0, a)
    tot = bc(w)
    flat_ = ~ok                                  # degenerate annulus (all f equal): plain ring weights
    a = np.where(flat_, R / np.maximum(tot, 1e-300), a); b = np.where(flat_, R / np.maximum(tot, 1e-300), b)
    flo = 0.1 * R / np.maximum(tot, 1e-300)     # floor: no cell class gets < 0.1 x the plain ring weight
    a, b = np.maximum(a, flo), np.maximum(b, flo)
    p = w * (f * a[ai] + (1 - f) * b[ai])
    p *= (R / np.maximum(bc(p), 1e-300))[ai]     # restore annulus totals after the floor
    in_tile = float(R.sum())
    return p, in_tile


# ------------------------------------------------------------------ regions + links
def regions(g, L, ipp_xy, k=10):
    n = g.n // k
    blk = lambda a, f=np.mean: f(a.reshape(n, k, n, k), axis=(1, 3))  # noqa: E731
    X, Y = g.centres()
    cx, cy = blk(X), blk(Y)
    area = (k * g.res) ** 2
    reg = {"cx": cx - ipp_xy[0], "cy": cy - ipp_xy[1], "prior": blk(L["prior"], np.sum),
           "tree_frac": blk(L["tree_frac"]), "slope": blk(L["slope"]), "elev": blk(L["dem"]),
           "water_frac": blk(L["water"].astype(np.float32)),
           "lin_density_m_per_km2": blk(L["lin_len"], np.sum) / (area / 1e6), "area_m2": np.full((n, n), area)}
    return {k_: np.asarray(v, np.float32).ravel() for k_, v in reg.items()}, np.c_[cx.ravel(), cy.ravel()]


def link_products(lm, cen, base_xy, tag, log, base_can=None):
    n = len(cen)
    i, j = np.triu_indices(n, 1)
    dd = np.hypot(*(cen[i] - cen[j]).T)
    keep = dd <= PAIR_MAX_M
    i, j = i[keep], j[keep]
    out = {}
    for alt in ALTS:
        t = time.time()
        pl = lm.path_loss(cen[i], alt, cen[j], alt)
        P = np.full((n, n), np.nan, np.float16); Lm = np.full((n, n), np.nan, np.float16)
        p = lm.p_up(pl)
        P[i, j] = P[j, i] = p; Lm[i, j] = Lm[j, i] = pl
        np.fill_diagonal(P, 1.0)
        out[f"{tag}_p_rr_{int(alt)}"] = P; out[f"{tag}_pl_rr_{int(alt)}"] = Lm
        # primary: base antenna in a clearing of radius BASE_CLEAR_M (launch site: no base foliage, no canopy
        # obstacle within the clearing);
        # variant `_canopybase`: base canopy as mapped (Weissberger charged when the 25 m IPP cell is forest)
        # `_bare`: terrain only (no canopy anywhere), to separate terrain from canopy effects
        lm_bare = LinkModel(lm.dem, np.zeros_like(lm.can), lm.x0, lm.y0, lm.res, lm.f, lm.mapl, lm.sigma, lm.step)
        for suf, bc, clr, mdl in (("", 0.0, BASE_CLEAR_M, lm), ("_canopybase", base_can, 0.0, lm),
                                  ("_bare", 0.0, 0.0, lm_bare)):
            plb = mdl.path_loss(cen, alt, base_xy[None], BASE_AGL, b_canopy=bc, b_clear_m=clr)
            out[f"{tag}_p_rb_{int(alt)}{suf}"] = lm.p_up(plb).astype(np.float32)
            out[f"{tag}_pl_rb_{int(alt)}{suf}"] = plb.astype(np.float32)
        log(f"  {tag} alt {alt:.0f}: {len(i)} pairs in {time.time() - t:.0f}s")
    return out


# ------------------------------------------------------------------ site
def build(site, log=print):
    sid = site["id"]
    t0 = time.time()
    ipp = json.loads((RAW / "osm" / sid / "ipp.json").read_text())
    go, ipp_xy = grid_for(ipp["lat"], ipp["lon"], 20000.0, 100.0)
    gi, _ = grid_for(ipp["lat"], ipp["lon"], 5000.0, 25.0)
    dem_src = _merged(RAW / "copdem" / sid, fill_gaps=True)
    wc_src = _merged(RAW / "worldcover" / sid)
    feats = load_osm(sid, go.epsg)
    table, share = CLASS_PRIOR[site["cls"]]
    rc = RingCDF(RINGS[table])
    npz = {}
    lay = {}
    for tag, g, ann in (("", go, 200.0), ("in_", gi, 50.0)):
        L = raster_layers(sid, g, dem_src, wc_src)
        L.update(osm_layers(feats, g, fine_f=5 if g.res >= 60 else 5))
        L["water"] = (L["wc_water_frac"] > 0.5) | (L["osm_water_frac"] > 0.5)
        L["prior"], in_tile = make_prior(g, ipp_xy, rc, L["near_frac"], L["water"], share, ann)
        if tag == "":
            tot = L["prior"].sum()
            L["prior"] = L["prior"] / tot
            npz["prior_out_of_tile_mass"] = np.float64(1 - in_tile)
        lay[tag] = (g, L)
        log(f"  layers{tag or ' outer'} {time.time() - t0:.0f}s")
    # inner prior: same model on the inner grid, scaled to the outer prior mass inside the inner square
    (g, Lo), (gi_, Li) = lay[""], lay["in_"]
    k = 200 - 50  # outer cells 150..249 cover the inner 10 km square exactly (IPP cell 200 at both grids' centre)
    inner_mass = Lo["prior"][k:k + 100, k:k + 100].sum()
    Li["prior"] = Li["prior"] / Li["prior"].sum() * inner_mass
    npz["inner_prior_mass"] = np.float64(inner_mass)
    keep = ["dem", "wc_class", "tree_frac", "water", "canopy_h", "slope", "dist_trail", "dist_road", "dist_drainage",
            "dist_water", "near_frac", "prior", "lin_len"]
    base_can = float(lay["in_"][1]["canopy_h"][200, 200])
    base_tree = float(lay["in_"][1]["tree_frac"][200, 200])
    for tag, (g, L) in lay.items():
        for kname in keep:
            npz[f"{tag}{kname}"] = L[kname].astype(np.float32) if L[kname].dtype.kind == "f" else L[kname]
        reg, cen = regions(g, L, ipp_xy)
        for kname, v in reg.items():
            npz[f"{'reg' if tag == '' else 'in_reg'}_{kname}"] = v
        lm = LinkModel(L["dem"], L["canopy_h"], g.x0, g.y0, g.res, mapl_db=MAPL, sigma_db=SIGMA,
                       step=g.res if tag == "" else 2 * g.res)
        npz.update(link_products(lm, cen, np.asarray(ipp_xy), "reg" if tag == "" else "in_reg", log, base_can))
    meta = dict(site_id=sid, cls=site["cls"], region=site["region"], ipp=ipp, epsg=go.epsg,
                ipp_utm=[float(ipp_xy[0]), float(ipp_xy[1])],
                outer=dict(x0=go.x0, y0=go.y0, res=go.res, n=go.n), inner=dict(x0=gi.x0, y0=gi.y0, res=gi.res, n=gi.n),
                base=dict(cell_outer=[200, 200], cell_inner=[200, 200], agl_m=BASE_AGL, canopy_h_m=base_can,
                          tree_frac_25m=base_tree,
                          clearing_radius_m=BASE_CLEAR_M,
                          note="*_p_rb_*: base in a clearing of radius clearing_radius_m (no base foliage, no canopy "
                               "obstacle inside it); *_canopybase: mapped canopy at the IPP (25 m cell) incl. "
                               "Weissberger; *_bare: terrain only, no canopy anywhere"),
                prior=dict(table=table, rings_km=RINGS[table], near_share=share, near_m=NEAR_M, water_weight=WATER_W),
                link=dict(f_ghz=2.4, mapl_db=MAPL, sigma_db=SIGMA, canopy_m=CANOPY_M, tree_thr=TREE_THR,
                          alts_m=ALTS, pair_max_m=PAIR_MAX_M, step_outer_m=go.res, step_inner_m=2 * gi.res,
                          model="FSPL + Deygout(3 edges, P.526 J) over DEM+canopy+4/3 earth + Weissberger ground end"),
                regions=dict(outer="40x40 @ 1 km, row-major from NW", inner="40x40 @ 250 m, row-major from NW",
                             rr_matrix="dense float16, NaN = not computed (> 12 km)"))
    lic = dict(copernicus_dem=["dem", "slope", "in_dem", "in_slope", "reg_slope", "reg_elev", "in_reg_slope",
                               "in_reg_elev", "*_p_*", "*_pl_*"],
               worldcover_cc_by_4=["wc_class", "tree_frac", "canopy_h", "water", "reg_tree_frac", "reg_water_frac",
                                   "in_* equivalents", "*_p_*", "*_pl_*"],
               osm_odbl=["dist_trail", "dist_road", "dist_drainage", "dist_water", "near_frac", "lin_len", "prior",
                         "water", "reg_prior", "reg_lin_density_m_per_km2", "in_* equivalents",
                         "prior_out_of_tile_mass", "inner_prior_mass"])
    npz["meta_json"] = np.array(json.dumps(meta))
    npz["licences_json"] = np.array(json.dumps(lic))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{sid}.npz", **npz)
    log(f"{sid} built in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--raw"]:                 # optional raw-download root (default RUNS/raw)
        RAW, args = Path(args[1]), args[2:]
    allsites = {s["id"]: s for s in SITES + list(ALT.values()) + HELDOUT + HELDOUT_B}
    for sid in args:
        build(allsites[sid], log=lambda m: print(m, flush=True))
