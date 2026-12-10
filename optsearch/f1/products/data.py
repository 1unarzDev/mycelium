"""Raw data for F1 products: USGS 3DEP 1/3" bare-earth DTM and the Meta/WRI 1 m global canopy height map (CC BY 4.0),
read with windowed remote reads and reprojected onto the WorldPack UTM grid of a site, in 1 km chunks (<= ~100 MB RAM).

Box = square of half-width hw_km centred on the IPP (the WorldPack's ipp_utm). Grids are north-up, top-left origin
(x0 = ipp_x - hw, y0 = ipp_y + hw). Outputs are cached under F1_RAW/<site>/ and re-used.
Run with python -I from a clean directory (downloaded data are untrusted; nothing here executes them).
"""
import json, math, os
import numpy as np

F1_RAW = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/f1_raw")
CHM_URL = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/{qk}.tif"
DTM_URL = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/{t}/USGS_13_{t}.tif"
GDAL_ENV = dict(GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2")


def quadkey(lat, lon, z=9):
    x = (lon + 180) / 360
    s = math.sin(math.radians(lat))
    y = 0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)
    n = 2 ** z
    tx, ty = int(x * n), int(y * n)
    q = ""
    for i in range(z, 0, -1):
        m = 1 << (i - 1)
        q += str((1 if tx & m else 0) + (2 if ty & m else 0))
    return q


def dtm_tile(lat, lon):
    return f"n{int(math.ceil(lat)):02d}w{int(math.ceil(-lon)):03d}"


def _box(meta, hw_km):
    ix, iy = meta["ipp_utm"]
    hw = hw_km * 1000.0
    return ix - hw, iy + hw, hw


def fetch_dtm(site, meta, hw_km, res=10.0, force=False):
    """3DEP 1/3" DTM -> (n, n) float32 at `res` m on the site's UTM box; bilinear. Returns (array, info)."""
    import rasterio
    from rasterio.warp import reproject, Resampling, transform_bounds
    from rasterio.transform import from_origin
    from rasterio.windows import from_bounds
    from pyproj import Transformer
    d = os.path.join(F1_RAW, site)
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, f"dtm_{res:g}m_hw{hw_km:g}.npy")
    x0, y0, hw = _box(meta, hw_km)
    n = int(round(2 * hw / res))
    if os.path.exists(f) and not force:
        return np.load(f), dict(x0=x0, y0=y0, res=res, n=n)
    dst_crs = f"EPSG:{meta['epsg']}"
    dst_tr = from_origin(x0, y0, res, res)
    out = np.full((n, n), np.nan, np.float32)
    lon0, lat0, lon1, lat1 = transform_bounds(dst_crs, "EPSG:4269", x0, y0 - 2 * hw, x0 + 2 * hw, y0, densify_pts=21)
    tiles = {dtm_tile(la, lo) for la in (lat0, lat1) for lo in (lon0, lon1)}
    with rasterio.Env(**GDAL_ENV):
        for t in sorted(tiles):
            with rasterio.open(DTM_URL.format(t=t)) as src:
                b = transform_bounds(dst_crs, src.crs, x0, y0 - 2 * hw, x0 + 2 * hw, y0, densify_pts=21)
                win = from_bounds(b[0] - 0.002, b[1] - 0.002, b[2] + 0.002, b[3] + 0.002, src.transform)
                win = win.round_offsets().round_lengths()
                a = src.read(1, window=win, boundless=True, fill_value=src.nodata).astype(np.float32)
                a[a == src.nodata] = np.nan
                tmp = np.full((n, n), np.nan, np.float32)
                reproject(a, tmp, src_transform=src.window_transform(win), src_crs=src.crs, src_nodata=np.nan,
                          dst_transform=dst_tr, dst_crs=dst_crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
                m = np.isnan(out) & ~np.isnan(tmp)
                out[m] = tmp[m]
    if np.isnan(out).any():
        raise RuntimeError(f"{site}: DTM has {int(np.isnan(out).sum())} missing cells")
    np.save(f, out)
    return out, dict(x0=x0, y0=y0, res=res, n=n)


def fetch_chm(site, meta, hw_km, chunk_m=1000, force=False, log=print):
    """Meta 1 m CHM -> uint8 (metres) memmap (n, n) at 1 m on the site's UTM box (nearest neighbour). Missing = 255."""
    import rasterio
    from rasterio.warp import reproject, Resampling, transform_bounds
    from rasterio.transform import from_origin
    from rasterio.windows import from_bounds
    d = os.path.join(F1_RAW, site)
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, f"chm_1m_hw{hw_km:g}.npy")
    done_f = f + ".done.json"
    x0, y0, hw = _box(meta, hw_km)
    n = int(round(2 * hw))
    if os.path.exists(f) and os.path.exists(done_f) and not force:
        return np.load(f, mmap_mode="r"), dict(x0=x0, y0=y0, res=1.0, n=n)
    mm = np.lib.format.open_memmap(f, mode="w+", dtype=np.uint8, shape=(n, n))
    mm[:] = 255
    dst_crs = f"EPSG:{meta['epsg']}"
    nc = int(math.ceil(n / chunk_m))
    srcs = {}
    try:
        with rasterio.Env(**GDAL_ENV):
            for ci in range(nc):
                for cj in range(nc):
                    r0, c0 = ci * chunk_m, cj * chunk_m
                    h, w = min(chunk_m, n - r0), min(chunk_m, n - c0)
                    cx0, cy0 = x0 + c0, y0 - r0
                    bb = transform_bounds(dst_crs, "EPSG:4326", cx0, cy0 - h, cx0 + w, cy0, densify_pts=5)
                    qks = {quadkey(la, lo) for la in (bb[1], bb[3]) for lo in (bb[0], bb[2])}
                    dst = np.full((h, w), 255, np.uint8)
                    for qk in sorted(qks):
                        if qk not in srcs:
                            srcs[qk] = rasterio.open(CHM_URL.format(qk=qk))
                        src = srcs[qk]
                        b = transform_bounds(dst_crs, src.crs, cx0, cy0 - h, cx0 + w, cy0, densify_pts=5)
                        win = from_bounds(b[0] - 5, b[1] - 5, b[2] + 5, b[3] + 5, src.transform).round_offsets().round_lengths()
                        a = src.read(1, window=win, boundless=True, fill_value=255)
                        tmp = np.full((h, w), 255, np.uint8)
                        reproject(a, tmp, src_transform=src.window_transform(win), src_crs=src.crs, src_nodata=255,
                                  dst_transform=from_origin(cx0, cy0, 1.0, 1.0), dst_crs=dst_crs, dst_nodata=255,
                                  resampling=Resampling.nearest)
                        m = (dst == 255) & (tmp != 255)
                        dst[m] = tmp[m]
                    mm[r0:r0 + h, c0:c0 + w] = dst
                log(f"chm {site}: row {ci + 1}/{nc}")
    finally:
        for s in srcs.values():
            s.close()
    mm.flush()
    miss = float((np.asarray(mm) == 255).mean())
    json.dump(dict(missing_frac=miss, quadkeys=sorted(srcs)), open(done_f, "w"))
    return np.load(f, mmap_mode="r"), dict(x0=x0, y0=y0, res=1.0, n=n)
