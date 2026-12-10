"""Real site tile on local IPP-centred coordinates (x east, y north, metres; the IPP is (0, 0)).

Sources (docs/SOURCES.md): worldpack inner tile (25 m: prior, trails, land cover, water), Meta/WRI 1 m CHM and USGS
3DEP 10 m DTM cached in F1_RAW/<site>/ by f1/products/data.py over a +-6.4 km box around the IPP.
Planning grid = the worldpack inner grid: 400 x 400 cells of 25 m, cell (200, 200) centred on the IPP.
"""
import json
import os
from dataclasses import dataclass, field

import math
import numpy as np
from scipy.ndimage import map_coordinates

ROOT = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch")
WP_DIRS = {"dev": f"{ROOT}/worldpacks", "heldout": f"{ROOT}/worldpacks_heldout"}
F1_RAW = f"{ROOT}/f1_raw"
CACHE = f"{ROOT}/uc"          # derived products of this package (trees, cell stats), per site
HW_RAW = 6400.0               # half-width of the cached CHM/DTM box (m)
RES = 25.0                    # planning cell (m)
N = 400                       # planning grid size (cells)
C0 = N // 2                   # IPP cell index


@dataclass
class Site:
    id: str
    meta: dict
    wp: dict                  # worldpack inner layers (25 m), keys without the 'in_' prefix
    chm: np.ndarray           # 1 m canopy height (uint8 m; 255 = missing -> treated as 0), memmap over +-6.4 km
    dtm: np.ndarray           # 10 m bare-earth elevation (m) over +-6.4 km
    cells: dict = field(default_factory=dict)   # per-cell derived stats (see cell_stats)

    # ---- coordinates ------------------------------------------------------------------------------------------
    @staticmethod
    def cell_xy(r, c):
        """local (x, y) of cell centres."""
        return (np.asarray(c) - C0) * RES, (C0 - np.asarray(r)) * RES

    @staticmethod
    def xy_cell(x, y):
        if isinstance(x, (float, int, np.floating, np.integer)) and isinstance(y, (float, int, np.floating, np.integer)):
            c = math.floor(x / RES + C0 + 0.5); r = math.floor(C0 + 0.5 - y / RES)      # scalar fast path, same result
            return min(max(r, 0), N - 1), min(max(c, 0), N - 1)
        c = np.floor(np.asarray(x) / RES + C0 + 0.5).astype(int)
        r = np.floor(C0 + 0.5 - np.asarray(y) / RES).astype(int)
        return np.clip(r, 0, N - 1), np.clip(c, 0, N - 1)

    def ground(self, x, y):
        """bare-earth elevation (m), bilinear on the 10 m DTM."""
        x = np.asarray(x, float); y = np.asarray(y, float)
        r = (HW_RAW - y) / 10.0 - 0.5
        c = (x + HW_RAW) / 10.0 - 0.5
        return map_coordinates(self.dtm, [r.ravel(), c.ravel()], order=1, mode="nearest").reshape(x.shape)

    def canopy(self, x, y):
        """canopy height above ground (m), nearest 1 m CHM pixel; missing -> 0."""
        x = np.asarray(x, float); y = np.asarray(y, float)
        r = np.clip((HW_RAW - y).astype(np.int64), 0, self.chm.shape[0] - 1)
        c = np.clip((x + HW_RAW).astype(np.int64), 0, self.chm.shape[1] - 1)
        h = self.chm[r, c].astype(np.float32)
        return np.where(h == 255, 0.0, h)

    def chm_window(self, half_m=5000.0):
        """1 m CHM over the planning tile, float32, aligned so cell (r, c) = rows/cols [25 r, 25 r + 25)."""
        i0 = int(round(HW_RAW - (C0 + 0.5) * RES))          # 6400 - 5012.5 -> 1388 (0.5 m shift, negligible)
        a = np.asarray(self.chm[i0:i0 + N * int(RES), i0:i0 + N * int(RES)]).astype(np.float32)
        a[a == 255] = 0.0
        return a


def load(site_id, split=None):
    """split None: the dev worldpack if one exists, else the held-out one (held-out ids never collide with dev ids)."""
    if split is None:
        split = "dev" if os.path.exists(f"{WP_DIRS['dev']}/{site_id}.npz") else "heldout"
    z = np.load(f"{WP_DIRS[split]}/{site_id}.npz")
    meta = json.loads(str(z["meta_json"]))
    wp = {k[3:]: z[k] for k in z.files if k.startswith("in_") and z[k].ndim == 2 and z[k].shape == (N, N)}
    chm = np.load(f"{F1_RAW}/{site_id}/chm_1m_hw6.4.npy", mmap_mode="r")
    dtm = np.load(f"{F1_RAW}/{site_id}/dtm_10m_hw6.4.npy")
    s = Site(site_id, meta, wp, chm, dtm)
    s.cells = cell_stats(s)
    return s


def cell_stats(site, cache=True):
    """Per 25 m cell from the 1 m CHM: cover (share of pixels > 5 m), mean and p90 canopy height (m), gap fraction
    (share < 2 m). Cached as CACHE/<site>/cells.npz."""
    f = f"{CACHE}/{site.id}/cells.npz"
    if cache and os.path.exists(f):
        d = dict(np.load(f))
        if "hole_min" in d:
            return d
    from scipy.ndimage import maximum_filter
    full = site.chm_window()
    mx3 = maximum_filter(full, size=3)                       # tallest pixel in each 3 x 3 m window
    a = full.reshape(N, int(RES), N, int(RES)).transpose(0, 2, 1, 3).reshape(N, N, -1)
    m3 = mx3.reshape(N, int(RES), N, int(RES)).transpose(0, 2, 1, 3).reshape(N, N, -1)
    p90 = np.percentile(a, 90, axis=-1)
    del full, mx3
    out = dict(hole_min=(m3.min(-1) / np.maximum(p90, 1.0)).astype(np.float32),   # lowest 3x3 opening / canopy p90
               cover=(a > 5).mean(-1).astype(np.float32),
               h_mean=a.mean(-1).astype(np.float32),
               h_p90=np.percentile(a, 90, axis=-1).astype(np.float32),
               gap=(a < 2).mean(-1).astype(np.float32))
    os.makedirs(os.path.dirname(f), exist_ok=True)
    tmp = f"{f}.{os.getpid()}.tmp.npz"                  # atomic: parallel first use on a new site
    np.savez_compressed(tmp, **out)
    os.replace(tmp, f)
    return out
