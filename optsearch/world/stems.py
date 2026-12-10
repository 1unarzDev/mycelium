"""Trees from the 1 m CHM (SYSTEM.md §2): variable-window local maxima (Popescu & Wynne 2004), DBH from height,
plus suppressed stems that a CHM cannot see.

Outputs per site (cached, CACHE/<site>/trees.npz): tree tops (x, y local m, h m, crown width m, dbh m) and per-cell
stem statistics on the 25 m planning grid. Parameters marked in docs/SOURCES.md:
  crown width CW(H) = 2.51503 + 0.00901 H^2 (Popescu & Wynne 2004, combined deciduous+pine; PENDING page check)
  dbh(H)            = DBH_PER_H * H (ASSUMED, swept; replace with a published H-D allometry per forest type)
  stem density      = RD * SDI_max * (QMD / 25.4 cm)^-1.605 * cover (Reineke 1933 self-thinning rule; SDI_max by
                      forest type from FIA, Woodall et al. 2005 PENDING; relative density RD ASSUMED 0.5, swept 0.3-0.7)
The Meta CHM is ML-derived and smooth, so ITD finds ~40 tops/ha in closed hardwood forest (vs hundreds of stems/ha in
inventories). ITD tops are therefore used for crown geometry and perch candidates only, never for stem density.
"""
import os
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from . import site as S

H_MIN = 5.0          # minimum tree height for ITD (m)
DBH_PER_H = 0.0175   # QMD per m of CHM p90: FIA QMD / top height 0.0123 (6 dev sites, W7 WORLD3 §B) / CHM-FIA height 0.70; swept 0.015-0.020


def crown_width(h):
    return 2.51503 + 0.00901 * np.asarray(h) ** 2


def detect_tops(chm, sigma=1.0, chunk=1000, pad=8):
    """chm (H, W) float32 1 m. Returns rows, cols, heights of tree tops."""
    Hh, W = chm.shape
    sizes = np.arange(3, 17, 2)
    rows, cols, hs = [], [], []
    for r0 in range(0, Hh, chunk):
        for c0 in range(0, W, chunk):
            ra, rb = max(r0 - pad, 0), min(r0 + chunk + pad, Hh)
            ca, cb = max(c0 - pad, 0), min(c0 + chunk + pad, W)
            a = gaussian_filter(chm[ra:rb, ca:cb], sigma)
            win = np.clip(np.round(crown_width(a)).astype(int) | 1, 3, sizes[-1])
            is_top = np.zeros(a.shape, bool)
            for s in sizes:
                m = win == s
                if m.any():
                    is_top |= m & (a >= maximum_filter(a, size=s)) & (a > H_MIN)
            ir, ic = np.nonzero(is_top)
            keep = (ir + ra >= r0) & (ir + ra < r0 + chunk) & (ic + ca >= c0) & (ic + ca < c0 + chunk)
            rows.append(ir[keep] + ra); cols.append(ic[keep] + ca); hs.append(a[ir[keep], ic[keep]])
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(hs)


def build(site, cache=True):
    f = f"{S.CACHE}/{site.id}/trees.npz"
    if cache and os.path.exists(f):
        return dict(np.load(f))
    chm = site.chm_window()
    r, c, h = detect_tops(chm)
    off = (S.C0 + 0.5) * S.RES                      # window origin in local coords: x = c - off, y = off - r
    x = c + 0.5 - off; y = off - r - 0.5
    cr, cc = r // int(S.RES), c // int(S.RES)
    n_cell = np.zeros((S.N, S.N), np.float32)
    np.add.at(n_cell, (cr, cc), 1.0)
    h_sum = np.zeros((S.N, S.N), np.float32)
    np.add.at(h_sum, (cr, cc), h)
    out = dict(x=x.astype(np.float32), y=y.astype(np.float32), h=h.astype(np.float32),
               cw=crown_width(h).astype(np.float32), n_top=n_cell,
               h_top_mean=np.where(n_cell > 0, h_sum / np.maximum(n_cell, 1), 0).astype(np.float32))
    os.makedirs(os.path.dirname(f), exist_ok=True)
    tmp = f"{f}.{os.getpid()}.tmp.npz"                  # atomic: parallel first use on a new site
    np.savez_compressed(tmp, **out)
    os.replace(tmp, f)
    return out


SDI_MAX = 1000.0     # trees/ha at QMD 25.4 cm, fully stocked (PENDING per forest type, Woodall et al. 2005)
RD = 0.5             # relative density, hardwood East: FIA 0.45-0.57 at SDI_MAX 1000 (W7 WORLD3 §B2), swept 0.3-0.7
RD_PNW = 0.95        # Pacific Northwest conifer: FIA 0.85-1.11 (E2a, E2b, E5b), swept 0.7-1.1


def rd_for(meta):
    """relative density by region from the IPP location (forest type per cell is not in the worldpack): PNW conifer
    west of 116 W and north of 40 N, otherwise the eastern hardwood value."""
    ipp = (meta or {}).get("ipp") or {}
    lat, lon = ipp.get("lat"), ipp.get("lon")
    return RD_PNW if lat is not None and lon is not None and lon < -116.0 and lat > 40.0 else RD


def cell_obstacles(cells, rd=None, sdi_max=SDI_MAX, dbh_per_h=DBH_PER_H):
    """Per-cell trunk density (stems / m^2) and quadratic-mean trunk diameter (m) from Reineke's rule.
    cells: site.cells (cover, h_p90). Stand height ~ CHM p90; QMD = dbh_per_h * height."""
    rd = RD if rd is None else rd
    h = np.asarray(cells["h_p90"], float)
    qmd = np.maximum(dbh_per_h * h, 0.05)
    n_ha = rd * sdi_max * (qmd * 100.0 / 25.4) ** -1.605 * np.asarray(cells["cover"], float)
    n = np.where(h > H_MIN, n_ha / 1e4, 0.0)
    return n.astype(np.float32), np.where(n > 0, qmd, 0.0).astype(np.float32)
