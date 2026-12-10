"""Ray-level visibility for the truth simulator (SYSTEM.md §2 "Visibility"). Correlation between looks comes from
the geometry itself: the same viewpoint sees the same occluders.

Under canopy: trunks are a reproducible Poisson field per 25 m cell (density and QMD from stems.cell_obstacles;
diameters lognormal sd 0.3, ASSUMED). A person is 5 vertical rays across its width; a trunk blocks a ray if the ray
passes within its radius. Understorey adds Beer-Lambert exp(-kappa_u r) (detect.KAPPA_UNDER).
Above canopy: rays from the camera to 4 points on the person pass through the 1 m CHM crown layer
[(1 - crown_frac) H, H]; transmittance exp(-kappa_crown * length inside crowns) (detect.KAPPA_CROWN)."""
import math

import numpy as np

from . import site as S
from . import detect as D

DBH_SD = 0.3


class Trunks:
    def __init__(self, n_t, d_t, site_seed=0):
        self.n_t, self.d_t, self.seed = n_t, d_t, site_seed
        self._cache = {}

    def cell(self, r, c):
        k = (r, c)
        v = self._cache.get(k)
        if v is None:
            g = np.random.default_rng((self.seed * 1_000_003 + r * S.N + c) & 0x7FFFFFFF)
            lam = float(self.n_t[r, c]) * S.RES ** 2
            n = g.poisson(lam)
            x0, y0 = S.Site.cell_xy(r, c)
            xs = x0 + g.uniform(-S.RES / 2, S.RES / 2, n)
            ys = y0 + g.uniform(-S.RES / 2, S.RES / 2, n)
            rad = 0.5 * float(self.d_t[r, c]) * np.exp(g.normal(-DBH_SD ** 2 / 2, DBH_SD, n))
            v = (xs, ys, rad)
            if len(self._cache) > 20000:
                self._cache.clear()
            self._cache[k] = v
        return v

    def near(self, x0, y0, x1, y1):
        r0, c0 = S.Site.xy_cell(min(x0, x1) - 1, max(y0, y1) + 1)
        r1, c1 = S.Site.xy_cell(max(x0, x1) + 1, min(y0, y1) - 1)
        xs, ys, rs = [], [], []
        for r in range(int(r0), int(r1) + 1):
            for c in range(int(c0), int(c1) + 1):
                a, b, rr = self.cell(r, c)
                xs.append(a); ys.append(b); rs.append(rr)
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(rs)

    def vis_under(self, dx_, dy_, sx, sy, width=D.PERSON_W, n_rays=5, kappa_u=None):
        """visible fraction of a person at (sx, sy) from a camera at (dx_, dy_), both under the canopy."""
        kappa_u = D.KAPPA_UNDER if kappa_u is None else kappa_u
        L = math.hypot(sx - dx_, sy - dy_)
        if L < 0.5:
            return 1.0
        ux, uy = (sx - dx_) / L, (sy - dy_) / L
        px, py = -uy, ux
        offs = np.linspace(-width / 2, width / 2, n_rays)
        tx, ty, tr = self.near(dx_, dy_, sx, sy)
        if len(tx) == 0:
            return float(math.exp(-kappa_u * L))
        vis = 0
        for o in offs:
            ex, ey = sx + o * px, sy + o * py
            vx, vy = ex - dx_, ey - dy_
            l2 = vx * vx + vy * vy
            t = np.clip(((tx - dx_) * vx + (ty - dy_) * vy) / l2, 0, 1)
            dist = np.hypot(dx_ + t * vx - tx, dy_ + t * vy - ty)
            blocked = np.any((dist < tr) & (t > 0.02) & (t < 0.98))
            vis += 0 if blocked else 1
        return vis / n_rays * math.exp(-kappa_u * L)


def vis_above(site, cam_xyz, sx, sy, crown_frac=0.6, kappa=None, n_lv=40):
    """visible fraction of a person at (sx, sy) on the ground from a camera at (x, y, z AGL-referenced to the ground at
    the subject), through the CHM crown layer."""
    kappa = D.KAPPA_CROWN if kappa is None else kappa
    cx, cy, cz = cam_xyz
    pts = np.array([[sx - 0.3, sy - 0.6], [sx + 0.3, sy - 0.6], [sx - 0.3, sy + 0.6], [sx + 0.3, sy + 0.6]])
    g0 = float(site.ground(np.array([sx]), np.array([sy]))[0])
    zc = cz                                  # camera height above ground at the subject (flat-earth over the ray)
    top = 45.0
    tmax = min(top / max(zc, 1.0), 1.0)
    t = np.linspace(0, tmax, n_lv + 1)[1:]
    out = []
    for px, py in pts:
        x = px + t * (cx - px); y = py + t * (cy - py); z = 0.3 + t * (zc - 0.3)
        H = site.canopy(x, y)
        inside = (z < H) & (z > (1 - crown_frac) * H) & (H > 2.0)
        seg = math.sqrt((cx - px) ** 2 + (cy - py) ** 2 + (zc - 0.3) ** 2) * tmax / n_lv
        out.append(math.exp(-kappa * inside.sum() * seg))
    return float(np.mean(out))
