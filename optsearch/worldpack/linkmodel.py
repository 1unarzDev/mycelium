"""Terrain-aware 2.4 GHz link model (vectorised numpy).

PL = FSPL(d3D) + Deygout multi-knife-edge diffraction (<= 3 edges, ITU-R P.526 J(nu)) over the DEM + canopy surface
     + Weissberger foliage loss for each endpoint that sits below the local canopy;
P(up) = Phi((MAPL - PL) / sigma), log-normal shadowing sigma (default 3 dB), MAPL default 115 dB.

Surface = DEM + canopy_h (canopy_h = 20 m where tree_frac > 0.5, else 0) + earth bulge d1 d2 / (2 k R), k = 4/3.
For an endpoint below canopy, the canopy within its foliage-path horizontal extent is not counted as a diffraction
obstacle (the Weissberger term already charges it).  DEM plateaus make naive Deygout stack edges on one hill
(each sample of a flat top becomes a sub-edge), so secondary edges within `merge_m` (300 m) of the principal edge are
treated as the same obstacle (approximation; reported in bench.md).  Samples are interior profile points at spacing <= `step`.
"""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import ndtr

C = 299792458.0
RE_EFF = 6371000.0 * 4.0 / 3.0


def fspl_db(d_m, f_ghz=2.4):
    return 20 * np.log10(np.maximum(d_m, 1.0) / 1000.0) + 20 * np.log10(f_ghz * 1000.0) + 32.45


def j_nu(nu):
    """ITU-R P.526 single knife-edge loss J(nu) (dB), 0 for nu <= -0.78."""
    v = nu - 0.1
    return np.where(nu > -0.78, 6.9 + 20 * np.log10(np.sqrt(v * v + 1) + v), 0.0)


def weissberger_db(depth_m, f_ghz=2.4):
    d = np.clip(depth_m, 0.0, 400.0)
    return np.where(d > 14, 1.33 * f_ghz ** 0.284 * d ** 0.588, 0.45 * f_ghz ** 0.284 * d)


class LinkModel:
    def __init__(self, dem, canopy_h, x0, y0, res, f_ghz=2.4, mapl_db=115.0, sigma_db=3.0, step=None,
                 merge_m=300.0):
        self.dem = np.asarray(dem, np.float64)
        self.can = np.asarray(canopy_h, np.float64)
        self.x0, self.y0, self.res = x0, y0, res
        self.f, self.mapl, self.sigma = f_ghz, mapl_db, sigma_db
        self.lam = C / (f_ghz * 1e9)
        self.step = step or res
        self.merge_m = merge_m   # secondary Deygout edges closer than this to the principal edge are ignored

    def _rc(self, x, y):
        return (self.y0 - y) / self.res - 0.5, (x - self.x0) / self.res - 0.5

    def sample(self, arr, x, y):
        r, c = self._rc(x, y)
        return map_coordinates(arr, [r.ravel(), c.ravel()], order=1, mode="nearest").reshape(np.shape(x))

    def endpoint(self, xy, agl):
        xy = np.atleast_2d(np.asarray(xy, float))
        g = self.sample(self.dem, xy[:, 0], xy[:, 1])
        ch = self.sample(self.can, xy[:, 0], xy[:, 1])
        return g + agl, np.maximum(ch - agl, 0.0)          # absolute antenna height, height of canopy above it

    def path_loss(self, a_xy, a_agl, b_xy, b_agl, chunk_elems=3_000_000, return_parts=False, b_canopy=None,
                  b_clear_m=0.0):
        """b_canopy: optional override of the canopy height at the b end (e.g. base canopy from a finer raster).
        b_clear_m: canopy within this horizontal distance of the b end is not an obstacle (b sits in a clearing)."""
        a_xy = np.atleast_2d(np.asarray(a_xy, float)); b_xy = np.atleast_2d(np.asarray(b_xy, float))
        n = max(len(a_xy), len(b_xy))
        a_xy = np.broadcast_to(a_xy, (n, 2)); b_xy = np.broadcast_to(b_xy, (n, 2))
        a_agl = np.broadcast_to(np.asarray(a_agl, float), (n,)); b_agl = np.broadcast_to(np.asarray(b_agl, float), (n,))
        za, ca = self.endpoint(a_xy, a_agl)
        zb, cb = self.endpoint(b_xy, b_agl)
        if b_canopy is not None:
            cb = np.maximum(np.broadcast_to(np.asarray(b_canopy, float), (n,)) - b_agl, 0.0)
        D = np.hypot(*(b_xy - a_xy).T)
        d3 = np.hypot(D, zb - za)
        sin_el = np.abs(zb - za) / np.maximum(d3, 1.0)
        # foliage depth through canopy at a below-canopy end (slant path inside the canopy layer), Weissberger <= 400 m
        dep_a = np.where(ca > 0, np.minimum(ca / np.maximum(sin_el, 1e-3), 400.0), 0.0)
        dep_b = np.where(cb > 0, np.minimum(cb / np.maximum(sin_el, 1e-3), 400.0), 0.0)
        hx_a = dep_a * np.sqrt(1 - sin_el ** 2)              # horizontal extent of that foliage path
        hx_b = dep_b * np.sqrt(1 - sin_el ** 2)
        hx_b = np.maximum(hx_b, b_clear_m)
        diff = np.zeros(n)
        K = np.maximum(np.ceil(D / self.step).astype(int) - 1, 0)
        order = np.argsort(K)
        i = 0
        while i < n:                                          # chunks of similar profile length
            kmax = max(int(K[order[min(n - 1, i + 1)]]), 1)
            m = max(1, chunk_elems // kmax)
            # K is sorted ascending: size the chunk by its *longest* profile so m * kmax <= chunk_elems (memory only;
            # rows are independent, so results are unchanged; 2026-12-02, the old sizing padded ~40M-element chunks)
            m = max(1, min(m, chunk_elems // max(int(K[order[min(n - 1, i + m - 1)]]), 1)))
            idx = order[i:i + m]
            kmax = max(int(K[idx].max()), 1)
            diff[idx] = self._deygout(a_xy[idx], b_xy[idx], za[idx], zb[idx], D[idx], K[idx], kmax,
                                      hx_a[idx], hx_b[idx])
            i += m
        fol = weissberger_db(dep_a, self.f) + weissberger_db(dep_b, self.f)
        pl = fspl_db(d3, self.f) + diff + fol
        if return_parts:
            return pl, dict(fspl=fspl_db(d3, self.f), diff=diff, foliage=fol, d=d3)
        return pl

    def _deygout(self, a, b, za, zb, D, K, kmax, hxa, hxb):
        k = np.arange(1, kmax + 1)[None, :]
        valid = k <= K[:, None]
        t = k / (K[:, None] + 1.0)                            # interior fractions
        x = a[:, 0:1] + t * (b[:, 0:1] - a[:, 0:1])
        y = a[:, 1:2] + t * (b[:, 1:2] - a[:, 1:2])
        d1 = t * D[:, None]
        d2 = D[:, None] - d1
        can = self.sample(self.can, x, y)
        can = np.where((d1 < hxa[:, None]) | (d2 < hxb[:, None]), 0.0, can)
        obs = self.sample(self.dem, x, y) + can + d1 * d2 / (2 * RE_EFF)
        obs = np.where(valid, obs, -1e9)
        lam = self.lam

        def max_nu(z1, z2, s1, s2, mask):
            # nu at each sample for the sub-path from (s1, z1) to (s2, z2) (distances along the main path)
            L = np.maximum(s2 - s1, 1e-6)
            e1 = d1 - s1; e2 = s2 - d1
            ok = mask & (e1 > 0) & (e2 > 0)
            h = obs - (z1 + (z2 - z1) * (e1 / L))
            nu = h * np.sqrt(2 * L / (lam * np.maximum(e1, 1e-6) * np.maximum(e2, 1e-6)))
            nu = np.where(ok, nu, -np.inf)
            j = np.argmax(nu, axis=1)
            return j, nu[np.arange(len(j)), j]

        zeros = np.zeros(len(D))
        j0, nu0 = max_nu(za[:, None], zb[:, None], zeros[:, None], D[:, None], valid)
        loss = np.where(np.isfinite(nu0), j_nu(np.where(np.isfinite(nu0), nu0, -9)), 0.0)
        hit = np.isfinite(nu0) & (nu0 > -0.78)
        if hit.any():
            r = np.arange(len(D))
            s0 = d1[r, j0][:, None]; z0 = obs[r, j0][:, None]
            sub = valid & (np.abs(d1 - s0) >= self.merge_m)   # samples near the principal edge = same obstacle
            _, nu1 = max_nu(za[:, None], z0, zeros[:, None], s0, sub)
            _, nu2 = max_nu(z0, zb[:, None], s0, D[:, None], sub)
            for nu in (nu1, nu2):
                ok = hit & np.isfinite(nu)
                loss = loss + np.where(ok, j_nu(np.where(ok, nu, -9)), 0.0)
        return loss

    def p_up(self, pl):
        return ndtr((self.mapl - pl) / self.sigma)


def flat_los_range_km(mapl_db=115.0, f_ghz=2.4):
    """Free-space distance where PL = MAPL (P(up) = 0.5)."""
    return 10 ** ((mapl_db - 20 * np.log10(f_ghz * 1000.0) - 32.45) / 20.0)
