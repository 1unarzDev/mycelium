"""F1 link physics (plan 2.2): FSPL + ITU-R P.526-15 Bullington diffraction over DTM + canopy obstacles (earth
curvature k = 4/3) + endpoint foliage (P.833 terminal-in-woodland 'low'/'nom', or Weissberger 'W', the F0 model).

Delta-Bullington: L = L_b(actual profile) + max(L_sph - L_b(smooth), 0). For every F1 geometry (paths <= 15 km,
terminals >= 3 m AGL at 2.4 / 0.915 GHz) the smooth-earth path is line of sight with full first-Fresnel clearance
except at the very ends, so the correction term is set to 0; `smooth_earth_los` asserts the LOS part (unit test).

Exclusion rule (no double count): canopy within `excl_m` of an endpoint is removed from the diffraction profile; the
foliage term charges it instead. Units: distances in m unless the name says _km; heights amsl in m.
"""
import math
import numpy as np
from scipy.special import ndtr
from optsearch.worldpack.linkmodel import fspl_db, weissberger_db

RE_M = 6371000.0


def j_nu(nu):
    v = nu - 0.1
    return np.where(nu > -0.78, 6.9 + 20 * np.log10(np.sqrt(v * v + 1) + v), 0.0)


def bullington_db(h, di_km, d_km, hts, hrs, lam_m, k=4.0 / 3.0):
    """P.526-15 Bullington loss for a batch of profiles.
    h (P, K) interior surface heights amsl; di_km (P, K) distances of the samples from the transmitter; d_km (P,);
    hts, hrs (P,) terminal heights amsl. Returns (P,) dB (>= 0)."""
    Ce = 1.0 / (k * RE_M / 1000.0)                                  # 1/km
    d = d_km[:, None]
    hb = h + 500.0 * Ce * di_km * (d - di_km)                      # earth bulge added (m)
    di = np.maximum(di_km, 1e-6)
    dd = np.maximum(d - di_km, 1e-6)
    stim = np.max((hb - hts[:, None]) / di, axis=1)
    str_ = (hrs - hts) / d_km
    los = stim < str_
    numax = np.max((hb - (hts[:, None] * dd + hrs[:, None] * di) / d) * np.sqrt(0.002 * d / (lam_m * di * dd)), axis=1)
    srim = np.max((hb - hrs[:, None]) / dd, axis=1)
    db = (hrs - hts + srim * d_km) / np.maximum(stim + srim, 1e-9)
    db = np.clip(db, 1e-6, d_km - 1e-6)
    nub = (hts + stim * db - (hts * (d_km - db) + hrs * db) / d_km) * np.sqrt(0.002 * d_km / (lam_m * db * (d_km - db)))
    luc = j_nu(np.where(los, numax, nub))
    return luc + (1 - np.exp(-luc / 6.0)) * (10 + 0.02 * d_km)


def smooth_earth_los(d_km, hts_agl, hrs_agl, k=4.0 / 3.0):
    """Geometric LOS over a smooth earth (radio horizon sum)."""
    re = k * RE_M
    return d_km * 1000.0 <= np.sqrt(2 * re * np.maximum(hts_agl, 0)) + np.sqrt(2 * re * np.maximum(hrs_agl, 0))


def p833_db(depth_m, am_db, gamma_db_m):
    """ITU-R P.833 terminal within woodland: A = A_m (1 - exp(-d gamma / A_m))."""
    return am_db * (1 - np.exp(-np.maximum(depth_m, 0.0) * gamma_db_m / am_db))


def foliage_db(depth_m, level, f_ghz, p1):
    if level == "W":
        return np.where(np.asarray(depth_m) > 0, weissberger_db(np.minimum(depth_m, p1.weiss_cap_m), f_ghz), 0.0)
    return p833_db(depth_m, p1.am_db(level, f_ghz), p1.gamma(f_ghz))


def foliage_depth_m(d_edge_m, h_canopy_m, h_ant_m, theta_rad):
    """Slant path length inside the stand: the ray leaves either through the stand edge (horizontal distance d_edge)
    or through the canopy top (height h_canopy - h_ant), whichever comes first. 0 if the antenna is above canopy."""
    s, c = np.sin(np.maximum(theta_rad, 1e-4)), np.cos(theta_rad)
    top = np.maximum(h_canopy_m - h_ant_m, 0.0) / s
    return np.where((h_canopy_m > h_ant_m) & (d_edge_m > 0), np.minimum(d_edge_m / np.maximum(c, 1e-4), top), 0.0)


def p_up(pl_db, mapl_db, sigma_db):
    return ndtr((mapl_db - pl_db) / sigma_db)


class Surface:
    """DTM (bilinear) + canopy obstacle height (nearest) on north-up grids with top-left origins (UTM metres)."""

    def __init__(self, dtm, dtm_info, can, can_info):
        self.dtm, self.di = np.asarray(dtm, np.float32), dtm_info
        self.can, self.ci = np.asarray(can, np.float32), can_info

    @staticmethod
    def _bil(a, info, x, y):
        r = (info["y0"] - y) / info["res"] - 0.5
        c = (x - info["x0"]) / info["res"] - 0.5
        n0, n1 = a.shape
        r = np.clip(r, 0, n0 - 1.001)
        c = np.clip(c, 0, n1 - 1.001)
        r0, c0 = np.floor(r).astype(np.int32), np.floor(c).astype(np.int32)
        fr, fc = r - r0, c - c0
        return ((1 - fr) * (1 - fc) * a[r0, c0] + (1 - fr) * fc * a[r0, c0 + 1] + fr * (1 - fc) * a[r0 + 1, c0]
                + fr * fc * a[r0 + 1, c0 + 1])

    def ground(self, x, y):
        return self._bil(self.dtm, self.di, x, y)

    def canopy(self, x, y):
        info = self.ci
        r = np.clip(((info["y0"] - y) / info["res"]).astype(np.int32), 0, self.can.shape[0] - 1)
        c = np.clip(((x - info["x0"]) / info["res"]).astype(np.int32), 0, self.can.shape[1] - 1)
        return self.can[r, c]


def path_losses(surf, ax, ay, a_agl, bx, by, b_agl, f_list, step_m=50.0, excl_a=None, excl_b=None,
                max_elems=4_000_000):
    """FSPL + Bullington for P paths (all arrays (P,)); returns dict f_ghz -> (P,) dB, plus 'theta_a' (elevation angle
    at endpoint a towards b, rad) and 'd_m'. Canopy within excl_a / excl_b metres of an endpoint is not an obstacle."""
    P = len(ax)
    excl_a = np.zeros(P) if excl_a is None else np.broadcast_to(np.asarray(excl_a, float), (P,))
    excl_b = np.zeros(P) if excl_b is None else np.broadcast_to(np.asarray(excl_b, float), (P,))
    za = surf.ground(ax, ay) + a_agl
    zb = surf.ground(bx, by) + b_agl
    d = np.hypot(bx - ax, by - ay)
    out = {f: np.zeros(P) for f in f_list}
    K = np.maximum(np.ceil(d / step_m).astype(np.int64) - 1, 1)
    order = np.argsort(K, kind="stable")
    i = 0
    while i < P:
        kk = K[order[i]]
        n = max(1, min(P - i, max_elems // max(int(K[order[min(P - 1, i + max_elems // kk)]]), 1)))
        idx = order[i:i + n]
        km = int(K[idx].max())
        t = (np.arange(1, km + 1)[None, :] / (K[idx][:, None] + 1.0))
        valid = np.arange(1, km + 1)[None, :] <= K[idx][:, None]
        t = np.where(valid, t, 0.5)
        x = ax[idx, None] + t * (bx - ax)[idx, None]
        y = ay[idx, None] + t * (by - ay)[idx, None]
        dist_a = t * d[idx, None]
        cz = surf.canopy(x, y)
        cz = np.where((dist_a < excl_a[idx, None]) | (d[idx, None] - dist_a < excl_b[idx, None]), 0.0, cz)
        h = surf.ground(x, y) + cz
        h = np.where(valid, h, -1e4)                                 # padding never limits
        di_km = np.where(valid, dist_a / 1000.0, 0.5 * d[idx, None] / 1000.0)
        for f in f_list:
            lam = 299792458.0 / (f * 1e9)
            lb = bullington_db(h, di_km, np.maximum(d[idx], 1.0) / 1000.0, za[idx], zb[idx], lam)
            out[f][idx] = fspl_db(np.hypot(d[idx], zb[idx] - za[idx]), f) + lb
        i += n
    out["theta_a"] = np.arctan2(zb - za, np.maximum(d, 1.0))
    out["d_m"] = d
    return out
