"""Iridium SBD availability proxy (plan 2.6): visible share of the sky above the 8.2 deg Iridium mask from a drone at
a block centre and band height, from the terrain horizon in 16 azimuths (WorldPack 100 m DEM, out to 10 km).
p_sky = sbd_base * share. The mapping share -> session success is an ASSUMPTION (B9) until vendor data are found."""
import math
import numpy as np


def sky_share(dem_fun, x_km, y_km, z_amsl, p1, n_az=16, r_max_km=10.0, n_r=48):
    """x_km, y_km, z_amsl (P,) -> share in [0, 1] of the solid angle above the mask that is not hidden by terrain."""
    az = np.arange(n_az) * 2 * math.pi / n_az
    r = np.geomspace(0.1, r_max_km, n_r)
    X = x_km[:, None, None] + r[None, None, :] * np.cos(az)[None, :, None]
    Y = y_km[:, None, None] + r[None, None, :] * np.sin(az)[None, :, None]
    zt = dem_fun(X, Y)
    ang = np.arctan2(zt - z_amsl[:, None, None], r[None, None, :] * 1000.0).max(-1)       # (P, n_az)
    m = math.radians(p1.iridium_mask_deg)
    lo = np.maximum(ang, m)
    return ((1 - np.sin(lo)) / (1 - math.sin(m))).mean(-1)
