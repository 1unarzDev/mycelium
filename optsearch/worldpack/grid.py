"""Local metric grids (UTM, north-up) centred on the IPP.  Row 0 is the northern edge.  The IPP sits at the centre of
cell (n//2, n//2), so the tile spans [ipp - (n/2) res - res/2, ipp + (n/2) res - res/2] on each axis."""
from dataclasses import dataclass

import numpy as np
from pyproj import CRS, Transformer
from rasterio.transform import from_origin


def utm_epsg(lat, lon):
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


@dataclass(frozen=True)
class Grid:
    epsg: int
    x0: float      # west edge (m)
    y0: float      # north edge (m)
    res: float
    n: int

    @property
    def transform(self):
        return from_origin(self.x0, self.y0, self.res, self.res)

    @property
    def crs(self):
        return CRS.from_epsg(self.epsg)

    def centres(self):
        """(X, Y) arrays of cell-centre coordinates, shape (n, n)."""
        c = (np.arange(self.n) + 0.5) * self.res
        return np.meshgrid(self.x0 + c, self.y0 - c)

    def bounds(self):
        return self.x0, self.y0 - self.n * self.res, self.x0 + self.n * self.res, self.y0

    def lonlat_bbox(self, margin_m=1000.0):
        w, s, e, n = self.bounds()
        t = Transformer.from_crs(self.epsg, 4326, always_xy=True)
        xs = np.r_[np.linspace(w - margin_m, e + margin_m, 21), np.full(21, e + margin_m),
                   np.linspace(w - margin_m, e + margin_m, 21), np.full(21, w - margin_m)]
        ys = np.r_[np.full(21, s - margin_m), np.linspace(s - margin_m, n + margin_m, 21),
                   np.full(21, n + margin_m), np.linspace(s - margin_m, n + margin_m, 21)]
        lo, la = t.transform(xs, ys)
        return float(np.min(lo)), float(np.min(la)), float(np.max(lo)), float(np.max(la))


def grid_for(lat, lon, half_m, res):
    epsg = utm_epsg(lat, lon)
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    n = int(round(2 * half_m / res))
    return Grid(epsg, x - (n // 2) * res - res / 2, y + (n // 2) * res + res / 2, res, n), (x, y)
