"""Calibrate above-canopy (near-nadir) person visibility through crowns: KAPPA_CROWN / crown transmittance.

  python -I optsearch/detfit/crown_calib.py fetch <outdir> [date]   # BEV ALS DSM/DTM windows over the AOS forests
  python -I optsearch/detfit/crown_calib.py floor                     # proxy zero-visibility floor (optsearch-det-venv)
  python -I optsearch/detfit/crown_calib.py fit <chm_dir> [<chm_dir2> ...]   # fit + residuals -> results/detector/crown_calib.json
  python -I optsearch/detfit/crown_calib.py summary                   # forestry cross-check + per-stand spread
Reproduce (note docs/scouting/CROWN_2026-12-06.md): fetch into bev_als_20190915 (2013 flight) and bev_als_20240915
(2023 flight), floor, then fit on both directories.

Data
- AOS forest sites F0-F11 (Schedl, Kurmi, Bimber, Nat. Mach. Intell. 2, 783 (2020), arXiv 2009.08835, Table 1: site
  coordinates, forest type, date). Per-person visible-fraction proxy from the AOS single thermal frames
  (results/detector/scores/aos_warmfrac.csv, optsearch/detfit/warmfrac.py): per site, mean over all labelled
  person-frames (each person is seen from ~all camera positions whose 31 m footprint covers it).
- Austrian open ALS: BEV "ALS DSM" and "ALS DTM" Hoehenraster 1 m, EPSG:3035, 50 km COG tiles, CC BY 4.0
  (https://data.bev.gv.at/download/ALS/{DSM,DTM}/<date>/...). Only small windows are read (HTTP range / vsicurl).

Model (optsearch/world/detect.py, geometry.py): a ray from the camera to the person is attenuated by
exp(-kappa * length inside the crown layer [(1 - crown_frac) H, H]) where H = CHM > 2 m; CHM < 2 m is a gap.
Forms compared:
  'kappa'  current form: transmittance exp(-kappa * path in crown) (deeper crowns -> darker), fit kappa
  'tau'    height-independent crown transmittance (Beer-Lambert on crown LAI: tau = exp(-G Omega LAI_c / cos th)),
           i.e. kappa_eff = -ln(tau) / (crown_frac H) along the vertical; fit tau
Both use the same oblique ray geometry as AOS (camera 32.5 m AGL, person anywhere in the 50.8 deg footprint).
Reads downloaded data only as arrays (numpy / rasterio); run with python -I.
"""
import json
import math
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
WARM_CSV = os.path.join(REPO, "results", "detector", "scores", "aos_warmfrac.csv")
OUT_JSON = os.path.join(REPO, "results", "detector", "crown_calib.json")

BEV = "https://data.bev.gv.at/download/ALS/{p}/{d}/{pre}CRS3035RES50000mN2800000E4600000.tif"

# AOS sites (NMI 2020 Table 1; DMS -> deg); centre of the 30 m x 30 m synthetic aperture (F7: 5 m circle)
def _dms(d, m, s):
    return d + m / 60 + s / 3600


AOS_SITES = {  # id: (lat, lon, forest, date)
    "F0": (_dms(48, 25, 17.32), _dms(14, 18, 10.08), "conifer", "2019-10-04"),
    "F1": (_dms(48, 19, 59.42), _dms(14, 19, 52.40), "broadleaf", "2019-10-24"),
    "F2": (_dms(48, 19, 59.56), _dms(14, 19, 52.77), "broadleaf", "2019-10-24"),
    "F3": (_dms(48, 20, 1.41), _dms(14, 19, 48.50), "mixed", "2019-10-25"),
    "F4": (_dms(48, 20, 1.56), _dms(14, 19, 48.74), "mixed", "2019-10-25"),
    "F5": (_dms(48, 19, 57.70), _dms(14, 19, 48.35), "conifer", "2019-11-08"),
    "F6": (_dms(48, 19, 57.70), _dms(14, 19, 48.35), "conifer", "2019-11-08"),
    "F7": (_dms(48, 19, 59.56), _dms(14, 19, 52.18), "broadleaf", "2019-11-20"),
    "F8": (_dms(48, 19, 59.19), _dms(14, 19, 52.11), "broadleaf", "2020-01-17"),
    "F9": (_dms(48, 19, 58.66), _dms(14, 19, 51.71), "broadleaf", "2020-01-17"),
    "F10": (_dms(48, 20, 1.75), _dms(14, 19, 48.92), "mixed", "2020-04-10"),
    "F11": (_dms(48, 19, 57.60), _dms(14, 19, 48.39), "conifer", "2020-04-10"),
}
# windows (EPSG:3035, metres): the Linz cluster (F1-F11, Sci. Robotics 2021 sites) and F0
WINDOWS = {"linz": (4641700, 2811300, 4642400, 2812500), "f0": (4639150, 2821050, 4639650, 2821550)}

ALT, FOV = 32.5, 50.82
FP_HALF = ALT * math.tan(math.radians(FOV / 2))         # 15.4 m: half footprint (512 px square)


# ---------------------------------------------------------------------------------------------------------------
def fetch(outdir, date="20190915"):
    import rasterio
    from rasterio.windows import from_bounds
    os.makedirs(outdir, exist_ok=False)
    meta = dict(date=date, windows={}, source=BEV)
    for name, (x0, y0, x1, y1) in WINDOWS.items():
        arrs = {}
        for p in ("DSM", "DTM"):
            pre = "" if date == "20190915" else f"ALS_{p}_"
            with rasterio.open("/vsicurl/" + BEV.format(p=p, d=date, pre=pre)) as r:
                w = from_bounds(x0, y0, x1, y1, r.transform)
                a = r.read(1, window=w).astype(np.float32)
                a[a == r.nodata] = np.nan
                arrs[p] = a
                tr = r.window_transform(w)
        np.save(os.path.join(outdir, f"{name}_dsm.npy"), arrs["DSM"])
        np.save(os.path.join(outdir, f"{name}_dtm.npy"), arrs["DTM"])
        meta["windows"][name] = dict(x0=tr.c, y0=tr.f, res=tr.a, shape=list(arrs["DSM"].shape))
        print(name, arrs["DSM"].shape, np.nanmean(arrs["DSM"] - arrs["DTM"]))
    with open(os.path.join(outdir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


# ---------------------------------------------------------------------------------------------------------------
FLOOR_CSV = os.path.join(REPO, "results", "detector", "scores", "aos_warmfloor.csv")


def floor(n_per_frame=4, max_frames=250, seed=0):
    """proxy value at zero visibility: the warmfrac.py statistic on person-sized boxes with no person in them
    (empty forests F8-F11 and the F0-F7 frames away from every label, >= 2 box sizes clear). Same px-bin
    normalisation by the open-field (O1-O4) median warm fraction. Needs cv2 + pandas (optsearch-det-venv)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cv2
    import pandas as pd
    import loaders as L
    rng = np.random.default_rng(seed)
    d = pd.read_csv(WARM_CSV)
    bins = np.array([0, 20, 25, 30, 35, 40, 50, 1e9])
    ref = d[d.seq.isin(["aos_O1", "aos_O2", "aos_O3", "aos_O4"])]
    med = ref.assign(pxbin=np.digitize(ref.px, bins)).groupby("pxbin").warm_frac.median()
    forest_px = d[d.seq.str.startswith("aos_F")].px.values
    rows = []
    for sid in ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11"]:
        for it in L.load_aos("img", sites=[sid], max_per_site=max_frames, seed=seed):
            img = cv2.imread(it["path"], cv2.IMREAD_GRAYSCALE).astype(np.float32)
            h, w = img.shape
            mask = np.zeros_like(img, bool)
            for g in it["gts"]:
                x1, y1, x2, y2 = g["box"]; bw, bh = x2 - x1, y2 - y1
                mask[max(int(y1 - 2 * bh), 0):int(y2 + 2 * bh), max(int(x1 - 2 * bw), 0):int(x2 + 2 * bw)] = True
            for _ in range(n_per_frame):
                px = float(rng.choice(forest_px)); ar = rng.uniform(0.5, 2.0)
                bw, bh = max(int(px * math.sqrt(ar)), 3), max(int(px / math.sqrt(ar)), 3)
                x1 = int(rng.integers(bw, w - 2 * bw)); y1 = int(rng.integers(bh, h - 2 * bh))
                x2, y2 = x1 + bw, y1 + bh
                if mask[y1:y2, x1:x2].any():
                    continue
                X1, Y1, X2, Y2 = max(x1 - bw, 0), max(y1 - bh, 0), min(x2 + bw, w), min(y2 + bh, h)
                ring = np.ones((Y2 - Y1, X2 - X1), bool); ring[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False
                ring = img[Y1:Y2, X1:X2][ring]
                thr = ring.mean() + 2 * ring.std()
                wf = float((img[y1:y2, x1:x2] > thr).mean())
                pb = int(np.digitize(math.sqrt(bw * bh), bins))
                rows.append(dict(site=sid, px=math.sqrt(bw * bh), warm_frac=wf,
                                 vis_warm=min(wf / float(med.get(pb, ref.warm_frac.median())), 1.0)))
    f = pd.DataFrame(rows)
    f.to_csv(FLOOR_CSV, index=False)
    print(f.groupby("site").vis_warm.agg(["mean", "median", "count"]).round(3).to_string())
    print("all", round(f.vis_warm.mean(), 3), "wrote", FLOOR_CSV)


# ---------------------------------------------------------------------------------------------------------------
CROWN_FRAC = 0.6
DEV = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia"]


class CHM:
    def __init__(self, d):
        self.meta = json.load(open(os.path.join(d, "meta.json")))
        self.a = {}
        for name in self.meta["windows"]:
            chm = np.load(os.path.join(d, f"{name}_dsm.npy")) - np.load(os.path.join(d, f"{name}_dtm.npy"))
            self.a[name] = np.nan_to_num(np.clip(chm, 0, 60), nan=0.0).astype(np.float32)

    def h(self, name, x, y):
        w = self.meta["windows"][name]
        a = self.a[name]
        r = np.clip((w["y0"] - y).astype(np.int64), 0, a.shape[0] - 1)
        c = np.clip((x - w["x0"]).astype(np.int64), 0, a.shape[1] - 1)
        return a[r, c]


def site_xy(sid):
    from pyproj import Transformer
    la, lo = AOS_SITES[sid][:2]
    return Transformer.from_crs(4326, 3035, always_xy=True).transform(lo, la)


def rays(chm, sid, shift=(0.0, 0.0), half=15.0, n_cam=7, n_step=80, nadir=False):
    """per-ray crown path length L (m) and normalised optical depth U = sum seg / (crown_frac H) for persons on a 1 m
    grid over the aperture (+-half m) seen from cameras ALT m above them anywhere in the 31 m footprint (oblique, as in
    the AOS frames) or straight down (nadir=True). Same crown band and 4-corner person as geometry.vis_above."""
    name = "f0" if sid == "F0" else "linz"
    x0, y0 = site_xy(sid)
    x0 += shift[0]; y0 += shift[1]
    g = np.arange(-half, half + 0.1, 1.0)
    px, py = np.meshgrid(x0 + g, y0 + g)
    px, py = px.ravel(), py.ravel()
    corners = np.array([[-0.3, -0.6], [0.3, -0.6], [-0.3, 0.6], [0.3, 0.6]])
    co = np.linspace(-FP_HALF, FP_HALF, n_cam) if not nadir else np.zeros(1)
    cx, cy = np.meshgrid(co, co)
    cx, cy = cx.ravel(), cy.ravel()
    t = (np.arange(n_step) + 0.5) / n_step
    L = np.zeros((len(px), 4, len(cx)), np.float32)
    U = np.zeros_like(L)
    for k, (ox, oy) in enumerate(corners):
        sx, sy = px + ox, py + oy                                    # (P,)
        ex, ey = sx[:, None] + cx[None], sy[:, None] + cy[None]       # camera xy (P, C)
        seg = np.sqrt(cx ** 2 + cy ** 2 + (ALT - 0.3) ** 2) / n_step  # (C,)
        for tt in t:
            x = sx[:, None] + tt * (ex - sx[:, None]); y = sy[:, None] + tt * (ey - sy[:, None])
            z = 0.3 + tt * (ALT - 0.3)
            H = chm.h(name, x, y)
            ins = (z < H) & (z > (1 - CROWN_FRAC) * H) & (H > 2.0)
            L[:, k] += ins * seg[None]
            U[:, k] += np.where(ins, seg[None] / np.maximum(CROWN_FRAC * H, 1e-3), 0.0)
    return L.reshape(len(px), -1), U.reshape(len(px), -1)


def vis_kappa(L, kappa):
    return float(np.exp(-kappa * L).mean())


def vis_tau(U, tau):
    return float(np.exp(np.log(tau) * U).mean())


def solve(f, target, lo, hi, increasing):
    """bisection for f(p) = target on [lo, hi]."""
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if (f(mid) < target) == increasing:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def targets():
    """per-site AOS proxy: raw mean, floor-corrected mean (v = (p - f) / (1 - f)), frame-bootstrap SE."""
    import csv
    vals, fl = {}, {}
    opn = []
    for r in csv.DictReader(open(WARM_CSV)):
        if r["seq"].startswith("aos_F"):
            vals.setdefault(r["seq"][4:], []).append(float(r["vis_warm"]))
        elif r["seq"] in ("aos_O1", "aos_O2", "aos_O3", "aos_O4"):
            opn.append(float(r["vis_warm"]))
    p_open = float(np.mean(opn))           # proxy of an unoccluded person (~0.92: the proxy is median-normalised)
    for r in csv.DictReader(open(FLOOR_CSV)):
        fl.setdefault(r["site"], []).append(float(r["vis_warm"]))
    out = {}
    rng = np.random.default_rng(0)
    for sid, v in vals.items():
        v = np.array(v); f = float(np.mean(fl[sid]))
        bs = [rng.choice(v, len(v)).mean() for _ in range(200)]
        out[sid] = dict(n=len(v), raw=float(v.mean()), median=float(np.median(v)), floor=f,
                        corr=float((v.mean() - f) / (1 - f)), se=float(np.std(bs)), p_open=p_open,
                        corr_open=float(min((v.mean() - f) / (p_open - f), 1.0)),
                        p_zero=float((v < 0.05).mean()), p_full=float((v > 0.95).mean()))
    return out


def fit(chm_dirs):
    T = targets()
    sites = [s for s in ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7"] if s in T]
    res = dict(targets=T, crown_frac=CROWN_FRAC, alt=ALT, chm={}, per_site={}, pooled={})
    for d in chm_dirs:
        tag = os.path.basename(os.path.normpath(d))
        chm = CHM(d)
        per = {}
        for sid in sites:
            half = 5.0 if sid == "F7" else 15.0
            L, U = rays(chm, sid, half=half)
            Ln, Un = rays(chm, sid, half=half, nadir=True)
            name = "f0" if sid == "F0" else "linz"
            x0, y0 = site_xy(sid)
            g = np.arange(-half, half + 0.1, 1.0)
            hh = chm.h(name, (x0 + g[None, :]).repeat(len(g), 0), (y0 - g[:, None]).repeat(len(g), 1))
            tg = T[sid]
            e = dict(h_mean=float(hh.mean()), h_p90=float(np.percentile(hh, 90)), gap2=float((hh < 2).mean()),
                     cover5=float((hh > 5).mean()), L_mean=float(L.mean()), L_nadir=float(Ln.mean()),
                     U_mean=float(U.mean()), vis_k025=vis_kappa(L, 0.25), vis_k025_nadir=vis_kappa(Ln, 0.25))
            for key in ("raw", "corr", "corr_open"):
                e[f"kappa_{key}"] = solve(lambda k: vis_kappa(L, k), tg[key], 0.0, 2.0, increasing=False)
                e[f"kappa_{key}_nadir"] = solve(lambda k: vis_kappa(Ln, k), tg[key], 0.0, 2.0, increasing=False)
                e[f"tau_{key}"] = solve(lambda t: vis_tau(U, t), tg[key], 1e-4, 1.0, increasing=True)
            # target +-1 SE and coordinate jitter (+-10 m)
            e["kappa_corr_se"] = [solve(lambda k: vis_kappa(L, k), tg["corr"] + s * tg["se"], 0.0, 2.0, False)
                                  for s in (+1, -1)]
            jit = []
            for sh in [(10, 0), (-10, 0), (0, 10), (0, -10)]:
                Lj, _ = rays(chm, sid, shift=sh, half=half, n_cam=5, n_step=60)
                jit.append(solve(lambda k: vis_kappa(Lj, k), tg["corr"], 0.0, 2.0, False))
            e["kappa_corr_jitter10m"] = [float(min(jit)), float(max(jit))]
            e["_L"] = L; e["_U"] = U
            per[sid] = e
            print(tag, sid, AOS_SITES[sid][2], {k: round(v, 3) for k, v in e.items() if not k.startswith("_") and
                                                 isinstance(v, float)})
        # pooled fits by forest type and all: least squares on site means (equal site weight)
        groups = dict(all=sites, conifer=[s for s in sites if AOS_SITES[s][2] == "conifer"],
                      broadleaf_oct=["F1", "F2"], broadleaf_nov=["F7"], mixed=["F3", "F4"],
                      leafon_like=["F0", "F5", "F6", "F1", "F2", "F3", "F4"])
        pooled = {}
        rng = np.random.default_rng(1)
        for gname, gs in groups.items():
            gs = [s for s in gs if s in per]
            if not gs:
                continue
            out = {}
            for form, key, grid, tkey in (("kappa", "_L", np.linspace(0.0, 0.6, 601), "corr"),
                                          ("tau", "_U", np.linspace(0.01, 0.99, 491), "corr"),
                                          ("kappa_open", "_L", np.linspace(0.0, 0.6, 601), "corr_open")):
                curves = {s: np.array([vis_kappa(per[s][key], p) if key == "_L" else vis_tau(per[s][key], p)
                                       for p in grid]) for s in gs}

                def best(ss):
                    sse = sum((curves[s] - T[s][tkey]) ** 2 for s in ss)
                    return float(grid[int(np.argmin(sse))]), float(np.sqrt(np.min(sse) / len(ss)))
                p, rmse = best(gs)
                boots = [best(list(rng.choice(gs, len(gs)))) [0] for _ in range(300)] if len(gs) > 1 else [p]
                resid = {s: float(np.interp(p, grid, curves[s]) - T[s][tkey]) for s in gs}
                out[form] = dict(value=p, ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                 rmse=rmse, resid=resid)
            pooled[gname] = out
            print(tag, gname, {f: (round(o["value"], 3), [round(c, 3) for c in o["ci95"]], round(o["rmse"], 3))
                               for f, o in out.items()})
        for e in per.values():
            e.pop("_L"); e.pop("_U")
        res["per_site"][tag] = per
        res["pooled"][tag] = pooled
    res["dev_forests"] = dev_check(res)
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", OUT_JSON)


def dev_check(res):
    """median vis_above_cell over forest cells (cover > 0.7) of the US dev sites (Meta CHM cells) for kappa values."""
    root = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/uc")
    out = {}
    for sid in DEV:
        f = os.path.join(root, sid, "cells.npz")
        if not os.path.exists(f):
            continue
        c = np.load(f)
        m = c["cover"] > 0.7
        if not m.any():
            continue
        gap, h = c["gap"][m], c["h_mean"][m]
        row = dict(gap_p50=float(np.median(gap)), h_mean_p50=float(np.median(h)))
        for k in (0.25, 0.12, 0.10, 0.08, 0.06, 0.04):
            row[f"vis_k{k}"] = float(np.median(gap + (1 - gap) * np.exp(-k * CROWN_FRAC * h)))
        for tau in (0.15, 0.3, 0.45):
            row[f"vis_tau{tau}"] = float(np.median(gap + (1 - gap) * tau))
        out[sid] = row
        print(sid, {k: round(v, 3) for k, v in row.items()})
    return out


# forestry nadir gap fraction P(0) = exp(-G Omega PAI) (Nilson 1971; Breda 2003 eq. p. 2406), G = 0.5 (spherical)
# Omega = Omega_E / gamma_E: Breda 2003 Tables 5-6 (Omega_E 0.70-0.82 conifer, 0.72-0.95 broadleaf; gamma_E 1.2-1.8
# conifer, 0.9-1.0 broadleaf); Chen et al. 2012 GBC: Omega 0.5-0.7 conifer, 0.7-0.9 broadleaf.
# PAI: Asner et al. 2003 (global mean LAI 4.5 +- 2.5; temperate evergreen forests 5.1-6.7); leaf-off WAI 0.43-2.45
# (oak stands, Breda 2003 p. 2412).
FORESTRY = dict(conifer_leafon=dict(omega=(0.5, 0.7), pai=(5.1, 6.7)),
                broadleaf_leafon=dict(omega=(0.7, 0.9), pai=(4.0, 6.0)),
                broadleaf_leafoff=dict(omega=(0.8, 1.0), pai=(0.43, 2.45)))


def forestry(h_ref=20.0):
    out = {}
    for k, v in FORESTRY.items():
        lo = math.exp(-0.5 * v["omega"][1] * v["pai"][1]); hi = math.exp(-0.5 * v["omega"][0] * v["pai"][0])
        mid = math.exp(-0.5 * np.mean(v["omega"]) * np.mean(v["pai"]))
        kap = lambda T: -math.log(T) / (CROWN_FRAC * h_ref)
        out[k] = dict(T_nadir=[lo, mid, hi], kappa_h20=[kap(hi), kap(mid), kap(lo)])
    return out


def summary():
    j = json.load(open(OUT_JSON))
    out = dict(forestry=forestry(), site_spread={})
    for tag, per in j["per_site"].items():
        k = np.array([per[s]["kappa_corr"] for s in ("F0", "F1", "F2", "F3", "F4", "F5", "F6") if s in per])
        out["site_spread"][tag] = dict(geo_mean=float(np.exp(np.log(k).mean())), sd_ln=float(np.log(k).std(ddof=1)),
                                       range95=[float(np.exp(np.log(k).mean() - 1.96 * np.log(k).std(ddof=1))),
                                                float(np.exp(np.log(k).mean() + 1.96 * np.log(k).std(ddof=1)))])
    j["summary"] = out
    with open(OUT_JSON, "w") as f:
        json.dump(j, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] in ("fit", "summary"):
    fit(sys.argv[2:]) if sys.argv[1] == "fit" else None
    summary()
    sys.exit(0)

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] in ("fetch", "floor"):
    if sys.argv[1] == "fetch":
        fetch(sys.argv[2], *(sys.argv[3:4] or []))
    else:
        floor()
    sys.exit(0)
