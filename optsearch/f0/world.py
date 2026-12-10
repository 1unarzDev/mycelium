"""WorldPack -> F0 static arrays for one (site, area, motion) scenario.

Regions are the packs' 1 km outer regions (40 x 40 over the 40 km tile, row-major from NW; centres reg_cx/reg_cy in
metres from the IPP = staging base). The *search area* is the set of regions whose centre lies within the ISRID
radius holding 50/75/95 % of mass (site table rings); everything else (rest of tile + out-of-tile mass) is the single
"outside" cell of every belief. Drones only fly inside the area (plus the base).
"""
import json, hashlib, os
from dataclasses import dataclass
import numpy as np
from .params import F0Params, MotionParams, MOTION
from . import motion as motion_mod

WP_DIR = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/worldpacks")
SITES = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic",
         "E5a_newriver", "E5b_columbia", "E6a_superstition", "E6b_joshuatree"]
AREA_Q = {50: 1, 75: 2, 95: 3}       # index into ISRID rings (25/50/75/95 %)
BUCKETS = (48, 176, 1280)
NG = 40


def manifest_hash():
    b = open(os.path.join(WP_DIR, "manifest.json"), "rb").read()
    return hashlib.sha256(b).hexdigest()


def _load(site):
    z = np.load(os.path.join(WP_DIR, site + ".npz"))
    return {k: z[k] for k in z.files}


def grid_kernel_propagate(p, q):
    """One step of the 4-neighbour kernel on a (NG*NG,) grid; mass leaving the tile is returned separately."""
    g = p.reshape(NG, NG)
    out = np.zeros_like(g)
    stay = 1 - 4 * q
    out += stay * g
    out[1:, :] += q * g[:-1, :]
    out[:-1, :] += q * g[1:, :]
    out[:, 1:] += q * g[:, :-1]
    out[:, :-1] += q * g[:, 1:]
    lost = q * (g[0, :].sum() + g[-1, :].sum() + g[:, 0].sum() + g[:, -1].sum())
    return out.reshape(-1), lost


@dataclass
class World:
    site: str
    cls: str
    area_pct: int
    mobile: bool
    motion: str
    mp: MotionParams
    R: int                      # real number of area regions
    Rp: int                     # padded
    area_grid: np.ndarray       # (R,) grid index of each area region
    reg_xy: np.ndarray          # (Rp, 2) km
    valid: np.ndarray           # (Rp,) bool
    grid_to_area: np.ndarray    # (1600,) nearest area index (for link lookup of any position)
    base_area: int
    rate: np.ndarray            # (2, Rp) detection effort per min (km^2/min * vis / area) at alt 60/120
    p_rr: np.ndarray            # (2, Rp, Rp) link P(up) drone-drone at alt 60/120
    p_rb: np.ndarray            # (2, Rp) drone-base
    p_sky: np.ndarray           # (Rp,) SBD success per step
    P_tab: np.ndarray           # (H+1, Rp+1) public prior propagated by the region kernel; last = outside
    decay: np.ndarray           # (H+1,) multiplicative per-step decay of effort (mobile)
    q_t: np.ndarray             # (H+1,)
    G: np.ndarray               # (2, n_r, n_fb, H+1)
    prior0_grid: np.ndarray     # (1600,) true initial prior over the tile (sums to 1 - out_of_tile)
    out_tile: float
    tree: np.ndarray            # (Rp,)
    area_mass: float            # prior mass inside the area at t=0
    base_xy: np.ndarray = None
    vis: np.ndarray = None
    in_p_rr: np.ndarray = None
    in_p_rb: np.ndarray = None
    rf: tuple = (False, False, False)
    base: str = "clearing"
    gx0: float = -20050.0
    gy0: float = 20050.0


def build_world(site, area_pct, motion="static", p: F0Params = F0Params(), link_penalty_db=0.0, base="clearing",
                rf=(False, False, False), cache={}):
    """link_penalty_db > 0: sensitivity (post-hoc) -- add this many dB to every obstructed path (excess loss over
    free space > 3 dB) and recompute P(up) = Phi((MAPL - PL)/sigma); SIM-3 found our model 29-46 dB optimistic vs ITM
    on obstructed paths."""
    # F0-0.2: base in {"clearing" (F0-0.1: IPP, antenna 3 m AGL in a 100 m clearing), "canopy" (IPP, mapped canopy
    # at the antenna: the packs' *_canopybase tables), "remote" (road-access ICP: lowest-elevation road cell 3-6 km
    # from the IPP, in a clearing), "forward" (high ground: highest cell within 1.5-3.5 km of the IPP that lies
    # within 300 m of a trail/road, in a clearing)}. rf = realism flags (refix_canopy, imagery_dispatch, sublink).
    key = (site, area_pct, motion, p, link_penalty_db, base, tuple(rf))
    if key in cache:
        return cache[key]
    mp = MOTION[motion]
    mobile = mp.mobile
    z = _load(site)
    meta = json.loads(str(z["meta_json"]))
    rings = meta["prior"]["rings_km"]
    rad = rings[AREA_Q[area_pct]]
    cx, cy = z["reg_cx"] / 1000.0, z["reg_cy"] / 1000.0
    d = np.hypot(cx, cy)
    in_area = d <= rad
    base_g = int(np.argmin(np.hypot(cx, cy)))
    in_area[base_g] = True
    area_grid = np.nonzero(in_area)[0]
    R = len(area_grid)
    Rp = next(b for b in BUCKETS if b >= R)
    reg_xy = np.zeros((Rp, 2), np.float32)
    reg_xy[:R, 0], reg_xy[:R, 1] = cx[area_grid], cy[area_grid]
    reg_xy[R:] = 1e3                                   # padding far away (never chosen: invalid)
    valid = np.zeros(Rp, bool); valid[:R] = True
    # nearest area region for every grid cell
    dd = (cx[:, None] - cx[area_grid][None]) ** 2 + (cy[:, None] - cy[area_grid][None]) ** 2
    g2a = np.argmin(dd, axis=1).astype(np.int32)
    tree = np.zeros(Rp, np.float32); tree[:R] = z["reg_tree_frac"][area_grid]
    vis60 = 1 - p.canopy_occl * tree
    vis120 = vis60 ** p.vis120_exp
    A = np.ones(Rp, np.float32); A[:R] = z["reg_area_m2"][area_grid] / 1e6
    rate = np.zeros((2, Rp), np.float32)
    rate[0] = p.sweep60 * vis60 / A
    rate[1] = p.sweep120 * vis120 / A
    rate[:, R:] = 0
    p_rr = np.zeros((2, Rp, Rp), np.float32)
    p_rb = np.zeros((2, Rp), np.float32)
    for ai, alt in enumerate((60, 120)):
        m = np.nan_to_num(z[f"reg_p_rr_{alt}"][np.ix_(area_grid, area_grid)].astype(np.float32), nan=0.0)
        p_rr[ai, :R, :R] = np.clip(m, 0, 1)
        p_rb[ai, :R] = np.clip(z[f"reg_p_rb_{alt}"][area_grid], 0, 1)
        if link_penalty_db:
            from scipy.stats import norm
            lk = meta["link"]
            fs = lambda dkm: 20 * np.log10(np.maximum(dkm, 0.05)) + 20 * np.log10(lk["f_ghz"] * 1000) + 32.44
            ax, ay = cx[area_grid], cy[area_grid]
            plb = z[f"reg_pl_rb_{alt}"][area_grid].astype(np.float64)
            plb = plb + link_penalty_db * ((plb - fs(np.hypot(ax, ay))) > 3)
            p_rb[ai, :R] = norm.cdf((lk["mapl_db"] - plb) / lk["sigma_db"])
            plr = np.nan_to_num(z[f"reg_pl_rr_{alt}"][np.ix_(area_grid, area_grid)].astype(np.float64), nan=999.0)
            dd_ = np.hypot(ax[:, None] - ax[None], ay[:, None] - ay[None])
            plr = plr + link_penalty_db * ((plr - fs(dd_)) > 3)
            m2 = norm.cdf((lk["mapl_db"] - plr) / lk["sigma_db"])
            np.fill_diagonal(m2, 1.0)
            p_rr[ai, :R, :R] = m2
    suf = "_canopybase" if base == "canopy" else ""
    if suf:
        for ai, alt in enumerate((60, 120)):
            p_rb[ai, :R] = np.clip(z[f"reg_p_rb_{alt}{suf}"][area_grid], 0, 1)
    in_p_rr = np.stack([np.nan_to_num(z[f"in_reg_p_rr_{a}"], nan=0.0) for a in (60, 120)]).astype(np.float16)
    in_p_rb = np.stack([z[f"in_reg_p_rb_{a}{suf}"] for a in (60, 120)]).astype(np.float32)
    base_xy = np.zeros(2, np.float32)
    if base in ("remote", "forward"):
        base_xy, p_out, p_in = staged_base_links(site, base, z, meta, cx[area_grid], cy[area_grid])
        p_rb[:, :R] = p_out
        in_p_rb = p_in
    elif base not in ("clearing", "canopy"):
        raise KeyError(base)
    bg = int(np.argmin(np.hypot(cx - base_xy[0], cy - base_xy[1])))
    if in_area[bg] and np.hypot(cx[bg] - base_xy[0], cy[bg] - base_xy[1]) < 0.75:
        p_rb[:, int(np.nonzero(area_grid == bg)[0][0])] = 1.0
    slope = np.zeros(Rp, np.float32); slope[:R] = z["reg_slope"][area_grid]
    p_sky = p.sbd_base * np.clip(1 - np.maximum(slope - p.sbd_slope0, 0) / p.sbd_slope_span, p.sbd_floor, 1.0)
    p_sky = p_sky.astype(np.float32)
    # prior and its public propagation
    out_tile = float(z["prior_out_of_tile_mass"])
    pr = z["reg_prior"].astype(np.float64)
    pr = pr / pr.sum() * (1 - out_tile)
    q = motion_mod.kernel_q(mp, p.H)
    q_t = np.r_[q, q[-1:]].astype(np.float32)
    P_tab = np.zeros((p.H + 1, Rp + 1), np.float64)
    g = pr.copy(); lost_tot = out_tile
    for t in range(p.H + 1):
        P_tab[t, :R] = g[area_grid]
        P_tab[t, Rp] = 1.0 - P_tab[t, :R].sum()
        if t < p.H:
            g, lost = grid_kernel_propagate(g, q_t[t])
            lost_tot += lost
    decay = np.exp(-4 * q_t).astype(np.float32)
    G = motion_mod.g_table(p, mp)
    w = World(site=site, cls=meta.get("cls", site[:2]) if "cls" in meta else site[:2], area_pct=area_pct,
              mobile=mobile, motion=motion, mp=mp, R=R, Rp=Rp, area_grid=area_grid, reg_xy=reg_xy, valid=valid, grid_to_area=g2a,
              base_area=int(np.nonzero(area_grid == base_g)[0][0]), rate=rate, p_rr=p_rr, p_rb=p_rb, p_sky=p_sky,
              P_tab=P_tab.astype(np.float32), decay=decay, q_t=q_t, G=G, prior0_grid=pr.astype(np.float32),
              out_tile=out_tile, tree=tree, area_mass=float(P_tab[0, :R].sum()), base_xy=base_xy,
              vis=vis60.astype(np.float32), in_p_rr=in_p_rr, in_p_rb=in_p_rb, rf=tuple(bool(x) for x in rf), base=base)
    cache[key] = w
    return w


def control_world(kind, p: F0Params = F0Params(), motion="fast", rf=(False, False, False)):
    """Planted controls built on the E6b (open, flat-ish) geometry at the 75 % area.
    'ridge': prior mass only east of x = 1.5 km; every link that touches a region east of the ridge is down except
             links to one ridge-top region (1 km east of base, linked to base and to all east regions) -> relays pay.
    'open':  all links up with P = 1 everywhere (perfect links) -> comm-aware rules cannot beat comm-agnostic ones.
    """
    import dataclasses
    w = build_world("E6b_joshuatree", 75, motion, p, rf=rf)
    R = w.R
    x = w.reg_xy[:R, 0]
    p_rr, p_rb = w.p_rr.copy(), w.p_rb.copy()
    P_tab = w.P_tab.copy()
    if kind == "open":
        p_rr[:, :R, :R] = 1.0
        p_rb[:, :R] = 1.0
    elif kind == "ridge":
        east = x > 1.5
        ridge = int(np.argmin(np.hypot(w.reg_xy[:R, 0] - 1.45, w.reg_xy[:R, 1] + 0.55)))
        east[ridge] = False
        for a in range(2):
            m = p_rr[a, :R, :R]
            m[east[:, None] ^ east[None, :]] = 0.0
            m[ridge, east] = 1.0
            m[east, ridge] = 1.0
            p_rb[a, :R][east] = 0.0
            p_rb[a, ridge] = 1.0
        pg = np.zeros_like(w.prior0_grid)
        pg[w.area_grid] = np.where(east, w.P_tab[0, :R], 0.0)
        pg *= w.area_mass / pg.sum()
        g = pg.astype(np.float64)
        for t in range(p.H + 1):
            P_tab[t, :R] = g[w.area_grid]
            P_tab[t, w.Rp] = 1.0 - P_tab[t, :R].sum()
            if t < p.H:
                g, _ = grid_kernel_propagate(g, w.q_t[t])
        w = dataclasses.replace(w, prior0_grid=pg.astype(np.float32), out_tile=float(1 - pg.sum()))
    else:
        raise KeyError(kind)
    # inner 250 m tables (used when rf[2] sublink is on) inherit the planted outer structure
    z = _load("E6b_joshuatree")
    icx, icy = z["in_reg_cx"] / 1000.0, z["in_reg_cy"] / 1000.0
    ia = np.argmin((icx[:, None] - w.reg_xy[None, :R, 0]) ** 2 + (icy[:, None] - w.reg_xy[None, :R, 1]) ** 2, axis=1)
    in_p_rr = np.stack([p_rr[a, :R, :R][np.ix_(ia, ia)] for a in range(2)]).astype(np.float16)
    in_p_rb = np.stack([p_rb[a, :R][ia] for a in range(2)]).astype(np.float32)
    return dataclasses.replace(w, p_rr=p_rr, p_rb=p_rb, P_tab=P_tab, site="control_" + kind, in_p_rr=in_p_rr,
                               in_p_rb=in_p_rb)


def staged_base_links(site, kind, z, meta, ax, ay, cache_dir=os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/f0_bases")):
    """Base link tables for a staging base away from the IPP, computed with the WorldPack link model (FSPL + Deygout
    over DEM+canopy + Weissberger, MAPL 115 dB, sigma 3 dB, base antenna 3 m AGL in a 100 m clearing) on the outer
    100 m rasters (the inner 250 m regions also use the 100 m raster here). Cached per site/kind.
    Returns base_xy (km, IPP frame), p_out (2, R_area) for the given area-region centres, p_in (2, 1600)."""
    from scipy.stats import norm
    from optsearch.worldpack.linkmodel import LinkModel
    os.makedirs(cache_dir, exist_ok=True)
    f = os.path.join(cache_dir, f"{site}_{kind}.npz")
    o = meta["outer"]
    ipp = np.array(meta["ipp_utm"])
    n = o["n"]
    xs = (np.arange(n) + 0.5) * o["res"] + o["x0"] - ipp[0]          # m, IPP frame, cell centres
    ys = o["y0"] - (np.arange(n) + 0.5) * o["res"] - ipp[1]
    X, Y = np.meshgrid(xs, ys)
    d = np.hypot(X, Y)
    if os.path.exists(f):
        c = np.load(f)
        bxy = c["base_xy"]
    else:
        if kind == "remote":
            m = (z["dist_road"] < 50) & (d >= 3000) & (d <= 6000) & ~z["water"]
            if not m.any():
                m = (d >= 3000) & (d <= 6000) & ~z["water"]
            k = np.argmin(np.where(m, z["dem"], np.inf))
        else:
            m = (np.minimum(z["dist_trail"], z["dist_road"]) < 300) & (d >= 1500) & (d <= 3500) & ~z["water"]
            k = np.argmax(np.where(m, z["dem"], -np.inf))
        bxy = np.array([X.flat[k], Y.flat[k]])
        lm = LinkModel(z["dem"], z["canopy_h"], o["x0"], o["y0"], o["res"], mapl_db=meta["link"]["mapl_db"],
                       sigma_db=meta["link"]["sigma_db"], step=o["res"])
        b_abs = (bxy + ipp)[None]
        out = {"base_xy": bxy}
        cen = np.stack([z["reg_cx"], z["reg_cy"]], 1) + ipp
        icen = np.stack([z["in_reg_cx"], z["in_reg_cy"]], 1) + ipp
        for alt in (60, 120):
            out[f"p_{alt}"] = lm.p_up(lm.path_loss(cen, alt, b_abs, 3.0, b_canopy=0.0, b_clear_m=100.0))
            out[f"pin_{alt}"] = lm.p_up(lm.path_loss(icen, alt, b_abs, 3.0, b_canopy=0.0, b_clear_m=100.0))
        np.savez(f, **out)
        c = np.load(f)
    gi = np.array([int(np.argmin((z["reg_cx"] - x) ** 2 + (z["reg_cy"] - y) ** 2)) for x, y in zip(ax * 1000, ay * 1000)])
    p_out = np.stack([c["p_60"][gi], c["p_120"][gi]]).astype(np.float32)
    p_in = np.stack([c["pin_60"], c["pin_120"]]).astype(np.float32)
    return (bxy / 1000.0).astype(np.float32), p_out, p_in
