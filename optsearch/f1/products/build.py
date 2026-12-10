"""Build F1 products for one (site, area) -> F1P_DIR/<site>_a<area>.npz (+ .json manifest).

Blocks: 4 x 4 per F0 area region (250 m), id = region_index * 16 + 4 * sub_row + sub_col (sub_row 0 = north), so
region beliefs are sums of 16 consecutive blocks. Base sub-cells: 4 x 4 per block (62.5 m).
Usage (python -I, from a clean cwd):  build.py SITE AREA [--skip-links]
"""
import hashlib, json, math, os, sys, time
import numpy as np

F1P_DIR = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/f1_products")
DEPTHS = (0, 25, 50, 100, 200)
BASES = ("ipp", "pole", "forward", "remote") + tuple(f"d{d}" for d in DEPTHS)
MOTIONS = ("hashimoto", "fast")


def block_centres(w):
    R = w.R
    i, j = np.divmod(np.arange(16), 4)
    bx = w.reg_xy[:R, 0][:, None] - 0.375 + 0.25 * j[None]
    by = w.reg_xy[:R, 1][:, None] + 0.375 - 0.25 * i[None]
    return np.stack([bx.ravel(), by.ravel()], 1).astype(np.float64)          # (16 R, 2) km, IPP frame


def sub_centres(bxy):
    i, j = np.divmod(np.arange(16), 4)
    sx = bxy[:, 0:1] - 0.09375 + 0.0625 * j[None]
    sy = bxy[:, 1:2] + 0.09375 - 0.0625 * i[None]
    return np.stack([sx.ravel(), sy.ravel()], 1)                               # (16 B, 2) km


def canopy10(chm, n10, log=print):
    """p90 of the 1 m CHM per 10 m cell (missing 255 -> 0), row chunks to bound memory."""
    out = np.zeros((n10, n10), np.float32)
    for r0 in range(0, n10, 64):
        r1 = min(n10, r0 + 64)
        a = np.asarray(chm[r0 * 10:r1 * 10, :n10 * 10]).astype(np.float32)
        a[a == 255] = 0
        a = a.reshape(r1 - r0, 10, n10, 10).transpose(0, 2, 1, 3).reshape(r1 - r0, n10, 100)
        out[r0:r1] = np.percentile(a, 90, axis=2)
    return out


def edge_dist(can_fun, x0, y0, az, step=5.0, rmax=400.0, thr=5.0):
    """Distance from (x0, y0) (UTM m) along azimuths az until the canopy drops below thr (stand edge); rmax if none."""
    r = np.arange(step, rmax + step, step)
    X = x0 + r[None, :] * np.cos(az)[:, None]
    Y = y0 + r[None, :] * np.sin(az)[:, None]
    below = can_fun(X, Y) < thr
    first = np.where(below.any(1), r[np.argmax(below, 1)], rmax)
    return first


def build(site, area, skip_links=False, log=print):
    from optsearch.f0.world import build_world, _load
    from optsearch.f0.motion import g_table
    from optsearch.f0.params import F0Params, MOTION
    from optsearch.f1.params import P1
    from optsearch.f1.products import data as D, links as LK, detect as DT, terrain as TR, energy as EN, horizon as HZ
    from optsearch.f0.world import SITES
    if site not in SITES and not os.environ.get("OPTSEARCH_EVAL_TOKEN"):
        raise PermissionError(f"{site} is not a dev site; held-out products need an explicit eval token (I7)")
    t0 = time.time()
    p1 = P1
    z = _load(site)
    meta = json.loads(str(z["meta_json"]))
    w = build_world(site, area, "static")
    w75 = build_world(site, 75, "static")
    hw = float(np.ceil((np.abs(w75.reg_xy[:w75.R]).max() + 0.5 + p1.box_margin_km) * 10) / 10)
    ix, iy = meta["ipp_utm"]
    dtm, dinfo = D.fetch_dtm(site, meta, hw)
    chm, cinfo = D.fetch_chm(site, meta, hw, log=lambda m: None)
    can10 = canopy10(chm, dinfo["n"])
    surf = LK.Surface(dtm, dinfo, can10, dinfo)
    gfun = surf.ground
    utm = lambda xy: (xy[..., 0] * 1000.0 + ix, xy[..., 1] * 1000.0 + iy)
    bxy = block_centres(w)
    B = len(bxy)
    bx, by = utm(bxy)
    # ---- altitude bands
    o = meta["outer"]
    inb = (np.abs(bxy) <= hw - 0.2).all(1)
    can_area = np.concatenate([surf.canopy(bx[inb][:, None] + np.linspace(-120, 120, 9)[None],
                                           by[inb][:, None] + np.zeros(9)[None]).ravel()])
    p95 = float(np.percentile(can_area, 95))
    h_low = float(min(p1.alt_high_m, max(p1.alt_low_min_m, p95 + p1.canopy_clear_m)))
    h_bands = (h_low, p1.alt_high_m)
    log(f"{site} a{area}: B={B} hw={hw} canopy p95={p95:.1f} -> bands {h_bands} ({time.time() - t0:.0f}s)")
    # ---- detection
    prior_info = dict(x0=o["x0"], y0=o["y0"], res=o["res"])
    prior_fun = lambda x, y: LK.Surface._bil(z["prior"].astype(np.float32), prior_info, x, y)
    q, wq, visc = DT.block_tables(np.stack([bx, by], 1), chm, cinfo, gfun, prior_fun, h_bands, p1)
    tsweep = np.array([[DT.sweep_s(h, v, p1) for v in (p1.v_slow, p1.v_cruise)] for h in h_bands], np.float32)
    log(f"{site}: detection done ({time.time() - t0:.0f}s); mean q by class {q.mean((0, 1)).round(3)}")
    out = dict(blk_xy=bxy.astype(np.float32), q=q.astype(np.float16), qw=wq.astype(np.float32),
               vis_conf=visc.astype(np.float32), tsweep=tsweep, h_bands=np.array(h_bands, np.float32),
               blk_ground=gfun(bx, by).astype(np.float32), blk_canopy=surf.canopy(bx, by).astype(np.float32))
    # ---- horizon / SBD share
    dem_info = dict(x0=o["x0"] - ix, y0=o["y0"] - iy, res=o["res"])
    dem_fun = lambda x, y: LK.Surface._bil(z["dem"].astype(np.float32), dict(x0=dem_info["x0"] / 1000, y0=dem_info["y0"] / 1000,
                                                                          res=o["res"] / 1000), x, y)
    out["sky"] = np.stack([HZ.sky_share(dem_fun, bxy[:, 0], bxy[:, 1], out["blk_ground"] + h, p1) for h in h_bands]).astype(np.float32)
    # ---- links
    freqs = (p1.f_mesh_ghz, p1.f_hw_ghz)
    if not skip_links:
        iu, ju = np.triu_indices(B, 1)
        for ai, h in enumerate(h_bands):
            r = LK.path_losses(surf, bx[iu], by[iu], h, bx[ju], by[ju], h, freqs, p1.profile_step_m)
            for fi, f in enumerate(freqs):
                M = np.zeros((B, B), np.float32)
                M[iu, ju] = r[f]
                M = M + M.T
                np.fill_diagonal(M, LK.fspl_db(np.full(B, 125.0), f))
                out[f"pl_dd_{ai}_{fi}"] = M.astype(np.float16)
            log(f"{site}: drone-drone band {ai} done ({time.time() - t0:.0f}s)")
    # base sites
    sxy = sub_centres(bxy)
    sx, sy = utm(sxy)
    from optsearch.f0.world import staged_base_links
    stand_h = float(np.median(can_area[can_area > p1.stand_edge_chm_m])) if (can_area > p1.stand_edge_chm_m).any() else 25.0
    bases = {}
    c_ipp = float(surf.canopy(np.array([ix]), np.array([iy]))[0])
    bases["ipp"] = dict(xy=(0.0, 0.0), ant=p1.base_ant_m, hc=c_ipp, under=c_ipp > p1.base_ant_m)
    bases["pole"] = dict(xy=(0.0, 0.0), ant=max(c_ipp, stand_h) + p1.pole_above_canopy_m, hc=0.0, under=False)
    for kind in ("forward", "remote"):
        bxy_k, _, _ = staged_base_links(site, kind, z, meta, w.reg_xy[:w.R, 0], w.reg_xy[:w.R, 1])
        bases[kind] = dict(xy=tuple(float(v) for v in bxy_k), ant=p1.base_ant_m, hc=0.0, under=False)
    for d in DEPTHS:
        bases[f"d{d}"] = dict(xy=(0.0, 0.0), ant=p1.base_ant_m, hc=stand_h if d > 0 else 0.0, under=d > 0, depth=float(d))
    meta_b = {}
    for name, bs in bases.items():
        bux, buy = bs["xy"][0] * 1000.0 + ix, bs["xy"][1] * 1000.0 + iy
        az = np.arctan2(sy - buy, sx - bux)
        if name == "ipp" and bs["under"]:
            d_edge = edge_dist(surf.canopy, bux, buy, az, thr=p1.stand_edge_chm_m)
        elif name.startswith("d"):
            d_edge = np.full(len(sx), bs["depth"])
        else:
            d_edge = np.zeros(len(sx))
        excl = np.maximum(d_edge, 100.0) if name != "ipp" or not bs["under"] else d_edge
        if name == "ipp" and not bs["under"]:
            excl = np.full(len(sx), 0.0)
        out[f"bd_edge_{name}"] = d_edge.astype(np.float16)
        if not skip_links:
            for ai, h in enumerate(h_bands):
                r = LK.path_losses(surf, np.full(len(sx), bux), np.full(len(sx), buy), bs["ant"], sx, sy, h, freqs,
                                   p1.profile_step_m, excl_a=excl)
                for fi, f in enumerate(freqs):
                    out[f"pl_db_{name}_{ai}_{fi}"] = r[f].astype(np.float16)
                out[f"theta_{name}_{ai}"] = r["theta_a"].astype(np.float16)
        meta_b[name] = dict(xy_km=bs["xy"], ant_m=bs["ant"], canopy_m=bs["hc"], under_canopy=bool(bs["under"]))
    log(f"{site}: base maps done ({time.time() - t0:.0f}s); IPP canopy {c_ipp:.1f} m, stand {stand_h:.1f} m")
    # ---- motion: public kernel, P_pub, decay, G table
    F = TR.fields(z)
    tb = TR.blk_tile(bxy[:, 0], bxy[:, 1])                       # area block -> tile lattice index
    assert len(np.unique(tb)) == B
    p0 = np.zeros(TR.LB * TR.LB)
    o_cx = (np.arange(400) + 0.5) * 0.1 - 20.05
    OX, OY = np.meshgrid(o_cx, -o_cx)
    np.add.at(p0, TR.blk_tile(OX.ravel(), OY.ravel()), z["prior"].astype(np.float64).ravel())
    out_tile = float(z["prior_out_of_tile_mass"])
    p0 = p0 / p0.sum() * (1 - out_tile)
    H = F0Params().H
    mot = {}
    for mname in MOTIONS:
        mp = MOTION[mname]
        starts = np.stack([np.random.default_rng(3).uniform(-6, 6, 4000), np.random.default_rng(4).uniform(-6, 6, 4000)], 1)
        sc, cal = TR.calibrate_scale(F, starts, mp, p1)
        K = TR.stencil(F, mp, p1, sc)
        m = TR.moving_fraction(mp, p1, H)
        Pt, lost = TR.propagate(p0, K, m)
        out[f"ppub_{mname}"] = Pt[:, tb].astype(np.float32)
        out[f"decay_{mname}"] = ((1 - m)[:, None] + m[:, None] * K[tb, 4][None]).astype(np.float32)
        # G table from terrain tracks started at prior samples
        rng = np.random.default_rng(9)
        ng = 10000
        cells = rng.choice(len(p0), ng, p=p0 / p0.sum())
        r_, c_ = np.divmod(cells, TR.LB)
        x0s = -20.05 + 0.25 * (c_ + rng.random(ng))
        y0s = 20.05 - 0.25 * (r_ + rng.random(ng))
        X, Y = TR.simulate(F, x0s, y0s, 2 * H, mp, p1, sc, seed=12)
        pos = np.empty(X.shape + (2,), np.float32)
        pos[..., 0], pos[..., 1] = X * 1000.0, Y * 1000.0
        del X, Y
        out[f"G_{mname}"] = g_table_tracks(pos, F0Params())
        del pos
        mot[mname] = dict(scale=sc, calib=cal, lost_8h=float(lost.sum()), area_mass_8h=float(Pt[-1, tb].sum()))
        log(f"{site}: motion {mname} scale {sc:.3f} {cal} ({time.time() - t0:.0f}s)")
    en = EN.summary(p1)
    man = dict(site=site, area=area, B=B, R=w.R, Rp=w.Rp, h_bands=h_bands, canopy_p95=p95, stand_h=stand_h,
               bases=meta_b, motion=mot, energy=en, params=p1.manifest(), skip_links=skip_links,
               dtm=dict(src="USGS 3DEP 1/3 arcsec", hw_km=hw, sha_head=hashlib.sha256(np.ascontiguousarray(dtm[::37, ::37]).tobytes()).hexdigest()),
               chm=dict(src="Meta/WRI 1 m CHM v1 (CC BY 4.0)", sha_head=hashlib.sha256(np.ascontiguousarray(chm[::997, ::997]).tobytes()).hexdigest()),
               built=time.strftime("%Y-%m-%dT%H:%M:%S"), secs=round(time.time() - t0))
    os.makedirs(F1P_DIR, exist_ok=True)
    f = os.path.join(F1P_DIR, f"{site}_a{area}.npz")
    out["manifest_json"] = np.array(json.dumps(man, default=float))
    np.savez_compressed(f, **out)
    man["sha256"] = hashlib.sha256(open(f, "rb").read()).hexdigest()
    json.dump(man, open(f[:-4] + ".json", "w"), indent=1, default=float)
    log(f"{site} a{area}: wrote {f} ({time.time() - t0:.0f}s)")
    return man


def g_table_tracks(pos, p):
    """F0's G[s, r, fb, age] (P(|X_{fix+age} - xhat| <= r_a)) from given tracks pos (n, 2H+1, 2) metres."""
    from optsearch.f0.motion import FB_MIN
    H = p.H
    sigs = np.array([p.sig_hit_m, p.sig_conf_m])
    n_fb = int(np.ceil(H / FB_MIN))
    G = np.zeros((2, len(p.r_a_m), n_fb, H + 1), np.float32)
    eps = np.random.default_rng(2).normal(0, 1, (pos.shape[0], 2))
    for fb in range(n_fb):
        f0 = fb * FB_MIN + FB_MIN // 2
        Dd = pos[:, f0:f0 + H + 1, :] - pos[:, f0:f0 + 1, :]
        for si, s in enumerate(sigs):
            d = np.linalg.norm(Dd + s * eps[:, None, :], axis=2)
            for ri, r in enumerate(p.r_a_m):
                G[si, ri, fb] = (d <= r).mean(0)
    return G


if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
    build(sys.argv[1], int(sys.argv[2]), skip_links="--skip-links" in sys.argv)
