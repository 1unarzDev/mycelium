"""ITM (Longley-Rice, itmlogic 1.2 point-to-point median, the SIM-3 wrapper worldpack.bench.itm_loss) link tables for
F1 (D0096: 'use ITM directly or calibrate F1's links to ITM').

Composition (defined here, frozen with the S6 manifest):
  PL = ITM_median(profile = 3DEP DTM + CHM canopy obstacles, canopy within the endpoint stand removed)
       + endpoint foliage (runtime: Weissberger nominal, field-anchored at 915 MHz; P.833 levels = optimistic sweep)
  i.e. ITM replaces the Bullington engine on exactly the surface F1 uses; canopy away from the endpoints acts as an
  obstacle (as clutter heights do in P.452 / P.1812); the bare-earth variant (no canopy obstacles) is the SIM-3 setting
  and is stored as a sensitivity.
Tables:
  * drone-base: ITM per 250 m block centre, per base site / band / arm; the 62.5 m sub-cell structure inside a block
    comes from the F1 model (PL_sub = ITM_block + (ours_sub - mean_block ours)).
  * drone-drone: ITM on the 500 m lattice (2 x 2 blocks), per band / arm; the 250 m structure inside a 500 m pair comes
    from the F1 model (PL_bb = ITM_cc + (ours_bb - mean_cc ours)). ITM-calibrated per-position tables.
Out: F1P_DIR/<site>_a<area>_itm.npz (+ agreement stats by LOS / obstructed, kwx validity flags).
"""
import json, math, os, time
import numpy as np


def itm_db(prof, step_m, h1, h2, f_ghz):
    from optsearch.worldpack.bench import itm_loss
    return itm_loss(prof, step_m, float(h1), float(h2), f=f_ghz * 1000.0)


def _profiles(surf, ax, ay, bx, by, step_m, excl_a=None, bare=False):
    """Yield (i, profile, step) for each path (python loop; ITM itself is per path)."""
    for i in range(len(ax)):
        d = math.hypot(bx[i] - ax[i], by[i] - ay[i])
        K = max(int(math.ceil(d / step_m)), 4)
        t = np.linspace(0, 1, K + 1)
        px, py = ax[i] + t * (bx[i] - ax[i]), ay[i] + t * (by[i] - ay[i])
        h = surf.ground(px, py)
        if not bare:
            cz = surf.canopy(px, py).astype(np.float64)
            if excl_a is not None:
                cz[t * d < excl_a[i]] = 0.0
            cz[0] = cz[-1] = 0.0                     # terminals stand on the ground; their own canopy is foliage
            h = h + cz
        yield i, h, d / K, d


def fresnel_min_ratio(prof, d, za, zb, f_ghz=2.4, k=4.0 / 3.0):
    """min over interior samples of (LOS height - surface - earth bulge) / r1 (first Fresnel radius); model-free
    obstruction criterion: obstructed iff < 0.6 (prereg 3)."""
    K = len(prof) - 1
    if K < 2:
        return 9.0
    lam = 0.299792458 / f_ghz
    t = np.arange(1, K) / K
    d1, d2 = t * d, (1 - t) * d
    bulge = d1 * d2 / (2 * k * 6371000.0)
    los = za + t * (zb - za)
    r1 = np.sqrt(lam * d1 * d2 / max(d, 1.0))
    return float(np.min((los - np.asarray(prof[1:-1]) - bulge) / np.maximum(r1, 1e-6)))


def itm_batch(surf, ax, ay, ha, bx, by, hb, freqs, step_m=50.0, excl_a=None, bare=False):
    P = len(ax)
    out = {f: np.full(P, np.nan) for f in freqs}
    out["fresnel"] = np.full(P, 9.0)
    kwx = np.zeros(P, np.int8)
    ha = np.broadcast_to(np.asarray(ha, float), (P,))
    hb = np.broadcast_to(np.asarray(hb, float), (P,))
    for i, prof, st, d in _profiles(surf, ax, ay, bx, by, step_m, excl_a, bare):
        if d < 100.0:
            for f in freqs:
                from optsearch.worldpack.linkmodel import fspl_db
                out[f][i] = fspl_db(max(d, 1.0), f)
            continue
        out["fresnel"][i] = fresnel_min_ratio(prof, d, prof[0] + ha[i], prof[-1] + hb[i])
        for f in freqs:
            L, k = itm_db(prof, st, ha[i], hb[i], f)
            out[f][i] = L
            kwx[i] = max(kwx[i], k)
    return out, kwx


def build_itm(site, area, log=print, bare_sample=400):
    from optsearch.f0.world import _load
    from optsearch.f1.params import P1
    from optsearch.f1.products import data as D, links as LK
    from optsearch.f1.products.build import canopy10, sub_centres, F1P_DIR, BASES
    t0 = time.time()
    p1 = P1
    pr = dict(np.load(os.path.join(F1P_DIR, f"{site}_a{area}.npz")))
    man = json.loads(str(pr["manifest_json"]))
    z = _load(site)
    meta = json.loads(str(z["meta_json"]))
    hw = man["dtm"]["hw_km"]
    dtm, di = D.fetch_dtm(site, meta, hw)
    chm, ci = D.fetch_chm(site, meta, hw)
    surf = LK.Surface(dtm, di, canopy10(chm, di["n"]), di)
    ix, iy = meta["ipp_utm"]
    bxy = pr["blk_xy"].astype(float)
    B = len(bxy)
    R = B // 16
    hb = [float(h) for h in pr["h_bands"]]
    freqs = (p1.f_mesh_ghz, p1.f_hw_ghz)
    out, stats = {}, {}
    # ---------------- drone-drone on the 500 m lattice
    i, j = np.divmod(np.arange(16), 4)
    cell_of_sub = (i // 2) * 2 + (j // 2)                              # 0..3 within a region
    cell = (np.arange(B) // 16) * 4 + cell_of_sub[np.arange(B) % 16]    # (B,) 500 m cell id
    C = 4 * R
    cxy = np.zeros((C, 2))
    np.add.at(cxy, cell, bxy)
    cxy /= 4.0
    iu, ju = np.triu_indices(C, 1)
    ux, uy = cxy[:, 0] * 1000 + ix, cxy[:, 1] * 1000 + iy
    for a, h in enumerate(hb):
        itm, kw = itm_batch(surf, ux[iu], uy[iu], h, ux[ju], uy[ju], h, freqs, p1.profile_step_m)
        ours = LK.path_losses(surf, ux[iu], uy[iu], h, ux[ju], uy[ju], h, freqs, p1.profile_step_m)
        los = itm["fresnel"] >= 0.6                                  # model-free (first Fresnel zone 60 % clear)
        Fo = np.zeros((C, C), bool); Fo[iu, ju] = ~los; Fo = Fo | Fo.T
        out[f"obs_dd_{a}"] = Fo
        out[f"kwx_dd_{a}"] = np.zeros((C, C), np.int8)
        out[f"kwx_dd_{a}"][iu, ju] = kw
        for fi, f in enumerate(freqs):
            Mi = np.zeros((C, C)); Mi[iu, ju] = itm[f]; Mi = Mi + Mi.T
            Mo = np.zeros((C, C)); Mo[iu, ju] = ours[f]; Mo = Mo + Mo.T
            Pb = pr[f"pl_dd_{a}_{fi}"].astype(np.float64)                 # ours at 250 m
            mean_cc = np.zeros((C, C))
            np.add.at(mean_cc, (cell[:, None].repeat(B, 1), cell[None, :].repeat(B, 0)), Pb)
            mean_cc /= 16.0
            off = (Mi - mean_cc)[cell[:, None], cell[None, :]]
            same = cell[:, None] == cell[None, :]
            T = np.where(same, Pb, Pb + off)
            np.fill_diagonal(T, np.diag(Pb))
            out[f"pl_dd_itm_{a}_{fi}"] = T.astype(np.float16)
            e = itm[f] - ours[f]
            near = (np.abs(itm[f] - (p1.mapl_mesh_db if fi == 0 else p1.mapl_hw_db)) <= 15) | \
                   (np.abs(ours[f] - (p1.mapl_mesh_db if fi == 0 else p1.mapl_hw_db)) <= 15)
            mapl = p1.mapl_mesh_db if fi == 0 else p1.mapl_hw_db
            st = {}
            short = ours["d_m"] <= 3000.0
            for nm, m in (("los", los), ("obstructed", ~los), ("near_los", near & los), ("near_obstructed", near & ~los),
                          ("obstructed_kwx0", ~los & (kw == 0)), ("short3km", short)):
                st[nm] = dict(n=int(m.sum()), med_itm_minus_ours=float(np.median(e[m])) if m.any() else None,
                              iqr=[float(x) for x in np.percentile(e[m], [25, 75])] if m.any() else None,
                              p10_p90=[float(x) for x in np.percentile(e[m], [10, 90])] if m.any() else None,
                              kwx_pos_frac=float(np.mean(kw[m] > 0)) if m.any() else None,
                              updown_agree=float(np.mean((itm[f][m] <= mapl) == (ours[f][m] <= mapl))) if m.any() else None)
            st["obstructed_share_short3km"] = float(np.mean(~los[short])) if short.any() else None
            if a == 0:
                out[f"near_obs_diff_f{fi}"] = e[near & ~los].astype(np.float32)     # pooled plausible range at freeze
            stats[f"dd_band{a}_f{f:g}"] = st
        stats[f"dd_band{a}_kwx_pos_frac"] = float(np.mean(kw > 0))
        log(f"{site}: ITM drone-drone band {a}: {len(iu)} pairs ({time.time() - t0:.0f}s)")
    # ---------------- drone-base per block (sub-cell structure from ours)
    sxy = sub_centres(bxy)
    for name, bm in man["bases"].items():
        bux, buy = bm["xy_km"][0] * 1000 + ix, bm["xy_km"][1] * 1000 + iy
        de = pr[f"bd_edge_{name}"].astype(float).reshape(B, 16)
        if name == "ipp" and bm["under_canopy"]:
            excl = np.median(de, 1)
        elif name == "ipp":
            excl = np.zeros(B)
        else:
            excl = np.maximum(np.median(de, 1), 100.0)
        bx_, by_ = bxy[:, 0] * 1000 + ix, bxy[:, 1] * 1000 + iy
        for a, h in enumerate(hb):
            itm, kw = itm_batch(surf, np.full(B, bux), np.full(B, buy), bm["ant_m"], bx_, by_, h, freqs, p1.profile_step_m,
                                excl_a=excl)
            for fi, f in enumerate(freqs):
                sub = pr[f"pl_db_{name}_{a}_{fi}"].astype(np.float64).reshape(B, 16)
                T = itm[f][:, None] + (sub - sub.mean(1, keepdims=True))
                out[f"pl_db_itm_{name}_{a}_{fi}"] = T.reshape(-1).astype(np.float16)
                out[f"obs_db_{name}_{a}"] = itm["fresnel"] < 0.6
                if name in ("d0", "ipp"):
                    ours_b = sub.mean(1)
                    los = itm["fresnel"] >= 0.6
                    stats[f"db_{name}_band{a}_obstructed_share"] = float(np.mean(~los))
                    stats[f"db_{name}_band{a}_kwx_pos_frac"] = float(np.mean(kw > 0))
                    e = itm[f] - ours_b
                    stats[f"db_{name}_band{a}_f{f:g}"] = {nm: dict(n=int(m.sum()), med_itm_minus_ours=float(np.median(e[m])) if m.any() else None)
                                                          for nm, m in (("los", los), ("obstructed", ~los))}
        log(f"{site}: ITM base {name} ({time.time() - t0:.0f}s)")
    # ---------------- bare-earth sensitivity sample (the SIM-3 setting)
    rng = np.random.default_rng(0)
    k = rng.choice(len(iu), min(bare_sample, len(iu)), replace=False)
    bi, _ = itm_batch(surf, ux[iu][k], uy[iu][k], hb[0], ux[ju][k], uy[ju][k], hb[0], (freqs[0],), bare=True)
    wi, _ = itm_batch(surf, ux[iu][k], uy[iu][k], hb[0], ux[ju][k], uy[ju][k], hb[0], (freqs[0],))
    stats["canopy_obstacle_effect_db"] = dict(median=float(np.nanmedian(wi[freqs[0]] - bi[freqs[0]])),
                                              p90=float(np.nanpercentile(wi[freqs[0]] - bi[freqs[0]], 90)))
    f = os.path.join(F1P_DIR, f"{site}_a{area}_itm.npz")
    out["stats_json"] = np.array(json.dumps(stats))
    np.savez_compressed(f, **out)
    log(f"{site} a{area}: wrote {f} ({time.time() - t0:.0f}s)")
    return stats


def sim3_reproduction(site):
    """Re-run SIM-3's ITM spot check (worldpack.bench.itm_spot) and compare its ITM values with SIM-3's
    diagnostics.json (validation of the wrapper / library version)."""
    from optsearch.f0.world import _load
    from optsearch.worldpack.bench import itm_spot
    z = _load(site)
    meta = json.loads(str(z["meta_json"]))
    new = itm_spot(z, meta)
    d = json.load(open(os.path.expanduser("~/worktrees/platform-drones/Docs/Research/optsearch/experiments/SIM-3/diagnostics.json")))
    old = d["sites"][site]["itm"]
    res = {}
    for g in ("random", "obstructed"):
        a = np.array([r["itm_db"] for r in new[g]["links"]])
        b = np.array([r["itm_db"] for r in old[g]["links"]]) if old else np.array([])
        res[g] = dict(n=len(a), max_abs_diff_db=float(np.max(np.abs(a - b))) if len(b) == len(a) and len(a) else None)
    return res
