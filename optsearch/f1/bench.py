"""S6 benchmarks for F1 on dev sites (plan 5.2; every number EXPLORATORY). Local CPU, <= 2 GB, one site at a time.

  python -I bench.py OUT_DIR SITE[,SITE..] [--area 50]
Writes OUT_DIR/bench_<site>.json: B1 drift, B3 feature share, B5 (in-range ITM on F1-visited paths; field geometry at
915 MHz per foliage level), PC5 (block-pair vs exact fine pairs), B6 (field-geometry sensor check), B7, B9.
"""
import json, math, os, sys, time
import numpy as np


def visited_pairs(site, area, n_ep=3, T=240, N=4, seed=0):
    """Drone-drone and drone-base geometry actually visited by F1 rollouts (rtr and chain arms)."""
    import jax
    from optsearch.f1 import env as E, policies as PO
    from optsearch.f1.world import build_world
    w = build_world(site, area, "hashimoto", base="clearing", rf=(True, True, True))
    S = E.to_static(w)
    stepj, polj = jax.jit(E.step), jax.jit(PO.baseline_policy)
    obsj = jax.jit(lambda S_, st_: E.observe(S_, E.public_view(st_)))
    dd, db = [], []
    for arm in ("rtr", "chain"):
        pp, fl = PO.make_config(arm, PO.arm_grid(arm, True)[0], w, N, True)
        for e in range(n_ep):
            st = E.reset(jax.random.PRNGKey(seed + e), S, N, fl)
            ps = PO.init_pstate(N)
            for t in range(T):
                a, ps = polj(pp, S, obsj(S, st), ps)
                st, _ = stepj(S, st, E.Act(*a))
                xy, alt, ld = np.asarray(st.xy), np.asarray(st.alt), np.asarray(st.landed)
                for i in range(N):
                    if ld[i]:
                        continue
                    db.append((xy[i, 0], xy[i, 1], alt[i]))
                    for j in range(i + 1, N):
                        if not ld[j]:
                            dd.append((xy[i, 0], xy[i, 1], xy[j, 0], xy[j, 1], min(alt[i], alt[j])))
    return w, np.array(dd), np.array(db)


def b5_itm(site, area, w, dd, db, n=400, seed=1):
    """Our exact fine-point PL vs ITM (itmlogic p2p, same DTM + canopy surface, kwx recorded) on F1-visited pairs;
    near threshold = |PL - MAPL| <= 15 dB under EITHER model."""
    from optsearch.f0.world import _load
    from optsearch.f1.products import data as D, links as LK
    from optsearch.f1.products.build import canopy10
    from optsearch.worldpack.bench import itm_loss
    z = _load(site)
    meta = json.loads(str(z["meta_json"]))
    hw = float(json.load(open(os.path.join(os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/f1_products"), f"{site}_a{area}.json")))["dtm"]["hw_km"])
    dtm, di = D.fetch_dtm(site, meta, hw)
    chm, ci = D.fetch_chm(site, meta, hw)
    surf = LK.Surface(dtm, di, canopy10(chm, di["n"]), di)
    ix, iy = meta["ipp_utm"]
    rng = np.random.default_rng(seed)
    hb = w.h_bands
    rows = []
    sel = rng.choice(len(dd), min(n, len(dd)), replace=False) if len(dd) else []
    for k in sel:
        x1, y1, x2, y2, a = dd[k]
        rows.append(("dd", x1, y1, hb[int(a)], x2, y2, hb[int(a)]))
    selb = rng.choice(len(db), min(n, len(db)), replace=False) if len(db) else []
    for k in selb:
        x1, y1, a = db[k]
        rows.append(("db", float(w.base_xy[0]), float(w.base_xy[1]), 3.0, x1, y1, hb[int(a)]))
    R = np.array([r[1:] for r in rows], float)
    ax, ay = R[:, 0] * 1000 + ix, R[:, 1] * 1000 + iy
    bx, by = R[:, 3] * 1000 + ix, R[:, 4] * 1000 + iy
    excl = np.where(np.array([r[0] for r in rows]) == "db", 100.0, 0.0)
    ours = LK.path_losses(surf, ax, ay, R[:, 2], bx, by, R[:, 5], (2.4,), excl_a=excl)[2.4]
    itm, kwx = [], []
    for i in range(len(R)):
        d = math.hypot(bx[i] - ax[i], by[i] - ay[i])
        if d < 200:
            itm.append(np.nan); kwx.append(-1); continue
        K = max(int(math.ceil(d / 50.0)), 4)
        t = np.linspace(0, 1, K + 1)
        px, py = ax[i] + t * (bx[i] - ax[i]), ay[i] + t * (by[i] - ay[i])
        cz = surf.canopy(px, py)
        cz[(t * d < excl[i])] = 0.0
        prof = surf.ground(px, py) + cz
        try:
            L, kw = itm_loss(prof, d / K, R[i, 2], R[i, 5])
        except Exception:
            L, kw = np.nan, -2
        itm.append(L); kwx.append(kw)
    itm, kwx = np.array(itm), np.array(kwx)
    ok = np.isfinite(itm)
    near = ok & ((np.abs(ours - 115) <= 15) | (np.abs(itm - 115) <= 15))
    out = {}
    for name, m in (("all", ok), ("near", near), ("near_kwx0", near & (kwx == 0)), ("near_kwx_pos", near & (kwx > 0)),
                    ("kwx0", ok & (kwx == 0))):
        e = ours[m] - itm[m]
        out[name] = dict(n=int(m.sum()), median_err_db=float(np.median(e)) if m.any() else None,
                         iqr=[float(x) for x in np.percentile(e, [25, 75])] if m.any() else None,
                         median_abs=float(np.median(np.abs(e))) if m.any() else None,
                         updown_agree=float(np.mean((ours[m] <= 115) == (itm[m] <= 115))) if m.any() else None)
    out["frac_up_ours"] = float(np.mean(ours[ok] <= 115))
    return out


def b5_field_geometry(p1):
    """FIELD_LINKDEP: 915 MHz, 20 dBm, drones below a 14-18 m canopy at 7-9 m, horizontal links (both ends in the
    stand). P(up) = Phi((MAPL - FSPL - foliage(d)) / sigma); 50 % edge per foliage level and MAPL in {125, 127, 130}.
    Field: 451 m [442, 461]."""
    from optsearch.f1.products import links as LK
    from optsearch.worldpack.linkmodel import fspl_db
    d = np.linspace(50, 3000, 2951)
    res = {}
    for lev in ("low", "nom", "W"):
        for mapl in (125.0, 127.0, 130.0):
            pl = fspl_db(d, 0.915) + LK.foliage_db(d, lev, 0.915, p1)
            res[f"{lev}@{mapl:g}"] = float(d[np.argmin(np.abs(pl - mapl))]) if (pl > mapl).any() else None
    return dict(edge_m=res, field_edge_m=[442, 451, 461])


def pc5(site, area, n=1500, seed=3):
    """Block-pair table PL vs exact PL between random points inside the blocks (drone-drone, both bands, 2.4 GHz)."""
    from optsearch.f0.world import _load
    from optsearch.f1.products import data as D, links as LK
    from optsearch.f1.products.build import canopy10
    from optsearch.f1.world import load_products
    pr = load_products(site, area)
    z = _load(site)
    meta = json.loads(str(z["meta_json"]))
    hw = pr["manifest"]["dtm"]["hw_km"]
    dtm, di = D.fetch_dtm(site, meta, hw)
    chm, ci = D.fetch_chm(site, meta, hw)
    surf = LK.Surface(dtm, di, canopy10(chm, di["n"]), di)
    ix, iy = meta["ipp_utm"]
    bxy = pr["blk_xy"].astype(float)
    B = len(bxy)
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, B, n), rng.integers(0, B, n)
    keep = i != j
    i, j = i[keep], j[keep]
    out = {}
    for a, h in enumerate(pr["h_bands"]):
        pa = bxy[i] + rng.uniform(-0.125, 0.125, (len(i), 2))
        pb = bxy[j] + rng.uniform(-0.125, 0.125, (len(i), 2))
        ex = LK.path_losses(surf, pa[:, 0] * 1000 + ix, pa[:, 1] * 1000 + iy, float(h), pb[:, 0] * 1000 + ix,
                            pb[:, 1] * 1000 + iy, float(h), (2.4,))[2.4]
        tb = pr[f"pl_dd_{a}_0"].astype(float)[i, j]
        e = tb - ex
        near = (np.abs(ex - 115) <= 15) | (np.abs(tb - 115) <= 15)
        from scipy.special import ndtr
        dP = np.abs(ndtr((115 - tb) / 6.0) - ndtr((115 - ex) / 6.0))
        out[f"band{a}"] = dict(n=int(len(e)), median_abs_db=float(np.median(np.abs(e))), median_abs_near=float(np.median(np.abs(e[near]))) if near.any() else None,
                               updown_agree=float(np.mean((tb <= 115) == (ex <= 115))),
                               updown_agree_near=float(np.mean((tb[near] <= 115) == (ex[near] <= 115))) if near.any() else None,
                               mean_abs_dP_sigma6=float(dP.mean()), mean_abs_dP_sigma6_near=float(dP[near].mean()) if near.any() else None,
                               pass_=bool(np.median(np.abs(e)) <= 3.0 and np.mean((tb <= 115) == (ex <= 115)) >= 0.95))
    return out


def b1_b3(site, area):
    """P_pub drift of the radial quantiles (B1) and the near-feature share (B3 proxy) over time, per motion profile."""
    from optsearch.f0.world import _load
    from optsearch.f1.world import load_products
    pr = load_products(site, area)
    z = _load(site)
    bxy = pr["blk_xy"].astype(float)
    r = np.hypot(bxy[:, 0], bxy[:, 1])
    o = json.loads(str(z["meta_json"]))["outer"]
    near = np.minimum(np.minimum(z["dist_trail"], z["dist_road"]), z["dist_drainage"])
    col = np.clip(np.floor((bxy[:, 0] + 20.05) / 0.1).astype(int), 0, 399)
    row = np.clip(np.floor((20.05 - bxy[:, 1]) / 0.1).astype(int), 0, 399)
    nb = near[row, col] <= 100
    out = {}
    for m in ("hashimoto", "fast"):
        P = pr[f"ppub_{m}"].astype(float)
        rec = {}
        for t in (0, 60, 120, 240, 480):
            p = P[t] / P[t].sum()
            o_ = np.argsort(r)
            c = np.cumsum(p[o_])
            q = [float(r[o_][np.searchsorted(c, x)]) for x in (0.25, 0.5, 0.75)]
            rec[t] = dict(r25_50_75_km=q, area_mass=float(P[t].sum()), near_feature_share=float(p[nb].sum()))
        out[m] = rec
    return out


def b6(p1):
    from optsearch.f1.products import detect as DT
    r = np.array([35.0, 60.0, 90.0])
    return dict(pd_frame_open_field_geometry={f"{v:g}m/s": DT.pd_sensor(DT.px_eff(r, v, p1), p1).round(3).tolist() for v in (2.0, 4.0)},
                ranges_m=r.tolist(), field_open=0.61, field_below_canopy=[0.118, 0.165, 0.201],
                pd_frame_nadir={f"{h:g}m": float(DT.pd_sensor(DT.px_eff(np.array([h]), 15.0, p1), p1)[0]) for h in (60.0, 120.0)})


def main(out, sites, area):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from optsearch.f1.params import P1
    from optsearch.f1.products import energy as EN
    from optsearch.f1.world import load_products
    os.makedirs(out, exist_ok=True)
    common = dict(B5_field_geometry=b5_field_geometry(P1), B6=b6(P1), B7=EN.summary(P1), label="exploratory, dev sites")
    json.dump(common, open(os.path.join(out, "bench_common.json"), "w"), indent=1, default=float)
    print(json.dumps(common, default=float)[:1500], flush=True)
    for site in sites:
        t0 = time.time()
        pr = load_products(site, area)
        res = dict(site=site, area=area, label="exploratory, dev site", manifest=dict(
            h_bands=pr["manifest"]["h_bands"], canopy_p95=pr["manifest"]["canopy_p95"], bases=pr["manifest"]["bases"],
            motion=pr["manifest"]["motion"]))
        res["B9_sky_share"] = dict(pct_5_50_95=np.percentile(pr["sky"], [5, 50, 95], axis=1).round(3).tolist())
        res["detection"] = dict(q_mean_by_class=pr["q"].astype(float).mean((0, 1)).round(3).tolist(),
                                q_within_block_sd_median=float(np.median(pr["q"].astype(float).std(1))),
                                vis_conf_pct_5_50_95=np.percentile(pr["vis_conf"], [5, 50, 95]).round(3).tolist())
        res["B1_B3"] = b1_b3(site, area)
        res["PC5"] = pc5(site, area)
        w, dd, db = visited_pairs(site, area)
        res["B5_itm_visited"] = b5_itm(site, area, w, dd, db)
        res["secs"] = round(time.time() - t0)
        json.dump(res, open(os.path.join(out, f"bench_{site}.json"), "w"), indent=1, default=float)
        print(site, json.dumps({k: res[k] for k in ("PC5", "B5_itm_visited")}, default=float)[:2000], flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2].split(","), int(a[a.index("--area") + 1]) if "--area" in a else 50)
