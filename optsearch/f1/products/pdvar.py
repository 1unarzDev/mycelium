"""E-ML2 G4: search-table pd variants (prereg experiments/E-ML2-perception, FROZEN v2, pd axis P1 / P2).

Axis label: "search-table pd, confirm visibility fixed". pd_open (0.61) is unchanged; only the crown extinction kappa
(F1Params.lad_kappa, nominal 0.25) moves, and vis_conf is copied from the nominal tables.

Frozen statistic (prereg): s(kappa) = pd_open x mean T(kappa), T = line-of-sight crown transmission from a subject
point to a nadir camera at the low band (the detect.py ray model), over ALL subject points of the dense blocks
(detvar.dense_mask: canopy >= 15 m and vis_conf < 0.5), pooled over the 8 dev sites. The subject points are exactly
detect.block_tables' (same seed and draw order). T = exp(-kappa L) with L the crown path length, so L is ray-cast
once (kappa = 1) and s(kappa) is closed-form; kappa solves s(kappa) = target by bisection.
Targets: 0.25 and 0.35 if s(0.25) = 0.165; otherwise s(0.25) x 0.25 / 0.165 and s(0.25) x 0.35 / 0.165 (prereg).

Data: the CHM / DTM are re-fetched (f1.products.data; public Meta/WRI CHM, USGS 3DEP) into $OPTSEARCH_F1RAW_DIR and
must match the nominal products' sha_head; the nominal tables are then rebuilt at kappa 0.25 and must equal the shipped
q (float16) bitwise before any variant is written.

  python -m optsearch.f1.products.pdvar OUT [--sites a,b,..]     (cluster CPU job; writes OUT/<site>_a75_det_pd25/35.npz
                                                                   and OUT/pdvar.json)
"""
import argparse, dataclasses, hashlib, json, math, os, time
import numpy as np

SITES = ("E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia",
         "E6a_superstition", "E6b_joshuatree")
AREA = 75
ANCHOR = 0.165
TARGETS = {"pd25": 0.25, "pd35": 0.35}


def subject_points(blocks_xy, p1, seed=0, block_m=250.0):
    """(B, S) subject x, y exactly as detect.block_tables draws them (same rng stream: per 16-block chunk sx, sy,
    then 2 bands x 2 speeds x 2 axes x (u, ph) draws of the same shape)."""
    rng = np.random.default_rng(seed)
    B, S = len(blocks_xy), p1.n_subj_samples
    X, Y = np.zeros((B, S)), np.zeros((B, S))
    for b0 in range(0, B, 16):
        bb = blocks_xy[b0:b0 + 16]
        nb = len(bb)
        X[b0:b0 + nb] = bb[:, 0:1] + rng.uniform(-block_m / 2, block_m / 2, (nb, S))
        Y[b0:b0 + nb] = bb[:, 1:2] + rng.uniform(-block_m / 2, block_m / 2, (nb, S))
        for _ in range(2 * 2 * 2 * 2):
            rng.uniform(0.0, 1.0, (nb, S))
    return X, Y


def site_ctx(site, area=AREA):
    """Nominal products, CHM / DTM (verified against the products' sha_head), ground, UTM block centres."""
    from optsearch.f0.world import _load
    from optsearch.f1.products import data as D, links as LK
    from optsearch.f1.world import F1P_DIR
    pr = dict(np.load(os.path.join(F1P_DIR, f"{site}_a{area}.npz")))
    man = json.loads(str(pr["manifest_json"]))
    z = _load(site)
    meta = json.loads(str(z["meta_json"]))
    hw = man["dtm"]["hw_km"]
    dtm, di = D.fetch_dtm(site, meta, hw)
    chm, ci = D.fetch_chm(site, meta, hw, log=lambda m: None)
    sh = lambda a, k: hashlib.sha256(np.ascontiguousarray(a[::k, ::k]).tobytes()).hexdigest()
    ok = dict(dtm=sh(dtm, 37) == man["dtm"]["sha_head"], chm=sh(chm, 997) == man["chm"]["sha_head"])
    surf = LK.Surface(dtm, di, np.zeros((2, 2), np.float32), di)
    ix, iy = meta["ipp_utm"]
    bxy = pr["blk_xy"].astype(float)
    o = meta["outer"]
    prior_fun = lambda x, y: LK.Surface._bil(z["prior"].astype(np.float32), dict(x0=o["x0"], y0=o["y0"], res=o["res"]), x, y)
    return dict(pr=pr, chm=chm, ci=ci, ground=surf.ground, prior=prior_fun, data_ok=ok,
                blocks=np.stack([bxy[:, 0] * 1000 + ix, bxy[:, 1] * 1000 + iy], 1),
                h_bands=tuple(float(h) for h in pr["h_bands"]))


def crown_path(ctx, p1):
    """Crown path length L (m-equivalent, T = exp(-kappa L)) for every subject point of the dense blocks, nadir camera
    at the low band."""
    from optsearch.f1.products import detect as DT
    from optsearch.f1.products.detvar import dense_mask
    m = np.nonzero(dense_mask(ctx["pr"]))[0]
    X, Y = subject_points(ctx["blocks"], p1)
    if not len(m):
        return np.zeros(0)
    sx, sy = X[m].ravel(), Y[m].ravel()
    g = ctx["ground"]
    sz = g(sx, sy) + p1.subj_h_m
    cz = g(sx, sy) + ctx["h_bands"][0]
    T1 = DT.transmittance(ctx["chm"], ctx["ci"], g, sx, sy, sz, sx, sy, cz, dataclasses.replace(p1, lad_kappa=1.0))
    return -np.log(np.maximum(T1, 1e-300))


def s_of(kappa, L, pd_open):
    return float(pd_open * np.mean(np.exp(-kappa * L)))


def solve(target, L, pd_open, hi=None, it=200):
    """kappa >= 0 with s(kappa) = target (s decreasing in kappa)."""
    if target >= pd_open:
        raise ValueError(f"target {target} >= pd_open {pd_open}: no kappa >= 0 reaches it")
    lo, hi = 0.0, hi or 1.0
    while s_of(hi, L, pd_open) > target:
        hi *= 2
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if s_of(mid, L, pd_open) > target else (lo, mid)
    return 0.5 * (lo + hi)


def tables(ctx, p1):
    from optsearch.f1.products import detect as DT
    return DT.block_tables(ctx["blocks"], ctx["chm"], ctx["ci"], ctx["ground"], ctx["prior"], ctx["h_bands"], p1)


def main(out, sites=SITES, progress=None):
    from optsearch.f1.params import P1
    from optsearch.f1.products import data as D
    D.F1_RAW = os.environ.get("OPTSEARCH_F1RAW_DIR") or os.path.join(out, "f1raw")
    os.makedirs(out, exist_ok=True)
    tick = progress or (lambda i, n, ph: None)
    n_steps, step = 2 * len(sites) + 1, 0
    t0 = time.time()
    rep = dict(prereg="E-ML2 FROZEN v2 (sha256 38545747)", anchor=ANCHOR, targets=TARGETS, pd_open=P1.pd_open,
               kappa_nominal=P1.lad_kappa, sites={})
    Ls, ctxs = [], {}
    for s in sites:                                   # (1) data check + nominal reproduction + crown paths
        c = site_ctx(s)
        q0, w0, v0 = tables(c, P1)
        same = bool(np.array_equal(q0.astype(np.float16), c["pr"]["q"]))
        rep["sites"][s] = dict(data_ok=c["data_ok"], nominal_q_bitwise=same,
                               nominal_q_maxabs=float(np.abs(q0.astype(np.float16).astype(np.float32)
                                                             - c["pr"]["q"].astype(np.float32)).max()),
                               nominal_vis_maxabs=float(np.abs(v0 - c["pr"]["vis_conf"].astype(np.float32)).max()))
        L = crown_path(c, P1)
        rep["sites"][s].update(n_dense_points=int(L.size), s_nominal_site=s_of(P1.lad_kappa, L, P1.pd_open)
                               if L.size else None)
        Ls.append(L)
        ctxs[s] = c
        step += 1
        tick(step, n_steps, "nominal")
    ok = all(v["data_ok"]["dtm"] and v["data_ok"]["chm"] and v["nominal_q_bitwise"] for v in rep["sites"].values())
    rep["checks_ok"] = ok
    L = np.concatenate(Ls)
    s0 = s_of(P1.lad_kappa, L, P1.pd_open)
    scale = 1.0 if abs(s0 - ANCHOR) < 1e-12 else s0 / ANCHOR
    tg = {k: v * scale for k, v in TARGETS.items()}
    kap = {k: solve(v, L, P1.pd_open) for k, v in tg.items()}
    rep.update(s_nominal=s0, n_dense_points=int(L.size), targets_used=tg, kappa=kap,
               s_check={k: s_of(kap[k], L, P1.pd_open) for k in kap})
    step += 1
    tick(step, n_steps, "kappa")
    if not ok:
        rep["error"] = "data or nominal-table check failed: no variants written"
        json.dump(rep, open(os.path.join(out, "pdvar.json"), "w"), indent=1, default=float)
        raise SystemExit(rep["error"])
    files = {}
    for s in sites:                                   # (2) variant tables; vis_conf nominal
        c = ctxs[s]
        for tag, k in kap.items():
            q, w, _ = tables(c, dataclasses.replace(P1, lad_kappa=k))
            f = os.path.join(out, f"{s}_a{AREA}_det_{tag}.npz")
            np.savez_compressed(f, q=q.astype(np.float16), qw=w, vis_conf=c["pr"]["vis_conf"], kappa=np.array(k),
                                s_target=np.array(tg[tag]))
            files[os.path.basename(f)] = hashlib.sha256(open(f, "rb").read()).hexdigest()
        step += 1
        tick(step, n_steps, "variants")
    rep.update(files=files, secs=time.time() - t0)
    json.dump(rep, open(os.path.join(out, "pdvar.json"), "w"), indent=1, default=float)
    json.dump(dict(pdvar_ok=1.0, s_nominal=s0, kappa_pd25=kap["pd25"], kappa_pd35=kap["pd35"]),
              open(os.path.join(out, "pdvar.metrics.json"), "w"))
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sites", default=",".join(SITES))
    a = ap.parse_args()
    from optsearch.learn.c3a_screen import progress
    main(a.out, tuple(a.sites.split(",")), progress)
