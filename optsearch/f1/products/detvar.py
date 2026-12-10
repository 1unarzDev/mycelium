"""D0099: effective dense-canopy sweep width and the 'dense2' detection variant.

W_eff (m) of a block = mean over latent samples of the per-sweep detection probability q (low band, cruise) x the lane
spacing (swath at the low band): the lateral-range integral for a lane sweep that covers the block exactly once.
Dense blocks: canopy at the block centre >= 15 m and confirm-look visibility < 0.5 (operational stand-in for
'gap fraction < 0.2'). Compared with the published 17-36 m (leaf-on conifer, ground searchers; LIT_F_pod).
'dense2': crown extinction kappa lowered (fixed on E2b by bisection) until the median dense-block W_eff doubles
(capped at the swath); detection tables recomputed for every block with that kappa ->
F1P_DIR/<site>_a<area>_det_dense2.npz (q, qw, vis_conf); world.build_world(detect='dense2') uses them.
"""
import dataclasses, json, os
import numpy as np


def dense_mask(pr):
    return (pr["blk_canopy"] >= 15.0) & (pr["vis_conf"] < 0.5)


def w_eff(q, h_low, p1):
    from optsearch.f1.products.detect import swath_m
    return q[:, :, 1].astype(float).mean(1) * swath_m(h_low, p1)


def report(site, area=75):
    from optsearch.f1.params import P1
    from optsearch.f1.products.build import F1P_DIR
    pr = dict(np.load(os.path.join(F1P_DIR, f"{site}_a{area}.npz")))
    m = dense_mask(pr)
    we = w_eff(pr["q"], float(pr["h_bands"][0]), P1)
    return dict(site=site, n_dense=int(m.sum()), frac_dense=float(m.mean()),
                w_eff_dense_median_m=float(np.median(we[m])) if m.any() else None,
                w_eff_dense_iqr_m=[float(x) for x in np.percentile(we[m], [25, 75])] if m.any() else None,
                w_eff_all_median_m=float(np.median(we)), published_m=[17, 36])


def _tables(site, area, p1, idx=None):
    from optsearch.f0.world import _load
    from optsearch.f1.products import data as D, links as LK, detect as DT
    from optsearch.f1.products.build import F1P_DIR, canopy10
    pr = dict(np.load(os.path.join(F1P_DIR, f"{site}_a{area}.npz")))
    man = json.loads(str(pr["manifest_json"]))
    z = _load(site)
    meta = json.loads(str(z["meta_json"]))
    hw = man["dtm"]["hw_km"]
    dtm, di = D.fetch_dtm(site, meta, hw)
    chm, ci = D.fetch_chm(site, meta, hw)
    surf = LK.Surface(dtm, di, np.zeros((2, 2), np.float32), di)
    ix, iy = meta["ipp_utm"]
    bxy = pr["blk_xy"].astype(float)
    if idx is not None:
        bxy = bxy[idx]
    o = meta["outer"]
    prior_fun = lambda x, y: LK.Surface._bil(z["prior"].astype(np.float32), dict(x0=o["x0"], y0=o["y0"], res=o["res"]), x, y)
    q, w, v = DT.block_tables(np.stack([bxy[:, 0] * 1000 + ix, bxy[:, 1] * 1000 + iy], 1), chm, ci, surf.ground,
                              prior_fun, tuple(float(h) for h in pr["h_bands"]), p1)
    return q, w, v, pr


def fit_kappa(site="E2b_olympic", area=75, n_sub=120, seed=0):
    """Bisection on kappa so that the median dense-block W_eff doubles (on a fixed random subset of dense blocks)."""
    from optsearch.f1.params import P1
    pr = dict(np.load(os.path.join(__import__("optsearch.f1.products.build", fromlist=["F1P_DIR"]).F1P_DIR, f"{site}_a{area}.npz")))
    m = np.nonzero(dense_mask(pr))[0]
    idx = np.random.default_rng(seed).choice(m, min(n_sub, len(m)), replace=False)
    from optsearch.f1.products.detect import swath_m
    cap = swath_m(float(pr["h_bands"][0]), P1)
    base = float(np.median(w_eff(pr["q"][idx], float(pr["h_bands"][0]), P1)))
    target = min(2 * base, cap)
    lo, hi = 0.0, P1.lad_kappa
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        q, _, _, _ = _tables(site, area, dataclasses.replace(P1, lad_kappa=mid), idx)
        we = float(np.median(w_eff(q, float(pr["h_bands"][0]), P1)))
        if we > target:
            lo = mid
        else:
            hi = mid
    return dict(kappa=0.5 * (lo + hi), base_w_eff=base, target=target, cap=cap, n_sub=len(idx))


def build_variant(site, kappa, area=75, tag="dense2"):
    from optsearch.f1.params import P1
    from optsearch.f1.products.build import F1P_DIR
    q, w, v, pr = _tables(site, area, dataclasses.replace(P1, lad_kappa=kappa))
    np.savez_compressed(os.path.join(F1P_DIR, f"{site}_a{area}_det_{tag}.npz"), q=q.astype(np.float16), qw=w, vis_conf=v,
                        kappa=np.array(kappa))
    return dict(site=site, kappa=kappa, w_eff_dense_median_m=float(np.median(w_eff(q, float(pr["h_bands"][0]), P1)[dense_mask(pr)]))
                if dense_mask(pr).any() else None)
