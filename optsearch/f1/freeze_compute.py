"""Compute the [FREEZE] fields of experiments/SIM-F1-claims/prereg.md from the 15-site products (procedure fixed in
the prereg; numbers only). Writes OUT/freeze.json and OUT/freeze_tables.md.

  python -I freeze_compute.py OUT [--kappa]       (--kappa: fit the D0099 kappa on E2b and build the dense2 tables)
Held-out WorldPacks are read from worldpacks_heldout (D0096 reuse).
"""
import json, os, sys
import numpy as np

RAW = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch")
DEV = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia",
       "E6a_superstition", "E6b_joshuatree"]
HO = ["E1d_whitemtns", "E2c_rainier", "E2d_trinity", "E3b_sierra", "E5c_hellscanyon", "E5d_redriver", "E6c_organ"]
TIPPING = ["E2b_olympic", "E5b_columbia"]


def point(site):
    from optsearch.f0 import world as W0
    W0.WP_DIR = os.path.join(RAW, "worldpacks_heldout" if site in HO else "worldpacks")
    W0.build_world.__defaults__[-1].clear()


def stand_table(site):
    from optsearch.f0.world import _load
    from optsearch.f1.products import data as D
    from optsearch.f1.products.build import F1P_DIR
    point(site)
    z = _load(site)
    meta = json.loads(str(z["meta_json"]))
    man = json.load(open(os.path.join(F1P_DIR, f"{site}_a75.json")))
    chm, ci = D.fetch_chm(site, meta, man["dtm"]["hw_km"])
    ix, iy = meta["ipp_utm"]
    r0, c0 = int(ci["y0"] - iy), int(ix - ci["x0"])
    win = np.asarray(chm[r0 - 300:r0 + 300, c0 - 300:c0 + 300]).astype(float)
    yy, xx = np.mgrid[-300:300, -300:300]
    disk = (xx ** 2 + yy ** 2) <= 300 ** 2
    win[win == 255] = 0
    cover = float((win[disk] > 5).mean())
    fallback = not (man["canopy_p95"] > 5.0)            # build.py fell back to 25 m when no CHM > 5 m in the sample
    cls = meta.get("cls", site[:2])
    stand_h = float(man["stand_h"])
    in_scope = cls in ("E1", "E2", "E5") and not fallback and stand_h >= 15.0 and cover >= 0.5
    return dict(site=site, cls=cls, stand_h=stand_h, cover_300m=cover, synthetic_stand=fallback,
                ipp_canopy_m=man["bases"]["ipp"]["canopy_m"], in_scope=bool(in_scope), heldout=site in HO)


def link_shares(site):
    from optsearch.f1.products.build import F1P_DIR
    z = np.load(os.path.join(F1P_DIR, f"{site}_a75_itm.npz"))
    st = json.loads(str(z["stats_json"]))
    dd = st["dd_band0_f2.4"]
    return dict(s_dd=dd["obstructed_share_short3km"], s_db=st["db_d0_band0_obstructed_share"],
                kwx_pos_obstructed=dd["obstructed"]["kwx_pos_frac"], kwx_pos_los=dd["los"]["kwx_pos_frac"],
                near_obs=z["near_obs_diff_f0"])


def link_agreement(sites, half):
    """Prereg 3 link-level agreement (pre-treatment, policy-independent): all area region pairs at <= 3 km plus all
    region-base pairs (clearing base), low band. F1 planner region P(up) and F0 region P(up), each converted to an
    equivalent path loss MAPL - sigma Phi^-1(P) with its own sigma; difference F1 - F0 in dB, up/down agreement and
    Cohen's kappa at P = 0.5, per half."""
    from scipy.special import ndtri
    from optsearch.f0 import world as W0
    from optsearch.f1.world import build_world
    from optsearch.f1.params import P1
    per = {}
    for s in sites:
        point(s)
        w0 = W0.build_world(s, 75, "static", base="clearing")
        w1 = build_world(s, 75, "static", base="clearing")
        R = w0.R
        xy = np.asarray(w0.reg_xy[:R], float)
        d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
        iu = np.triu_indices(R, 1)
        m = d[iu] <= 3.0
        s0 = float(json.loads(str(W0._load(s)["meta_json"]))["link"]["sigma_db"])
        eq = lambda p_, mapl, sg: mapl - sg * ndtri(np.clip(p_, 1e-9, 1 - 1e-9))
        P0 = np.r_[np.asarray(w0.p_rr[0, :R, :R], float)[iu][m], np.asarray(w0.p_rb[0, :R], float)]
        P1_ = np.r_[np.asarray(w1.p_rr[0, :R, :R], float)[iu][m], np.asarray(w1.p_rb[0, :R], float)]
        per[s] = dict(d=eq(P1_, P1.mapl_mesh_db, P1.sigma_db) - eq(P0, P1.mapl_mesh_db, s0), u0=P0 >= 0.5, u1=P1_ >= 0.5)
    out = {}
    for h in ("los", "obstructed"):
        ss = [s for s in sites if half[s] == h]
        dd = np.concatenate([per[s]["d"] for s in ss])
        u0 = np.concatenate([per[s]["u0"] for s in ss]); u1 = np.concatenate([per[s]["u1"] for s in ss])
        po = float((u0 == u1).mean())
        pe = float(u0.mean() * u1.mean() + (1 - u0.mean()) * (1 - u1.mean()))
        out[h] = dict(n_links=int(len(dd)), median_db=float(np.median(dd)), p10_db=float(np.percentile(dd, 10)),
                      p90_db=float(np.percentile(dd, 90)), updown_agree=po, cohen_kappa=(po - pe) / (1 - pe) if pe < 1 else None)
    return out


def main(out, kappa=False, only_links=False):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    os.environ.setdefault("OPTSEARCH_EVAL_TOKEN", "D0096")
    os.makedirs(out, exist_ok=True)
    sites = DEV + HO
    stands = [stand_table(s) for s in sites]
    shares = {s: link_shares(s) for s in sites}
    # LOS / obstructed split: mean rank of s_dd and s_db; obstructed half = 8 highest (median site included)
    rd = np.argsort(np.argsort([shares[s]["s_dd"] for s in sites]))
    rb = np.argsort(np.argsort([shares[s]["s_db"] for s in sites]))
    comb = (rd + rb) / 2.0
    order = np.argsort(-comb, kind="stable")
    half = {sites[i]: ("obstructed" if k < 8 else "los") for k, i in enumerate(order)}
    # plausible range: [-P90, -P10] of pooled (ITM - Bullington) on near-threshold obstructed pairs; pess edge >= +5
    pooled = np.concatenate([shares[s]["near_obs"] for s in sites])
    p10, p90 = (float(x) for x in np.percentile(pooled, [10, 90]))
    edge_opt = float(np.round(min(-p90, -5.0)))
    edge_pess = float(np.round(max(-p10, 5.0)))
    # D0099 effective dense-canopy sweep width
    from optsearch.f1.products import detvar as DV
    weff = []
    for s in sites:
        point(s)
        weff.append(DV.report(s))
    fr = dict(sites=sites, dev=DEV, heldout=HO, tipping=TIPPING, in_scope=[t["site"] for t in stands if t["in_scope"]],
              stands=stands, los_half=half,
              link_shares={s: {k: v for k, v in shares[s].items() if k != "near_obs"} for s in sites},
              plausible=dict(n_pairs=int(len(pooled)), p10=p10, p90=p90, edge_opt=edge_opt, edge_pess=edge_pess,
                             note="model-to-model (ITM vs P.526 Bullington) on one surface, not error vs reality"),
              edge_opt=edge_opt, edge_pess=edge_pess, w_eff=weff)
    fr["link_agreement"] = link_agreement(sites, half)
    if kappa:
        point("E2b_olympic")
        k = DV.fit_kappa("E2b_olympic")
        fr["dense2"] = dict(fit=k)
        fr["dense2"]["sites"] = []
        for s in sites:
            point(s)
            fr["dense2"]["sites"].append(DV.build_variant(s, k["kappa"]))
    json.dump(fr, open(os.path.join(out, "freeze.json"), "w"), indent=1, default=float)
    with open(os.path.join(out, "freeze_tables.md"), "w") as f:
        f.write("| site | class | held-out | stand_h (m) | CHM>5 m cover within 300 m | synthetic stand | IPP canopy (m) | in scope (iii) | s_dd | s_db | half | W_eff dense (m) |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for t, w in zip(stands, weff):
            s = t["site"]
            f.write(f"| {s} | {t['cls']} | {t['heldout']} | {t['stand_h']:.1f} | {t['cover_300m']:.2f} | {t['synthetic_stand']} | "
                    f"{t['ipp_canopy_m']:.0f} | {t['in_scope']} | {shares[s]['s_dd']:.2f} | {shares[s]['s_db']:.2f} | {half[s]} | "
                    f"{w['w_eff_dense_median_m'] if w['w_eff_dense_median_m'] is not None else '-'} |\n")
        f.write(f"\nPlausible range (pooled, {len(pooled)} near-threshold obstructed pairs): P10 {p10:.1f}, P90 {p90:.1f} dB of "
                f"(ITM - Bullington) -> EDGE_OPT {edge_opt:+.0f} dB, EDGE_PESS {edge_pess:+.0f} dB (obstructed links only).\n")
    return fr


if __name__ == "__main__":
    main(sys.argv[1], kappa="--kappa" in sys.argv)


def add_link_agreement(out):
    """Add link_agreement to an existing freeze.json (same procedure; used after the first freeze-number pass)."""
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    os.environ.setdefault("OPTSEARCH_EVAL_TOKEN", "D0096")
    f = os.path.join(out, "freeze.json")
    fr = json.load(open(f))
    fr["link_agreement"] = link_agreement(fr["sites"], fr["los_half"])
    json.dump(fr, open(f, "w"), indent=1, default=float)
    return fr["link_agreement"]
