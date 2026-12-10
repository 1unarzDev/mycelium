"""Fit det_model_v1.json from the score CSVs in results/detector/scores/.

  python -I optsearch/detfit/fit_model.py [--thr 0.25] [--n_boot 200]

Model per modality (the simulator's interface, optsearch/world/detect.py):
  logit p_frame = b0 + b_logpx*ln(px) + b_vis*vis + b_blur*blur_px + b_contrast*(contrast_C - 10)
px = sqrt(GT box area) in pixels at the detector input, vis = visible fraction, blur_px = linear motion-blur length at
the detector input. y = 1 when a detection with confidence >= thr matches the person (IoU >= 0.3 or centre inside box).
Each dataset gets equal total weight; CIs are percentile bootstraps that resample whole sequences/flights/sites.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
import fitlib as F  # noqa: E402

S = os.path.join(C.RESULTS, "scores")
AOS_OPEN_FIT = ["aos_O1", "aos_O2", "aos_O3", "aos_O4"]   # O5/O6: low-contrast subjects, reported separately
TERMS = [("b_logpx", lambda d: np.log(np.maximum(d.px, 1.0))), ("b_vis", lambda d: d.vis), ("b_blur", lambda d: d.blur_px)]
EXT_TERMS = TERMS + [("b_blur_over_px", lambda d: d.blur_px / np.maximum(d.px, 1.0))]


def load(pattern, kind="gt"):
    fs = sorted(glob.glob(os.path.join(S, f"{pattern}_{kind}.csv")))
    if not fs:
        return pd.DataFrame()
    out = []
    for f in fs:
        d = pd.read_csv(f, low_memory=False)
        d["run"] = os.path.basename(f)[: -len(f"_{kind}.csv")]
        out.append(d)
    return pd.concat(out, ignore_index=True)


def eq_weights(df, key="dataset"):
    n = df.groupby(key)[key].transform("size")
    return (len(df) / df[key].nunique()) / n


def fit_weighted(df, y, terms, n_boot, seed=0):
    """IRLS with per-dataset equal weights; cluster bootstrap by seq."""
    X, names = F.design(df, terms)
    w = eq_weights(df).to_numpy()
    yv = np.asarray(y, float)
    est = F.irls(X, yv, w)
    rng = np.random.default_rng(seed)
    g = df["seq"].to_numpy()
    ug = np.unique(g)
    idx = {k: np.flatnonzero(g == k) for k in ug}
    B = []
    for _ in range(n_boot):
        ii = np.concatenate([idx[k] for k in rng.choice(ug, len(ug), replace=True)])
        B.append(F.irls(X[ii], yv[ii], w[ii]))
    B = np.array(B)
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    return {n: [float(e), float(a), float(b)] for n, e, a, b in zip(names, est, lo, hi)}, X, names


def intercept_offset(df, y, coefs, terms):
    """Refit only the intercept for one dataset with the slopes fixed: the site's own operating point."""
    X, names = F.design(df, terms)
    slope = np.array([coefs[n][0] for n in names[1:]])
    off = X[:, 1:] @ slope
    b = coefs["b0"][0]
    for _ in range(200):
        p = 1 / (1 + np.exp(-np.clip(b + off, -30, 30)))
        step = np.clip(np.sum(y - p) / (np.sum(p * (1 - p)) + 1e-9), -1.0, 1.0)
        b += step
        if abs(step) < 1e-8:
            break
    return float(b)


def roc_table(gt, img, thrs=(0.1, 0.25, 0.5)):
    rows = []
    for t in thrs:
        r, rci = F.recall_ci(gt.score, gt.seq, t) if len(gt) else (np.nan, [np.nan, np.nan])
        fa = F.fa_summary(img, t) if len(img) else {}
        rows.append(dict(thr=t, recall=r, recall_ci=rci, persons=int(len(gt)), **fa))
    return rows


def describe(df):
    return dict(px_range=[float(np.nanpercentile(df.px, 2)), float(np.nanpercentile(df.px, 98))],
                px_median=float(np.nanmedian(df.px)), vis_range=[float(df.vis.min()), float(df.vis.max())],
                blur_range=[float(df.blur_px.min()), float(df.blur_px.max())], persons=int(len(df)),
                groups=int(df.seq.nunique()))


def track_block():
    """The `track` entry of det_model_v1.json, built from track_v1.json (track.py analyze)."""
    tf = os.path.join(C.RESULTS, "track_v1.json")
    if not os.path.exists(tf):
        return None
    tr = json.load(open(tf))
    pdk = tr["per_detector"]
    th = pdk.get("aos__hituavft__w640", {})
    fo = th.get("by_context", {}).get("forest", {})
    fw = {w["k"]: w for w in fo.get("windows", [])}
    wM = fw.get(tr["M"], {})
    keep_w = ("k", "p_persist_clutter", "p_persist_clutter_ci", "n_fp_clutter", "p_persist_clutter_any_height",
              "p_persist_clutter_any_height_ci", "p_persist_all_fp", "p_persist_all_fp_ci", "n_fp_all_fp",
              "p_look", "p_look_ci", "true_confirm_given_hit", "true_confirm_given_hit_ci",
              "true_confirm_if_independent", "true_track_recall", "true_track_recall_ci", "n_true_track_recall",
              "p_any_hit_in_1pk", "p_any_hit_in_1pk_ci", "p_any_hit_if_independent")
    slim = lambda ws: [{k: w.get(k) for k in keep_w if k in w} for w in ws]  # noqa: E731
    per_site = []
    for e in th.get("per_site", []):
        ws = {w["k"]: w for w in e.get("windows", [])}.get(tr["M"], {})
        per_site.append(dict(site=e["site"], extra=e["extra"], frames=e["frames"],
                             spacing_m=e["spacing"].get("spacing_m_median"),
                             fa_clutter_per_frame=e["fa_clutter_per_frame"], fa_per_frame=e["fa_per_frame"],
                             p_persist=ws.get("p_persist_clutter"), p_persist_ci=ws.get("p_persist_clutter_ci"),
                             n_fp_clutter=ws.get("n_fp_clutter"), p_look=ws.get("p_look"),
                             true_track_recall=ws.get("true_track_recall"),
                             true_track_recall_ci=ws.get("true_track_recall_ci"),
                             true_confirm_given_hit=ws.get("true_confirm_given_hit")))
    return dict(
        M=tr["M"], thr=tr["thr"], rule=tr["rule"],
        p_persist=wM.get("p_persist_clutter"), p_persist_ci=wM.get("p_persist_clutter_ci"),
        per_site=per_site,
        true_track_recall=wM.get("true_track_recall"), true_track_recall_ci=wM.get("true_track_recall_ci"),
        true_confirm_given_hit=wM.get("true_confirm_given_hit"),
        true_confirm_given_hit_ci=wM.get("true_confirm_given_hit_ci"),
        p_persist_any_height=wM.get("p_persist_clutter_any_height"),
        p_persist_any_height_ci=wM.get("p_persist_clutter_any_height_ci"),
        fa_clutter_per_frame=fo.get("fa_clutter_per_frame"), fa_per_frame_all=fo.get("fa_per_frame"),
        spacing_m=fo.get("spacing_m_median"),
        by_window=slim(fo.get("windows", [])),
        by_context={c: {k: (slim(v) if k == "windows" else v) for k, v in d.items()}
                    for c, d in th.get("by_context", {}).items()},
        by_detector={k: dict(modality=v["modality"], registration=v["registration"],
                             near_gt_share=v.get("near_gt_share"),
                             registration_error_px_median=v.get("registration_error_px_median"),
                             registration_error_px_p90=v.get("registration_error_px_p90"),
                             windows=slim(v.get("windows", [])),
                             by_context={c: {kk: (slim(vv) if kk == "windows" else vv) for kk, vv in d.items()}
                                         for c, d in v.get("by_context", {}).items()},
                             per_site_spacing={e["site"]: e["spacing"] for e in v["per_site"]})
                     for k, v in pdk.items()},
        source="Top-level values: thermal (HIT-UAV fine-tuned YOLO11s at 640 px) on AOS forest sites F0-F7 "
               "(30-35 m AGL, nadir, consecutive frames ~1.1 m of camera travel apart, i.e. ~1 look per metre). "
               "by_window gives k = 1, 2, 5, 10, 15 covered looks; by_context adds open field; by_detector adds "
               "WiSARD RGB (few false alarms; no altitude metadata, so spacing only in px).",
        definitions=f"Window k = the next k frames whose field of view covers the same ground spot after "
                    "registration. p_persist(k): share of 'clutter' false alarms (unmatched detections >= 3 "
                    "sqrt(GT area) from every labelled person) with another detection within r of their projected "
                    "ground position in the window (only false alarms with >= k covering frames registered). "
                    f"Unmatched detections close to a person (part/duplicate hits, "
                    f"{100 * (th.get('near_gt_share') or 0):.0f}% of thermal FPs) are excluded because "
                    "investigating them finds the person (p_persist_all_fp includes them). any_height: the object "
                    "may sit up to 0.6 x AGL above ground (canopy parallax). true_confirm_given_hit(k): P(>= 1 hit "
                    "in the window | person hit at look 0). true_track_recall(k): P(hit at look 0 and >= 1 hit in "
                    "the window) per covered look. p_any_hit_in_1pk: P(>= 1 hit in looks 0..k), with the value "
                    "independent looks would give. CIs: cluster bootstrap over sites (per site: blocks of 20 "
                    "frames). fa_clutter_per_frame: clutter false alarms per 640-px frame (~31 x 31 m).",
        note="Forest clutter is transient (p_persist 0.06-0.09 for k = 1-15, ~0.2 allowing canopy height), so "
             "the sim's assumed 0.1 holds for a ground-plane tracker under canopy-filtered thermal. Open-field "
             "clutter is static warm ground objects and persists (0.7 at k=1 to 0.95 at k=15): track confirmation "
             "does not reject it. True-person looks are positively correlated in forest: P(>= 1 hit in 6 looks) "
             "= 0.72 vs 0.94 if looks were independent, 0.88 vs 1.00 in 16 looks; the sim should not treat "
             "repeat looks at the same spot as independent draws.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.25)
    ap.add_argument("--n_boot", type=int, default=200)
    a = ap.parse_args()
    thr = a.thr
    out = dict(model="det_model_v1", threshold=thr, sim_coeffs={}, sim_coeffs_ci={}, site_spread={}, roc={},
               fit_detail={}, extended={}, checks={})

    # ---------------- thermal ----------------
    other_w = lambda d: d[~d.run.str.contains("__w640__")] if len(d) else d  # noqa: E731
    th = pd.concat([load("hituav-heldout__hituavft__w640__b*__o*"),
                    other_w(load("hituav-heldout__hituavft__w*__b0__o0")),
                    load("aos-img-open__hituavft__w640__b*__o*"),
                    other_w(load("aos-img-open__hituavft__w*__b0__o0")),
                    load("aos-img__hituavft__w640__b0__o0").query("seq in @AOS_OPEN_FIT or seq.str.match('aos_F')",
                                                                  engine="python")],
                   ignore_index=True)
    th["dataset"] = np.where(th.seq.str.match("aos_F"), "aos_forest",
                             np.where(th.dataset == "aos", "aos_open", th.dataset))
    # real thermal visibility for AOS persons: warm-pixel fraction proxy (warmfrac.py); HIT-UAV persons are in the open
    wf = pd.read_csv(os.path.join(S, "aos_warmfrac.csv"))[["image", "gt", "vis_warm"]]
    th = th.merge(wf, on=["image", "gt"], how="left")
    is_aos = th.dataset.str.startswith("aos")
    th["vis_syn"] = th.vis
    th.loc[is_aos, "vis"] = (1 - th.occ_synth[is_aos]) * th.vis_warm[is_aos]
    th = th[np.isfinite(th.vis)]
    real = th[th.occ_synth == 0].copy()          # primary fit: real visibility only (no synthetic occluders)
    yt = (real.score >= thr).astype(float).to_numpy()
    ct, _, _ = fit_weighted(real, yt, TERMS, a.n_boot)
    cte, _, _ = fit_weighted(real, yt, EXT_TERMS + [("b_angle_deg", lambda d: d.angle_deg.fillna(0.0))],
                             max(50, a.n_boot // 4))
    syn = th[~th.dataset.eq("aos_forest")].copy()
    syn["vis"] = syn.vis_syn
    cts, _, _ = fit_weighted(syn, (syn.score >= thr).astype(float).to_numpy(), TERMS, max(50, a.n_boot // 4))
    # leave-one-forest-site-out: refit without the site, predict its single-frame recall
    loso = []
    for sid in sorted(real[real.dataset == "aos_forest"].seq.unique()):
        tr, te = real[real.seq != sid], real[(real.seq == sid)]
        X, names = F.design(tr, TERMS)
        beta = F.irls(X, (tr.score >= thr).astype(float).to_numpy(), eq_weights(tr).to_numpy())
        Xt, _ = F.design(te, TERMS)
        loso.append(dict(site=sid, observed=float((te.score >= thr).mean()),
                         predicted=float(np.mean(1 / (1 + np.exp(-(Xt @ beta))))), persons=int(len(te)),
                         mean_vis_warm=float(te.vis.mean())))
    out["checks"]["thermal_leave_one_forest_site_out"] = loso
    out["checks"]["thermal_vis_synthetic_occluders"] = dict(
        coefs=cts, note="Same thermal data but visibility from synthetic background-texture occluders on open-field "
        "persons (no forest rows). Synthetic occluders barely hurt until 75 % cover, so this b_vis is far weaker than "
        "real canopy occlusion implies; it is NOT used for sim_coeffs.")
    out["fit_detail"]["thermal"] = dict(
        detector="yolo11s COCO-pretrained, fine-tuned on HIT-UAV (person only) training days; best val epoch of 46 "
                 "(run stopped by the host OOM guard)",
        input="native frame (HIT-UAV 640x512, AOS 512x512) plus controlled downscaled copies (HIT-UAV 480/320, "
              "AOS open 384/256/192 px) to vary pixels on target on the same persons",
        vis="HIT-UAV: 1 (urban, open). AOS: warm-pixel visible-fraction proxy vis_warm (warmfrac.py), so the vis "
            "term is identified from real canopy occlusion (AOS forest F0-F7 single frames)",
        data=describe(real), datasets=sorted(real.dataset.unique()), runs=sorted(real.run.unique()))
    # ---------------- rgb ----------------
    rg = pd.concat([load("visdrone__yolo11s__w*__b*__o*")], ignore_index=True)
    rg = rg[np.isfinite(rg.vis)]
    yr = (rg.score >= thr).astype(float).to_numpy()
    cr, _, _ = fit_weighted(rg, yr, TERMS, a.n_boot)
    cre, _, _ = fit_weighted(rg, yr, EXT_TERMS, max(50, a.n_boot // 4))
    out["fit_detail"]["rgb"] = dict(detector="yolo11s COCO-pretrained (off the shelf, person class)",
                                    input="long side resized to 640 (and 1280 for the px-range run)",
                                    data=describe(rg), datasets=sorted(rg.dataset.unique()), runs=sorted(rg.run.unique()))
    # occlusion bins as categories (checks linearity of the vis term on real labels)
    base = rg[(rg.blur_px == 0) & (rg.occ_synth == 0)].copy()
    for b in (1, 2):
        base[f"occ{b}"] = (base.occ_bin.astype(str) == str(b)).astype(float)
    cb, _, _ = fit_weighted(base, (base.score >= thr).astype(float).to_numpy(),
                            [TERMS[0], ("b_occ_partial", lambda d: d.occ1), ("b_occ_heavy", lambda d: d.occ2)],
                            max(50, a.n_boot // 4))
    syn = rg[(rg.blur_px == 0) & (rg.occ_bin.astype(str) == "0")]
    cs, _, _ = fit_weighted(syn, (syn.score >= thr).astype(float).to_numpy(), TERMS[:2], max(50, a.n_boot // 4))
    crl, _, _ = fit_weighted(base, (base.score >= thr).astype(float).to_numpy(), TERMS[:2], max(50, a.n_boot // 4))
    out["checks"]["rgb_vis_real_vs_synthetic"] = dict(
        real_occlusion_labels=crl, synthetic_occlusion_on_unoccluded=cs, occlusion_bins=cb,
        note="VisDrone real labels (bins mapped to vis 0.95/0.75/0.25) vs synthetic background-texture occluders "
             "pasted on unoccluded persons; similar b_vis supports using synthetic occlusion for thermal.")

    # ---------------- false alarms (per look) and site spread ----------------
    def fa_of(pattern, query=None):
        d = load(pattern, "img")
        if query is not None and len(d):
            d = d[d.seq.str.match(query)]
        return d

    sites = {
        "thermal": [
            ("hituav_heldout_days (in-domain, urban, 60-130 m)", "hituav-heldout__hituavft__w640__b0__o0", None),
            ("aos_open_field (cross-dataset, 30-35 m nadir, vis~1)", "aos-img__hituavft__w640__b0__o0", r"aos_O[1-4]"),
            ("aos_open_lowcontrast (O5/O6 subjects with weak thermal signature)", "aos-img__hituavft__w640__b0__o0",
             r"aos_O[56]"),
            ("aos_forest (cross-dataset, 30-35 m nadir through canopy)", "aos-img__hituavft__w640__b0__o0", r"aos_F"),
            ("wisard_ir (cross-dataset, wilderness WA, 20-120 m)", "wisard-thermal__hituavft__w640__b0__o0", None),
        ],
        "rgb": [
            ("visdrone (urban, varied altitude/angle, real occlusion labels)", "visdrone__yolo11s__w640__b0__o0", None),
            ("wisard_vis_under (below canopy, oblique; 1 flight)", "wisard-rgb__yolo11s__w640__b0__o0", "|under"),
            ("wisard_vis_trail (low over forest trails/roads)", "wisard-rgb__yolo11s__w640__b0__o0", "|trail"),
            ("wisard_vis_canopy (above/through canopy)", "wisard-rgb__yolo11s__w640__b0__o0", "|canopy"),
            ("wisard_vis_open (field/snow)", "wisard-rgb__yolo11s__w640__b0__o0", "|open"),
            ("wisard_vis_all at 640-px input", "wisard-rgb__yolo11s__w640__b0__o0", None),
            ("wisard_vis_all at 1280-px input", "wisard-rgb__yolo11s__w1280__b0__o0", None),
            ("wisard_vis_all at 1920-px input", "wisard-rgb__yolo11s__w1920__b0__o0", None),
        ],
    }
    def spread(lst, coef):
        entries, rocs = [], {}
        for name, run, q in lst:
            gt, img = load(run), load(run, "img")
            if q is not None and q.startswith("|"):          # WiSARD view tag stored at the end of `extra`
                gt = gt[gt.extra.astype(str).str.endswith(q)] if len(gt) else gt
                img = img[img.extra.astype(str).str.endswith(q)] if len(img) else img
            elif q is not None:
                gt = gt[gt.seq.str.match(q)] if len(gt) else gt
                img = img[img.seq.str.match(q)] if len(img) else img
            if not len(img):
                entries.append(dict(site=name, status="not run / data unavailable"))
                continue
            vis_src = None
            if len(gt):
                gt = gt.copy()
                gt["vis"] = gt.vis.fillna(1.0)
                if run.startswith("aos-img"):
                    gt = gt.merge(wf, on=["image", "gt"], how="left")
                    gt["vis"] = gt.vis_warm.fillna(1.0)
                    vis_src = "vis_warm proxy"
            roc = roc_table(gt, img)
            rocs[name] = roc
            op = [r for r in roc if r["thr"] == thr][0]
            entry = dict(site=name, run=run, recall=op["recall"], recall_ci=op["recall_ci"], persons=op["persons"],
                         fa_per_frame=op.get("fp_per_frame"), fa_per_frame_ci=op.get("fp_per_frame_ci"),
                         fa_per_1000m2=op.get("fp_per_1000m2"), frames=op.get("frames"))
            if len(gt):
                b = intercept_offset(gt, (gt.score >= thr).astype(float).to_numpy(), coef, TERMS)
                entry.update(b0_site=b, b0_offset=b - coef["b0"][0], px_median=float(gt.px.median()),
                             vis_assumed=vis_src or ("label" if gt.vis_label.notna().any() else "1.0 (unknown)"),
                             vis_mean=float(gt.vis.mean()))
            entries.append(entry)
        return entries, rocs

    coefs = {"thermal": ct, "rgb": cr}
    for mod, lst in sites.items():
        out["site_spread"][mod], out["roc"][mod] = spread(lst, coefs[mod])

    # ---------------- rgb, top-down fine-tuned detector (VisDrone train -> person) ----------------
    rf = load("visdrone__visdroneft__w*__b*__o*")
    if len(rf):
        rf = rf[np.isfinite(rf.vis)]
        yf = (rf.score >= thr).astype(float).to_numpy()
        cf, _, _ = fit_weighted(rf, yf, TERMS, a.n_boot)
        ft_sites = [(n.replace("yolo11s", "visdroneft"), r.replace("__yolo11s__", "__visdroneft__"), q)
                    for n, r, q in sites["rgb"]]
        ft_spread, ft_roc = spread(ft_sites, cf)
        fa, faci, fasite = None, [None, None], None
        for e in ft_spread:
            if e["site"].startswith("wisard_vis_all at 640") and e.get("fa_per_frame") is not None:
                fa, faci, fasite = e["fa_per_frame"], e["fa_per_frame_ci"], e["site"]
        out["sim_coeffs_rgb_ft"] = dict(
            b0=cf["b0"][0], b_logpx=cf["b_logpx"][0], b_vis=cf["b_vis"][0], b_blur=cf["b_blur"][0], b_contrast=0.0,
            fa_per_look=fa,
            ci=dict(b0=cf["b0"][1:], b_logpx=cf["b_logpx"][1:], b_vis=cf["b_vis"][1:], b_blur=cf["b_blur"][1:],
                    b_contrast=[0.0, 0.0], fa_per_look=faci),
            fa_per_look_source=fasite, site_spread=ft_spread, roc=ft_roc,
            detector="YOLO11s fine-tuned on VisDrone2019-DET train (pedestrian+people -> person; category-0 "
                     "ignore regions masked; 10% of train sequences held out for early stopping)",
            fit_data=dict(describe(rf), runs=sorted(rf.run.unique())),
            note="Same model form and threshold as sim_coeffs.rgb. Fit on VisDrone val+test-dev (never seen in "
                 "training); WiSARD rows are cross-dataset tests. Use b0_site of the matching WiSARD view for "
                 "above-canopy / open / trail RGB.")

    # per-site AOS forest check: implied mean visible fraction from the thermal model
    gt = load("aos-img__hituavft__w640__b0__o0")
    chk = []
    if len(gt):
        for sid, g in gt[gt.seq.str.match("aos_F")].groupby("seq"):
            r = float((g.score >= thr).mean())
            z0 = ct["b0"][0] + ct["b_logpx"][0] * np.log(g.px).mean()
            vis_imp = (np.log(max(r, 1e-4) / max(1 - r, 1e-4)) - z0) / ct["b_vis"][0]
            chk.append(dict(site=sid, forest=g.extra.iloc[0], recall=r, persons=len(g), px_median=float(g.px.median()),
                            implied_mean_vis=float(vis_imp)))
    ref = load("aos-img__aosyolov3__w640__b0__o0")
    if len(ref):
        for c in chk:
            g = ref[ref.seq == c["site"]]
            c["recall_aos_authors_yolov3_in_domain"] = float((g.score >= thr).mean()) if len(g) else None
    out["checks"]["aos_forest_single_frame"] = chk
    wb = load("wisard-rgb__yolo11s__w640__b*__o0")
    if len(wb):
        wb = wb[wb.extra.astype(str).str.endswith(("|trail", "|under"))]
        out["checks"]["rgb_blur_wisard_trail_under"] = [
            dict(blur_px=float(b), recall=float((g.score >= thr).mean()), persons=int(len(g)), px_median=float(g.px.median()),
                 predicted=float(np.mean(F.predict({k: v[0] for k, v in cr.items()}, g.assign(vis=1.0), TERMS))))
            for b, g in wb.groupby("blur_px")]
    coco_th = load("hituav-heldout__yolo11s__w640__b0__o0")
    coco_aos = load("aos-img__yolo11s__w640__b0__o0")
    out["checks"]["coco_offtheshelf_on_thermal"] = dict(
        hituav_heldout_recall=float((coco_th.score >= thr).mean()) if len(coco_th) else None,
        aos_all_sites_recall=float((coco_aos.score >= thr).mean()) if len(coco_aos) else None,
        note="COCO-only weights almost never fire on nadir thermal persons; thermal needs a fine-tuned detector.")

    # ---------------- sim interface ----------------
    def pick_fa(mod):
        prefer = {"thermal": "aos_forest", "rgb": "wisard_vis_all at 640"}[mod]
        fall = {"thermal": "aos_open_field", "rgb": "visdrone"}[mod]
        for key in (prefer, fall):
            for e in out["site_spread"][mod]:
                if e["site"].startswith(key) and e.get("fa_per_frame") is not None:
                    return e["fa_per_frame"], e["fa_per_frame_ci"], e["site"]
        return None, [None, None], None

    for mod, c in (("thermal", ct), ("rgb", cr)):
        fa, faci, fasite = pick_fa(mod)
        out["sim_coeffs"][mod] = dict(b0=c["b0"][0], b_logpx=c["b_logpx"][0], b_vis=c["b_vis"][0],
                                      b_blur=c["b_blur"][0], b_contrast=0.0, fa_per_look=fa)
        out["sim_coeffs_ci"][mod] = dict(b0=c["b0"][1:], b_logpx=c["b_logpx"][1:], b_vis=c["b_vis"][1:],
                                         b_blur=c["b_blur"][1:], b_contrast=[0.0, 0.0], fa_per_look=faci)
        out["fit_detail"][mod]["fa_per_look_source"] = fasite
    # other operating points: point fits of the same model at thresholds 0.1 and 0.5 (FA per frame from the same sites)
    out["operating_points"] = {}
    for mod, d in (("thermal", real), ("rgb", rg)):
        out["operating_points"][mod] = {}
        for t in (0.1, 0.25, 0.5):
            X, names = F.design(d, TERMS)
            beta = F.irls(X, (d.score >= t).astype(float).to_numpy(), eq_weights(d).to_numpy())
            src = out["fit_detail"][mod].get("fa_per_look_source")
            fa = None
            if src and src in out["roc"][mod]:
                fa = [r["fp_per_frame"] for r in out["roc"][mod][src] if r["thr"] == t][0]
            out["operating_points"][mod][str(t)] = dict(zip(names, map(float, beta)), b_contrast=0.0, fa_per_look=fa)
    out["extended"] = dict(thermal=cte, rgb=cre, note="Extended fits (not in the sim interface): blur relative to "
                           "target size and HIT-UAV look angle (deg off nadir; 0 for AOS).")
    tb = track_block()
    if tb is not None:
        out["track"] = tb
    meta = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_meta.json")))
    out = {**meta, **out}
    with open(os.path.join(C.RESULTS, "det_model_v1.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(json.dumps(dict(sim_coeffs=out["sim_coeffs"], sim_coeffs_ci=out["sim_coeffs_ci"]), indent=1))
    for mod in out["site_spread"]:
        for e in out["site_spread"][mod]:
            print(mod, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items() if k not in ("run",)})
    print(json.dumps(out["checks"], indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
