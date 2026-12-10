"""Track-level rates from real frame sequences: how often a false alarm re-appears at the same ground spot within the
next k looks that cover it (P_PERSIST(k), k = 1, 2, 5, 10, 15), how often a true person is confirmed (hit, then >= 1
more hit within the window), and the camera travel between frames (to match the sim's 1-look-per-metre convention).

  python -I optsearch/detfit/track.py dets --dataset aos --weights hituavft.pt
  python -I optsearch/detfit/track.py dets --dataset wisard --modality rgb --weights yolo11s.pt
  python -I optsearch/detfit/track.py analyze [--thr 0.25] [--M 5]

`dets` stores every detection (conf >= 0.05, native-pixel boxes) and the GT boxes per frame, in frame order, under
DETDATA/_track/. `analyze` registers consecutive frames (AOS: translation from the static labelled persons, whose
labels are projections through the known camera poses -- image registration of forest thermal frames failed (fixed
pattern noise dominates phase correlation); frames without >= 2 shared labels break the chain, so the empty forest
sites F8-F11 drop out; WiSARD video frames: ORB + RANSAC homography),
chains the transforms until 15 covering frames are seen (or a registration fails), and associates detections whose centres land within
r = max(TOL * sqrt(box area), R_MIN px) of the projected position. The registration error is checked against the
static, labelled persons. Writes results/detector/track_v1.json; fit_model.py merges it into det_model_v1.json as `track`.
"""
import argparse
import json
import os
import pickle
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import common as C  # noqa: E402
import loaders as L  # noqa: E402

TDIR = os.path.join(C.DETDATA, "_track")
TOL, R_MIN = 1.0, 8.0
NEAR_GT = 3.0   # an unmatched detection within NEAR_GT x sqrt(GT area) of a labelled person is a part/duplicate hit


# ---------------------------------------------------------------------------------------------------- detections
def frame_key(path):
    """Sort key for frame order inside a sequence."""
    b = os.path.basename(path)
    m = re.findall(r"\d+", b)
    return [int(x) for x in m] if m else [b]


def run_dets(args):
    import cv2
    if args.dataset == "aos":
        items = L.load_aos("img")
    elif args.dataset == "wisard":
        items = L.load_wisard(args.modality)
    else:
        raise SystemExit("aos | wisard")
    det = C.Detector(args.weights, conf=0.05)
    seqs = {}
    for it in items:
        seqs.setdefault(it["seq"], []).append(it)
    out = {}
    t0 = time.time()
    for sq, its in sorted(seqs.items()):
        its.sort(key=lambda i: frame_key(i["path"]))
        frames = []
        for b0 in range(0, len(its), 8):
            chunk = its[b0:b0 + 8]
            imgs, scales = [], []
            for it in chunk:
                im = cv2.imread(it["path"], cv2.IMREAD_COLOR)
                im2, s, sz = C.to_detector_scale(im, args.input_w)
                imgs.append(im2)
                scales.append((s, sz, im.shape[1], im.shape[0]))
            for sz in sorted({x[1] for x in scales}):
                sel = [i for i, x in enumerate(scales) if x[1] == sz]
                res = det([imgs[i] for i in sel], sz)
                for i, (bx, sc) in zip(sel, res):
                    s, _, w, h = scales[i]
                    it = chunk[i]
                    frames.append(dict(path=it["path"], w=w, h=h, scale=s, boxes=(bx / s).astype(np.float32),
                                       scores=sc.astype(np.float32),
                                       gts=np.array([g["box"] for g in it["gts"]], np.float32).reshape(-1, 4),
                                       ignore=np.array(it.get("ignore_boxes", []), np.float32).reshape(-1, 4),
                                       extra=it["meta"].get("extra", "")))
        frames.sort(key=lambda f: frame_key(f["path"]))
        out[sq] = frames
        print(f"{sq}: {len(frames)} frames ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(TDIR, exist_ok=True)
    tag = f"{args.dataset}{'-' + args.modality if args.modality else ''}__{os.path.splitext(args.weights)[0]}__w{args.input_w}"
    with open(os.path.join(TDIR, tag + ".pkl"), "wb") as f:
        pickle.dump(out, f)
    print("wrote", tag)


# ---------------------------------------------------------------------------------------------------- registration
def _gray(path, maxw):
    import cv2
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    s = min(1.0, maxw / max(im.shape))
    if s < 1:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return im, s


def label_shift(ga, gb, tol=6.0):
    """Translation that maps the most labelled persons of frame a onto frame b (persons are static and AOS labels are
    projections of the integral-image labels through the known camera poses, so this recovers the pose change)."""
    if len(ga) == 0 or len(gb) == 0:
        return None, 0
    ca, cb = centres(ga), centres(gb)
    best = (0, None)
    for t in (cb[None] - ca[:, None]).reshape(-1, 2):
        d = np.linalg.norm((ca + t)[:, None] - cb[None], axis=2).min(1)
        n = int((d < tol).sum())
        if n > best[0]:
            best = (n, np.median(((cb[np.argmin(np.linalg.norm((ca + t)[:, None] - cb[None], axis=2), 1)] - ca)
                                  [d < tol]), 0))
    return best[1], best[0]


def register_pair(pa, pb, method, fa=None, fb=None):
    """3x3 H mapping native pixel coords of frame a to frame b, plus a quality score (None if it failed)."""
    import cv2
    if method == "labels":
        t, n = label_shift(fa["gts"], fb["gts"])
        one = n == 1 and len(fa["gts"]) == 1 and len(fb["gts"]) == 1 and np.hypot(*t) < 60
        if t is None or (n < 2 and not one):
            return None, float(n)
        return np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1]], float), float(n)
    if method == "phase":
        a, s = _gray(pa, 512)
        b, _ = _gray(pb, 512)
        win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
        (dx, dy), resp = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32), win)
        H = np.array([[1, 0, dx / s], [0, 1, dy / s], [0, 0, 1]], float)
        return H, float(resp)
    a, s = _gray(pa, 960)
    b, _ = _gray(pb, 960)
    orb = cv2.ORB_create(3000)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 30 or len(kb) < 30:
        return None, 0.0
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < 30:
        return None, 0.0
    A = np.float32([ka[x.queryIdx].pt for x in m])
    B = np.float32([kb[x.trainIdx].pt for x in m])
    Hs, inl = cv2.findHomography(A, B, cv2.RANSAC, 4.0)
    if Hs is None or inl.sum() < 25:
        return None, float(inl.sum()) if inl is not None else 0.0
    S = np.diag([s, s, 1.0])
    return np.linalg.inv(S) @ Hs @ S, float(inl.sum())


def proj(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def centres(b):
    return np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]


def radius(b):
    return np.maximum(TOL * np.sqrt(np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1)), R_MIN)


# ---------------------------------------------------------------------------------------------------- analysis
def label_frame(f, thr):
    """Per detection (score >= thr): index of matched GT or -1 (FP) or -2 (ignored). Per GT: hit flag."""
    keep = f["scores"] >= thr
    bx = f["boxes"][keep]
    lab = np.full(len(bx), -1)
    gt_hit = np.zeros(len(f["gts"]), bool)
    if len(bx) and len(f["gts"]):
        m = (C.iou_matrix(bx, f["gts"]) >= C.MATCH_IOU) | C.centre_in(bx, f["gts"])
        for i in range(len(bx)):
            if m[i].any():
                lab[i] = int(np.argmax(m[i]))
        gt_hit = m.any(0)
    if len(bx) and len(f["ignore"]):
        ig = ((C.iou_matrix(bx, f["ignore"]) >= C.MATCH_IOU) | C.centre_in(bx, f["ignore"])).any(1)
        lab[(lab == -1) & ig] = -2
    return bx, lab, gt_hit


def fa_rates(frames, thr):
    """All frames (registered or not): unmatched detections per frame, and 'clutter' ones (>= NEAR_GT radii from
    every labelled person; part/duplicate hits on a person excluded)."""
    nf = fp = cl = 0
    for f in frames:
        bx, lb, _ = label_frame(f, thr)
        b = bx[lb == -1]
        nf += 1
        fp += len(b)
        if len(b) and len(f["gts"]):
            g = np.asarray(f["gts"], float)
            d = np.linalg.norm(centres(b)[:, None] - centres(g)[None], axis=2) / \
                np.sqrt(np.maximum((g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]), 1))[None]
            cl += int((d.min(1) >= NEAR_GT).sum())
        else:
            cl += len(b)
    return nf, fp, cl



KS = (1, 2, 5, 10, 15)                 # windows (covered looks after the first hit)


def analyze_seq(frames, thr, K, method, reg_cache):
    """Per start look k: for every clutter/near FP and every labelled person, the hit flags over the next frames that
    cover its projected position (up to K covered frames; the chain stops when a registration fails or the sequence
    ends, so the window may be truncated)."""
    n = len(frames)
    Hs = []
    for k in range(n - 1):
        key = (frames[k]["path"], frames[k + 1]["path"], method)
        if key not in reg_cache:
            reg_cache[key] = register_pair(key[0], key[1], method, frames[k], frames[k + 1])
        Hs.append(reg_cache[key][0])
    lab = [label_frame(f, thr) for f in frames]
    fp_rows, tp_rows, reg_err = [], [], []
    for k in range(n):
        bx, lb, gh = lab[k]
        f = frames[k]
        fpb = bx[lb == -1]
        fp_c = centres(fpb) if len(fpb) else np.zeros((0, 2))
        fp_r = radius(fpb) if len(fpb) else np.zeros(0)
        gts = np.asarray(f["gts"], float).reshape(-1, 4)
        g_c = centres(gts) if len(gts) else np.zeros((0, 2))
        g_r = radius(gts) if len(gts) else np.zeros(0)
        if len(fp_c) and len(g_c):
            fp_near = (np.linalg.norm(fp_c[:, None, :] - g_c[None], axis=2) / (g_r[None, :] / TOL)).min(1) < NEAR_GT
        else:
            fp_near = np.zeros(len(fp_c), bool)
        fp_seq = [[] for _ in fp_c]      # hit flags over covering frames
        fph_seq = [[] for _ in fp_c]     # same, any height (labels/translation only)
        g_seq = [[] for _ in g_c]
        H = np.eye(3)
        for m in range(1, n - k):
            if all(len(s) >= K for s in fp_seq) and all(len(s) >= K for s in g_seq):
                break
            Hm = Hs[k + m - 1]
            if Hm is None:
                break
            H = Hm @ H
            g = frames[k + m]
            bx2, lb2, gh2 = lab[k + m]
            c2 = centres(bx2) if len(bx2) else np.zeros((0, 2))
            inside = lambda p: (p[:, 0] >= 0) & (p[:, 0] < g["w"]) & (p[:, 1] >= 0) & (p[:, 1] < g["h"])  # noqa: E731
            if len(fp_c):
                p = proj(H, fp_c)
                cov = inside(p)
                ok2 = lb2 != -2
                near = np.zeros(len(p), bool)
                nh = np.zeros(len(p), bool)
                if len(bx2):
                    d = np.linalg.norm(p[:, None, :] - c2[None], axis=2)
                    near = ((d <= fp_r[:, None]) & ok2[None, :]).any(1)
                    if method == "labels":       # object at height z moves by t * A / (A - z); z up to 0.6 A
                        t = H[:2, 2]
                        for sc in np.linspace(1.0, 2.5, 7):
                            dh = np.linalg.norm((fp_c + sc * t)[:, None, :] - c2[None], axis=2)
                            nh |= ((dh <= fp_r[:, None]) & ok2[None, :]).any(1)
                for i in np.flatnonzero(cov):
                    if len(fp_seq[i]) < K:
                        fp_seq[i].append(int(near[i]))
                        fph_seq[i].append(int(near[i] or nh[i]))
            if len(g_c):
                p = proj(H, g_c)
                cov = inside(p)
                g2 = np.asarray(g["gts"], float).reshape(-1, 4)
                if len(g2):
                    d = np.linalg.norm(p[:, None, :] - centres(g2)[None], axis=2)
                    j = np.argmin(d, 1)
                    dj = d[np.arange(len(p)), j]
                    same = (dj <= g_r) & cov
                    reg_err += list(dj[same])
                    for i in np.flatnonzero(same):
                        if len(g_seq[i]) < K:
                            g_seq[i].append(int(gh2[j[i]]))
        for i in range(len(fp_c)):
            fp_rows.append(dict(k=k, near=int(fp_near[i]), seq=fp_seq[i], seq_h=fph_seq[i]))
        for i in range(len(g_c)):
            tp_rows.append(dict(k=k, hit=int(gh[i]), seq=g_seq[i]))
    return fp_rows, tp_rows, reg_err


def _share(by_site, n_boot=1000, seed=0):
    """by_site: {site: array of 0/1}. Pooled share, CI from a cluster bootstrap over sites."""
    agg = np.array([[np.sum(v), len(v)] for v in by_site.values() if len(v)], float).reshape(-1, 2)
    if not len(agg):
        return None, [None, None], 0
    est = agg[:, 0].sum() / agg[:, 1].sum()
    rng = np.random.default_rng(seed)
    bs = [(lambda a: a[:, 0].sum() / a[:, 1].sum())(agg[rng.integers(0, len(agg), len(agg))]) for _ in range(n_boot)]
    return float(est), [float(x) for x in np.percentile(bs, [2.5, 97.5])], int(agg[:, 1].sum())


def _block_share(rows, vals, block=20, n_boot=500, seed=0):
    """Per-site share with a CI from a bootstrap over blocks of `block` consecutive start frames."""
    if not len(vals):
        return None, [None, None], 0
    ks = np.array([r["k"] for r in rows]) // block
    v = np.asarray(vals, float)
    agg = np.array([[v[ks == b].sum(), (ks == b).sum()] for b in np.unique(ks)])
    rng = np.random.default_rng(seed)
    bs = [(lambda a: a[:, 0].sum() / a[:, 1].sum())(agg[rng.integers(0, len(agg), len(agg))]) for _ in range(n_boot)]
    return float(v.mean()), [float(x) for x in np.percentile(bs, [2.5, 97.5])], int(len(v))


def window_metrics(fp_by, tp_by, ks, method, per_site=False):
    """Per window k: false-alarm persistence and true-person confirmation / track recall."""
    out = []
    for k in ks:
        sel = lambda rows, f: [r for r in rows if len(r["seq"]) >= k and f(r)]  # noqa: E731
        e = dict(k=k)
        groups = (("clutter", fp_by, lambda r: not r["near"], "seq"),
                  ("clutter_any_height", fp_by, lambda r: not r["near"], "seq_h"),
                  ("all_fp", fp_by, lambda r: True, "seq"))
        for name, by, f, key in groups:
            if name == "clutter_any_height" and method != "labels":
                continue
            d = {s: [r for r in sel(v, f)] for s, v in by.items()}
            vals = {s: np.array([int(any(r[key][:k])) for r in v]) for s, v in d.items()}
            if per_site:
                (s0, v0), = d.items()
                est, ci, nn = _block_share(v0, vals[s0])
            else:
                est, ci, nn = _share(vals)
            e[f"p_persist_{name}"], e[f"p_persist_{name}_ci"], e[f"n_fp_{name}"] = est, ci, nn
        d = {s: sel(v, lambda r: True) for s, v in tp_by.items()}
        look = {s: np.array([r["hit"] for r in v]) for s, v in d.items()}
        conf = {s: np.array([int(any(r["seq"][:k])) for r in v if r["hit"]]) for s, v in d.items()}
        trk = {s: np.array([int(r["hit"] and any(r["seq"][:k])) for r in v]) for s, v in d.items()}
        anyh = {s: np.array([int(r["hit"] or any(r["seq"][:k])) for r in v]) for s, v in d.items()}
        for name, vals, rows in (("p_look", look, d), ("p_any_hit_in_1pk", anyh, d), ("true_confirm_given_hit", conf,
                                 {s: [r for r in v if r["hit"]] for s, v in d.items()}), ("true_track_recall", trk, d)):
            if per_site:
                (s0, v0), = rows.items()
                est, ci, nn = _block_share(v0, vals[s0])
            else:
                est, ci, nn = _share(vals)
            e[name], e[f"{name}_ci"], e[f"n_{name}"] = est, ci, nn
        pl = e["p_look"]
        e["true_confirm_if_independent"] = None if pl is None else float(1 - (1 - pl) ** k)
        e["p_any_hit_if_independent"] = None if pl is None else float(1 - (1 - pl) ** (k + 1))
        out.append(e)
    return out


def frame_spacing(frames, method, reg_cache, gsd_m):
    """Median displacement of the image centre between consecutive registered frames (px and m)."""
    sh = []
    for a, b in zip(frames[:-1], frames[1:]):
        H = reg_cache.get((a["path"], b["path"], method), (None,))[0]
        if H is None:
            continue
        c = np.array([[a["w"] / 2, a["h"] / 2]])
        sh.append(float(np.linalg.norm(proj(H, c) - c)))
    if not sh:
        return dict(registered_pairs=0)
    med = float(np.median(sh))
    return dict(registered_pairs=len(sh), pairs=len(frames) - 1, shift_px_median=med,
                shift_px_p10_p90=[float(x) for x in np.percentile(sh, [10, 90])],
                shift_frac_of_width=med / frames[0]["w"],
                spacing_m_median=None if gsd_m is None else med * gsd_m, gsd_m_per_px=gsd_m)


CONTEXTS = (("forest", r"aos_F|.*\|(canopy|under|trail)$"), ("open", r"aos_O[1-4]$|.*\|open$"),
            ("open_lowcontrast", r"aos_O[56]$"))


def run_analyze(args):
    thr, M = args.thr, args.M
    K = max(KS + (M,))
    ks = tuple(sorted(set(KS + (M,))))
    jobs = [("aos__hituavft__w640", "labels", "thermal"),
            ("wisard-rgb__yolo11s__w640", "orb", "rgb"),
            ("wisard-rgb__visdroneft__w640", "orb", "rgb_ft")]
    gsd_aos = 2 * L.AOS_ALT * np.tan(np.radians(L.AOS_FOV / 2)) / 512
    res = dict(M=M, thr=thr, windows=list(ks),
               rule=f"raw hit at look k; window k = the next k frames whose field of view covers the same ground spot "
                    f"(after registration); association radius r = max({TOL} x sqrt(box area), {R_MIN} px); "
                    f"'clutter' false alarms are >= {NEAR_GT} x sqrt(GT area) from every labelled person",
               per_detector={})
    cache_f = os.path.join(TDIR, "reg_cache.pkl")
    reg_cache = pickle.load(open(cache_f, "rb")) if os.path.exists(cache_f) else {}
    for tag, method, mod in jobs:
        f = os.path.join(TDIR, tag + ".pkl")
        if not os.path.exists(f):
            continue
        seqs = pickle.load(open(f, "rb"))
        fp_by, tp_by, per_site, errs = {}, {}, [], []
        for sq, frames in sorted(seqs.items()):
            fp, tp, err = analyze_seq(frames, thr, K, method, reg_cache)
            fp_by[sq], tp_by[sq] = [r for r in fp if r["seq"]], [r for r in tp if r["seq"]]
            errs += err
            gsd = gsd_aos if tag.startswith("aos") else None
            nf, nfp, ncl = fa_rates(frames, thr)
            per_site.append(dict(site=sq, extra=frames[0]["extra"] if frames else "", frames=len(frames),
                                 fa_per_frame=nfp / max(nf, 1), fa_clutter_per_frame=ncl / max(nf, 1),
                                 spacing=frame_spacing(frames, method, reg_cache, gsd),
                                 windows=window_metrics({sq: fp_by[sq]}, {sq: tp_by[sq]}, ks, method, per_site=True)))
        ctx = {}
        for name, rx in CONTEXTS:
            sel = [sq for sq in seqs if re.match(rx, sq) or (seqs[sq] and re.match(rx, seqs[sq][0]["extra"]))]
            if not sel:
                continue
            fr = np.array([fa_rates(seqs[sq], thr) for sq in sel]).reshape(-1, 3)
            sp = [e["spacing"].get("spacing_m_median") for e in per_site if e["site"] in sel]
            sp = [x for x in sp if x is not None]
            ctx[name] = dict(sites=sel, fa_frames=int(fr[:, 0].sum()),
                             fa_per_frame=float(fr[:, 1].sum() / max(fr[:, 0].sum(), 1)),
                             fa_clutter_per_frame=float(fr[:, 2].sum() / max(fr[:, 0].sum(), 1)),
                             spacing_m_median=float(np.median(sp)) if sp else None,
                             windows=window_metrics({s: fp_by[s] for s in sel}, {s: tp_by[s] for s in sel}, ks,
                                                    method))
        allw = window_metrics(fp_by, tp_by, ks, method)
        wM = [w for w in allw if w["k"] == M][0]
        allfp = [r for v in fp_by.values() for r in v]
        res["per_detector"][tag] = dict(
            modality=mod, registration=method,
            p_persist=wM["p_persist_all_fp"], p_persist_ci=wM["p_persist_all_fp_ci"],
            p_persist_clutter=wM["p_persist_clutter"], p_persist_clutter_ci=wM["p_persist_clutter_ci"],
            true_confirm_given_hit=wM["true_confirm_given_hit"], true_confirm_given_hit_ci=wM["true_confirm_given_hit_ci"],
            true_track_recall=wM["true_track_recall"], true_track_recall_ci=wM["true_track_recall_ci"],
            p_look=wM["p_look"], near_gt_share=float(np.mean([r["near"] for r in allfp])) if allfp else None,
            windows=allw, by_context=ctx,
            registration_error_px_median=float(np.median(errs)) if errs else None,
            registration_error_px_p90=float(np.percentile(errs, 90)) if errs else None, per_site=per_site)
        for name, c in ctx.items():
            print(tag, name, "spacing m", c["spacing_m_median"], "clutter FA/frame", round(c["fa_clutter_per_frame"], 3))
            for w in c["windows"]:
                print("   k=%2d clutter %s n=%d | person p_look %.2f any-hit %s (indep %.2f) confirm|hit %s track %s n=%d" % (
                    w["k"], _r(w["p_persist_clutter"], w["p_persist_clutter_ci"]), w["n_fp_clutter"],
                    w["p_look"] or 0, _r(w["p_any_hit_in_1pk"], w["p_any_hit_in_1pk_ci"]), w["p_any_hit_if_independent"] or 0,
                    _r(w["true_confirm_given_hit"], w["true_confirm_given_hit_ci"]),
                    _r(w["true_track_recall"], w["true_track_recall_ci"]), w["n_true_track_recall"]), flush=True)
    pickle.dump(reg_cache, open(cache_f, "wb"))
    with open(os.path.join(C.RESULTS, "track_v1.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("wrote track_v1.json")


def _r(x, ci):
    return "-" if x is None else f"{x:.2f} [{ci[0]:.2f},{ci[1]:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dets", "analyze"])
    ap.add_argument("--dataset", default="aos")
    ap.add_argument("--modality", default=None)
    ap.add_argument("--weights", default="hituavft.pt")
    ap.add_argument("--input_w", type=int, default=640)
    ap.add_argument("--thr", type=float, default=0.25)
    ap.add_argument("--M", type=int, default=5)
    a = ap.parse_args()
    run_dets(a) if a.cmd == "dets" else run_analyze(a)


if __name__ == "__main__":
    main()
