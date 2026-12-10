"""Run a person detector over a dataset under controlled degradations; write per-GT and per-image score CSVs.

  python -I optsearch/detfit/evaluate.py --dataset hituav --weights yolo11s.pt --blur 0 4 8 --occ 0 0.5

Per-GT CSV  (results/detector/scores/<tag>_gt.csv): one row per labelled person with covariates and `score` = best
matching detection confidence (0 if none), so recall at threshold t = mean(score >= t).
Per-image CSV (<tag>_img.csv): false-positive scores (>= 0.05) per frame, frame footprint, covariates.
"""
import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import common as C  # noqa: E402
import loaders as L  # noqa: E402

FP_KEEP = 0.05


def get_items(name, args):
    if name == "hituav":
        return L.load_hituav(part=args.part)
    if name == "aos":
        return L.load_aos(args.aos_kind, sites=args.aos_sites, max_per_site=args.max_per_site)
    if name == "nomad":
        return L.load_nomad()
    if name == "visdrone":
        return L.load_visdrone()
    if name == "wisard":
        return L.load_wisard(args.modality)
    raise SystemExit(f"unknown dataset {name}")


def run(items, det, blur_px, occ_frac, seed, input_w, tag, max_items=None, batch=16):
    import cv2
    rng = np.random.default_rng(seed)
    if max_items and len(items) > max_items:
        idx = rng.choice(len(items), max_items, replace=False)
        items = [items[i] for i in sorted(idx)]
    gt_rows, img_rows = [], []
    t0 = time.time()
    for b0 in range(0, len(items), batch):
        chunk = items[b0:b0 + batch]
        imgs, scales, metas = [], [], []
        for it in chunk:
            img = cv2.imread(it["path"], cv2.IMREAD_COLOR)
            if img is None:
                print("unreadable", it["path"], file=sys.stderr)
                continue
            img, s, imgsz = C.to_detector_scale(img, input_w)
            gts = [[v * s for v in g["box"]] for g in it["gts"]]
            if occ_frac > 0:
                avoid = gts + [[v * s for v in b] for b in it.get("ignore_boxes", [])]
                for g in gts:
                    img = C.occlude(img, g, occ_frac, rng, avoid=avoid)
            ang = float(rng.uniform(0, 180))
            img = C.motion_blur(img, blur_px, ang)
            imgs.append(img)
            scales.append((s, imgsz, gts, ang))
            metas.append(it)
        if not imgs:
            continue
        # group by imgsz so a batch shares one network input size
        for sz in sorted({x[1] for x in scales}):
            sel = [i for i, x in enumerate(scales) if x[1] == sz]
            if hasattr(det, "cur"):
                det.cur = [os.path.basename(metas[i]["path"]) for i in sel]
            outs = det([imgs[i] for i in sel], sz)
            for i, (boxes, scores) in zip(sel, outs):
                it, (s, _, gts, ang) = metas[i], scales[i]
                ign = [[v * s for v in b] for b in it.get("ignore_boxes", [])]
                keep = [j for j, g in enumerate(it["gts"]) if not g.get("ignore")]
                ign += [gts[j] for j, g in enumerate(it["gts"]) if g.get("ignore")]
                best, fps = C.match(boxes, scores, [gts[j] for j in keep], ign)
                m = it["meta"]
                h, w = imgs[i].shape[:2]
                for k, j in enumerate(keep):
                    x1, y1, x2, y2 = gts[j]
                    bw, bh = x2 - x1, y2 - y1
                    vis0 = it["gts"][j].get("vis", C.NAN)
                    gt_rows.append(dict(
                        dataset=it["dataset"], seq=it["seq"], split=it.get("split", ""), image=os.path.basename(it["path"]),
                        modality=it["modality"], gt=j, occ_bin=it["gts"][j].get("occ_bin", ""), px=math.sqrt(max(bw * bh, 0)), box_w=bw, box_h=bh,
                        img_w=w, img_h=h, scale=s, vis_label=vis0, occ_synth=occ_frac,
                        vis=(1 - occ_frac) * (1.0 if math.isnan(vis0) else vis0),
                        blur_px=blur_px, blur_ang=ang, alt_m=m.get("alt_m", C.NAN), angle_deg=m.get("angle_deg", C.NAN),
                        daynight=m.get("daynight", ""), extra=m.get("extra", ""), score=float(best[k])))
                img_rows.append(dict(
                    dataset=it["dataset"], seq=it["seq"], split=it.get("split", ""), image=os.path.basename(it["path"]),
                    modality=it["modality"], n_gt=len(keep), img_w=w, img_h=h, scale=s, blur_px=blur_px,
                    occ_synth=occ_frac, alt_m=m.get("alt_m", C.NAN), angle_deg=m.get("angle_deg", C.NAN),
                    daynight=m.get("daynight", ""), footprint_m2=m.get("footprint_m2", C.NAN), extra=m.get("extra", ""),
                    n_fp05=int((fps >= FP_KEEP).sum()),
                    fp_scores=";".join(f"{v:.3f}" for v in sorted(fps[fps >= FP_KEEP], reverse=True))))
        if (b0 // batch) % 20 == 0:
            print(f"[{tag}] {b0 + len(chunk)}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    out = os.path.join(C.RESULTS, "scores")
    if gt_rows:
        C.write_csv(os.path.join(out, f"{tag}_gt.csv"), gt_rows)
    C.write_csv(os.path.join(out, f"{tag}_img.csv"), img_rows)
    print(f"[{tag}] wrote {len(gt_rows)} GT rows, {len(img_rows)} image rows in {time.time() - t0:.0f}s", flush=True)


class JsonDetector:
    """Replays precomputed Darknet detections (the AOS authors' YOLOv3-SPP trained on AOS single images of the
    training sites; JSON files shipped in the Zenodo record). Only valid with no degradation (blur 0, occ 0)."""

    def __init__(self, path):
        import json
        self.name = "aosyolov3"
        self.by = {}
        for fr in json.load(open(path)):
            self.by[os.path.basename(fr["filename"])] = fr["objects"]
        self.cur = []

    def __call__(self, imgs, imgsz):
        out = []
        for img, fn in zip(imgs, self.cur):
            h, w = img.shape[:2]
            b, s = [], []
            for o in self.by.get(fn, []):
                r = o["relative_coordinates"]
                b.append([(r["center_x"] - r["width"] / 2) * w, (r["center_y"] - r["height"] / 2) * h,
                          (r["center_x"] + r["width"] / 2) * w, (r["center_y"] + r["height"] / 2) * h])
                s.append(o["confidence"])
            out.append((np.asarray(b, float).reshape(-1, 4), np.asarray(s, float)))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--weights", default="yolo11s.pt")
    ap.add_argument("--wtag", default=None, help="short name for the weights in output file names")
    ap.add_argument("--blur", type=float, nargs="*", default=[0.0])
    ap.add_argument("--occ", type=float, nargs="*", default=[0.0])
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--modality", default=None)
    ap.add_argument("--part", default="all", help="hituav: all | heldout | train")
    ap.add_argument("--aos_kind", default="img")
    ap.add_argument("--aos_sites", nargs="*", default=None)
    ap.add_argument("--dtag_suffix", default="")
    ap.add_argument("--input_w", type=int, default=C.INPUT_W)
    ap.add_argument("--max_items", type=int, default=None)
    ap.add_argument("--max_per_site", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--conf", type=float, default=0.01)
    a = ap.parse_args()
    items = get_items(a.dataset, a)
    print(f"{a.dataset}: {len(items)} images, {sum(len(i['gts']) for i in items)} persons", flush=True)
    if a.weights.endswith(".json"):
        det = JsonDetector(a.weights)
        keep = set(det.by)
        items = [i for i in items if os.path.basename(i["path"]) in keep]
        print(f"replaying {len(keep)} frames of precomputed detections; {len(items)} items matched", flush=True)
    else:
        det = C.Detector(a.weights, conf=a.conf)
    wtag = a.wtag or os.path.splitext(os.path.basename(a.weights))[0]
    dtag = a.dataset + (f"-{a.aos_kind}" if a.dataset == "aos" else "") + (f"-{a.part}" if a.part != "all" else "") + (f"-{a.modality}" if a.modality else "") + a.dtag_suffix
    for bl in a.blur:
        for oc in a.occ:
            tag = f"{dtag}__{wtag}__w{a.input_w}__b{bl:g}__o{oc:g}"
            if os.path.exists(os.path.join(C.RESULTS, "scores", f"{tag}_img.csv")) and not a.force:
                print(f"[{tag}] exists, skipped", flush=True)
                continue
            run(items, det, bl, oc, a.seed, a.input_w, tag, a.max_items, a.batch)


if __name__ == "__main__":
    main()
