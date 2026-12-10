"""Thermal apparent visible fraction per labelled person in AOS single frames (real forest occlusion).

  python -I optsearch/detfit/warmfrac.py
For each GT box: background = ring around the box (one box-size wide, other GT boxes masked); warm pixels = box pixels
> ring mean + 2 ring std. warm_frac = warm pixels / box pixels. vis_warm = warm_frac / median warm_frac of unoccluded
open-field persons (O1-O4) in the same px bin, clipped to [0, 1]. Writes results/detector/scores/aos_warmfrac.csv
(keyed by image + gt index, joinable to the aos-img score CSVs). This is a proxy: it merges occlusion with contrast and
with label misregistration (single-frame labels are projected from the integral image).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
import loaders as L  # noqa: E402


def main():
    rows = []
    for it in L.load_aos("img"):
        if not it["gts"]:
            continue
        img = cv2.imread(it["path"], cv2.IMREAD_GRAYSCALE).astype(np.float32)
        h, w = img.shape
        mask_all = np.zeros_like(img, bool)
        for g in it["gts"]:
            x1, y1, x2, y2 = [int(round(v)) for v in g["box"]]
            mask_all[max(y1, 0):min(y2, h), max(x1, 0):min(x2, w)] = True
        for j, g in enumerate(it["gts"]):
            x1, y1, x2, y2 = [int(round(v)) for v in g["box"]]
            x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
            bw, bh = x2 - x1, y2 - y1
            if bw < 3 or bh < 3:
                continue
            X1, Y1, X2, Y2 = max(x1 - bw, 0), max(y1 - bh, 0), min(x2 + bw, w), min(y2 + bh, h)
            ring = img[Y1:Y2, X1:X2][~mask_all[Y1:Y2, X1:X2]]
            if ring.size < 20:
                continue
            thr = ring.mean() + 2 * ring.std()
            box = img[y1:y2, x1:x2]
            rows.append(dict(image=os.path.basename(it["path"]), gt=j, seq=it["seq"], px=float(np.sqrt(bw * bh)),
                             warm_frac=float((box > thr).mean()),
                             contrast_sd=float((np.percentile(box, 90) - ring.mean()) / max(ring.std(), 1e-3))))
    d = pd.DataFrame(rows)
    ref = d[d.seq.isin(["aos_O1", "aos_O2", "aos_O3", "aos_O4"])]
    bins = np.array([0, 20, 25, 30, 35, 40, 50, 1e9])
    d["pxbin"] = np.digitize(d.px, bins)
    med = ref.assign(pxbin=np.digitize(ref.px, bins)).groupby("pxbin").warm_frac.median()
    d["vis_warm"] = np.clip(d.warm_frac / d.pxbin.map(med).fillna(ref.warm_frac.median()), 0, 1)
    out = os.path.join(C.RESULTS, "scores", "aos_warmfrac.csv")
    d.to_csv(out, index=False)
    print(d.groupby("seq")[["warm_frac", "vis_warm", "contrast_sd"]].median().round(3).to_string())
    print("wrote", out)


if __name__ == "__main__":
    main()
