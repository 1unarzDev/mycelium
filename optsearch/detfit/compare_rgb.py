"""Above-canopy RGB check: WiSARD recall and false alarms per view for COCO vs VisDrone-fine-tuned YOLO11s, binned by
pixels on target, next to WiSARD/AOS thermal at the same px.

  python -I optsearch/detfit/compare_rgb.py [--ft visdroneft] [--thr 0.25]   ->  results/detector/rgb_ft_compare.csv
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402

S = os.path.join(C.RESULTS, "scores")
BINS = [0, 10, 15, 20, 30, 45, 1e9]


def load(run, kind):
    f = os.path.join(S, f"{run}_{kind}.csv")
    return pd.read_csv(f, low_memory=False) if os.path.exists(f) else None


def fa_per_frame(img, thr):
    s = img.fp_scores.fillna("").astype(str)
    return float(np.mean([sum(float(x) >= thr for x in v.split(";") if x) for v in s]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", default="visdroneft")
    ap.add_argument("--thr", type=float, default=0.25)
    a = ap.parse_args()
    rows = []
    runs = [("rgb", "yolo11s", f"wisard-rgb__yolo11s__w640__b0__o0"),
            ("rgb", a.ft, f"wisard-rgb__{a.ft}__w640__b0__o0"),
            ("rgb", a.ft + "@1280", f"wisard-rgb__{a.ft}__w1280__b0__o0"),
            ("thermal", "hituavft", "wisard-thermal__hituavft__w640__b0__o0")]
    for mod, det, run in runs:
        gt, img = load(run, "gt"), load(run, "img")
        if gt is None:
            continue
        gt["view"] = gt.extra.astype(str).str.split("|").str[-1]
        img["view"] = img.extra.astype(str).str.split("|").str[-1]
        gt["pxbin"] = pd.cut(gt.px, BINS, right=False)
        for view in sorted(gt.view.unique()) + ["all"]:
            g = gt if view == "all" else gt[gt.view == view]
            im = img if view == "all" else img[img.view == view]
            rows.append(dict(modality=mod, detector=det, view=view, pxbin="all", persons=len(g),
                             px_median=float(g.px.median()), recall=float((g.score >= a.thr).mean()),
                             fa_per_frame=fa_per_frame(im, a.thr), frames=len(im)))
            for b, gb in g.groupby("pxbin", observed=True):
                rows.append(dict(modality=mod, detector=det, view=view, pxbin=str(b), persons=len(gb),
                                 px_median=float(gb.px.median()), recall=float((gb.score >= a.thr).mean())))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(C.RESULTS, "rgb_ft_compare.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(out[out.pxbin == "all"].round(3).to_string(index=False))
        piv = out[(out.pxbin != "all") & (out.view == "all")].pivot_table(index="pxbin", columns="detector",
                                                                          values="recall")
        print(piv.round(3))


if __name__ == "__main__":
    main()
