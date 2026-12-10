"""Fine-tune a COCO-pretrained YOLO person detector on one dataset's training part (person class only), so it can be
evaluated on that dataset's held-out flights and on a DIFFERENT dataset (cross-dataset shift).

  python -I optsearch/detfit/finetune.py --dataset hituav --epochs 60
Writes a YOLO-format view (symlinks + person-only label txt) under DETDATA/_ft/<name>/ and trains into DETDATA/_ft/runs.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import loaders as L  # noqa: E402


def build_view(items, root, part):
    import cv2
    idir, ldir = os.path.join(root, "images", part), os.path.join(root, "labels", part)
    os.makedirs(idir, exist_ok=True)
    os.makedirs(ldir, exist_ok=True)
    n = 0
    for it in items:
        base = f"{it['seq']}__{os.path.basename(it['path'])}"
        dst = os.path.join(idir, base)
        if not os.path.exists(dst):
            os.symlink(it["path"], dst)
        h, w = cv2.imread(it["path"], cv2.IMREAD_GRAYSCALE).shape[:2]
        with open(os.path.join(ldir, os.path.splitext(base)[0] + ".txt"), "w") as f:
            for g in it["gts"]:
                x1, y1, x2, y2 = g["box"]
                f.write(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
        n += 1
    return n


def build_visdrone_view(root, val_frac=0.1, seed=0):
    """VisDrone train -> person-only YOLO view. Ignored regions (category 0) are filled with the image mean so they
    are neither positives nor negatives; ~10 % of training SEQUENCES are held out for early stopping (val/test-dev
    stay untouched for testing)."""
    import cv2
    import numpy as np
    src = os.path.join(L.VISDRONE, "VisDrone2019-DET-train")
    files = sorted(os.listdir(os.path.join(src, "images")))
    seqs = sorted({f.split("_")[0] for f in files})
    rng = np.random.default_rng(seed)
    val_seqs = set(rng.choice(seqs, max(1, int(len(seqs) * val_frac)), replace=False))
    n = {"train": 0, "val": 0}
    for f in files:
        part = "val" if f.split("_")[0] in val_seqs else "train"
        idir, ldir = os.path.join(root, "images", part), os.path.join(root, "labels", part)
        os.makedirs(idir, exist_ok=True)
        os.makedirs(ldir, exist_ok=True)
        dst = os.path.join(idir, f)
        lab = os.path.join(ldir, f[:-4] + ".txt")
        if os.path.exists(dst) and os.path.exists(lab):
            n[part] += 1
            continue
        img = cv2.imread(os.path.join(src, "images", f), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        mean = img.reshape(-1, 3).mean(0).astype(img.dtype)
        rows = []
        for ln in open(os.path.join(src, "annotations", f[:-4] + ".txt")):
            v = [int(x) for x in ln.strip().rstrip(",").split(",")[:8]]
            if len(v) < 8:
                continue
            x, y, bw, bh, sc, cat = v[:6]
            if cat == 0:
                img[max(y, 0):y + bh, max(x, 0):x + bw] = mean
            elif cat in (1, 2) and bw > 0 and bh > 0:
                rows.append(f"0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}\n")
        cv2.imwrite(dst, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(lab, "w") as fh:
            fh.writelines(rows)
        n[part] += 1
    return n, sorted(val_seqs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hituav")
    ap.add_argument("--base", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    root = os.path.join(C.DETDATA, "_ft", f"{a.dataset}_bydate")
    if a.dataset == "visdrone":
        root = os.path.join(C.DETDATA, "_ft", "visdrone_person")
        n, vs = build_visdrone_view(root)
        print("visdrone view", n, "val sequences", vs, flush=True)
    elif a.dataset == "hituav":
        tr = L.load_hituav(part="train")
        te = L.load_hituav(part="heldout")
        # validation for early stopping = one training day (never the held-out days)
        val_day = "20210116"
        va = [i for i in tr if i["seq"].endswith(val_day)]
        tr = [i for i in tr if not i["seq"].endswith(val_day)]
    else:
        raise SystemExit("hituav | visdrone")
    if a.dataset == "hituav":
        print("train", build_view(tr, root, "train"), "val", build_view(va, root, "val"), "(held-out:", len(te), ")")
    yaml = os.path.join(root, "data.yaml")
    with open(yaml, "w") as f:
        f.write(f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
    from ultralytics import YOLO
    last = os.path.join(C.DETDATA, "_ft", "runs", a.name or f"{a.dataset}_{os.path.splitext(a.base)[0]}", "weights",
                        "last.pt")
    if a.resume and os.path.exists(last):        # continue after the host OOM guard killed a run
        YOLO(last).train(resume=True)
        return
    m = YOLO(os.path.join(C.WEIGHTS, a.base))
    m.train(data=yaml, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers, device=0, patience=15, seed=0,
            project=os.path.join(C.DETDATA, "_ft", "runs"), name=a.name or f"{a.dataset}_{os.path.splitext(a.base)[0]}",
            exist_ok=True, cache=False, plots=False, verbose=False)


if __name__ == "__main__":
    main()
