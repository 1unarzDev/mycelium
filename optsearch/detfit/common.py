"""Shared pieces: paths, the item schema, detector wrapper, GT matching, image degradations.

Item (one image) = dict(
    path, dataset, seq (hold-out group: sequence / flight / site / actor), modality ('rgb'|'thermal'),
    gts = [dict(box=[x1,y1,x2,y2] native px, vis=float|nan, ignore=bool)],
    ignore_boxes = [[x1,y1,x2,y2], ...]   regions where detections are neither TP nor FP,
    meta = dict(alt_m, angle_deg (0 = nadir), daynight, footprint_m2, ...)  NaN when unknown)
"""
import math
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
DETDATA = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/detdata")
RESULTS = os.path.join(REPO, "results", "detector")
WEIGHTS = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/detdata/_weights")
INPUT_W = 640          # detector input long side (px); px_on_target is measured at this scale when the image is larger
MATCH_IOU = 0.3        # a detection matches a GT if IoU >= MATCH_IOU or its centre lies inside the GT box
NAN = float("nan")


def iou_matrix(a, b):
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def centre_in(dets, gts):
    """[n_det, n_gt] bool: detection centre inside GT box."""
    d = np.asarray(dets, float).reshape(-1, 4)
    g = np.asarray(gts, float).reshape(-1, 4)
    cx = (d[:, 0] + d[:, 2]) / 2
    cy = (d[:, 1] + d[:, 3]) / 2
    return ((cx[:, None] >= g[None, :, 0]) & (cx[:, None] <= g[None, :, 2])
            & (cy[:, None] >= g[None, :, 1]) & (cy[:, None] <= g[None, :, 3]))


def match(dets, scores, gts, ignore_boxes=()):
    """Return (gt_best_score [n_gt] (0 if unmatched), fp_scores [k]) for one image.

    gt_best_score[j] = max score over detections that match GT j (IoU >= MATCH_IOU or centre inside), so recall at any
    threshold t is mean(gt_best_score >= t). A detection is a false positive if it matches no GT and no ignore box.
    """
    dets = np.asarray(dets, float).reshape(-1, 4)
    scores = np.asarray(scores, float).reshape(-1)
    gts = np.asarray(gts, float).reshape(-1, 4)
    best = np.zeros(len(gts))
    if len(dets) == 0:
        return best, np.zeros(0)
    m = np.zeros((len(dets), len(gts)), bool)
    if len(gts):
        m = (iou_matrix(dets, gts) >= MATCH_IOU) | centre_in(dets, gts)
        s = np.where(m, scores[:, None], 0.0)
        best = s.max(0)
    used = m.any(1)
    if len(ignore_boxes):
        ib = np.asarray(ignore_boxes, float).reshape(-1, 4)
        used |= ((iou_matrix(dets, ib) >= MATCH_IOU) | centre_in(dets, ib)).any(1)
    return best, scores[~used]


# ---- detector ------------------------------------------------------------------------------------------------------
class Detector:
    """Ultralytics YOLO wrapper returning person boxes in the coordinates of the image passed in."""

    def __init__(self, weights="yolo11s.pt", person_cls=0, conf=0.01, device=0):
        from ultralytics import YOLO
        os.makedirs(WEIGHTS, exist_ok=True)
        w = weights if os.path.isabs(weights) else os.path.join(WEIGHTS, weights)
        if not os.path.exists(w):     # ultralytics downloads official weights to cwd; fetch into WEIGHTS instead
            cwd = os.getcwd()
            os.chdir(WEIGHTS)
            try:
                YOLO(weights)
            finally:
                os.chdir(cwd)
        self.model = YOLO(w)
        self.name = os.path.basename(w)
        self.person_cls = person_cls
        self.conf = conf
        self.device = device

    def __call__(self, imgs, imgsz):
        """imgs: list of HxWx3 uint8 BGR arrays (all already at the detector scale). Returns list of (boxes, scores)."""
        res = self.model.predict(imgs, imgsz=imgsz, conf=self.conf, classes=[self.person_cls], device=self.device,
                                 half=True, verbose=False, max_det=300)
        out = []
        for r in res:
            b = r.boxes
            out.append((b.xyxy.cpu().numpy(), b.conf.cpu().numpy()))
        return out


def to_detector_scale(img, input_w=INPUT_W):
    """Downscale so the long side is input_w (never upscale). Returns (img, scale, imgsz)."""
    h, w = img.shape[:2]
    s = min(1.0, input_w / max(h, w))
    if s < 1.0:
        import cv2
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    imgsz = int(math.ceil(max(img.shape[:2]) / 32) * 32)
    return img, s, imgsz


# ---- degradations --------------------------------------------------------------------------------------------------
def motion_blur(img, length_px, angle_deg):
    """Linear motion blur (box PSF of `length_px` along `angle_deg`), applied at the detector scale."""
    if length_px < 0.5:
        return img
    import cv2
    k = int(math.ceil(length_px)) | 1
    ker = np.zeros((k, k), np.float32)
    c = (k - 1) / 2
    dx, dy = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    n = max(int(length_px * 4), 2)
    for t in np.linspace(-length_px / 2, length_px / 2, n):
        x, y = c + t * dx, c + t * dy
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - x0, y - y0
        for xx, yy, w in ((x0, y0, (1 - fx) * (1 - fy)), (x0 + 1, y0, fx * (1 - fy)),
                          (x0, y0 + 1, (1 - fx) * fy), (x0 + 1, y0 + 1, fx * fy)):
            if 0 <= xx < k and 0 <= yy < k:
                ker[yy, xx] += w
    ker /= ker.sum()
    return cv2.filter2D(img, -1, ker, borderType=cv2.BORDER_REFLECT)


def occlude(img, box, frac, rng, blob_px=None, avoid=()):
    """Synthetic foliage occlusion: cover ~`frac` of the box area with irregular blobs filled with background texture
    copied from a ring around the box (so occluders look like the local scene, not a black patch). Returns new image."""
    if frac <= 0:
        return img
    import cv2
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    bw, bh = x2 - x1, y2 - y1
    if bw < 2 or bh < 2:
        return img
    # occluder mask: threshold a smoothed noise field at the quantile giving the target coverage
    noise = rng.random((bh, bw)).astype(np.float32)
    sig = blob_px if blob_px else max(1.0, 0.25 * min(bw, bh))
    noise = cv2.GaussianBlur(noise, (0, 0), sig)
    thr = np.quantile(noise, 1 - frac)
    mask = noise >= thr
    # background donor: shifted copy of a neighbouring patch of the same size
    out = img.copy()
    av = np.asarray(avoid, float).reshape(-1, 4)
    for _ in range(40):
        ox = int(rng.integers(-3 * bw, 3 * bw + 1))
        oy = int(rng.integers(-3 * bh, 3 * bh + 1))
        if abs(ox) < bw and abs(oy) < bh:
            continue
        sx1, sy1 = x1 + ox, y1 + oy
        cand = [sx1, sy1, sx1 + bw, sy1 + bh]
        if len(av) and (iou_matrix([cand], av) > 0).any():      # never copy another person into the box
            continue
        if 0 <= sx1 and 0 <= sy1 and sx1 + bw <= w and sy1 + bh <= h:
            donor = img[sy1:sy1 + bh, sx1:sx1 + bw]
            break
    else:
        donor = np.full((bh, bw, img.shape[2]), np.median(img.reshape(-1, img.shape[2]), 0), img.dtype)
    region = out[y1:y2, x1:x2]
    region[mask] = donor[mask]
    return out


def write_csv(path, rows, cols=None):
    import csv
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = cols or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
