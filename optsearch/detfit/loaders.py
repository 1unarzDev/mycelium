"""Dataset loaders -> lists of items (schema in common.py). Each reads only labels/images; nothing from the archives runs.

Hold-out groups (`seq`) are flights/videos/actors, never random frames.
"""
import glob
import json
import math
import os

from common import DETDATA, NAN


def _footprint_m2(alt_m, angle_from_horizontal_deg, hfov_deg, vfov_deg):
    """Ground footprint of a frame for a camera at altitude alt_m pitched `angle_from_horizontal_deg` below horizontal
    (90 = nadir), flat ground. Far edge clipped at 1 km when the upper ray is near/above the horizon."""
    if not (alt_m > 0):
        return NAN
    dep = math.radians(angle_from_horizontal_deg)
    hv, hh = math.radians(vfov_deg / 2), math.radians(hfov_deg / 2)
    near_ang, far_ang = dep + hv, dep - hv
    d_near = alt_m / math.tan(near_ang) if near_ang < math.pi / 2 else -alt_m * math.tan(near_ang - math.pi / 2)
    d_far = alt_m / math.tan(far_ang) if far_ang > math.radians(1) else 1000.0
    d_far = min(d_far, 1000.0)
    sl_near = math.hypot(alt_m, d_near)
    sl_far = math.hypot(alt_m, d_far)
    w_near, w_far = 2 * sl_near * math.tan(hh), 2 * sl_far * math.tan(hh)
    return 0.5 * (w_near + w_far) * (d_far - d_near)


# ---- HIT-UAV (CC BY 4.0) -------------------------------------------------------------------------------------------
# Filenames: <night:0 day / 1 night?>_<alt m>_<camera angle deg>_<weather>_<frame>.jpg ; categories 0 Person, 1 Car,
# 2 Bicycle, 3 OtherVehicle, 4 DontCare. Camera: DJI Zenmuse XT2 640x512 (lens not stated in the repo; footprint uses
# an ASSUMED 13 mm lens, 45 x 37 deg, flagged in the note).
HITUAV = os.path.join(DETDATA, "hituav", "repo", "normal_json")
HITUAV_FOV = (45.0, 37.0)
# Hold-out by flight day (the official random split leaks frames of one video across splits). The two held-out days
# together span 60-130 m, day and night.
HITUAV_TEST_DATES = ("20210119", "20210120")


def load_hituav(splits=("train", "val", "test"), part="all"):
    """part: 'all' | 'heldout' (HITUAV_TEST_DATES) | 'train' (other dates)."""
    items = []
    for sp in splits:
        d = json.load(open(os.path.join(HITUAV, "annotations", f"{sp}.json")))
        by_img = {}
        for a in d["annotation"]:
            by_img.setdefault(a["image_id"], []).append(a)
        for im in d["images"]:
            fn = im["filename"]
            dn, alt, ang, wx, fr = fn[:-4].split("_")
            gts, ign = [], []
            for a in by_img.get(im["id"], []):
                x, y, w, h = a["bbox"]
                b = [x, y, x + w, y + h]
                if a["category_id"] == 0:
                    gts.append(dict(box=b, vis=NAN, ignore=False))
                elif a["category_id"] in (2, 4):      # bicycle (ridden) and DontCare: neither TP nor FP
                    ign.append(b)
            alt, ang = float(alt), float(ang)
            date = im.get("date_captured", "")
            if (part == "heldout" and date not in HITUAV_TEST_DATES) or (part == "train" and date in HITUAV_TEST_DATES):
                continue
            items.append(dict(
                path=os.path.join(HITUAV, sp, fn), dataset="hituav", modality="thermal", split=("heldout" if date in HITUAV_TEST_DATES else "train"),
                seq=f"hituav_{dn}_{int(alt)}_{int(ang)}_{wx}_{im.get('date_captured', '')}",
                gts=gts, ignore_boxes=ign,
                meta=dict(alt_m=alt, angle_deg=90.0 - ang, daynight="day" if dn == "0" else "night",
                          footprint_m2=_footprint_m2(alt, ang, *HITUAV_FOV))))
    return items


# ---- AOS (Schedl, Kurmi, Bimber 2020; Zenodo 3894773 v2 = record 4024677; data CC BY 4.0) ---------------------------
# Thermal FLIR Vue Pro (9 mm, non-radiometric) rectified/cropped to 512 x 512 px at 50.82 deg FOV, nadir, ~30-35 m AGL
# over forest (paper Table 1, Methods). Single-image labels are projected from the integral image, so a label exists
# even where the person is hidden in that frame: single-frame recall therefore includes canopy occlusion.
AOS = os.path.join(DETDATA, "aos", "x", "YOLO", "data", "SARAOS")
AOS_FOV = 50.82
AOS_ALT = 32.5
AOS_SITES = {  # id: (forest, date, set)  -- paper Table 1
    "F0": ("conifer", "2019-10-04", "test"), "F1": ("broadleaf", "2019-10-24", "test"),
    "F2": ("broadleaf", "2019-10-24", "test"), "F3": ("mixed", "2019-10-25", "test"),
    "F4": ("mixed", "2019-10-25", "test"), "F5": ("conifer", "2019-11-08", "test"),
    "F6": ("conifer", "2019-11-08", "test"), "F7": ("broadleaf", "2019-11-20", "test"),
    "O1": ("none", "2020-01-08", "train"), "O2": ("none", "2020-01-08", "train"),
    "F8": ("broadleaf", "2020-01-17", "train"), "F9": ("broadleaf", "2020-01-17", "test"),
    "O3": ("none", "2020-01-22", "train"), "O4": ("none", "2020-01-22", "train"),
    "O5": ("none", "2020-02-07", "train"), "O6": ("none", "2020-02-07", "valid"),
    "F10": ("mixed", "2020-04-10", "train"), "F11": ("conifer", "2020-04-10", "test"),
}


def _yolo_txt(path, w, h):
    out = []
    if os.path.exists(path):
        for ln in open(path):
            p = ln.split()
            if len(p) >= 5:
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                out.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return out


def load_aos(kind="img", sites=None, max_per_site=None, seed=0):
    """kind 'img': single thermal frames (no AHE; rot000 only for train/valid sites); 'aos': integral images."""
    import random
    rnd = random.Random(seed)
    items = []
    fp = (2 * AOS_ALT * math.tan(math.radians(AOS_FOV / 2))) ** 2
    for sid, (forest, date, st) in AOS_SITES.items():
        if sites and sid not in sites:
            continue
        sub = {"test": "TEST", "train": "TRAIN", "valid": "VALID"}[st]
        d = os.path.join(AOS, "AOS" if kind == "aos" else "img", sub, sid)
        files = sorted(f for f in os.listdir(d) if f.endswith(".png") and "AHE" not in f
                       and (st == "test" or "_rot000" in f) and (kind == "img" or "fpH0.00_rx0.0_ry0.0" in f or st == "test"))
        if max_per_site and len(files) > max_per_site:
            files = sorted(rnd.sample(files, max_per_site))
        month = int(date[5:7])
        leaf = "leaf-off" if forest in ("broadleaf", "mixed") and month in (12, 1, 2, 3, 4) else "leaf-on"
        for f in files:
            gts = [dict(box=b, vis=NAN, ignore=False) for b in _yolo_txt(os.path.join(d, f[:-4] + ".txt"), 512, 512)]
            items.append(dict(path=os.path.join(d, f), dataset="aos", modality="thermal", split=st, seq=f"aos_{sid}",
                              gts=gts, ignore_boxes=[],
                              meta=dict(alt_m=AOS_ALT, angle_deg=0.0, daynight="day", footprint_m2=fp,
                                        extra=f"{sid}|{forest}|{leaf}|{date}")))
    return items


# ---- WiSARD (Broyles, Hayner, Leung, IROS 2022; MIT licence on the project page) -----------------------------------
# Folders = flights: <yymmdd>_<site>_<platform>_<VIS|IR>[_n]. Altitude 20-120 m (paper) but not per image; labels YOLO
# txt per image (folders with only count.txt are unlabelled and skipped). Fetched as a subset of the 43.5 GB zip.
WISARD = os.path.join(DETDATA, "wisard", "x")


def _season(month):
    return {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring", 6: "summer", 7: "summer",
            8: "summer"}.get(month, "autumn")


# View class per VIS flight, tagged by eye from 1-3 frames each (worker 3, 2026-12-06): 'under' = camera below the
# canopy (oblique, trunks in view), 'canopy' = above/through forest canopy, 'trail' = low over a forest trail/road
# with canopy beside it, 'open' = field/snow without canopy over the subject.
WISARD_VIEW = {
    "200321_Baker_Phantom_VIS": "open", "200402_Carnation_Inspire_VIS": "open", "200402_Karen_Inspire_VIS": "canopy",
    "200426_SkookumCreek_Mavic_Mini_VIS_0006": "trail", "200426_SkookumCreek_Mavic_Mini_VIS_0007": "trail",
    "200426_SkookumCreek_Mavic_Mini_VIS_0008": "trail", "200505_Bellingham_Mavic_Mini_VIS_0015": "trail",
    "200505_Bellingham_Mavic_Mini_VIS_0016": "trail", "200528_Everson_Mavic_Mini_VIS_0021": "canopy",
    "200528_Everson_Mavic_Mini_VIS_0028": "canopy", "200528_Everson_Mavic_Mini_VIS_0029": "under",
    "200528_Everson_Mavic_Mini_VIS_0031": "trail", "200614_SuddenValley_Phantom_VIS_0005": "trail",
    "200614_SuddenValley_Phantom_VIS_0006": "trail", "200614_SuddenValley_Phantom_VIS_0012": "trail",
    "200614_SuddenValley_Phantom_VIS_0013": "trail", "200614_SuddenValley_Phantom_VIS_0014": "trail",
}


def load_wisard(modality=None):
    from PIL import Image
    items = []
    for fold in sorted(os.listdir(WISARD)):
        d = os.path.join(WISARD, fold)
        if not os.path.isdir(d):
            continue
        mod = "thermal" if "_IR" in fold else "rgb"
        if modality and mod != modality:
            continue
        parts = fold.split("_")
        date, site = parts[0], parts[1]
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            p = os.path.join(d, f)
            try:
                with Image.open(p) as im:
                    wh = im.size
            except Exception:
                continue
            gts = [dict(box=b, vis=NAN, ignore=False) for b in _yolo_txt(os.path.splitext(p)[0] + ".txt", *wh)]
            items.append(dict(path=p, dataset="wisard", modality=mod, split="", seq=f"wisard_{fold}", gts=gts,
                              ignore_boxes=[], meta=dict(alt_m=NAN, angle_deg=NAN, daynight="", footprint_m2=NAN,
                                                         extra=f"{site}|{date}|{_season(int(date[2:4]))}|{WISARD_VIEW.get(fold, '')}")))
    return items


# ---- VisDrone2019-DET (Zhu et al., TPAMI 2021; academic/non-commercial use) ----------------------------------------
# RGB aerial frames (mostly urban/suburban China), many altitudes and look angles. Per-box occlusion label: 0 none,
# 1 partial (1-50 % occluded), 2 heavy (50-100 %). Mapped to visible fraction at bin centres 0.95 / 0.75 / 0.25 and
# kept as the raw label (occ_bin) too. Categories 1 pedestrian and 2 people are persons; 0 = ignored region.
VISDRONE = os.path.join(DETDATA, "visdrone", "x")
VIS_OF_OCC = {0: 0.95, 1: 0.75, 2: 0.25}


def load_visdrone(parts=("VisDrone2019-DET-val", "VisDrone2019-DET-test-dev")):
    from PIL import Image
    items = []
    for part in parts:
        d = os.path.join(VISDRONE, part)
        for f in sorted(os.listdir(os.path.join(d, "images"))):
            p = os.path.join(d, "images", f)
            gts, ign = [], []
            for ln in open(os.path.join(d, "annotations", f[:-4] + ".txt")):
                v = [int(x) for x in ln.strip().rstrip(",").split(",")[:8]]
                if len(v) < 8:
                    continue
                x, y, w, h, sc, cat, trunc, occ = v
                b = [x, y, x + w, y + h]
                if cat in (1, 2):
                    gts.append(dict(box=b, vis=VIS_OF_OCC.get(occ, NAN), ignore=False, occ_bin=occ, trunc=trunc))
                elif cat == 0:
                    ign.append(b)
            items.append(dict(path=p, dataset="visdrone", modality="rgb", split=part.split("-")[-1],
                              seq=f"visdrone_{f.split('_')[0]}", gts=gts, ignore_boxes=ign,
                              meta=dict(alt_m=NAN, angle_deg=NAN, daynight="", footprint_m2=NAN, extra=part)))
    return items
