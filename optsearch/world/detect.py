"""Detection model (SYSTEM.md §2 "Detection"). Interface consumed by the sim and the planner:

  p_frame(px, vis, blur_px, modality, contrast_c) -> per-look detection probability
  visible fraction geometry:  vis_under(r, n_t, d_t)      under canopy, oblique, horizontal range r
                              vis_above(site, x, y, ...)  above canopy, near nadir, from the 1 m CHM
  false alarms per look: fa_per_look(modality)

The coefficients come from results/detector/det_model_v1.json (worker 3's fit on public imagery) when it exists.
Until then PLACEHOLDER coefficients are used: they exist only to exercise the pipeline and are never reported.
"""
import json
import math
import os

import numpy as np

DET_JSON = os.path.join(os.path.dirname(__file__), "..", "..", "results", "detector", "det_model_v1.json")

PLACEHOLDER = {
    "rgb": dict(b0=-6.0, b_logpx=1.5, b_vis=4.0, b_blur=-0.15, b_contrast=0.0, fa_per_look=1e-3),
    "thermal": dict(b0=-6.5, b_logpx=1.5, b_vis=4.0, b_blur=-0.10, b_contrast=0.25, fa_per_look=5e-4),
}


def load_coeffs():
    if os.path.exists(DET_JSON):
        with open(DET_JSON) as f:
            j = json.load(f)
        return j.get("sim_coeffs", PLACEHOLDER), True, j
    return PLACEHOLDER, False, {}


COEF, FITTED, _J = load_coeffs()


def _site(mod, key):
    return next((s for s in _J.get("site_spread", {}).get(mod, []) if s["site"].startswith(key)), None)


# Context overrides from det_model_v1 site_spread (pooled slopes, the context's own intercept / FA rate).
#  rgb above canopy is a near-nadir view: off-the-shelf COCO weights barely fire on top-down people; WiSARD field/snow
#  (vis ~ 1, so the intercept carries the view angle, not occlusion) gives b0 = -14.1. Pending a top-down fine-tune.
#  rgb under canopy: WiSARD below-canopy oblique flight (FA 0.057/frame). rgb above: WiSARD canopy flights (0.013).
#  thermal: AOS forest nadir-through-canopy FA (pooled fa_per_look); same rate assumed under canopy (ASSUMED).
CTX = {}
if FITTED:
    for key, mod, band, use_b0 in (("wisard_vis_open", "rgb", "above", True), ("wisard_vis_under", "rgb", "under", False)):
        st = _site(mod, key)
        if st:
            CTX[(mod, band)] = dict(COEF[mod], **({"b0": st["b0_site"]} if use_b0 else {}),
                                    fa_per_look=st["fa_per_frame"])
    st = _site("rgb", "wisard_vis_canopy")
    if st and ("rgb", "above") in CTX:
        CTX[("rgb", "above")]["fa_per_look"] = st["fa_per_frame"]


def set_threshold(thr):
    """switch the detector operating point (0.1 / 0.25 / 0.5): pooled coefficients from operating_points, context FA
    from the per-site ROC at that threshold, context intercepts shifted by the pooled intercept change."""
    global COEF, THR
    if not FITTED:
        return
    THR = float(thr)
    key = {0.1: "0.1", 0.25: "0.25", 0.5: "0.5"}[float(thr)]
    base = _J["sim_coeffs"]
    COEF = {m: dict(_J["operating_points"][m][key]) for m in ("rgb", "thermal")}
    for (mod, band), site_key in ((("rgb", "above"), "wisard_vis_open"), (("rgb", "under"), "wisard_vis_under")):
        st = _site(mod, site_key)
        b0 = st["b0_site"] + (COEF[mod]["b0"] - base[mod]["b0"]) if band == "above" else COEF[mod]["b0"]
        fa_key = "wisard_vis_canopy" if band == "above" else site_key
        roc = next(v for k, v in _J["roc"][mod].items() if k.startswith(fa_key))
        fa = next(r["fp_per_frame"] for r in roc if abs(r["thr"] - float(thr)) < 1e-9)
        fa = max(fa, 0.5 / _site(mod, fa_key)["frames"])          # zero-count floor (small flights)
        CTX[(mod, band)] = dict(COEF[mod], b0=b0, fa_per_look=fa)


RGB_ABOVE = "coco"


def set_rgb_above(mode):
    """above-canopy RGB detector (arrangement variable): 'coco' off-the-shelf (near blind from above, FA 0.013/frame),
    'ft' VisDrone fine-tune (W3 round 2: WiSARD canopy recall 0.22, FA 0.15/frame; field/snow intercept -6.9 with
    pooled ft slopes), 'off' (RGB not used above the canopy). Under-canopy RGB stays COCO (ft is worse there)."""
    global RGB_ABOVE
    RGB_ABOVE = mode
    if not FITTED:
        return
    if mode == "ft":
        ft = _J["sim_coeffs_rgb_ft"]
        st_open = next(x for x in ft["site_spread"] if x["site"].startswith("wisard_vis_open"))
        st_can = next(x for x in ft["site_spread"] if x["site"].startswith("wisard_vis_canopy"))
        CTX[("rgb", "above")] = dict({k: ft[k] for k in ("b0", "b_logpx", "b_vis", "b_blur", "b_contrast")},
                                     b0=st_open["b0_site"], fa_per_look=st_can["fa_per_frame"])
    elif mode == "off":
        CTX[("rgb", "above")] = dict(COEF["rgb"], b0=-50.0, fa_per_look=0.0)
    else:
        set_threshold(THR)


def coef_for(modality, band):
    modality = mod_of(modality)
    return CTX.get((modality, band), COEF[modality])


# Onboard track confirmation: a raw hit becomes a candidate packet only if the same object is hit again within the
# next M_CONFIRM looks (in-view window); a raw false alarm survives with probability P_PERSIST (a person-like stump/rock/hot spot that
# re-fires). P_PERSIST is ASSUMED (swept 0.02-0.3) until measured from AOS/WiSARD frame sequences.
M_CONFIRM = 15                 # track kept alive while the object stays in view (~15 looks above canopy at 1 look/m)
P_PERSIST = 0.1


SIGMA_PASS = 2.0      # per-pass logit random effect (fit to AOS forest thermal sequences, det_model_v1 track); RGB ASSUMED same
T_PASS = 10.0         # s out of view that starts a new pass (ASSUMED)

# Confirmed (post-tracker) false alarms per look by context. Thermal: AOS clutter FAs (part/duplicate hits next to the
# person excluded: investigating them finds the person) x measured persistence; forest clutter is transient, open-field
# clutter (static warm objects) persists. RGB: per-context FA/frame x P_PERSIST (not measurable: WiSARD has 8 clutter FAs).
# Per look, distinct confirmed tracks = clutter/frame x (1 - p_refire(k=1)) [a new run starts] x p_persist(k=5).
FA_THERMAL = {"forest": (0.097 * (1 - 0.06) * 0.09,), "open": (0.28 * (1 - 0.69) * 0.88,)}   # thr 0.25


def _load_track():
    t = _J.get("track", {}).get("by_context", {})
    out = dict(FA_THERMAL)
    for ctx in ("forest", "open"):
        c = t.get(ctx)
        if c and c.get("windows"):
            w1 = next((w for w in c["windows"] if w["k"] == 1), None)
            w5 = next((w for w in c["windows"] if w["k"] == 5), None)
            if w1 and w5:
                out[ctx] = (c["fa_clutter_per_frame"] * (1 - w1["p_persist_clutter"]) * w5["p_persist_clutter"],)
    return out


if FITTED:
    FA_THERMAL = _load_track()


FA_SCALE = 1.0   # DIAGNOSTIC ONLY (oracle ablation of detector specificity); 1.0 = the fitted world


def fa_confirmed_per_look(cam, band, cover):
    """false-alarm tracks per look that survive the 2-hit confirmation. cover = canopy cover of the cell flown over."""
    mod = mod_of(cam)
    if mod == "thermal" and THR == 0.25:
        fc, fo = FA_THERMAL["forest"], FA_THERMAL["open"]
        w = 1.0 if band == "under" else min(max((cover - 0.3) / 0.4, 0.0), 1.0)      # forest weight
        fa = FA_SCALE * (w * fc[0] + (1 - w) * fo[0])
    else:
        fa = FA_SCALE * fa_per_look(mod, band=band) * P_PERSIST
    return fa * fa_tier(cam) if "fa_n" in CAMS.get(cam, {}) else fa


THR = 0.25

_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(9)
_GH_W = _GH_W / _GH_W.sum()


def cond_p(p_marg, z):
    """conditional per-look p given the pass effect z (marginal fitted p -> scaled conditional logit + z)."""
    pm = np.clip(np.asarray(p_marg, float), 1e-9, 1 - 1e-9)
    eta = np.log(pm / (1 - pm)) * math.sqrt(1 + 0.346 * SIGMA_PASS ** 2)
    return 1.0 / (1.0 + np.exp(-(eta + z)))


def pass_pod(p_seq, axis=-1):
    """P(confirmed track in one pass) = E_z[P(>= 2 hits)] for a sequence of marginal per-look probabilities."""
    p_seq = np.asarray(p_seq, float)
    out = 0.0
    for x, wq in zip(_GH_X, _GH_W):
        pc = np.clip(cond_p(p_seq, SIGMA_PASS * x), 0, 1 - 1e-9)
        p0 = np.prod(1 - pc, axis=axis)
        p1 = p0 * np.sum(pc / (1 - pc), axis=axis)
        out = out + wq * np.clip(1 - p0 - p1, 0, 1)
    return out


def _p_look_eff_exact(p_marg, n):
    p_marg = np.asarray(p_marg, float)
    g = pass_pod(np.repeat(p_marg[..., None], n, axis=-1))
    return 1 - (1 - np.clip(g, 0.0, 1 - 1e-12)) ** (1.0 / n)


_PLE = {}
_PLE_GRID = np.linspace(0.0, 1.0, 2001)


def p_look_eff(p_marg, n=None):
    """per-look p that, compounded independently over a typical n-look pass, gives the correlated, track-confirmed
    pass POD (used by look logs, where looks arrive one step at a time). Tabulated per (sigma, n)."""
    n = M_CONFIRM if n is None else n
    key = (SIGMA_PASS, n)
    if key not in _PLE:
        _PLE[key] = _p_look_eff_exact(_PLE_GRID, n)
    return np.interp(np.asarray(p_marg, float), _PLE_GRID, _PLE[key])


def p_track(pf, m=M_CONFIRM):
    """per-look probability that a look starts a confirmed track (hit, then >= 1 hit in the next m looks)."""
    pf = np.asarray(pf, float)
    return pf * (1 - (1 - pf) ** m)


# Cameras (PENDING datasheets): detector input width (px) and horizontal FOV (deg)
CAMS = {"rgb": dict(w_px=640, hfov=69.0, t_exp=1 / 250), "thermal": dict(w_px=640, hfov=32.0, t_exp=0.010)}   # Boson 640, 32° lens (airframe A)

# Sensor tiers (SYSTEM.md §13 I2; W20 12-06; values docs/scouting/FLEET_2026-12-06.md §6). A DroneSpec.cams entry is a
# key of CAMS: "rgb" / "thermal" are airframe A's cameras (unchanged). Tier keys carry the detector-input width after
# resize or tiling (w_px), the lens hfov, t_exp, the frame aspect, and the detector modality whose fitted
# coefficients they use (px-on-target carries the resolution, so the fitted p_frame applies across tiers).
#   fa_n  FA scale base: confirmed FA per look x fa_n ** FA_TIER_EXP (tiles N for tiled input, MicroSlicer 2026;
#         w_px / 640 for lower-res tiers, ASSUMED same exponent)
#   load  detector compute load multiplier (tiling 2 x 2: x4 -> rho_det x4, infeasible on Orin Nano / NX)
# thermal_160 (Lepton 3.5) is below det_model_v1's fitted px range: sensitivity tier only. A 1280 core resized to the
# 640-px detector (thermal_1280r) is no better than Boson 640/32 deg. Keep every hfov <= rgb's 69 deg
# (belief/passlog.py sizes its above-canopy reach over CAMS).
CAMS.update({
    "thermal_160": dict(w_px=160, hfov=57.0, t_exp=0.010, aspect=120 / 160, modality="thermal", fa_n=160 / 640),
    "thermal_320": dict(w_px=320, hfov=34.0, t_exp=0.010, aspect=256 / 320, modality="thermal", fa_n=320 / 640),
    "thermal_640": dict(w_px=640, hfov=32.0, t_exp=0.010, aspect=512 / 640, modality="thermal"),   # = "thermal"
    "thermal_1280r": dict(w_px=640, hfov=35.5, t_exp=0.010, aspect=512 / 640, modality="thermal"),  # H30T resized
    "thermal_1280t": dict(w_px=1280, hfov=35.5, t_exp=0.010, aspect=1024 / 1280, modality="thermal", fa_n=4.0,
                          load=4.0),                                                              # H30T tiled 2 x 2
})
FA_TIER_EXP = 0.65    # FA per frame ~ N_tiles^a (MicroSlicer 2026: a 0.38-0.83); sweep 0.4-0.85


def mod_of(cam):
    """detector modality ('rgb' | 'thermal') of a camera key; default keys are their own modality."""
    c = CAMS.get(cam)
    return c.get("modality", cam) if c is not None else cam


def fa_tier(cam):
    """confirmed-FA factor of a camera tier (1 for the default keys and same-resolution tiers)."""
    return CAMS[cam].get("fa_n", 1.0) ** FA_TIER_EXP


def det_load(cams):
    """detector compute load multiplier of a camera set (max over its tiers)."""
    return max([CAMS[c].get("load", 1.0) for c in cams if c in CAMS] or [1.0])


def aspect(cam, default):
    """along/cross-track frame ratio of a camera (tiers); default keys use the engine's FRAME_ASPECT (default)."""
    return CAMS[cam].get("aspect", default)


def register_cam(key, w_px, hfov, t_exp, modality, aspect=None, fa_n=None, load=None):
    """add a sensor tier. hfov must stay <= the widest default camera (see above)."""
    assert hfov <= max(CAMS[c]["hfov"] for c in ("rgb", "thermal")) + 1e-9, "tier hfov wider than passlog's reach"
    CAMS[key] = dict(w_px=w_px, hfov=hfov, t_exp=t_exp, modality=modality,
                     **{k: v for k, v in (("aspect", aspect), ("fa_n", fa_n), ("load", load)) if v is not None})
# thermal t_exp: microbolometer time constant ~8-12 ms used as effective exposure (det_model_v1 assumption, PENDING)
PERSON_H, PERSON_W = 1.7, 0.5     # m


def f_px(modality):
    c = CAMS[modality]
    return c["w_px"] / (2 * math.tan(math.radians(c["hfov"] / 2)))


def px_on_target(rng_m, modality, lying=False):
    """characteristic target size in px (sqrt of box area) at slant range."""
    a = PERSON_H * PERSON_W
    return f_px(modality) * math.sqrt(a) / np.maximum(np.asarray(rng_m, float), 0.5)


def blur_px(v, rng_m, modality):
    c = CAMS[modality]
    return f_px(modality) * np.asarray(v) * c["t_exp"] / np.maximum(np.asarray(rng_m, float), 0.5)


# px-on-target sensitivity (FLEET §11.2: within-dataset thermal recall is flat in px above ~8 px; the pooled slope is
# a between-dataset contrast). Thermal only: W19's tests are thermal, so RGB stays on the fit.
#   PX_MODEL "fit"  (default) b_logpx x PX_SLOPE_SCALE, intercept re-centred at the fit data's median px (PX_REF), so
#                   per-look p is unchanged there; PX_SLOPE_SCALE 1.0 is the fitted world, sweep 0-1.27/1.27
#            "flat" slope 0, re-centred at PX_REF
#            "sat"  fitted slope (x PX_SLOPE_SCALE) below PX_SAT, flat above, continuous at PX_SAT and re-centred so p
#                   at PX_REF (30.6 px > PX_SAT) is unchanged; detection only falls where px < PX_SAT
PX_MODEL = "fit"
PX_SLOPE_SCALE = 1.0
PX_SAT = 10.0          # sweep 8-16
PX_REF = {"thermal": float(_J.get("fit_detail", {}).get("thermal", {}).get("data", {}).get("px_median", 30.61))}


def px_state():
    """module state of the px term (planner table cache keys)."""
    return (PX_MODEL, PX_SLOPE_SCALE, PX_SAT)


def _px_term(b, px, modality):
    lp = np.log(np.maximum(px, 1e-3))
    if modality != "thermal" or (PX_MODEL == "fit" and PX_SLOPE_SCALE == 1.0):
        return b * lp
    lref = math.log(PX_REF["thermal"])
    if PX_MODEL == "flat":
        return b * lref + 0.0 * lp
    bs = b * PX_SLOPE_SCALE
    if PX_MODEL == "sat":
        ls = math.log(PX_SAT)
        return bs * np.minimum(lp, ls) + b * lref - bs * min(lref, ls)
    if PX_MODEL == "fit":
        return bs * lp + (b - bs) * lref
    raise ValueError(f"PX_MODEL {PX_MODEL!r}: fit | flat | sat")


def p_frame(px, vis, blur, modality, contrast_c=10.0, coef=None, band=None, b0_off=0.0):
    """b0_off: mission thermal-contrast class offset (world.conditions.THERMAL_B0), thermal only."""
    modality = mod_of(modality)
    k = coef[modality] if coef else coef_for(modality, band)
    z = (k["b0"] + (b0_off if modality == "thermal" else 0.0) + _px_term(k["b_logpx"], px, modality)
         + k["b_vis"] * np.asarray(vis)
         + k["b_blur"] * np.asarray(blur) + k["b_contrast"] * (np.asarray(contrast_c) - 10.0))
    p = 1.0 / (1.0 + np.exp(-z))
    if modality == "rgb":
        return p
    return p * (np.asarray(contrast_c) > 1.0)        # no thermal contrast -> no detection


def fa_per_look(modality, coef=None, band=None):
    modality = mod_of(modality)
    return coef[modality]["fa_per_look"] if coef else coef_for(modality, band)["fa_per_look"]


# ---- visibility geometry -------------------------------------------------------------------------------------------
KAPPA_UNDER = 0.02      # understorey foliage extinction (1/m) at 1-2 m height (ASSUMED, swept 0-0.06)
# crown extinction along a ray through the CHM crown band (1/m). Fit (W5, docs/scouting/CROWN_2026-12-06.md,
# detfit/crown_calib.py): AOS thermal person visibility (Schedl et al. 2020, sites F0-F7) vs BEV ALS 1 m CHM of the
# same forests: leaf-on pooled 0.105-0.116 [0.08, 0.16]; per-stand sd(ln kappa) ~0.5. Forestry exp(-0.5 Omega PAI)
# gives 0.11-0.23 at h 20 m.
KAPPA_CROWN = 0.12                     # leaf-on default; sweep 0.06 / 0.12 / 0.25
KAPPA_CROWN_BY_TYPE = {                # use when the site's forest type / season is known
    "conifer": 0.09,                   # AOS 0.077-0.093 [0.06, 0.18]; forestry 0.11-0.20
    "broadleaf_leafon": 0.15,          # AOS Oct (part senescent) 0.10 = lower bound; forestry 0.12-0.23
    "mixed": 0.20,                     # AOS 0.17-0.27 (2 stands)
    "broadleaf_leafoff": 0.03,         # AOS F7 0.024-0.037 (2 persons); forestry WAI 0.014-0.10
}
SIGMA_LN_KAPPA = 0.5                   # stand-to-stand spread not predictable from a 1 m CHM (AOS sd 0.46-0.52)


def kappa_field(shape, seed, kappa=None, corr_cells=2):
    """truth per-cell crown extinction: kappa * exp(sigma z - sigma^2/2), z smooth over ~corr_cells (25 m cells).
    The team's model uses the nominal kappa (it cannot see stand-level variation in a 1 m CHM)."""
    from scipy.ndimage import gaussian_filter
    k = KAPPA_CROWN if kappa is None else kappa
    if SIGMA_LN_KAPPA <= 0:
        return np.full(shape, k)
    z = gaussian_filter(np.random.default_rng(seed).normal(size=shape), corr_cells)
    z /= max(z.std(), 1e-9)
    return k * np.exp(SIGMA_LN_KAPPA * z - SIGMA_LN_KAPPA ** 2 / 2)


def vis_under(r, n_t, d_t, kappa_u=None):
    """expected unblocked fraction of a person at horizontal range r under the canopy: Poisson trunks + understorey."""
    kappa_u = KAPPA_UNDER if kappa_u is None else kappa_u
    return np.exp(-(np.asarray(n_t) * np.asarray(d_t) + kappa_u) * np.asarray(r))


def vis_above_cell(cells, crown_frac=0.6, kappa=None):
    """expected visible fraction per cell from a near-nadir view above the canopy: gaps see through; crowns attenuate
    over their depth (crown_frac of tree height)."""
    kappa = KAPPA_CROWN if kappa is None else kappa
    gap = np.asarray(cells["gap"], float)
    depth = crown_frac * np.asarray(cells["h_mean"], float)
    # expectation over the per-stand kappa spread (lognormal, mean kappa): the team knows the spread, not the stand
    x, wq = np.polynomial.hermite_e.hermegauss(7)
    wq = wq / wq.sum()
    m = np.exp(SIGMA_LN_KAPPA * x - SIGMA_LN_KAPPA ** 2 / 2)
    tr = sum(wk * np.exp(-kappa * mk * depth) for wk, mk in zip(wq, m))
    return gap + (1 - gap) * tr


def vis_above_point(site, x, y, crown_frac=0.6, kappa=None):
    """visible fraction of a person at (x, y) seen near nadir: CHM pixels over a 1 x 2 m footprint."""
    kappa = KAPPA_CROWN if kappa is None else kappa
    xs = np.asarray(x, float)[..., None] + np.array([-0.5, 0.5, -0.5, 0.5])
    ys = np.asarray(y, float)[..., None] + np.array([-0.5, -0.5, 0.5, 0.5])
    h = site.canopy(xs, ys)
    return np.where(h < 2.0, 1.0, np.exp(-kappa * crown_frac * h)).mean(-1)
