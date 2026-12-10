"""Planner's expected-value sensing model (fast tier): per-cell sweep width and POD per band, tabulated from the same
detection + visibility models the truth uses, in expectation (no ray geometry). Planner/truth mismatch is deliberate
and measured (BENCHMARKS.md: planner-model calibration).

Sensor tiers: every table builder takes a camera key `cam`; a tier key of detect.CAMS (e.g. "thermal_1280t") is the
tier argument (own w_px / hfov / t_exp / frame aspect, its modality's fitted coefficients); "rgb" / "thermal" give the
default tables unchanged.

Kept consistent with the engine (sim/engine.py, checked by tests/test_system_claims*.py):
- speed: tables are built at the commanded speed (binned to V_BIN); under the canopy at the flown speed World._move
  gives for it (min(commanded, v_safe) x realized/target ratio, flight.realized_speed); blur and look spacing use it.
- look spacing: 1 look per DELTA_VIEW m of flown path, at most FPS_MAX per second (World._sense). Under the canopy the
  path is TORTUOSITY x the straight track, so the along-track look spacing is DELTA_VIEW / TORTUOSITY.
- above-canopy height: canopy p90 + ABOVE_CLEAR of the cell (World.agl_for), per cell, tabulated on H_GRID.
- above-canopy lateral POD is a step at the footprint half-width, so the sweep width is w(h) x POD_in exactly (no
  offset-grid smoothing of the edge)."""
import math

import numpy as np

from optsearch.world import detect as D, flight as F, site as S
from optsearch.sim import engine as E

CONCEAL_MEAN = 0.75
V_BIN = 0.25                                   # m/s: speed bin of the cached tables
H_GRID = np.arange(3.0, getattr(E, "ALT_CAP", 120.0) + 0.01, 0.25)   # above-canopy flight heights (m AGL) of the POD_in table
VIS_GRID = np.linspace(0.0, 1.0, 41)           # team visible fraction from above
EXTS = np.linspace(0.0, 0.08, 33)              # under-canopy extinction (stems x dbh + understorey), 1/m
OFFS_W = np.arange(0.0, 45.0, 0.5)             # lateral offsets for the under-canopy sweep-width integral


def vbin(v):
    return round(float(v) / V_BIN) * V_BIN


def _state_key(cam, band):
    """detector / world module state the tables depend on (tests and diagnostics change these)."""
    return (D.SIGMA_PASS, D.THR, D.RGB_ABOVE, D.KAPPA_UNDER, D.M_CONFIRM, E.DELTA_VIEW, E.FPS_MAX, E.TORTUOSITY,
            E.FRAME_ASPECT, E.R_DET_UNDER, tuple(sorted(D.coef_for(cam, band).items())), D.px_state())


def look_spacing(v, band):
    """along-track metres between independent looks (World._sense: one look per DELTA_VIEW of path, <= FPS_MAX / s)."""
    sp = max(E.DELTA_VIEW, float(v) / E.FPS_MAX)
    return sp / E.TORTUOSITY if band == "under" else sp


def pass_pod_const(p, n):
    """D.pass_pod(np.full(n, p)) vectorised over arrays p and n (same quadrature, closed form for equal looks)."""
    p = np.asarray(p, float); n = np.asarray(n, float)
    out = 0.0
    for x, wq in zip(D._GH_X, D._GH_W):
        pc = np.clip(D.cond_p(p, D.SIGMA_PASS * x), 0, 1 - 1e-9)
        p0 = (1 - pc) ** n
        p1 = p0 * n * pc / (1 - pc)
        out = out + wq * np.clip(1 - p0 - p1, 0, 1)
    return np.where(n >= 1, out, 0.0)


# ---- under the canopy -----------------------------------------------------------------------------------------------
def lateral_pd_under_grid(exts, offs, v, cam, b0_off=0.0):
    """lateral pass POD under the canopy for every (ext, offset): array (len(exts), len(offs))."""
    sp = look_spacing(v, "under")
    a = np.arange(-E.R_DET_UNDER, E.R_DET_UNDER, sp)                      # camera along-track positions
    hf = math.radians(D.CAMS[cam]["hfov"]) / 2
    ahead = -a[None, :]                                                   # subject ahead of the camera by -a
    off = np.abs(np.asarray(offs, float))[:, None]
    r = np.hypot(ahead, off)
    inview = (ahead > 0) & (np.arctan2(off, ahead) < hf) & (r < E.R_DET_UNDER) & (r > 1)      # (O, A)
    ext = np.asarray(exts, float)[:, None, None]
    vis = np.exp(-ext * r[None]) * CONCEAL_MEAN                           # (X, O, A)
    p = D.p_frame(D.px_on_target(r, cam)[None], vis, D.blur_px(v, r, cam)[None], cam, band="under", b0_off=b0_off)
    return D.pass_pod(np.where(inview[None], p, 0.0), axis=-1)


def _lateral_pd_under(ext, offset, v, cam, b0_off=0.0):
    return float(lateral_pd_under_grid([ext], [offset], v, cam, b0_off)[0, 0])


_UCACHE = {}


def under_w_table(cam, b0_off, v):
    """under-canopy sweep width W(ext) on EXTS at speed bin vbin(v)."""
    key = (cam, float(b0_off), vbin(v), _state_key(cam, "under"))
    if key not in _UCACHE:
        pd = lateral_pd_under_grid(EXTS, OFFS_W, max(vbin(v), V_BIN), cam, b0_off)
        _UCACHE[key] = 2 * np.trapezoid(pd, OFFS_W, axis=1)
    return _UCACHE[key]


# ---- above the canopy -----------------------------------------------------------------------------------------------
def footprint_w(hgt, cam):
    """cross-track nadir footprint width (m) at height hgt (World._look_above)."""
    return 2 * np.asarray(hgt, float) * math.tan(math.radians(D.CAMS[cam]["hfov"]) / 2)


def n_looks_above(v, hgt, cam):
    """looks with the subject inside the footprint during one pass (along-track frame length / look spacing)."""
    return np.maximum(np.round(D.aspect(cam, E.FRAME_ASPECT) * footprint_w(hgt, cam) / look_spacing(v, "above")), 1.0)


def pod_above_in(vis_mean, v, cam, hgt, b0_off=0.0):
    """pass POD for a subject inside the footprint (any lateral offset < w / 2), vectorised over vis_mean and hgt."""
    hgt = np.asarray(hgt, float)
    p = D.p_frame(D.px_on_target(hgt, cam), np.asarray(vis_mean, float) * CONCEAL_MEAN, D.blur_px(v, hgt, cam), cam,
                  band="above", b0_off=b0_off)
    return pass_pod_const(p, n_looks_above(v, hgt, cam))


def _lateral_pd_above(vis_mean, offset, v, cam, hgt, b0_off=0.0):
    if abs(offset) > float(footprint_w(hgt, cam)) / 2:
        return 0.0
    return float(pod_above_in(vis_mean, v, cam, hgt, b0_off))


_ACACHE = {}


def above_pod_table(cam, b0_off, v):
    """POD_in on (H_GRID, VIS_GRID) at speed bin vbin(v) (shared by the planner and the look log)."""
    key = (cam, float(b0_off), vbin(v), _state_key(cam, "above"))
    if key not in _ACACHE:
        _ACACHE[key] = pod_above_in(VIS_GRID[None, :], max(vbin(v), V_BIN), cam, H_GRID[:, None], b0_off)
    return _ACACHE[key]


def interp_hv(T, hgt, vis):
    """bilinear lookup of an (H_GRID, VIS_GRID) table."""
    hi = np.clip((np.asarray(hgt, float) - H_GRID[0]) / (H_GRID[1] - H_GRID[0]), 0, len(H_GRID) - 1)
    vi = np.clip(np.asarray(vis, float) * (len(VIS_GRID) - 1), 0, len(VIS_GRID) - 1)
    h0 = np.minimum(np.floor(hi).astype(int), len(H_GRID) - 2); v0 = np.minimum(np.floor(vi).astype(int), len(VIS_GRID) - 2)
    fh, fv = hi - h0, vi - v0
    return ((1 - fh) * (1 - fv) * T[h0, v0] + fh * (1 - fv) * T[h0 + 1, v0] + (1 - fh) * fv * T[h0, v0 + 1]
            + fh * fv * T[h0 + 1, v0 + 1])


def above_w(cam, b0_off, v, hgt, vis):
    """above-canopy sweep width (m) = footprint width x POD_in, per cell (exact integral of the step POD)."""
    return footprint_w(hgt, cam) * interp_hv(above_pod_table(cam, b0_off, v), hgt, vis)


def sweep_width_tables(v_under=2.0, v_above=8.0, cam="rgb", hgt=35.0, b0_off=0.0):
    """W(ext) under and W(vis) above at one height (diagnostics; the planner uses per-cell heights)."""
    viss = np.linspace(0.0, 1.0, 21)
    Wa = footprint_w(hgt, cam) * pod_above_in(viss, v_above, cam, np.full_like(viss, hgt), b0_off)
    pd = lateral_pd_under_grid(EXTS, OFFS_W, v_under, cam, b0_off)
    return dict(exts=EXTS, Wu=2 * np.trapezoid(pd, OFFS_W, axis=1), viss=viss, Wa=Wa)


def above_hgt(world):
    """above-canopy flight height per cell (World.agl_for('above'))."""
    return np.asarray(world.canopy_top, float) + E.ABOVE_CLEAR


def flown_under(v_cmd, vsafe):
    """under-canopy flown (camera) speed along the path for a commanded speed (World._move: flight.realized_speed,
    i.e. min(commanded, v_safe) x the realized/target ratio)."""
    return F.realized_speed(v_cmd, vsafe) if hasattr(F, "realized_speed") else np.minimum(v_cmd, vsafe)


def under_speed(world, v_under, vsafe=None):
    """under-canopy flown speed per cell while sensing (blur and look count use the camera's travel). vsafe: a drone
    class's detector-on safe-speed map (World.vsafe_of(i, 1.0)); default the default class's (world.vsafe[1.0])."""
    vs = world.vsafe[1.0] if vsafe is None else vsafe
    return np.asarray(flown_under(float(v_under), np.asarray(vs, float)), float)


def cams_by_width(cams):
    """cameras ordered by footprint width, narrowest first (nested nadir footprints)."""
    return sorted(cams, key=lambda c: D.CAMS[c]["hfov"])


_UJCACHE = {}


def under_w_joint_table(cams, b0s, v):
    """joint under-canopy sweep width of a camera set on EXTS: 2 x integral of 1 - prod_c (1 - p_c(o)). Cameras on one
    drone look at the same subject from the same place, so their PODs are high together near the track; summing
    per-camera sweep widths (independence) over-states W by ~60 % under the canopy in good thermal."""
    cams = tuple(sorted(cams))
    key = (cams, tuple(float(b0s[c]) for c in cams), vbin(v), tuple(_state_key(c, "under") for c in cams))
    if key not in _UJCACHE:
        miss = 1.0
        for c in cams:
            miss = miss * (1 - lateral_pd_under_grid(EXTS, OFFS_W, max(vbin(v), V_BIN), c, b0s[c]))
        _UJCACHE[key] = 2 * np.trapezoid(1 - miss, OFFS_W, axis=1)
    return _UJCACHE[key]


def above_w_joint(cams, b0s, v, hgt, vis):
    """joint above-canopy sweep width: nested footprints (narrowest first, half-widths h_k), POD_in per camera;
    W = sum_k 2 (h_k - h_{k-1}) (1 - prod_{j >= k} (1 - POD_in_j))."""
    cs = cams_by_width(cams)
    pins = [interp_hv(above_pod_table(c, b0s[c], v), hgt, vis) for c in cs]
    hs = [footprint_w(hgt, c) / 2 for c in cs]
    W, h_prev = 0.0, 0.0
    for k in range(len(cs)):
        miss = 1.0
        for j in range(k, len(cs)):
            miss = miss * (1 - pins[j])
        W = W + 2 * (hs[k] - h_prev) * (1 - miss)
        h_prev = hs[k]
    return W


class SenseModel:
    """POD = 1 - exp(-W / spacing) with W the JOINT sweep width of the drone's cameras (1 - prod_c (1 - p_c) integrated
    over the offset; cameras are not independent). Per cell, at the rule's speeds (flown speed under the canopy) and
    the engine's above-canopy height. Wc keeps the per-camera widths (diagnostics)."""
    def __init__(self, world, cams=None, v_under=2.0, v_above=8.0, vsafe=None, v_max=None):
        """vsafe / v_max: per drone class (World.vsafe_of(i, 1.0), v_range_of(i)[1]); default the default class's."""
        self.w = world
        self.v_under, self.v_above = float(v_under), float(v_above)
        cams = cams or tuple(sorted({c for sp in world.team if sp.role == "searcher" for c in sp.cams})) or ("rgb",)
        if world.night:
            cams = tuple(c for c in cams if D.mod_of(c) != "rgb") or cams
        ext = world.n_t * world.d_t + D.KAPPA_UNDER
        vu = np.round(under_speed(world, v_under, vsafe) / V_BIN) * V_BIN
        hg = above_hgt(world)
        va = min(self.v_above, world.af.v_max if v_max is None else v_max)
        self.T, self.Wc = {}, {}
        bus, bas = {}, {}
        for cam in cams:
            th = D.mod_of(cam) == "thermal"
            bu = bus[cam] = world.cond.b0("under") if th else 0.0            # contrast differs by band
            ba = bas[cam] = world.cond.b0("above") if th else 0.0
            wu = np.zeros_like(ext, dtype=np.float64)
            for vb in np.unique(vu):
                m = vu == vb
                wu[m] = np.interp(ext[m], EXTS, under_w_table(cam, bu, vb))
            wa = above_w(cam, ba, va, hg, world.vis_above)
            self.Wc[cam] = dict(under=wu, above=wa)
            self.T[cam] = dict(exts=EXTS, Wu=under_w_table(cam, bu, self.v_under), b0_under=bu, b0_above=ba, v_above=va)
        self.cams = tuple(cams)
        wj = np.zeros_like(ext, dtype=np.float64)
        for vb in np.unique(vu):
            m = vu == vb
            wj[m] = np.interp(ext[m], EXTS, under_w_joint_table(cams, bus, vb))
        self.W_under = wj.astype(np.float32)
        self.W_above = np.asarray(above_w_joint(cams, bas, va, hg, world.vis_above), dtype=np.float32)

    def pod(self, band, spacing):
        W = self.W_under if band == "under" else self.W_above
        return 1 - np.exp(-W / spacing)
