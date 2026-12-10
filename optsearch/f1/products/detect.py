"""CHM line-of-sight detection with persistent occlusion (plan 2.3).

For each 250 m block b: S subject points (importance-weighted by the fine prior, weights w[b, s]). For each point,
altitude band a in {low, high}, search speed v in {v_slow, v_cruise} (class k = 2 a + v) and both lane axes, the
frames of the lane whose swath contains the point are ray-cast against the 1 m CHM (crowns transmit with
Beer-Lambert, kappa per metre inside the crown). Per frame pd = pd_sensor(px_eff) * T; per sweep
q[b, s, k] = 1 - prod(1 - pd_frame * T), averaged over the two lane axes.

Truth model (env): the subject carries a latent sample s ~ w[b] (redrawn when it changes block); given s, sweeps are
independent with probability q[b, s, k]. The matching negative-evidence likelihood is
L_b(C) = sum_s w[b, s] prod_k (1 - q[b, s, k] p_c)^{C_k}.
"""
import math
import numpy as np


def pd_sensor(px_eff, p1):
    """logit pd = a + b log2(px_eff); b from F4 recall by pixel height, a anchors the FIELD_ROC open pd 0.61 at the
    field geometry (target at ~60 m, 3 m/s)."""
    return 1.0 / (1.0 + np.exp(-(_intercept(p1) + p1.pd_slope * np.log2(np.maximum(px_eff, 0.5)))))


def _fpx(p1):
    return (p1.width_px / 2.0) / math.tan(math.radians(p1.hfov_deg / 2.0))


def px_eff(r_m, v, p1):
    f = _fpx(p1)
    px = f * p1.target_m / np.maximum(r_m, 1.0)
    gsd = np.maximum(r_m, 1.0) / f
    blur = v * p1.t_int_s / gsd
    return px / np.sqrt(1.0 + (blur / 2.0) ** 2)


def _intercept(p1):
    pe = float(px_eff(p1.pd_open_range_m, 3.0, p1))
    return math.log(p1.pd_open / (1 - p1.pd_open)) - p1.pd_slope * math.log2(pe)


def swath_m(h, p1):
    return 2 * h * math.tan(math.radians(p1.hfov_deg / 2.0))


def sweep_s(h, v, p1, block_m=250.0):
    """Lane time for one block: n lanes x block length + turns (lane spacing) + transfer half a block."""
    w = swath_m(h, p1)
    nl = math.ceil(block_m / w)
    return (nl * block_m + (nl - 1) * w + 0.5 * block_m) / v


def transmittance(chm, cinfo, gfun, px, py, pz, cx, cy, cz, p1, n_lv=48, top_m=75.0):
    """Beer-Lambert transmittance of rays from points (px, py, pz) to cameras (cx, cy, cz); arrays of equal shape.
    Rays are sampled at n_lv height levels over the first top_m metres of rise (above that no canopy)."""
    dz = cz - pz
    frac = np.minimum(top_m / np.maximum(dz, 1.0), 1.0)
    t = (np.arange(1, n_lv + 1) / n_lv)[(None,) * px.ndim] * frac[..., None]
    x = px[..., None] + t * (cx - px)[..., None]
    y = py[..., None] + t * (cy - py)[..., None]
    z = pz[..., None] + t * dz[..., None]
    r = np.clip(((cinfo["y0"] - y) / cinfo["res"]).astype(np.int64), 0, chm.shape[0] - 1)
    c = np.clip(((x - cinfo["x0"]) / cinfo["res"]).astype(np.int64), 0, chm.shape[1] - 1)
    H = chm[r, c].astype(np.float32)
    H = np.where(H == 255, 0.0, H)
    zr = z - gfun(x, y)
    inside = (zr < H) & (zr > p1.crown_base_frac * H) & (H > 2.0)
    seg = np.sqrt((cx - px) ** 2 + (cy - py) ** 2 + dz ** 2) * frac / n_lv
    return np.exp(-p1.lad_kappa * inside.sum(-1) * seg)


def block_tables(blocks_xy, chm, cinfo, gfun, prior_fun, h_bands, p1, seed=0, block_m=250.0):
    """blocks_xy (B, 2) UTM centres. Returns q (B, S, 4) float32, w (B, S), vis_conf (B,), meta."""
    rng = np.random.default_rng(seed)
    B, S = len(blocks_xy), p1.n_subj_samples
    q = np.zeros((B, S, 4), np.float32)
    w = np.zeros((B, S), np.float32)
    visc = np.zeros(B, np.float32)
    speeds = (p1.v_slow, p1.v_cruise)
    fov_v = math.tan(math.radians(p1.vfov_deg / 2.0))
    for b0 in range(0, B, 16):
        bb = blocks_xy[b0:b0 + 16]
        nb = len(bb)
        sx = bb[:, 0:1] + rng.uniform(-block_m / 2, block_m / 2, (nb, S))
        sy = bb[:, 1:2] + rng.uniform(-block_m / 2, block_m / 2, (nb, S))
        pw = np.maximum(prior_fun(sx, sy), 1e-12)
        w[b0:b0 + nb] = pw / pw.sum(1, keepdims=True)
        sz = gfun(sx, sy) + p1.subj_h_m
        for ai, h in enumerate(h_bands):
            W = swath_m(h, p1)
            L = 2 * h * fov_v
            for vi, v in enumerate(speeds):
                dt = v / p1.fps
                nf = int(math.ceil(L / dt)) + 1
                qa = np.zeros((nb, S))
                for ax in (0, 1):
                    u = rng.uniform(-W / 2, W / 2, (nb, S))              # across-track offset of the subject
                    ph = rng.uniform(0, dt, (nb, S))
                    tt = -L / 2 + ph[..., None] + dt * np.arange(nf)[None, None, :]
                    ok = tt <= L / 2
                    along = np.array([[0.0, 1.0], [1.0, 0.0]])[ax]
                    acr = np.array([[1.0, 0.0], [0.0, 1.0]])[ax]
                    cx = sx[..., None] + tt * along[0] - u[..., None] * acr[0]
                    cy = sy[..., None] + tt * along[1] - u[..., None] * acr[1]
                    cz = gfun(cx, cy) + h
                    T = transmittance(chm, cinfo, gfun, np.broadcast_to(sx[..., None], cx.shape),
                                      np.broadcast_to(sy[..., None], cx.shape), np.broadcast_to(sz[..., None], cx.shape),
                                      cx, cy, cz, p1)
                    rr = np.sqrt((cx - sx[..., None]) ** 2 + (cy - sy[..., None]) ** 2 + (cz - sz[..., None]) ** 2)
                    pdf = pd_sensor(px_eff(rr, v, p1), p1) * T
                    qa += 0.5 * (1 - np.prod(np.where(ok, 1 - pdf, 1.0), axis=-1))
                q[b0:b0 + nb, :, 2 * ai + vi] = qa
        # confirm/track look: hover over the fix, 8 viewpoints on a ring at the low band (conf_view_offnadir off
        # nadir); the look succeeds if any view has line of sight (block mean over latent samples)
        h = h_bands[0]
        rad = h * math.tan(math.radians(p1.conf_view_offnadir_deg))
        az = np.arange(8) * math.pi / 4
        cx = sx[..., None] + rad * np.cos(az)
        cy = sy[..., None] + rad * np.sin(az)
        cz = gfun(cx, cy) + h
        T = transmittance(chm, cinfo, gfun, np.broadcast_to(sx[..., None], cx.shape),
                          np.broadcast_to(sy[..., None], cx.shape), np.broadcast_to(sz[..., None], cx.shape), cx, cy, cz, p1)
        visc[b0:b0 + nb] = (w[b0:b0 + nb] * (1 - np.prod(1 - T, axis=-1))).sum(1)   # P(any orbit view sees the target)
    return q, w, visc
