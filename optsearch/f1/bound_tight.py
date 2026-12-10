"""F1-bound-tight (Docs/Research/optsearch/experiments/F1-bound-tight, D0162): a tighter, still valid, comm-blind lower
bound on E[min(tau, H)] for the SIM-F1-claims (ii) cells. NEW code; the frozen f1/bound.py and bound/f0_b2.py are
imported and reused unchanged (FW1 objective, drone-path LMO, curve_bound, concave_majorant). Only the per-region
detection curves F_k and the sortie length EMAX change. Ladder (each level adds one tightening to the previous):

  L0  the frozen comm-blind B2 (f1/bound.bound_cell(comm_blind=True)), quoted from SIM-F1-claims bounds.json
  L1  EMAX = 40 min (frozen: 42 = min-power endurance). Every minute that can earn search effort drains >= 1 cruise-
      minute (sweep at 15 m/s 1.00, at 7 m/s 1.08, transit 1.00; only an on-target loiter drains 0.948 and it earns no
      effort), the battery holds 40, and the forced-return rule lands a drone with energy >= -0.23 (see DESIGN.md), so a
      sortie has <= 40 effort-earning minutes. Dropping a sortie's loiter minutes moves its later effort earlier, which
      can only lower the bound's objective, so the bound over 40-minute sorties stays below every policy's J.
  L2  episode-level search speed (Flags.spd: one speed per episode). For speed v the per-latent hazard is the max over
      the two altitude bands at v (frozen: max over all four (band, speed) classes). B = min over v in {7, 15 m/s}:
      every policy runs one v per episode, a randomised policy is a mixture, so J >= min_v B_v.
  L3  latent-aware band choice. The latent visibility state s of the subject's block is hidden and persistent, so a
      policy splits a block's effort e over the bands (x_lo + x_hi = e) without knowing s:
          F_b(e) = p_b * max_{x_lo + x_hi = e} sum_s w_bs (1 - exp(-(h_bs,lo x_lo + h_bs,hi x_hi)))
      (frozen: max over classes INSIDE the latent sum, i.e. a different class per hidden state). Concave (sup-
      convolution of a jointly concave function), so the FW certificate stays valid.

Numerical validity: block curves are represented by TANGENT lines (value + supergradient) at sample efforts, whose
lower envelope is a concave piecewise-linear function >= the true F_b everywhere (concave functions lie below their
tangents). Blocks are combined exactly (merge of linear pieces by slope = optimal water-filling of PL concave curves).
The region curve is put on FW1's 0.25-min grid with each grid point raised by the largest excess of the PL curve over
the chords of its two adjacent intervals, so FW1's linear interpolation never undercuts it. Approximate band splits add the KKT residual
(lambda_max - lambda_min_used) * e to the value. `check_envelope` asserts all of this on a 4x finer grid.

  python -m optsearch.f1.bound_tight run OUT_JSON SITE [SITE ...] [--N 16,64] [--bases clearing,d200] [--heldout-token]
  python -m optsearch.f1.bound_tight golden OUT_JSON SITE N [SITE N ...] [--heldout-token]
"""
import json, math, os, socket, sys, time
import numpy as np

from optsearch.bound import f0_b2 as B0
from optsearch.f1 import bound as BF
from optsearch.f0.params import F0Params

P = F0Params()
GRID = BF.GRID
EMAX_L1 = 40
N_SAMPLES = 400


# ------------------------------------------------------------------------------------------------ block curves
def hazards(w, classes):
    """(B, S, K) per-minute hazards of the given (band, speed) classes k = 2 * alt + spd; qw (B, S); pb (B,)."""
    B = 16 * w.R
    q = np.asarray(w.q[:B], np.float64)[:, :, classes]
    T = np.asarray(w.tsweep, np.float64).reshape(-1)[classes]
    h = -np.log1p(-np.clip(q, 0, 1 - 1e-9)) / T[None, None, :]
    return h, np.asarray(w.qw[:B], np.float64), np.asarray(w.ppub[0, :B], np.float64)


def block_tangents(h, qw, pb, e):
    """Tangent lines of the per-block detection curves at efforts e (n,): values V (Bn, n), slopes Sl (Bn, n), both
    already upper (value + KKT residual; slope = largest band partial). h (Bn, S, K) with K in {1, 2}."""
    E = e[None, :, None]                                                     # (1, n, 1)
    W = qw[:, None, :]                                                       # (Bn, 1, S)
    if h.shape[2] == 1:
        hh = h[:, None, :, 0]                                                # (Bn, 1, S)
        ex = np.exp(-E * hh)
        G = (W * (1 - ex)).sum(-1)
        lam = (W * hh * ex).sum(-1)
        return pb[:, None] * G, pb[:, None] * lam
    h0, h1 = h[:, None, :, 0], h[:, None, :, 1]                              # (Bn, 1, S)

    def dGda(a):                                                             # a (Bn, n) share of effort in band 0
        ha = a[..., None] * h0 + (1 - a[..., None]) * h1
        return (W * (h0 - h1) * np.exp(-E * ha)).sum(-1) * e[None, :]
    Bn, n = h.shape[0], len(e)
    lo, hi = np.zeros((Bn, n)), np.ones((Bn, n))
    d0, d1 = dGda(lo), dGda(hi)
    for _ in range(50):                                                      # G concave in a: bisect on dG/da
        mid = 0.5 * (lo + hi)
        pos = dGda(mid) > 0
        lo, hi = np.where(pos, mid, lo), np.where(pos, hi, mid)
    a = np.where(d1 >= 0, 1.0, np.where(d0 <= 0, 0.0, 0.5 * (lo + hi)))
    ha = a[..., None] * h0 + (1 - a[..., None]) * h1
    ex = np.exp(-E * ha)
    G = (W * (1 - ex)).sum(-1)
    p0, p1 = (W * h0 * ex).sum(-1), (W * h1 * ex).sum(-1)                   # band partials at the split
    lam = np.maximum(p0, p1)
    lmin = np.minimum(np.where(a > 0, p0, np.inf), np.where(a < 1, p1, np.inf))
    resid = np.where(np.isfinite(lmin), lam - lmin, 0.0) * e[None, :]
    return pb[:, None] * (G + resid), pb[:, None] * lam


def lower_env_pieces(v, s, e):
    """Min of the lines v_j + s_j (x - e_j) on x >= 0 as (value at 0, [(slope, length)]) with slopes non-increasing;
    the last piece has length inf."""
    o = np.lexsort((v - s * e, -s))                                          # slope desc, then intercept asc
    lines = []
    for j in o:
        b, m = v[j] - s[j] * e[j], s[j]
        if lines and abs(lines[-1][0] - m) < 1e-300:
            continue                                                         # same slope: keep the smaller intercept
        while lines:
            m1, b1, x1 = lines[-1]
            x = (b - b1) / (m1 - m)                                          # where the new line goes below
            if x <= x1:
                lines.pop()
            else:
                lines.append((m, b, x)); break
        else:
            lines.append((m, b, 0.0))
    pieces = []
    for i, (m, b, x) in enumerate(lines):
        x0 = max(x, 0.0)
        x1 = lines[i + 1][2] if i + 1 < len(lines) else np.inf
        if x1 > x0:
            pieces.append((m, x1 - x0))
    return float(lines[0][1]), pieces                                         # first hull line starts at x = 0


def region_curve(tan_v, tan_s, e, emax):
    """Exact water-filling of the 16 block envelopes: breakpoints (X, Y) of the region's concave PL upper curve."""
    v0, allp = 0.0, []
    for b in range(tan_v.shape[0]):
        if tan_v[b].max() <= 0 and tan_s[b].max() <= 0:
            continue
        z, p = lower_env_pieces(tan_v[b], tan_s[b], e)
        v0 += max(z, 0.0)
        allp += p
    allp.sort(key=lambda t: -t[0])
    X, Y = [0.0], [v0]
    for m, L in allp:
        if X[-1] >= emax:
            break
        L = min(L, emax - X[-1])
        X.append(X[-1] + L); Y.append(Y[-1] + max(m, 0.0) * L)
    if X[-1] < emax:
        X.append(emax); Y.append(Y[-1])
    return np.array(X), np.array(Y)


def on_grid(X, Y, grid, cap):
    """Grid values whose linear interpolation is >= the PL curve (X, Y) everywhere on [0, grid[-1]], capped at cap.
    Per-interval correction: e_i = largest excess of the PL curve over the chord of interval i (attained at a breakpoint);
    grid point i is raised by max(e_{i-1}, e_i), so the interpolation on interval i is >= chord + e_i >= the curve."""
    g = np.interp(grid, X, Y)
    G = grid[1] - grid[0]
    inside = (X > 0) & (X < grid[-1])
    xb = X[inside]
    exc_b = np.interp(xb, X, Y) - np.interp(xb, grid, g)
    e = np.zeros(len(grid) - 1)
    np.maximum.at(e, np.clip(np.floor(xb / G).astype(int), 0, len(e) - 1), np.maximum(exc_b, 0.0))
    raise_ = np.maximum(np.r_[0.0, e], np.r_[e, 0.0])
    return np.minimum(g + raise_ + 1e-12, cap), float(e.max(initial=0.0))


def region_detection_tight(w, N, classes, mix, H=480):
    """F (R, n_grid), p (R,) as f1/bound.region_detection, for the given classes; mix=False: per-latent max over the
    classes (frozen form), mix=True (two classes): latent-blind split."""
    R = w.R
    h, qw, pb = hazards(w, classes)
    if not mix:
        h = h.max(2, keepdims=True)
    emax = float(H * N)
    grid = np.arange(0.0, emax + GRID / 2, GRID)
    e = np.r_[0.0, np.geomspace(1e-3, emax, N_SAMPLES)]
    out, excs = np.zeros((R, len(grid))), []
    for r in range(R):
        sl = slice(16 * r, 16 * r + 16)
        if pb[sl].max() <= 0:
            continue
        tv, ts = block_tangents(h[sl], qw[sl], pb[sl], e)
        X, Y = region_curve(tv, ts, e, emax)
        out[r], ex = on_grid(X, Y, grid, pb[sl].sum())
        out[r] = BF.concave_majorant(grid, out[r])
        excs.append(ex)
    p = np.asarray(w.P_tab[0, :R], np.float64)
    return out, p, dict(max_chord_excess=float(max(excs, default=0.0)))


def check_envelope(w, N, classes, mix, F, regions=None, H=480, n_check=4000):
    """Validity check of the numerics: the curve FW1 uses (linear interpolation of F on the grid) is >= a direct
    evaluation of the true region optimum, in EVERY region with mass and over the FULL effort range [0, H*N] (half the
    points uniform, half log-spaced from 1e-3, plus both ends). The reference is built from exact per-block values at a
    4x denser sample set, water-filled over chords (chords lie below the concave true curve, so the reference is <= the
    true optimum up to its own chord error, which shrinks with the denser sample)."""
    h, qw, pb = hazards(w, classes)
    if not mix:
        h = h.max(2, keepdims=True)
    emax = float(H * N)
    grid = np.arange(0.0, emax + GRID / 2, GRID)
    rng = np.random.default_rng(0)
    x = np.sort(np.r_[0.0, emax, rng.uniform(0, emax, n_check // 2), np.geomspace(1e-3, emax, n_check // 2)])
    ed = np.r_[0.0, np.geomspace(1e-3, emax, 4 * N_SAMPLES)]
    worst, n_reg = np.inf, 0
    for r in (range(w.R) if regions is None else regions):
        sl = slice(16 * r, 16 * r + 16)
        if pb[sl].max() <= 0:
            continue
        n_reg += 1
        tv, _ = block_tangents(h[sl], qw[sl], pb[sl], ed)                     # values at exact points (+tiny resid)
        dv = np.diff(tv, axis=1)
        de = np.diff(ed)[None, :].repeat(tv.shape[0], 0)
        o = np.argsort(-(dv / de).ravel())
        cx = np.r_[0.0, np.cumsum(de.ravel()[o])]
        cy = np.r_[0.0, np.cumsum(dv.ravel()[o])]
        lower = np.interp(x, cx, cy)
        used = np.interp(x, grid, F[r])
        worst = min(worst, float((used - lower).min()))
    return dict(min_margin=float(worst), n_regions=n_reg, n_points=int(len(x)), range=[0.0, emax],
                ok=bool(n_reg > 0 and worst >= -1e-9))


# ------------------------------------------------------------------------------------------------ bounds
def fw_bound(w, N, F, p, emax, iters):
    old = B0.EMAX
    B0.EMAX = int(emax)
    try:
        fw = BF.FW1(w, N, np.zeros((w.R, P.H + 1), int), F, p)
        lb, fval, _ = fw.solve(iters)
    finally:
        B0.EMAX = old
    return float(lb), float(fval - lb)


SPEEDS = {7: 0, 15: 1}


def bound_cell_tight(site, base, N, rf=(True, True, True, False, False, False), levels=("L1", "L2", "L3"), iters=200,
                     check=True, **wkw):
    from .world import build_world
    w = build_world(site, 75, "static", base=base, rf=tuple(rf), **wkw)
    out = dict(site=site, base=base, N=N, rf=list(rf), R=w.R, iters=iters, levels={})
    allc = [0, 1, 2, 3]
    for L in levels:
        t0 = time.time()
        if L == "L1":
            F, p, info = region_detection_tight(w, N, allc, mix=False)
            lb, gap = fw_bound(w, N, F, p, EMAX_L1, iters)
            res = dict(B=lb, fw_gap=gap, chord=info["max_chord_excess"], U={"all": BF.curve_bound(w, N, P.H, F, p).round(6).tolist()})
            if check:
                res["check"] = check_envelope(w, N, allc, False, F)
        else:
            per = {}
            for v, spd in SPEEDS.items():
                cl = [spd, 2 + spd]                                          # bands 0 (low) and 1 (high) at speed v
                F, p, info = region_detection_tight(w, N, cl, mix=(L == "L3"))
                lb, gap = fw_bound(w, N, F, p, EMAX_L1, iters)
                per[str(v)] = dict(B=lb, fw_gap=gap, chord=info["max_chord_excess"],
                                   U=BF.curve_bound(w, N, P.H, F, p).round(6).tolist())
                if check:
                    per[str(v)]["check"] = check_envelope(w, N, cl, L == "L3", F)
            res = dict(B=min(x["B"] for x in per.values()), per_speed=per)
        res["secs"] = round(time.time() - t0, 1)
        out["levels"][L] = res
        print(f'RC-PROGRESS {{"done": {len(out["levels"])}, "total": {len(levels)}}}', flush=True)
    return out


GOLDEN_TOL = dict(up_rel=1e-6, down_rel=0.01, curve=-1e-8)


def golden(site, N, base="clearing", rf=(True, True, True, False, False, False), iters=200):
    """L0 reproduction: this module with the frozen settings (all four classes, per-latent max, EMAX 42) against the
    frozen f1/bound.bound_cell(comm_blind=True). B is a LOWER bound on time and FW1's objective decreases in F; this
    module's curve is a tangent (upper) envelope >= the frozen interpolated curve, so a LARGER curve gives a LOWER bound.
    Required (hard gate, enforced in bound_tight_analyze):
        F_here - F_frozen >= -1e-8 on the grid          (curve at least the frozen one)
        B_here <= B_frozen * (1 + 1e-6)                  (hence bound not above the frozen one)
        B_here >= B_frozen * (1 - 0.01)                  (reproduction: only grid / tangent rounding separates them)."""
    from .world import build_world
    from .products import energy as EN
    from .params import P1
    w = build_world(site, 75, "static", base=base, rf=tuple(rf))
    emax = int(math.floor(EN.summary(P1)["endurance_min_power_min"]))
    F, p, info = region_detection_tight(w, N, [0, 1, 2, 3], mix=False)
    Ff, pf = BF.region_detection(w, P.H, N)
    lb, gap = fw_bound(w, N, F, p, emax, iters)
    fz = BF.bound_cell(site, base, N, rf=tuple(rf), comm_blind=True, iters=iters)
    d = F - Ff
    return dict(site=site, N=N, B_here=lb, B_frozen=fz["B2"], rel=(lb - fz["B2"]) / fz["B2"], emax=emax,
                F_minus_frozen=dict(min=float(d.min()), max=float(d.max())), chord=info["max_chord_excess"],
                ok=golden_ok(lb, fz["B2"], float(d.min())))


def golden_ok(b_here, b_frozen, dmin, tol=GOLDEN_TOL):
    return bool(dmin >= tol["curve"] and b_here <= b_frozen * (1 + tol["up_rel"])
                and b_here >= b_frozen * (1 - tol["down_rel"]))


def main(argv):
    from optsearch.campaign.run import repoint
    if "--heldout-token" in argv:
        os.environ.setdefault("OPTSEARCH_EVAL_TOKEN", "D0096")
    opt = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    pos = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or not argv[i - 1].startswith("--"))]
    t0 = time.time()
    wp = repoint()
    mode, out = pos[0], pos[1]
    res = json.load(open(out)) if os.path.exists(out) else {}
    if mode == "golden":                                                     # golden OUT SITE N [SITE N ...]
        for site, N in zip(pos[2::2], pos[3::2]):
            if f"{site}|{N}" not in res:
                res[f"{site}|{N}"] = golden(site, int(N))
                json.dump(res, open(out, "w"), indent=1)
    else:
        Ns = [int(x) for x in opt("--N", "16,64").split(",")]
        bases = opt("--bases", "clearing,d200").split(",")
        levels = tuple(opt("--levels", "L1,L2,L3").split(","))
        for site in pos[2:]:
            for base in bases:
                for N in Ns:
                    key = f"{site}|{base}|0|{N}|static|1|nofa"
                    if key in res:
                        continue
                    res[key] = bound_cell_tight(site, base, N, levels=levels)
                    json.dump(res, open(out, "w"), indent=1)
    json.dump(res, open(out, "w"), indent=1)
    rd = os.environ.get("CRANE_RUN_DIR")
    if rd:
        json.dump(dict(ok=1, n=len(res), secs=round(time.time() - t0, 1), mode=mode, wp_manifest_hash=wp,
                       host=socket.gethostname()), open(os.path.join(rd, "metrics.json"), "w"))


if __name__ == "__main__":
    main(sys.argv[1:])
