"""F1-valid B2 bound (plan 2.8; review item 1). Scope as F0's B2: static subject, no false alarms, r_a = 50 m.

Changes vs bound/f0_b2.py (whose Frank-Wolfe machinery, delivery kernel and drone-path LMO are reused unchanged):
  * detection: per region k a CONCAVE detection function of cumulative effort e (drone-minutes in k),
        F_k(e) = max_{sum_b e_b = e} sum_b p_b (1 - sum_s w_bs exp(-h_bs e_b)),
    h_bs = max over (altitude band, speed) classes of -log(1 - q_bs,class) / T_sweep(class)  (no confirm factor:
    an optimistic upper envelope over every action the rules can take), water-filled over the 16 blocks on a 0.25 min
    grid. Sweeps are relaxed to continuous effort (interpolation is >= the integer-sweep detection), so F_k is an upper
    bound on what any F1 policy detects with e minutes in k. S_k(e) = 1 - F_k(e) / p_k is convex decreasing, so the
    B2 objective stays convex and the Frank-Wolfe certificate stays a valid lower bound on E[min(tau*, H)].
  * endurance: EMAX = max over speeds of the F1 endurance (minimum-power loiter), in minutes.
  * the delivery kernel uses the F1 planner-computable region link tables (support: P(up) > eps), as F0's does.
    A region average <= eps only bounds each of its 256 entries (16 x 16 block pairs; 16 blocks x 16 base sub-cells)
    by 256 eps, so the penalty for links treated as down uses EPS_AMP * eps (X2-bound-003; fixed before the F1
    freeze). Default eps = 1e-13 keeps that penalty <= 0.013 min at N = 64.
  * the planner tables are NOMINAL links (mesh 2.4 GHz, offset 0, nominal foliage and sigma). In any other link world
    (offset_obs_db / offset_db != 0, another foliage, arm or sigma) the kernel would not describe the truth links (an
    optimistic offset could make it invalid), so bound_cell uses the comm-blind kernel D = 0 there: valid at any link
    offset, and at F1 equal to the kernel bound late in the mission for N >= 4 (X2-bound-003 w_scan: W_late = 0 on
    every site, base and offset up to +40 dB; prior-mean W <= 0.26 min even at N = 2).
I16 (bound validity) is checked by the caller: every arm's mean min(tau*, H) >= B2 - MC error.
"""
import math
import numpy as np

from optsearch.bound import f0_b2 as B0
from optsearch.f0.params import F0Params
from .params import P1
from .products import energy as EN

P = F0Params()
GRID = 0.25            # minutes
EPS_AMP = 256          # entries behind one region-average table cell (16 x 16 block pairs; 16 blocks x 16 base sub-cells)
EPS = 1e-13            # support threshold of the delivery kernel (region averages)


def eps_penalty(M, H, eps, amp=EPS_AMP):
    """Upper bound (minutes) on what thresholding the region tables at eps can cost the bound: every node pair whose
    region average is <= eps has each underlying block-level P(up) <= amp * eps; over H steps and a horizon H."""
    return M * (M - 1) / 2 * H * (amp * eps) * H


def links_nominal(p1=P1, **wkw):
    """True iff the world's truth links are the ones the planner tables describe (the kernel's support is valid)."""
    return (not wkw.get("offset_obs_db") and not wkw.get("offset_db") and wkw.get("arm", "mesh") == "mesh"
            and wkw.get("foliage") in (None, p1.foliage_nominal) and wkw.get("sigma_db") in (None, p1.sigma_db)
            and wkw.get("link_model") in (None, p1.link_model) and not wkw.get("link_penalty_db"))


def _block_curves(w):
    R = w.R
    B = 16 * R
    q = np.asarray(w.q[:B], np.float64)                       # (B, S, 4)
    qw = np.asarray(w.qw[:B], np.float64)
    T = np.asarray(w.tsweep, np.float64).reshape(-1)          # class k = 2 alt + spd -> T[alt, spd]
    h = (-np.log1p(-np.clip(q, 0, 1 - 1e-9)) / T[None, None, :]).max(2)     # (B, S) best per-minute hazard
    pb = np.asarray(w.ppub[0, :B], np.float64)
    return h, qw, pb


def region_detection(w, H=480, N=64, n_lam=600):
    """F (R, n_grid): the optimal (water-filled) detected mass in region k with total effort e on the grid
    0, GRID, ..., N*H; p (R,) region prior mass. Parametric form: blocks get effort until their marginal gain
    m_b(e) = p_b sum_s w_s h_s exp(-h_s e) falls to a common level lam (KKT of a separable concave program)."""
    R = w.R
    h, qw, pb = _block_curves(w)
    emax = H * N
    grid = np.arange(0.0, emax + GRID / 2, GRID)
    out = np.zeros((R, len(grid)))
    for r in range(R):
        hb, wb, pr = h[16 * r:16 * r + 16], qw[16 * r:16 * r + 16], pb[16 * r:16 * r + 16]
        m0 = pr * (wb * hb).sum(1)                                   # marginal at e = 0
        if m0.max() <= 0:
            continue
        lam = np.geomspace(m0.max(), m0.max() * 1e-12, n_lam)       # (L,)
        lo = np.zeros((n_lam, 16))
        hi = np.full((n_lam, 16), float(emax))
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            m = pr[None, :] * (wb[None] * hb[None] * np.exp(-hb[None] * mid[..., None])).sum(-1)
            big = m > lam[:, None]
            lo = np.where(big, mid, lo)
            hi = np.where(big, hi, mid)
        eb = np.where(m0[None, :] > lam[:, None], 0.5 * (lo + hi), 0.0)
        Fb = pr[None, :] * (1 - (wb[None] * np.exp(-hb[None] * eb[..., None])).sum(-1))
        et, Ft = eb.sum(1), Fb.sum(1)
        et = np.r_[0.0, et]
        Ft = np.r_[0.0, Ft]
        o = np.argsort(et)
        out[r] = concave_majorant(grid, np.interp(grid, et[o], Ft[o]))
    p = np.asarray(w.P_tab[0, :R], np.float64)
    return out, p


def concave_majorant(x, y):
    """Least concave majorant (upper hull) of y(x); identity for concave input. Keeps the bound valid if numerical
    error makes a detection curve locally non-concave (prereg 2 (ii))."""
    hull = [0]
    for i in range(1, len(x)):
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (y[b] - y[a]) * (x[i] - x[a]) <= (y[i] - y[a]) * (x[b] - x[a]):
                hull.pop()
            else:
                break
        hull.append(i)
    return np.interp(x, x[hull], y[hull])


def curve_bound(w, N, H=480, F=None, p=None, eps_out=None):
    """U(t) = max detectable mass by t with total effort N*t drone-minutes (no travel, no delivery): water-filling the
    concave region functions F_k; an upper bound on P(found by t) for any F1 policy (I16, curve level)."""
    if F is None:
        F, p = region_detection(w, H, N)
    R, n = F.shape
    dF = np.diff(F, axis=1)                                         # marginal gains per GRID, non-increasing per region
    gains = np.sort(dF.ravel())[::-1]
    cum = np.r_[0.0, np.cumsum(gains)]
    U = np.zeros(H + 1)
    for t in range(H + 1):
        k = int(min(len(gains), round(N * t / GRID)))
        U[t] = cum[k]
    return np.minimum(U, 1.0)


class FW1(B0.FW):
    def __init__(self, w, N, D, F, p):
        super().__init__(w, N, D)
        self.F, self.p = F, p
        self.S = 1.0 - F / np.maximum(p[:, None], 1e-300)                  # (R, n) convex decreasing

    def _S_and_dS(self, cum):
        x = cum / GRID
        i = np.clip(np.floor(x).astype(int), 0, self.S.shape[1] - 2)
        fr = np.clip(x - i, 0, 1)
        Rr = np.arange(self.R)[None, :]
        s0, s1 = self.S[Rr, i], self.S[Rr, i + 1]
        return s0 + fr * (s1 - s0), (s1 - s0) / GRID

    def f_grad(self, rho):
        cum = np.cumsum(rho[1:], axis=0)
        S, dS = self._S_and_dS(cum)
        cT = self.c[:, 1:].T
        f = float((self.p * (self.g[:, 1] + (cT * S).sum(0))).sum() + self.eps_out * self.H)
        tail = np.cumsum((cT * dS)[::-1], axis=0)[::-1]
        grad = np.zeros_like(rho)
        grad[1:] = self.p[None, :] * tail
        return f, grad


def bound_cell(site, base, N, rf=(True, True, True), area=75, iters=200, eps=EPS, comm_blind=False, in_area=False,
               **wkw):
    """in_area=True: B2 on the in-area-renormalised prior (out-of-area mass removed), the valid bound for the in-area
    population (prereg 2 (ii)). Non-nominal link worlds (links_nominal False) get the comm-blind kernel."""
    import dataclasses
    from .world import build_world
    forced_blind = (not comm_blind) and not links_nominal(wkw.get("p1", P1), **wkw)
    comm_blind = comm_blind or forced_blind
    w = build_world(site, area, "static", base=base, rf=rf, **wkw)
    m_area = float(np.asarray(w.P_tab[0, :w.R], np.float64).sum())          # in-area prior mass before renormalising
    if in_area:
        Pt = w.P_tab.copy()
        Pt[:, :w.R] = Pt[:, :w.R] / Pt[0, :w.R].sum()
        Pt[:, w.Rp] = 0.0
        w = dataclasses.replace(w, P_tab=Pt)
    emax = int(math.floor(EN.summary(P1)["endurance_min_power_min"]))
    old = B0.EMAX
    B0.EMAX = emax
    try:
        if comm_blind:
            D, info = np.zeros((w.R, P.H + 1), int), dict(note="comm-blind" + (
                " (forced: non-nominal link world; the planner tables are nominal)" if forced_blind else ""))
        else:
            import dataclasses
            # F1 links are per position: the support of the region tables (planner averages > eps iff some block pair
            # can be up) is used; F0's inner-cell tables (rf[2]) do not apply at F1
            wk = dataclasses.replace(w, rf=(w.rf[0], w.rf[1], False) + tuple(w.rf[3:]))
            D, info = B0.delay_kernel(wk, N, eps)
        F, p = region_detection(w, P.H, N)
        if in_area:
            # region_detection reads the block prior (w.ppub, full-prior mass) for F and the renormalised P_tab for p:
            # rescale F by the in-area mass so F_k / p_k is the conditional detection curve (fixed rev 3.1; before,
            # F was divided by p.sum() = 1 and B2_in came out identical to the full-prior B2)
            F, p = F / m_area, p / p.sum()
        fw = FW1(w, N, D, F, p)
        lb, fval, hist = fw.solve(iters)
    finally:
        B0.EMAX = old
    M = N + 1
    pen = 0.0 if comm_blind else eps_penalty(M, P.H, eps)          # D = 0 thresholds nothing
    U = curve_bound(w, N, P.H, F, p)
    return dict(site=site, base=base, N=N, rf=list(rf), area=area, R=w.R, B2=lb - pen, fw_primal=fval, fw_gap=fval - lb,
                eps=eps, eps_amp=EPS_AMP, eps_penalty=pen, kernel=info, comm_blind=comm_blind, forced_blind=forced_blind,
                in_area=in_area, emax=emax, tier="F1",
                U_curve=U.round(6).tolist())
