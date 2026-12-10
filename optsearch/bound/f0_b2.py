"""B2 for F0-0.2 in the bound's scope (static subject, fa_rate = 0, r_a = 50 m): delivery kernel + Frank-Wolfe.

Kernel K_F0 (support kernel; theory_bound_draft.md §9). For a detection look at time T in region k:
  D_k(T) = min{ L(k) (fly home and land: a landed drone has P(base link) = 1),
               min j >= 0 s.t. the finder can be in a region r within j steps and r has a POSSIBLE path to the base
               (every hop P(up) > eps at some altitude / sub-position) through <= N-1 relay regions that drones can
               occupy by time T + j }
  side channel: excluded when rf[1] (imagery gate: an SBD report cannot dispatch); otherwise p_sky > 0 everywhere,
               so D = 0 (the bound is then the comm-blind bound).
  g_k(T) = lower envelope over T' >= T of min(T' + D_k(T'), H) (non-decreasing, needed for convexity).
Why a support kernel: F0 links are a Gaussian-copula AR(1) per drone pair and policies see last-step connectivity, so
conditional on the history a link with any P(up) > 0 can be up with probability arbitrarily close to 1. The only
history-proof statement is which links CAN be up. Links with P(up) <= eps are treated as down; the event that any such
link is up somewhere in [0, H] has probability <= (M choose 2) H eps (the latent is exogenous), which costs at most
H times that in RMST (subtracted from the bound).

Search side: the B2 copy with the free kernel reduces (Jensen, convex survival) to min over drone flows rho of
  f(rho) = sum_k p_k [ g_k(1) + sum_T c_k(T) S_k(T) ] + eps_out H,  S_k(T) = exp(-r_k sum_{T'<=T} rho_T'(k)),
c_k(T) = g_k(T+1) - g_k(T) >= 0, r_k = max over altitudes of the per-minute detection rate (F0: p_hit = 1 - e^{-rate}).
rho = N x a mixture of single-drone paths on a time-expanded (region, energy) graph: 8-neighbour moves (0.9 km/min
from anywhere in a 1 km region reaches only the 8 neighbours), energy 40 min, a drone at y needs >= L(y) min to land,
landing step + 3 swap minutes on the ground, then takeoff. Relays are free (a drone may look and relay at once).
f is convex; Frank-Wolfe gives a certified lower bound f(rho) + grad . (s - rho) at every iteration.
"""
from __future__ import annotations

import math

import numpy as np

from optsearch.f0.params import F0Params
from optsearch.f0.world import build_world

P = F0Params()
EMAX = int(P.endurance)


def region_geometry(w):
    R = w.R
    xy = w.reg_xy[:R].astype(float)
    # 8-neighbourhood in the 1 km grid (area regions only)
    d = np.abs(xy[:, None, :] - xy[None, :, :]).max(-1)
    nbr = [np.nonzero(d[y] <= 1.01)[0] for y in range(R)]
    # min distance from the base to each region square, steps to land
    bx, by = float(w.base_xy[0]), float(w.base_xy[1])
    dx = np.maximum(np.abs(xy[:, 0] - bx) - 0.5, 0)
    dy = np.maximum(np.abs(xy[:, 1] - by) - 0.5, 0)
    dmin = np.hypot(dx, dy)
    L = np.maximum(1, np.ceil(dmin / P.v_cruise - 1e-9)).astype(int)
    return nbr, L, dmin


def possible_links(w, eps):
    """(R,R) bool region-region and (R,) region-base 'can be up' under F0-0.2 with w.rf."""
    R = w.R
    rr = (w.p_rr[:, :R, :R].max(0) > eps)
    rb = (w.p_rb[:, :R].max(0) > eps)
    xy = w.reg_xy[:R].astype(float)
    if w.rf[2]:
        # inner 250 m cells (10 km box) -> outer region membership
        n = 40
        c = (np.arange(n) + 0.5) * 0.25 - 5.0125
        IX, IY = np.meshgrid(c, -c)                       # row 0 = north
        ix, iy = IX.ravel(), IY.ravel()
        own = -np.ones(n * n, int)
        for k in range(R):
            m = (np.abs(ix - xy[k, 0]) <= 0.5) & (np.abs(iy - xy[k, 1]) <= 0.5)
            own[m] = k
        inn = own >= 0
        Mb = np.zeros((n * n, R), bool)
        Mb[np.nonzero(inn)[0], own[inn]] = True
        pin = (np.asarray(w.in_p_rr, np.float32).max(0) > eps)
        rr |= (Mb.T.astype(np.float32) @ pin.astype(np.float32) @ Mb.astype(np.float32)) > 0
        rb |= (Mb.T.astype(np.float32) @ (np.asarray(w.in_p_rb).max(0) > eps).astype(np.float32)) > 0
    # within 0.15 km of the base counts as at the base (rf[2] or a non-IPP base)
    if w.rf[2] or np.any(np.asarray(w.base_xy) != 0):
        bx, by = float(w.base_xy[0]), float(w.base_xy[1])
        dx = np.maximum(np.abs(xy[:, 0] - bx) - 0.5, 0)
        dy = np.maximum(np.abs(xy[:, 1] - by) - 0.5, 0)
        rb |= np.hypot(dx, dy) < 0.15
    np.fill_diagonal(rr, True)
    return rr, rb


def bfs(adj_list, sources, R, allowed=None):
    INF = 10 ** 6
    d = np.full(R, INF)
    frontier = [s for s in sources if allowed is None or allowed[s]]
    for s in frontier:
        d[s] = 0
    k = 0
    while frontier:
        k += 1
        nxt = []
        for u in frontier:
            for v in adj_list[u]:
                if d[v] == INF and (allowed is None or allowed[v]):
                    d[v] = k
                    nxt.append(v)
        frontier = nxt
    return d


def delay_kernel(w, N, eps=1e-10, sbd_dispatch=None):
    """D[k, T] for T = 1..H (index T), and diagnostics."""
    R, H = w.R, P.H
    nbr, L, dmin = region_geometry(w)
    rr, rb = possible_links(w, eps)
    if sbd_dispatch is None:
        sbd_dispatch = not w.rf[1]
    if sbd_dispatch:
        return np.zeros((R, H + 1), int), dict(note="side channel can dispatch: D = 0")
    takeoff = np.nonzero(L == 1)[0]
    step_from_base = bfs(nbr, list(takeoff), R) + 1          # earliest time a drone can be in y
    adj = [np.nonzero(rr[y])[0] for y in range(R)]
    stepd = np.stack([bfs(nbr, [k], R) for k in range(R)])  # finder move distance
    D = np.zeros((R, H + 1), int)
    cache = {}
    Tstab = int(step_from_base.max()) + 2
    for T in range(1, H + 1):
        Tc = min(T, Tstab)
        if Tc in cache:
            D[:, T] = cache[Tc]
            continue
        dk = L.copy()
        for j in range(0, int(L.max()) + 1):
            avail = step_from_base <= Tc + j
            # hop distance to base: regions with a possible base link are 1 hop; relays must be 'avail'
            # recompute with relay availability: BFS where intermediate nodes must be avail
            INF = 10 ** 6
            h = np.full(R, INF)
            src = np.nonzero(rb)[0]
            h[src] = 1
            frontier = [s for s in src if avail[s]]
            k = 1
            while frontier:
                k += 1
                nxt = []
                for u in frontier:
                    for v in adj[u]:
                        if h[v] == INF:
                            h[v] = k
                            if avail[v]:
                                nxt.append(v)
                frontier = nxt
            ok = h <= N                                       # <= N-1 relays
            reach = (stepd <= j) & ok[None, :]
            can = reach.any(1)
            dk = np.where(can & (dk > j), j, dk)
        cache[Tc] = dk
        D[:, T] = dk
    return D, dict(L=L.tolist(), frac_direct=float(rb.mean()), frac_D0_late=float((D[:, -1] == 0).mean()),
                   D_mean_late=float(D[:, -1].mean()), D_max_late=int(D[:, -1].max()))


def g_table(D, H):
    T = np.arange(H + 1)
    g = np.minimum(T[None, :] + D, H).astype(float)
    g[:, 0] = g[:, 1]
    # lower envelope over T' >= T
    return np.minimum.accumulate(g[:, ::-1], axis=1)[:, ::-1]


class FW:
    def __init__(self, w, N, D):
        self.w, self.N, self.H = w, N, P.H
        R = w.R
        self.R = R
        self.nbr, self.L, _ = region_geometry(w)
        deg = max(len(n) for n in self.nbr)
        self.nb = np.array([np.r_[n, [n[0]] * (deg - len(n))] for n in self.nbr]).astype(int)     # padded with a duplicate
        self.p = w.P_tab[0, :R].astype(float)
        self.eps_out = float(w.P_tab[0, w.Rp])
        self.r = np.asarray(w.rate[:, :R], float).max(0)
        self.g = g_table(D, self.H)                                 # (R, H+1)
        c = np.diff(self.g, axis=1)                                 # c[:, T-1] = g(T+1)-g(T), T = 1..H-1 -> idx 1..
        self.c = np.zeros((R, self.H + 1))
        self.c[:, 1:self.H] = c[:, 1:self.H]
        self.c[:, self.H] = self.H - self.g[:, self.H]
        self.landable = self.L == 1

    def f_grad(self, rho):
        """rho (H+1, R) occupancy at times 0..H (row 0 unused)."""
        cum = np.cumsum(rho[1:], axis=0)                             # (H, R) effort through T = 1..H
        S = np.exp(-self.r[None, :] * cum)                           # S(T), T = 1..H
        cT = self.c[:, 1:].T                                         # (H, R)
        f = float((self.p * (self.g[:, 1] + (cT * S).sum(0))).sum() + self.eps_out * self.H)
        tail = np.cumsum((cT * S)[::-1], axis=0)[::-1]               # sum_{T >= tau}
        grad = np.zeros_like(rho)
        grad[1:] = -(self.p * self.r)[None, :] * tail
        return f, grad

    def lmo(self, wgt):
        """Max-weight single-drone path; wgt (H+1, R) = -grad >= 0. Returns occupancy (H+1, R) of N drones."""
        H, R, E = self.H, self.R, EMAX
        NEG = -1e18
        e_idx = np.arange(E + 1)
        feas = e_idx[None, :] >= self.L[:, None]                    # flying (y, e) needs e >= L(y)
        Vf = np.where(feas, 0.0, NEG)                               # value-to-go at T = H (flying)
        Vl = np.zeros(4)                                            # landed s = 3, 2, 1, 0
        chf = np.zeros((H + 1, R, E + 1), np.int16)                 # choice: -1 land, else neighbour slot
        chl = np.zeros(H + 1, np.int8)                               # landed 0: 0 stay, 1 takeoff
        tko = np.zeros(H + 1, np.int32)
        Vf = Vf + wgt[H][:, None] * feas
        for T in range(H - 1, -1, -1):
            # next-state values at T+1 for a flying drone at (y, e): move to (y', e-1)
            nxt = np.full((R, E + 1), NEG)
            Vshift = np.full((R, E + 1), NEG)
            Vshift[:, 1:] = Vf[:, :-1]                               # (y', e) <- value at (y', e-1)
            cand = Vshift[self.nb]                                   # (R, deg, E+1)
            best_slot = cand.argmax(1)
            nxt = np.take_along_axis(cand, best_slot[:, None, :], 1)[:, 0, :]
            land = np.where(self.landable[:, None] & (e_idx[None, :] >= 1), Vl[0], NEG)
            useland = land > nxt
            choice = np.where(useland, -1, best_slot)
            newVf = np.maximum(nxt, land)
            if T >= 1:
                newVf = newVf + wgt[T][:, None]
            newVf = np.where(feas, newVf, NEG)
            # landed transitions
            tk = np.where(self.landable, Vf[:, E - 1], NEG)            # takeoff into (y', E-1) at T+1
            ky = int(np.argmax(tk))
            newVl = np.array([Vl[1], Vl[2], Vl[3], max(Vl[3], tk[ky])])
            chl[T] = 1 if tk[ky] > Vl[3] else 0
            tko[T] = ky
            chf[T] = choice
            Vf, Vl = newVf, newVl
        # forward from landed s=0 at T = 0
        occ = np.zeros((H + 1, R))
        state = ("L", 0)
        for T in range(0, H):
            if state[0] == "L":
                s = state[1]
                if s > 0:
                    state = ("L", s - 1)
                elif chl[T] == 1:
                    y = tko[T]
                    state = ("F", y, E - 1)
                    occ[T + 1, y] = 1
                continue
            _, y, e = state
            ch = chf[T][y, e]
            if ch == -1:
                state = ("L", 3)
                continue
            y2 = self.nb[y, ch]
            state = ("F", y2, e - 1)
            occ[T + 1, y2] = 1
        return self.N * occ

    def solve(self, iters=300, verbose=False):
        H, R = self.H, self.R
        w0 = np.zeros((H + 1, R))
        w0[1:] = self.p[None, :]
        rho = self.lmo(w0)
        best_lb, hist = -np.inf, []
        for it in range(iters):
            f, g = self.f_grad(rho)
            s = self.lmo(np.maximum(-g, 0.0))
            gap = float((g * (rho - s)).sum())
            lb = f - gap
            best_lb = max(best_lb, lb)
            hist.append((f, lb))
            if verbose and it % 25 == 0:
                print(it, f, lb, best_lb, flush=True)
            # exact line search on [0, 1]
            d = s - rho
            lo, hi = 0.0, 1.0
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                _, gm = self.f_grad(rho + mid * d)
                if (gm * d).sum() > 0:
                    hi = mid
                else:
                    lo = mid
            rho = rho + 0.5 * (lo + hi) * d
        self.rho = rho
        return best_lb, f, hist


def bound_cell(site, base, N, rf=(True, True, True), area=75, iters=300, eps=1e-10, comm_blind=False):
    w = build_world(site, area, "static", base=base, rf=rf)
    if comm_blind:
        D, info = np.zeros((w.R, P.H + 1), int), dict(note="comm-blind")
    else:
        D, info = delay_kernel(w, N, eps)
    fw = FW(w, N, D)
    lb, fval, hist = fw.solve(iters)
    M = N + 1
    pen = M * (M - 1) / 2 * P.H * eps * P.H
    return dict(site=site, base=base, N=N, rf=list(rf), area=area, R=w.R, B2=lb - pen, fw_primal=fval,
                fw_gap=fval - lb, eps_penalty=pen, kernel=info, comm_blind=comm_blind)
