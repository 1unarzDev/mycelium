"""F0 binding cells (mobile subject, false alarms, imagery gate, canopy base): moving-target floor of Theorem B5.

What this computes (theory_bound_v2_draft.md §5): B5 with every history-proof kernel collapses at F0 to the search part
(D0071), and the latent-link version of B5 has no finite F0 abstraction yet (§5.3). What IS valid in the binding cells
and computable on a laptop is the moving-target search floor that B5 sits on:
    RMST_H(pi) >= E[min(T_d + 1, H)] >= min_rho  E_xi[ 1 + sum_{T=1}^{H-1} exp(-sum_{s<=T} r(xi_s) rho_s(xi_s)) ]
  * T_d = first step with a true hit; a correct dispatch at step t gives tau = t + 1 >= T_d + 1 (condition A1': a
    correct dispatch needs a fix of the true subject; lucky false-alarm dispatches are measured, not bounded);
  * xi = the subject's region track, simulated with F0's own motion model (motion.py / env.step order: the subject
    moves, then drones look); detection of a subject in region k by a drone searching k has p = 1 - exp(-rate);
  * Lemma B0 (pre-detection trajectory independent of X, false alarms included) + Jensen (exp convex) give the
    second inequality for any fractional drone flow rho = E[occupancy] on W7's energy-aware time-expanded graph;
  * the subject law enters through K sampled tracks (sample-average approximation). E[min_rho F_K] <= min_rho F
    (Mak, Morton & Wood 1999), and Frank-Wolfe's certificate lb_K <= min F_K, so a one-sided t lower confidence
    bound over independent replications of lb_K is a statistically valid bound.
usage: python -m optsearch.bound.b3_f0 OUT.json SITE N [K] [reps] [iters]
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

from optsearch.bound.f0_b2 import FW, P
from optsearch.f0.env import GX0
from optsearch.f0.params import MOTION
from optsearch.f0.world import build_world


def grid_idx_np(xy):
    col = np.clip(np.floor(xy[..., 0] + GX0).astype(np.int64), 0, 39)
    row = np.clip(np.floor(GX0 - xy[..., 1]).astype(np.int64), 0, 39)
    return row * 40 + col


def sample_tracks(w, motion, K, seed, H=P.H):
    """(K, H) int region index of the subject at env step t = 0..H-1 (after t+1 moves; -1 = outside the area).
    Stratified: round(area_mass K) tracks start inside the area, the rest outside (same prior, conditioned)."""
    rng = np.random.default_rng(seed)
    mp = MOTION[motion]
    g2a_exact = -np.ones(1600, np.int64)
    g2a_exact[w.area_grid] = np.arange(w.R)
    pr = np.r_[w.prior0_grid, w.out_tile].astype(np.float64)
    pr = pr / pr.sum()
    inside = np.r_[g2a_exact >= 0, False]
    k_in = int(round(w.area_mass * K))
    cells = np.r_[rng.choice(1601, k_in, p=np.where(inside, pr, 0) / pr[inside].sum()),
                  rng.choice(1601, K - k_in, p=np.where(~inside, pr, 0) / pr[~inside].sum())]
    tile = cells < 1600
    row, col = cells // 40, cells % 40
    off = rng.uniform(0, 1, (K, 2))
    x = np.where(tile, col - GX0 + off[:, 0], 99.0)
    y = np.where(tile, GX0 - row - off[:, 1], 99.0)
    st = np.where(rng.random(K) < mp.p_start_moving, 0, 1) if mp.mobile else np.full(K, 2)
    hd = rng.uniform(0, 2 * np.pi, K)
    sin = tile.copy()
    reg = np.full((K, H), -1, np.int32)
    for t in range(H):
        hd = hd + rng.normal(0, mp.heading_sd, K)
        moving = mp.mobile & (st == 0) & sin
        v = mp.v_move_m / 1000.0 * P.dt
        x = x + np.where(moving, v, 0.0) * np.cos(hd)
        y = y + np.where(moving, v, 0.0) * np.sin(hd)
        u0, u1 = rng.random(K), rng.random(K)
        nst = st.copy()
        nst = np.where((st == 0) & (u0 < mp.p_move_rest), 1, np.where((st == 1) & (u0 < mp.p_rest_move), 0, nst))
        if mp.mobile:
            nst = np.where((st < 2) & (u1 < mp.p_stop), 2, nst)
        st = nst
        sin = sin & (np.abs(x + 0.05) < GX0) & (np.abs(y + 0.05) < GX0)
        gi = grid_idx_np(np.stack([x, y], -1))
        reg[:, t] = np.where(sin, g2a_exact[gi], -1)
    return reg


class FWTrack(FW):
    """W7's Frank-Wolfe on the energy-aware flow polytope, objective = SAA over subject tracks (moving target)."""

    def __init__(self, w, N, tracks):
        H = P.H
        super().__init__(w, N, np.zeros((w.R, H + 1), int))
        self.tr = tracks                                    # (K, H): region at env step t = T - 1
        self.Kt = tracks.shape[0]
        R = w.R
        self.valid_t = tracks >= 0
        self.trc = np.where(self.valid_t, tracks, 0)
        self.rk = np.where(self.valid_t, self.r[self.trc], 0.0)    # (K, H) rate of the track's region
        # warm start weight: where the tracks are
        cnt = np.zeros((H + 1, R))
        for t in range(H):
            np.add.at(cnt[t + 1], self.trc[:, t][self.valid_t[:, t]], 1.0)
        self.w0 = cnt / self.Kt

    def f_grad(self, rho):
        H = self.H
        Tix = np.arange(1, H + 1)[None, :]                         # rows T = 1..H <-> env step t = T - 1
        eff = self.rk * rho[Tix, self.trc]                          # (K, H) effort on the track at row T
        cum = np.cumsum(eff, axis=1)
        S = np.exp(-cum)                                            # survival through row T
        # E[min(T_d+1, H)] = 1 + sum_{T=1}^{H-1} S(T)   (rows 1..H-1 <-> env steps 0..H-2)
        Sm = S[:, :H - 1]
        f = float(1.0 + Sm.sum(1).mean())
        tail = np.zeros_like(S)
        tail[:, :H - 1] = np.cumsum(Sm[:, ::-1], axis=1)[:, ::-1]  # sum_{T' >= T, T' <= H-1} S(T')
        gk = -self.rk * tail / self.Kt                              # d f / d rho[T, track region]
        grad = np.zeros_like(rho)
        rows = np.broadcast_to(Tix, self.trc.shape)
        np.add.at(grad, (rows[self.valid_t], self.trc[self.valid_t]), gk[self.valid_t])
        return f, grad

    def solve(self, iters=200, verbose=False):
        rho = self.lmo(self.w0)
        best_lb = -np.inf
        f = None
        for it in range(iters):
            f, g = self.f_grad(rho)
            s = self.lmo(np.maximum(-g, 0.0))
            gap = float((g * (rho - s)).sum())
            best_lb = max(best_lb, f - gap)
            if verbose and it % 20 == 0:
                print(it, round(f, 3), round(f - gap, 3), round(best_lb, 3), flush=True)
            d = s - rho
            lo, hi = 0.0, 1.0
            for _ in range(25):
                mid = 0.5 * (lo + hi)
                _, gm = self.f_grad(rho + mid * d)
                if (gm * d).sum() > 0:
                    hi = mid
                else:
                    lo = mid
            rho = rho + 0.5 * (lo + hi) * d
        self.rho = rho
        return best_lb, f


def floor_cell(site, N, motion="fast", base="canopy", K=1024, reps=5, iters=150, seed0=0, verbose=False):
    rf = (True, True, True, False, False, False)
    w = build_world(site, 75, motion, base=base, rf=rf)
    out = dict(site=site, N=N, motion=motion, base=base, rf=list(rf), area=75, R=w.R, K=K, reps=reps, iters=iters,
               area_mass=w.area_mass, reps_out=[])
    for rep in range(reps):
        t0 = time.time()
        tr = sample_tracks(w, motion, K, seed=1000 * (seed0 + 1) + rep)
        fw = FWTrack(w, N, tr)
        lb, fval = fw.solve(iters, verbose=verbose)
        out["reps_out"].append(dict(rep=rep, lb=lb, primal=fval, fw_gap=fval - lb, secs=time.time() - t0,
                                    frac_tracks_ever_in_area=float((tr >= 0).any(1).mean())))
        if verbose:
            print(out["reps_out"][-1], flush=True)
    lbs = np.array([r["lb"] for r in out["reps_out"]])
    m, se = float(lbs.mean()), float(lbs.std(ddof=1) / math.sqrt(len(lbs))) if len(lbs) > 1 else float("nan")
    tq = {2: 6.314, 3: 2.920, 4: 2.353, 5: 2.132, 6: 2.015, 8: 1.895, 10: 1.833}.get(len(lbs), 1.645)
    out.update(lb_mean=m, lb_se=se, lcb95=m - tq * se, t_quantile=tq)
    return out


if __name__ == "__main__":
    a = sys.argv
    res = floor_cell(a[2], int(a[3]), K=int(a[4]) if len(a) > 4 else 1024, reps=int(a[5]) if len(a) > 5 else 5,
                     iters=int(a[6]) if len(a) > 6 else 150, verbose=True)
    json.dump(res, open(a[1], "w"), indent=1, default=float)
