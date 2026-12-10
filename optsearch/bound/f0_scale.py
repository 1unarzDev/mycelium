"""Timing of the B2 decomposition on a WorldPack region graph (X2-bound-001, task 3).

Instance (illustrative; the kernel is NOT F0's delivery model, see theory_bound_draft.md §5):
  positions = the WorldPack's regions (40 x 40 = 1600); moves = 8-neighbourhood + stay, one region per step;
  base = the region nearest the tile centre (IPP); prior = reg_prior (inner mass; the rest is eps);
  pd per look; options per region: l in 0..n_max looks, plus any subset of m designated relays S(x)
  (the m best one-hop relays by r(x,y) r_b(y), 120 m altitude link maps);
  kernel: per-step delivery success q(x, A) = 1 - (1-r_b(x)) prod_{y in A} (1 - r(x,y) r_b(y))
          prod_{best N-1-|A| positions outside S(x)} (1 - r(x,y) r_b(y))   (one-hop store-and-forward, independent
          links per step, every drone outside S(x) optimally placed: optimistic), W = sum_k (1-q)^(k+1).
Usage: python -m optsearch.bound.f0_scale NPZ OUT.json
"""
import json, sys, time, resource

import numpy as np

from optsearch.bound.decomp import Decomp


def build(npz, H, N, pd=0.5, m=2, n_max=10, sub=1):
    z = np.load(npz)
    cx, cy = z["reg_cx"].astype(float), z["reg_cy"].astype(float)
    prior = z["reg_prior"].astype(float)
    rr = z["reg_p_rr_120"].astype(np.float32)
    rb = z["reg_p_rb_120"].astype(float)
    if sub > 1:                       # aggregate sub x sub blocks: prior summed, links optimistic (max over members)
        ux, uy = np.unique(cx), np.unique(cy)
        bx = np.searchsorted(ux, cx) // sub
        by = np.searchsorted(uy, cy) // sub
        blk = bx * (by.max() + 1) + by
        ub, inv = np.unique(blk, return_inverse=True)
        B = len(ub)
        prior = np.bincount(inv, prior, B)
        ncx = np.bincount(inv, cx, B) / np.bincount(inv, None, B)
        ncy = np.bincount(inv, cy, B) / np.bincount(inv, None, B)
        rb = np.array([rb[inv == b].max() for b in range(B)])
        rr1 = np.stack([rr[inv == b].max(0) for b in range(B)])
        rr = np.stack([rr1[:, inv == b].max(1) for b in range(B)], 1)
        cx, cy = ncx, ncy
    rr = rr.astype(float)
    R = len(cx)
    dx = np.min(np.diff(np.unique(np.round(cx, 3))))
    d = np.hypot(cx[:, None] - cx[None, :], cy[:, None] - cy[None, :])
    nbrs = [np.nonzero(d[y] <= 1.5 * dx)[0] for y in range(R)]
    base = int(np.argmin(np.hypot(cx - cx.mean(), cy - cy.mean())))
    p = prior / prior.sum() * min(prior.sum(), 1.0) if prior.sum() > 1 else prior
    eps = max(0.0, 1.0 - p.sum())
    rel = rr * rb[None, :]                                    # one-hop relay value r(x,y) r_b(y)
    np.fill_diagonal(rel, 0.0)
    S = np.argsort(-rel, axis=1)[:, :m]
    subsets = [tuple(j for j in range(m) if (b >> j) & 1) for b in range(2 ** m)]
    L = np.arange(n_max + 1)
    O = len(L) * len(subsets)
    opt_l = np.zeros((R, O), int)
    opt_pos = np.full((R, O, max(m, 1)), -1)
    Wexp = np.zeros((R, H + 1, O))
    Tgrid = np.arange(H + 1)
    for x in range(R):
        others = np.sort(rel[x][np.setdiff1d(np.arange(R), np.r_[S[x], x])])[::-1]
        for si, A in enumerate(subsets):
            k_out = max(N - 1 - len(A), 0)
            miss = (1 - rb[x]) * np.prod(1 - rel[x, S[x][list(A)]]) * np.prod(1 - others[:k_out])
            q = 1 - miss
            # W(T) = sum_{k=0}^{H-T-1} (1-q)^{k+1}
            k = np.maximum(H - Tgrid, 0)
            W = np.where(q > 0, (1 - q) * (1 - (1 - q) ** k) / max(q, 1e-300), k)
            for li, l in enumerate(L):
                o = li * len(subsets) + si
                opt_l[x, o] = l
                opt_pos[x, o, :len(A)] = S[x][list(A)]
                Wexp[x, :, o] = Tgrid + W
    return Decomp(p, np.arange(R), nbrs, base, H, N, pd, opt_l, opt_pos, Wexp, eps=eps, n_max=n_max), dict(
        R=R, O=O, base=base, eps=eps, dx_m=float(dx))


if __name__ == "__main__":
    npz, out = sys.argv[1], sys.argv[2]
    rows = []
    for (H, N, m, sub, iters) in [(48, 256, 2, 2, 0), (48, 16, 2, 2, 0), (96, 256, 2, 2, 0), (48, 256, 0, 2, 0),
                                  (48, 256, 2, 1, 0), (48, 16, 2, 1, 0), (48, 256, 2, 2, 300), (48, 256, 2, 1, 300)]:
        t0 = time.time()
        D, info = build(npz, H, N, m=m, sub=sub)
        tb = time.time() - t0
        t1 = time.time(); Lh, _, _ = D.dual(D.mu); th = time.time() - t1
        t2 = time.time(); Ls, _ = D.smooth_dual(D.mu, 1e-3); ts = time.time() - t2
        r = dict(H=H, N=N, m=m, sub=sub, **info, n_mult=int(D.mu.size), t_build_s=tb, t_hard_eval_s=th,
                 t_smooth_eval_s=ts, L_mu0=float(Lh))
        if iters:
            from scipy.optimize import minimize
            t3 = time.time()
            Lb = D.solve_smooth(taus=(0.01, 0.001), maxiter=iters // 2)
            r['L_hard_mu0'] = float(Lh); r['commblind_gap_note'] = 'see summary'
            r.update(bound_after_iters=float(Lb), iters=iters, t_solve_s=time.time() - t3)
        r["maxrss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        rows.append(r)
        print(r, flush=True)
        json.dump(rows, open(out, "w"), indent=1)
