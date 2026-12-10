"""Theorem B5 LP (theory_bound_v2_draft.md §2): B2 with the link Markov state inside the relaxation.

Variables
  m[t, a, b]        team flow: expected number of drones taking move arc a from step t to t+1 while lambda_t = b
                    (the move is chosen seeing lambda_t; lambda_{t+1} ~ K(b, .) is drawn afterwards, exogenously);
  y[j, t, n, b, z]  copy of cell j: P(n_j(t-1) = n looks at j so far, lambda_{t-1} = b, configuration zeta_t = z).
Constraints
  team    sum_a out of y  m[0, a, b] = N pi(b) [y = base];  out(y', b', t) = sum_b K(b, b') in(y', b, t-1);
  copy    sum_z y[j, 1, 0, b, z] = pi(b);  sum_z y[j, t+1, n', b', z] = sum_{b} K(b, b') sum_{n + l_j(z) = n'} y[j, t, n, b, z];
  link    sum_{n, z} occ_y(z) y[j, t, n, b, z] <= rho_t(y | b) := sum_{arcs into y} m[t-1, a, b]   (for every j, t, y, b);
  states with n >= n_max leave the copy (cost 0, no link constraint): a relaxation.
Objective
  sum_j p_j sum y[j,t,n,b,z] (1-pd)^n (1-(1-pd)^{l_j(z)}) sum_b' K(b, b') W(t, z, j, b')  +  terminal p_j (1-pd)^{n+l} H
  + eps H,  W = any valid kernel GIVEN lambda_t (exact post-detection value with lambda_t revealed).
Variants (same code): K = 1 collapses the latent (B2): kernel = min_b W (history-proof, valid), pi-average of W
(the 'probability kernel', NOT valid in general), or t (perfect comm = search only). team=False drops the latent index
from the team flow (copies keep it): valid but weaker (each copy re-aligns its looks with good link states).
"""
from __future__ import annotations

import itertools

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


def multisets(n_nodes, N):
    Z = list(itertools.combinations_with_replacement(range(n_nodes), N))
    occ = np.zeros((len(Z), n_nodes), int)
    for zi, z in enumerate(Z):
        for x in z:
            occ[zi, x] += 1
    return Z, occ


def b5_lp(nbrs, base, N, H, cells, p, eps, pd, nmax, pi, Kmat, W, team=True, cfg_team=False,
          return_solution=False):
    """W[ci, t, zi, b'] kernel (only entries with l_j(z) >= 1 are used). Returns the LP minimum (a lower bound on
    RMST_H) and optionally the solution."""
    nN = len(nbrs)
    Z, occ = multisets(nN, N)
    nZ, K, J = len(Z), len(pi), len(cells)
    Kt = K if team else 1
    arcs = [(y, y2) for y in range(nN) for y2 in nbrs[y]]
    A = len(arcs)
    out_of = [[a for a, (y, _) in enumerate(arcs) if y == x] for x in range(nN)]
    into = [[a for a, (_, y2) in enumerate(arcs) if y2 == x] for x in range(nN)]
    ell = np.array([[occ[zi, cells[ci]] for zi in range(nZ)] for ci in range(J)])        # (J, nZ)
    T1 = H - 1                                                                              # copy steps t = 1..H-1
    nm = (H - 1) * A * Kt
    mi = lambda t, a, b: (t * A + a) * Kt + b
    ny = J * T1 * nmax * K * nZ
    yi = lambda j, t, n, b, z: nm + ((((j * T1 + (t - 1)) * nmax + n) * K + b) * nZ + z)
    nv = nm + ny
    c = np.zeros(nv)
    q = 1.0 - pd
    for j in range(J):
        for t in range(1, H):
            for n in range(nmax):
                for b in range(K):
                    base_i = yi(j, t, n, b, 0)
                    det = (1 - q ** ell[j]) * (q ** n)                                       # (nZ,)
                    ew = W[j, t] @ Kmat[b]                                                  # (nZ,) E[W | b]
                    cc = p[j] * det * ew
                    if t == H - 1:
                        alive = (n + ell[j]) < nmax
                        cc = cc + p[j] * (q ** (n + ell[j])) * H * alive
                    c[base_i:base_i + nZ] = cc
    rows, cols, vals, rhs = [], [], [], []
    r = 0

    def add(entries, b_):
        nonlocal r
        for col, v in entries:
            rows.append(r)
            cols.append(col)
            vals.append(v)
        rhs.append(b_)
        r += 1
    piT = pi if team else np.ones(1)
    KT = Kmat if team else np.ones((1, 1))
    # team flow
    for x in range(nN):
        for b in range(Kt):
            add([(mi(0, a, b), 1.0) for a in out_of[x]], N * piT[b] * (x == base))
    for t in range(1, H - 1):
        for x in range(nN):
            for b2 in range(Kt):
                e = [(mi(t, a, b2), 1.0) for a in out_of[x]]
                for b in range(Kt):
                    if KT[b, b2] != 0:
                        e += [(mi(t - 1, a, b), -KT[b, b2]) for a in into[x]]
                add(e, 0.0)
    # copy flows
    for j in range(J):
        for n in range(nmax):
            for b in range(K):
                add([(yi(j, 1, n, b, z), 1.0) for z in range(nZ)], pi[b] if n == 0 else 0.0)
        for t in range(1, H - 1):
            for n2 in range(nmax):
                for b2 in range(K):
                    e = [(yi(j, t + 1, n2, b2, z), 1.0) for z in range(nZ)]
                    for n in range(n2 + 1):
                        zs = np.nonzero(n + ell[j] == n2)[0]
                        for b in range(K):
                            if Kmat[b, b2] != 0:
                                e += [(yi(j, t, n, b, int(z)), -Kmat[b, b2]) for z in zs]
                    add(e, 0.0)
    Aeq = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    beq = np.array(rhs)
    # link constraints
    rows, cols, vals = [], [], []
    r = 0
    if cfg_team:
        # configuration-level team flow (tight but not scalable: one variable per team configuration move)
        succ = [sorted({tuple(sorted(w)) for w in itertools.product(*[nbrs[x] for x in z])}) for z in Z]
        zid = {z: i for i, z in enumerate(Z)}
        marcs = [(zi, zid[w]) for zi in range(nZ) for w in succ[zi]]
        MA = len(marcs)
        base0 = nv
        Mi = lambda t, a, b: base0 + (t * MA + a) * K + b
        nv2 = nv + (H - 1) * MA * K
        c = np.r_[c, np.zeros(nv2 - nv)]
        mout = [[a for a, (z, _) in enumerate(marcs) if z == zi] for zi in range(nZ)]
        minto = [[a for a, (_, w) in enumerate(marcs) if w == zi] for zi in range(nZ)]
        z0 = zid[tuple([base] * N)]
        Aeq_rows, Aeq_cols, Aeq_vals, Aeq_rhs = [], [], [], []
        rr = Aeq.shape[0]
        def addeq(entries, b_):
            nonlocal rr
            for col, v in entries:
                Aeq_rows.append(rr), Aeq_cols.append(col), Aeq_vals.append(v)
            Aeq_rhs.append(b_)
            rr += 1
        for zi in range(nZ):
            for b in range(K):
                addeq([(Mi(0, a, b), 1.0) for a in mout[zi]], pi[b] * (zi == z0))
        for t in range(1, H - 1):
            for zi in range(nZ):
                for b2 in range(K):
                    e = [(Mi(t, a, b2), 1.0) for a in mout[zi]]
                    for b in range(K):
                        if Kmat[b, b2] != 0:
                            e += [(Mi(t - 1, a, b), -Kmat[b, b2]) for a in minto[zi]]
                    addeq(e, 0.0)
        Aeq = sp.vstack([sp.csr_matrix((Aeq.data, Aeq.indices, Aeq.indptr), shape=(Aeq.shape[0], nv2)),
                         sp.csr_matrix((Aeq_vals, (np.array(Aeq_rows) - Aeq.shape[0], Aeq_cols)),
                                       shape=(rr - Aeq.shape[0], nv2))]).tocsr()
        beq = np.r_[beq, Aeq_rhs]
        for j in range(J):
            for t in range(1, H):
                for zi in range(nZ):
                    for b in range(K):
                        for n in range(nmax):
                            rows.append(r), cols.append(yi(j, t, n, b, zi)), vals.append(1.0)
                        for a in minto[zi]:
                            rows.append(r), cols.append(Mi(t - 1, a, b)), vals.append(-1.0)
                        r += 1
        nv = nv2
    else:
        for j in range(J):
            for t in range(1, H):
                for x in range(nN):
                    zs = np.nonzero(occ[:, x])[0]
                    if team:
                        for b in range(K):
                            for n in range(nmax):
                                for z in zs:
                                    rows.append(r), cols.append(yi(j, t, n, b, int(z))), vals.append(float(occ[z, x]))
                            for a in into[x]:
                                rows.append(r), cols.append(mi(t - 1, a, b)), vals.append(-1.0)
                            r += 1
                    else:
                        for b in range(K):
                            for n in range(nmax):
                                for z in zs:
                                    rows.append(r), cols.append(yi(j, t, n, b, int(z))), vals.append(float(occ[z, x]))
                        for a in into[x]:
                            rows.append(r), cols.append(mi(t - 1, a, 0)), vals.append(-1.0)
                        r += 1
    Aub = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    bub = np.zeros(r)
    res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=(0, None), method="highs",
                  options=dict(primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9))
    if res.status != 0:
        raise RuntimeError(res.message)
    val = float(res.fun + eps * H)
    # certified value: a dual-feasible point gives a bound independent of primal round-off (HiGHS duals)
    if return_solution:
        return val, res
    return val


def toy_kernels(toy):
    """W[ci, t, zi, b'] exact kernel of b3_toy.Toy (E[min(tau,H) | detection at t, z, j, lambda_t])."""
    Z, occ = multisets(toy.n, toy.N)
    J, H, K = len(toy.cells), toy.H, toy.K
    W = np.zeros((J, H + 1, len(Z), K))
    for ci, j in enumerate(toy.cells):
        for zi, z in enumerate(Z):
            if j not in z:
                continue
            for t in range(1, H):
                for b in range(K):
                    W[ci, t, zi, b] = toy.W(t, z, j, b)
    return W


def toy_bounds(toy, nmax=None, variants=("B5", "B5_cfg", "B5_noteam", "B2_min", "B2_prob", "B2_cfg_prob", "search_only")):
    nmax = nmax or (1 if toy.pd >= 1 else 6)
    W = toy_kernels(toy)
    nbrs = [sorted(set(o)) for o in toy.nb]
    args = (nbrs, toy.B, toy.N, toy.H, toy.cells, toy.p, toy.eps, toy.pd, nmax)
    one = (np.ones(1), np.ones((1, 1)))
    out = {}
    for v in variants:
        if v == "B5":
            out[v] = b5_lp(*args, toy.pi, toy.Kmat, W, team=True)
        elif v == "B5_cfg":
            out[v] = b5_lp(*args, toy.pi, toy.Kmat, W, team=True, cfg_team=True)
        elif v == "B2_cfg_prob":
            out[v] = b5_lp(*args, *one, (W @ toy.pi)[..., None], team=True, cfg_team=True)
        elif v == "B5_noteam":
            out[v] = b5_lp(*args, toy.pi, toy.Kmat, W, team=False)
        elif v == "B2_min":
            out[v] = b5_lp(*args, *one, W.min(-1, keepdims=True), team=True)
        elif v == "B2_prob":
            out[v] = b5_lp(*args, *one, (W @ toy.pi)[..., None], team=True)
        elif v == "search_only":
            Ws = np.zeros_like(W[..., :1])
            for t in range(toy.H + 1):
                Ws[:, t] = t
            out[v] = b5_lp(*args, *one, Ws, team=True)
    return out
