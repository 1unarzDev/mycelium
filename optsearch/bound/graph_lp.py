"""Theorem B2 as an exact LP on a general move graph with N drones and pd = 1 (two-valley toy, T12 M0).

Same construction as t10_lp.lp_bound: a fractional time-expanded flow rho of N drones from the base, one unit-flow
copy per search cell over (T, found?) x configuration z (multisets of N positions), linking
sum_z f^x(T, z) occ_y(z) <= rho_T(y). Cost of a first look at x at time T with configuration z: p(x)(T + W(T, x, z)),
survival cost H at T = H, eps H for the outside mass. pd = 1, so a cell is found at its first look (n in {0, 1}).
"""
from __future__ import annotations

import itertools

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


def multisets(P, N):
    Z = list(itertools.combinations_with_replacement(range(P), N))
    occ = np.zeros((len(Z), P))
    for i, z in enumerate(Z):
        for y in z:
            occ[i, y] += 1
    return Z, occ


def lp_bound_graph(nbrs, base, N, H, cells, p, eps, W, method="highs-ipm"):
    """nbrs[y]: positions reachable from y in one step (incl. y). cells: list of search positions; p: prior per cell
    (sums to 1 - eps). W[c, T, z]: delivery kernel (extra steps after the look at T), any value where z has no
    drone at cells[c]. Returns the bound (lower bound on RMST_H)."""
    P = len(nbrs)
    Z, occ = multisets(P, N)
    nZ, K = len(Z), len(cells)
    nf = K * H * 2 * nZ

    def fidx(c, T, n, z):
        return ((c * H + (T - 1)) * 2 + n) * nZ + z

    arcs = [(T, y, y2) for T in range(H) for y in range(P) for y2 in nbrs[y]]
    nv = nf + len(arcs)
    cost = np.zeros(nv)
    for c in range(K):
        l = occ[:, cells[c]]
        for T in range(1, H + 1):
            for z in range(nZ):
                if T == H:
                    v = H
                elif l[z] > 0:
                    v = T + W[c, T, z]
                else:
                    v = 0.0
                cost[fidx(c, T, 0, z)] = p[c] * v
    rows, cols, vals, beq = [], [], [], []
    r = 0
    for c in range(K):
        l = occ[:, cells[c]]
        for n in range(2):
            for z in range(nZ):
                rows.append(r); cols.append(fidx(c, 1, n, z)); vals.append(1.0)
            beq.append(1.0 if n == 0 else 0.0); r += 1
        for T in range(2, H + 1):
            for n in range(2):
                for z in range(nZ):
                    rows.append(r); cols.append(fidx(c, T, n, z)); vals.append(1.0)
                for z in range(nZ):
                    n_from = [0] if (n == 0 and l[z] == 0) else ([] if n == 0 else [1] + ([0] if l[z] > 0 else []))
                    for n0 in n_from:
                        rows.append(r); cols.append(fidx(c, T - 1, n0, z)); vals.append(-1.0)
                beq.append(0.0); r += 1
    out_of, in_of = {}, {}
    for k, (T, y, y2) in enumerate(arcs):
        out_of.setdefault((T, y), []).append(nf + k)
        in_of.setdefault((T + 1, y2), []).append(nf + k)
    for T in range(H):
        for y in range(P):
            for v in out_of.get((T, y), []):
                rows.append(r); cols.append(v); vals.append(1.0)
            if T == 0:
                beq.append(float(N) if y == base else 0.0)
            else:
                for v in in_of.get((T, y), []):
                    rows.append(r); cols.append(v); vals.append(-1.0)
                beq.append(0.0)
            r += 1
    Aeq = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    rows, cols, vals = [], [], []
    r = 0
    for c in range(K):
        for T in range(1, H + 1):
            for y in range(P):
                zs = np.nonzero(occ[:, y])[0]
                for n in range(2):
                    for z in zs:
                        rows.append(r); cols.append(fidx(c, T, n, z)); vals.append(occ[z, y])
                for v in in_of.get((T, y), []):
                    rows.append(r); cols.append(v); vals.append(-1.0)
                r += 1
    Aub = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    res = linprog(cost, A_ub=Aub, b_ub=np.zeros(r), A_eq=Aeq, b_eq=np.array(beq), bounds=(0, None), method=method)
    if res.status != 0:
        raise RuntimeError(res.message)
    return float(res.fun + eps * H)
