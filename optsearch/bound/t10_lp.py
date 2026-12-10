"""Theorem B2 (time-expanded, cell-decomposed delivery bound) for T10-class toys, solved as an exact LP.

Lower bound on RMST_H (= upper bound on J = -RMST) of every policy in the T10 model (theory_bound_draft.md §3):

  min   sum_x p(x) E_{f^x}[cost_x]  +  eps * H
  s.t.  rho  = a fractional time-expanded flow of N = 2 drones from the base (moves -1/0/+1 per step, travel kept)
        f^x  = a unit flow over the per-cell DAG (T, n) -> (T+1, n + l(z)) choosing a team configuration z each step
        sum_{n,z} f^x(T, n, z) occ_y(z) <= rho_T(y)            for every cell x, time T, position y   (copy <= team)

cost_x(T, n, z) = p(x) (1-pd)^n [ (1-(1-pd)^l) (T + W(T, x, z)) ]  (+ survival cost H at T = H), where l(z) = number of
drones of z at x and W is a delivery KERNEL: any lower bound on the optimal post-detection cost given the detection
time, cell and team configuration. Kernels:
  exact     W = V2 of t10 (the exact post-detection optimum; isolates the search/coupling relaxation)
  envelope  per-step delivery prob <= best pdel over configurations reachable in j steps (no joint DP; scalable)
  free      W = min over the teammate's position (route 1: the best-case relay is always in place; no coupling)
Perfect comms: W == 0 for every kernel and the LP is the classical time-expanded search relaxation.

n is the number of looks at x so far, capped at n_max; costs in the cap state are set to 0 (a lower bound).
Duals mu^x_{T,y} >= 0 of the linking rows are the occupancy prices (sum_x mu = price of a drone at y at time T).
"""
from __future__ import annotations

import itertools

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


def configs(K):
    """Unordered pairs (a, b), a <= b, over positions 0..K. Returns list and occupancy matrix (Z x (K+1))."""
    Z = [(a, b) for a in range(K + 1) for b in range(a, K + 1)]
    occ = np.zeros((len(Z), K + 1))
    for i, (a, b) in enumerate(Z):
        occ[i, a] += 1
        occ[i, b] += 1
    return Z, occ


def _envelope_W(model, T, pairs_holders):
    """Lower bound on E[min(D, H-T)] for each (pair_index, holder) using reachable-envelope delivery probs."""
    K, P, H = model.K, model.P, model.H
    out = []
    for pair, h in pairs_holders:
        a, b = divmod(pair, P)
        surv, val = 1.0, 0.0
        for j in range(H - T):          # attempt at T + j; D > k needs attempts 0..k to fail
            aa = np.arange(max(0, a - j), min(K, a + j) + 1)
            bb = np.arange(max(0, b - j), min(K, b + j) + 1)
            if h == 2:                  # both hold: they may move independently
                q = model.pdel[(aa[:, None] * P + bb[None, :]).ravel(), 2].max()
            else:
                q = model.pdel[(aa[:, None] * P + bb[None, :]).ravel(), h].max()
            surv *= (1 - q)
            val += surv                 # P(D > j)
        out.append(val)
    return np.array(out)


def kernel_table(model, kind="exact", V2=None):
    """Wexp[x-1, T, z] = E[T + W | detection at T in cell x with configuration z] (z with l(z) >= 1); nan if l == 0."""
    K, P, H, pd = model.K, model.P, model.H, model.pd
    if V2 is None:
        V2, _ = model.solve_deliver()
    Z, occ = configs(K)
    q2 = 1 - (1 - pd) ** 2
    pboth = pd * pd / q2 if q2 > 0 else 0.0
    W = np.full((K, H + 1, len(Z)), np.nan)
    for x in range(1, K + 1):
        for T in range(1, H + 1):
            if kind == "free":
                free = min(V2[T][x * P + np.arange(P), 0].min(), V2[T][x * P + x, 2])
            for iz, (a, b) in enumerate(Z):
                l = (a == x) + (b == x)
                if l == 0:
                    continue
                if kind == "free":
                    w = free
                elif kind == "exact":
                    if l == 1:
                        y = b if a == x else a
                        w = V2[T][x * P + y, 0]
                    else:
                        w = pboth * V2[T][x * P + x, 2] + (1 - pboth) * V2[T][x * P + x, 0]
                elif kind == "envelope":
                    if l == 1:
                        y = b if a == x else a
                        w = _envelope_W(model, T, [(x * P + y, 0)])[0]
                    else:
                        e = _envelope_W(model, T, [(x * P + x, 2), (x * P + x, 0)])
                        w = pboth * e[0] + (1 - pboth) * e[1]
                else:
                    raise ValueError(kind)
                W[x - 1, T, iz] = T + w
    return W


def lp_bound(model, kind="exact", n_max=None, V2=None, return_duals=False, W=None, method="highs-ipm"):
    """Solve the B2 LP. Returns dict(bound=..., status=..., [mu, rho])."""
    K, P, H, pd, N = model.K, model.P, model.H, model.pd, 2
    if n_max is None:
        n_max = 1 if pd >= 1 else int(np.ceil(np.log(1e-7) / np.log(1 - pd)))
    if W is None:
        W = kernel_table(model, kind, V2)
    Z, occ = configs(K)
    nZ = len(Z)
    nN = n_max + 1
    lvec = np.zeros((K, nZ), int)
    for x in range(1, K + 1):
        lvec[x - 1] = occ[:, x]
    # ---- variable layout ----
    # f[x, T, n, z] for x in 0..K-1, T in 1..H, n in 0..n_max, z
    nf = K * H * nN * nZ
    def fidx(x, T, n, z):
        return ((x * H + (T - 1)) * nN + n) * nZ + z
    # arc flows g[T, y, d], T in 0..H-1, d in (-1, 0, +1) -> target clip(y+d); skip duplicates at the ends
    arcs = []
    for T in range(H):
        for y in range(P):
            for d in (-1, 0, 1):
                y2 = y + d
                if 0 <= y2 <= K:
                    arcs.append((T, y, y2))
    ng = len(arcs)
    nv = nf + ng
    c = np.zeros(nv)
    surv = (1 - pd) ** np.arange(nN)
    surv[n_max] = 0.0                               # cap state: cost lower-bounded by 0
    for x in range(K):
        px = model.p[x]
        for T in range(1, H + 1):
            for z in range(nZ):
                l = lvec[x, z]
                if T == H:
                    cz = H * np.ones(nN)            # detected at H or not: cost H either way
                else:
                    pdet = 1 - (1 - pd) ** l
                    cz = (pdet * W[x, T, z] if l > 0 else 0.0) * np.ones(nN)
                    # survival cost beyond H is charged at T == H
                c[[fidx(x, T, n, z) for n in range(nN)]] = px * surv * cz
    # ---- equality constraints ----
    rows, cols, vals, beq = [], [], [], []
    r = 0
    for x in range(K):
        # T = 1: start mass in n = 0
        for n in range(nN):
            for z in range(nZ):
                rows.append(r); cols.append(fidx(x, 1, n, z)); vals.append(1.0)
            beq.append(1.0 if n == 0 else 0.0); r += 1
        for T in range(2, H + 1):
            for n in range(nN):
                for z in range(nZ):
                    rows.append(r); cols.append(fidx(x, T, n, z)); vals.append(1.0)
                for n0 in range(nN):
                    for z in range(nZ):
                        if min(n0 + lvec[x, z], n_max) == n:
                            rows.append(r); cols.append(fidx(x, T - 1, n0, z)); vals.append(-1.0)
                beq.append(0.0); r += 1
    # flow conservation: out(T, y) = in(T, y) (= N at base for T = 0)
    out_of = {}
    in_of = {}
    for k, (T, y, y2) in enumerate(arcs):
        out_of.setdefault((T, y), []).append(nf + k)
        in_of.setdefault((T + 1, y2), []).append(nf + k)
    for T in range(H):
        for y in range(P):
            for v in out_of.get((T, y), []):
                rows.append(r); cols.append(v); vals.append(1.0)
            if T == 0:
                beq.append(float(N) if y == 0 else 0.0)
            else:
                for v in in_of.get((T, y), []):
                    rows.append(r); cols.append(v); vals.append(-1.0)
                beq.append(0.0)
            r += 1
    Aeq = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    # ---- linking inequalities: sum f occ_y - rho_T(y) <= 0 ----
    rows, cols, vals = [], [], []
    r = 0
    link_index = {}
    for x in range(K):
        for T in range(1, H + 1):
            for y in range(P):
                zs = np.nonzero(occ[:, y])[0]
                for n in range(nN):
                    for z in zs:
                        rows.append(r); cols.append(fidx(x, T, n, z)); vals.append(occ[z, y])
                for v in in_of.get((T, y), []):
                    rows.append(r); cols.append(v); vals.append(-1.0)
                link_index[(x, T, y)] = r
                r += 1
    Aub = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    res = linprog(c, A_ub=Aub, b_ub=np.zeros(r), A_eq=Aeq, b_eq=np.array(beq), bounds=(0, None), method=method)
    out = dict(status=res.status, message=res.message)
    if res.status != 0:
        return out
    out["bound"] = float(res.fun + model.eps * H)
    if return_duals:
        mu = np.zeros((K, H + 1, P))
        marg = -res.ineqlin.marginals
        for (x, T, y), i in link_index.items():
            mu[x, T, y] = marg[i]
        rho = np.zeros((H + 1, P))
        rho[0, 0] = N
        for k, (T, y, y2) in enumerate(arcs):
            rho[T + 1, y2] += res.x[nf + k]
        out["mu"] = mu
        out["rho"] = rho
    return out
