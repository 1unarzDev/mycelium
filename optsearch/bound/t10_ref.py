"""Reference optimum of the T10 *true* model (no leaky count cap), as a certified sandwich [L_m, U_m].

Why: t10.T10 caps look counts at m and keeps the capped posterior, so a look at a cell with >= m looks still detects
with probability post_capped * pd. That is not a Bayesian model: for pd < 1 its DP value is optimistic. Example
(K=6, H=18, far prior, perfect comms): T10(m=3) reports 6.413, but Monte Carlo of the same policy in the true model
gives 6.89 +- 0.03 (m=4: 6.628 vs 6.77). For pd = 1, m = 1 the cap is exact and T10 is exact.

Exact structure used here: before the first detection the team observes nothing but "no detection" (f = 0, and in
T10 nothing else is observed before detection), so the optimal pre-detection plan is open-loop and its cost is a sum
of unnormalised terms p_x (1-pd)^{n_x} (...). Post-detection cost is t10's exact V2. Counts are capped at m:
  L_m: mass that survives its m-th look is charged min(T+1, H) (it cannot be delivered earlier) and dropped
       -> L_m <= OPT (every other term is exact)
  U_m: the L_m-optimal policy evaluated exactly in the true model (one deterministic pre-detection path)
       -> U_m >= OPT
For pd = 1 and m >= 1, L = U = OPT.
"""
from __future__ import annotations

import itertools

import numpy as np

from optsearch.exact.t10 import JOINT, MOVES, T10


def _moves(K, P):
    tab = []
    for pair in range(P * P):
        a, b = divmod(pair, P)
        row = []
        for j in range(9):
            na = min(max(a + MOVES[JOINT[j, 0]], 0), K)
            nb = min(max(b + MOVES[JOINT[j, 1]], 0), K)
            row.append((na, nb))
        tab.append(row)
    return tab


def _det_cost(model, V2, Tn, na, nb, n_a, n_b):
    """Expected cost contributed by looks at time Tn, given true counts before the look; returns list of
    (cell index x, detected-mass factor * cost, survival factor) per looked cell."""
    pd, H, P = model.pd, model.H, model.P
    p2 = na * P + nb
    out = []
    if na == nb and na >= 1:
        e = (pd * pd * (Tn + V2[Tn][p2, 2]) + 2 * pd * (1 - pd) * (Tn + V2[Tn][p2, 0])) if Tn < H \
            else H * (1 - (1 - pd) ** 2)
        out.append((na - 1, e, 2))
    else:
        for c, h in ((na, 0), (nb, 1)):
            if c >= 1:
                e = pd * (Tn + V2[Tn][p2, h]) if Tn < H else H * pd
                out.append((c - 1, e, 1))
    return out


def sandwich(model: T10, m: int, V2=None):
    K, P, H, pd = model.K, model.P, model.H, model.pd
    if V2 is None:
        V2, _ = model.solve_deliver()
    C = (m + 1) ** K
    digits = np.array(list(itertools.product(range(m + 1), repeat=K)), dtype=np.int16)
    pw = (m + 1) ** np.arange(K)[::-1]
    idx = np.arange(C)
    inc1 = np.empty((K + 1, C), np.int64)
    inc1[0] = idx
    for j in range(K):
        inc1[j + 1] = np.where(digits[:, j] < m, idx + pw[j], idx)
    s = (1 - pd) ** np.arange(m + 3)
    sL = s[:m + 1].copy()
    sL[m] = 0.0
    Sx = np.stack([model.p[j] * sL[digits[:, j]] for j in range(K)])           # K x C live mass (cap: dropped)
    mv = _moves(K, P)
    Vn = H * (model.eps + Sx.sum(0))[None, :].repeat(P * P, 0)
    A = np.zeros((H, P * P, C), np.int8)
    for T in range(H - 1, -1, -1):
        Tn = T + 1
        # the step cost and next counts depend only on the target pair (na, nb): compute once per target
        Q = np.empty((P * P, C))
        for tgt in range(P * P):
            na, nb = divmod(tgt, P)
            cost = np.zeros(C)
            n2 = idx
            for x, e, l in _det_cost(model, V2, Tn, na, nb, None, None):
                d = digits[:, x]
                cost += Sx[x] * e
                enter = (d < m) & (d + l >= m)
                cost += np.where(enter, model.p[x] * s[np.minimum(d + l, m + 2)] * min(Tn + 1, H), 0.0)
                for _ in range(l):
                    n2 = inc1[x + 1][n2]
            Q[tgt] = cost + Vn[tgt][n2]
        Vc = np.full((P * P, C), np.inf)
        for pair in range(P * P):
            for j in range(9):
                na, nb = mv[pair][j]
                v = Q[na * P + nb]
                better = v < Vc[pair]
                Vc[pair] = np.where(better, v, Vc[pair])
                A[T, pair] = np.where(better, j, A[T, pair])
        Vn = Vc
    L = float(Vn[0, 0])
    # ---- U: evaluate the L-policy exactly (true counts) ----
    pair, ci, n = 0, 0, np.zeros(K, int)
    U = 0.0
    for T in range(H):
        Tn = T + 1
        j = int(A[T, pair, ci])
        na, nb = mv[pair][j]
        for x, e, l in _det_cost(model, V2, Tn, na, nb, None, None):
            U += model.p[x] * (1 - pd) ** n[x] * e
            n[x] += l
            for _ in range(l):
                ci = inc1[x + 1][ci]
        pair = na * P + nb
    U += H * (model.eps + float(np.sum(model.p * (1 - pd) ** n)))
    return L, U
