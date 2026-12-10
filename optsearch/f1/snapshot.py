"""F011 snapshot predictor at F1 (prereg 2 (i-c)): zero-parameter link-table snapshot contact c_mc, computed as in
X5-regime-fit-001 (x5_features.py): Stone footprint over area cells with total effort N * T_REF * DUTY, N iid drone
positions ~ footprint, independent Bernoulli links, c = share of drones in the base's component, 64 snapshots.
F1 version: cells = 250 m blocks; links = the F1 world's PLANNER-COMPUTABLE tables (nominal: mesh arm, offset 0,
Weissberger foliage, total sigma), never a truth draw; detection rate = F1's region rate spread over blocks.
Comparator S1: c = 1 - exp(-0.8844 sqrt(N)) (frozen at G3)."""
import math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import ndtr

T_REF, DUTY = 120.0, 0.8
S1_COEF = 0.8844


def stone_weights(p, a, phi):
    lo, hi = math.log(1e-30), math.log(max((p * a).max(), 1e-29))
    for _ in range(200):
        lam = 0.5 * (lo + hi)
        x = np.maximum(0.0, (np.log(p * a + 1e-300) - lam) / np.maximum(a, 1e-12))
        if x.sum() > phi:
            lo = lam
        else:
            hi = lam
    x = np.maximum(0.0, (np.log(p * a + 1e-300) - 0.5 * (lo + hi)) / np.maximum(a, 1e-12))
    return x / x.sum()


def c_mc(w, Ns=(4, 16, 64), n_mc=64, seed=0, sigma=6.0):
    """w: F1 World (nominal). Returns {N: c_mc}."""
    R = w.R
    B = 16 * R
    mapl = w.mapl
    Pdd = ndtr((mapl - w.pl_dd[0, :B, :B].astype(np.float64)) / sigma)
    np.fill_diagonal(Pdd, 1.0)
    pb = ndtr((mapl - w.pl_db[0, :B].astype(np.float64)) / sigma).mean(1)
    p_b = np.asarray(w.ppub[0, :B], np.float64)
    a_b = np.repeat(np.asarray(w.rate[0, :R], np.float64), 16) * 16.0      # per-block-minute rate
    rng = np.random.default_rng(seed)
    out = {}
    for N in Ns:
        wb = stone_weights(p_b, a_b, N * T_REF * DUTY)
        cs = []
        for _ in range(n_mc):
            pos = rng.choice(B, size=N, p=wb)
            Pp = Pdd[np.ix_(pos, pos)]
            U = rng.random((N, N))
            U = np.triu(U, 1)
            U = U + U.T
            A = (U < Pp) & ~np.eye(N, dtype=bool)
            lb = rng.random(N) < pb[pos]
            M = np.zeros((N + 1, N + 1), bool)
            M[:N, :N] = A
            M[:N, N] = lb
            M[N, :N] = lb
            _, lab = connected_components(csr_matrix(M), directed=False)
            cs.append(float((lab[:N] == lab[N]).mean()))
        out[N] = float(np.mean(cs))
    return out


def s1(N):
    return 1.0 - math.exp(-S1_COEF * math.sqrt(N))
