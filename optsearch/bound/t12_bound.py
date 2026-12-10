"""B2 for the two-valley toy (exact/t12.py, M0 = static subject, pd = 1, no false alarms) vs its exact optimum.

Kernel = T12's own exact post-detection value given the configuration at the detection look (shadow drawn at its
stationary law at detection, as T12 models it; then T12's phase-2 MMDP, solved lazily). Valid for T12 because the
pre-detection plan observes nothing but 'no detection' (T12 phase 1 has no observations), so Lemma B0 holds and the
kernel is the exact conditional continuation value.
usage: python -m optsearch.bound.t12_bound OUT.json [N]
"""
import itertools, json, sys, time

import numpy as np

from optsearch.bound.graph_lp import lp_bound_graph, multisets
from optsearch.exact.t12 import DONE, toy


def kernel(m, cells, H):
    G = m.G
    nbrs = [sorted(set(o)) for o in G.opts]
    Z, occ = multisets(G.n, m.N)
    W = np.zeros((len(cells), H + 1, len(Z)))
    for ci, j in enumerate(cells):
        for zi, z in enumerate(Z):
            if j not in z:
                continue
            pos = tuple(z)
            ages = tuple(0 if x == j else -1 for x in pos)
            for T in range(1, H):
                v = 0.0
                for ps, sh in m.shadow_dist(pos, None):
                    s2 = (2, pos, j, 0, ages, None, 0, sh)
                    for s3, p3 in m.comm(s2):
                        if s3 != DONE:
                            v += ps * p3 * m.lazy_q(T, s3).min()
                W[ci, T, zi] = v
    return nbrs, W


def main(out, N=2):
    rows = []
    for prior, deep, theta in itertools.product(["deep", "mouth", "flat", "onevalley"], [0.0, 0.1], [0.8, 0.0]):
        t0 = time.time()
        m = toy(prior, deep, theta, "M0", N=N)
        H = m.H
        cells = list(m.G.search)
        nbrs, W = kernel(m, cells, H)
        b = lp_bound_graph(nbrs, m.G.base, N, H, cells, m.p, m.eps, W)
        b0 = lp_bound_graph(nbrs, m.G.base, N, H, cells, m.p, m.eps, np.zeros_like(W))
        mb = toy(prior, deep, theta, "M0", N=N).build(keep_index=False)
        V, _ = mb.solve()
        opt = mb.value(V)
        r = dict(prior=prior, deep=deep, theta=theta, N=N, H=H, optimal=opt, bound=b, bound_commblind=b0,
                 valid=bool(b <= opt + 1e-6), gap_pct=100 * (opt - b) / opt, gap_commblind_pct=100 * (opt - b0) / opt,
                 secs=time.time() - t0)
        rows.append(r)
        print(r, flush=True)
        json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2)
