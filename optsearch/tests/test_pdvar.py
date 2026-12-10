"""E-ML2 G4 builder (f1/products/pdvar.py): numpy-only checks of the frozen statistic and the point replication."""
import dataclasses

import numpy as np

from optsearch.f1.params import P1
from optsearch.f1.products import pdvar as PV


def test_subject_points_match_block_tables_draws():
    blocks = np.array([[1000.0 + 250 * i, 2000.0] for i in range(40)])
    X, Y = PV.subject_points(blocks, P1)
    rng = np.random.default_rng(0)
    S = P1.n_subj_samples
    for b0 in range(0, 40, 16):
        nb = min(16, 40 - b0)
        sx = blocks[b0:b0 + nb, 0:1] + rng.uniform(-125, 125, (nb, S))
        sy = blocks[b0:b0 + nb, 1:2] + rng.uniform(-125, 125, (nb, S))
        assert np.array_equal(X[b0:b0 + nb], sx) and np.array_equal(Y[b0:b0 + nb], sy)
        for _ in range(16):
            rng.uniform(0, 1, (nb, S))


def test_solve_hits_targets_and_is_monotone():
    L = np.random.default_rng(1).exponential(8.0, 5000)
    s0 = PV.s_of(0.25, L, 0.61)
    for t in (0.25, 0.35):
        k = PV.solve(t * s0 / 0.165, L, 0.61) if t * s0 / 0.165 < 0.61 else None
        if k is not None:
            assert abs(PV.s_of(k, L, 0.61) - t * s0 / 0.165) < 1e-9 and k < 0.25
    assert PV.s_of(0.1, L, 0.61) > PV.s_of(0.2, L, 0.61)
