"""R0 parallel-track sweep (f0/sweep.py): sector coverage, sector cycles, a rollout that actually sweeps."""
import functools
import numpy as np
import jax
import pytest

from optsearch.f0 import env as E
from optsearch.f0 import sweep as SW
from optsearch.f0.rollout import stack
from optsearch.f0.world import build_world


@functools.lru_cache(None)
def W(site="E1b_shenandoah", area=75):
    return build_world(site, area, "static", base="clearing")


@pytest.mark.parametrize("pat", ["parallel", "sector"])
@pytest.mark.parametrize("N", [1, 4, 16, 64, 256])
def test_sectors_partition_area(N, pat):
    w = W()
    pp, _ = SW.make_sweep_config(dict(pat=pat, cov=1.0, alt_s=0), w, N)
    nxt, start = np.asarray(pp.nxt), np.asarray(pp.start)
    R = w.R
    assert (nxt[:R] >= 0).all() and (nxt[R:] == -1).all()
    if N < R:
        seen = []
        for s in start:                       # walk each drone's cycle; cycles partition the area
            c, cyc = int(s), []
            while True:
                cyc.append(c)
                c = int(nxt[c])
                if c == s:
                    break
                assert len(cyc) <= R
            seen += cyc
        assert sorted(seen) == list(range(R))
    else:                                     # one cycle through every cell, drones start at distinct offsets
        c, n = int(start[0]), 0
        while True:
            c, n = int(nxt[c]), n + 1
            if c == start[0]:
                break
        assert n == R


def test_serpentine_is_mostly_adjacent():
    w = W()
    o = SW.serpentine(w.reg_xy[:w.R])
    d = np.hypot(*np.diff(w.reg_xy[o], axis=0).T)
    assert np.median(d) <= 1.01 and (d <= 1.5).mean() > 0.8


def test_dwell_matches_coverage():
    w = W()
    A = SW.cell_area_km2(w)
    p1, _ = SW.make_sweep_config(dict(cov=1.0, alt_s=0), w, 4, A)
    p2, _ = SW.make_sweep_config(dict(cov=2.0, alt_s=0), w, 4, A)
    d1, d2 = np.asarray(p1.dwell[:w.R]), np.asarray(p2.dwell[:w.R])
    assert (d1 >= 1).all() and (d2 >= d1).all()
    assert np.allclose(d1, np.maximum(1, np.ceil(A / E.P.sweep60)))


def test_rollout_visits_sector_cells():
    w = W()
    N, H, K = 4, 240, 4
    S = E.to_static(w)
    pp, fl = SW.make_sweep_config(dict(cov=1.0, alt_s=0), w, N)
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(0), K))
    out = SW.run_sweep_batch(S, N, keys, stack([fl] * K), stack([pp] * K), H)
    assert out["tau"].shape[0] == K
    assert (out["fly_steps"] > 0).all()


def test_sector_pattern_starts_near_ipp():
    w = W()
    pp, _ = SW.make_sweep_config(dict(pat="sector", cov=1.0, alt_s=0), w, 8)
    d = np.hypot(*w.reg_xy[np.asarray(pp.start)].T)
    assert d.max() <= 2.0
