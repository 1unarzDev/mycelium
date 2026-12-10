"""Subject position prior (docs/scouting/PRIOR_2026-12-06.md): ring CDFs reproduce the published ISRID rings with
lognormal tails, hiker near-IPP mass sits inside the real-data envelope, p_out is consistent with sampling, and
category_prior is a normalised in-grid conditional that keeps the worldpack's within-annulus structure."""
import os

import numpy as np
import pytest

from optsearch.sim import engine as E
from optsearch.world import behavior as B
from optsearch.world import site as S

H = B.CATS["hiker"]
R_KM = np.geomspace(1e-3, 200.0, 4000)
HALF = S.N * S.RES / 2


@pytest.mark.parametrize("terrain", ["mtn", "flat"])
def test_ring_cdfs_monotone_and_hit_published_rings(terrain):
    for k, p in B.CATS.items():
        F = B.ring_cdf(p, R_KM, terrain)
        assert np.all(np.diff(F) >= 0), k
        assert F[0] < 1e-3 and F[-1] > 0.97 and np.all((F >= 0) & (F <= 1)), k
        q = np.asarray(B.ring_table(p, terrain), float)
        if np.all(np.diff(q) > 0):                       # tables with ties (worker flat) are nudged apart
            assert np.allclose(B.ring_cdf(p, q, terrain), [.25, .5, .75, .95], atol=1e-9), k


def test_density_integrates_to_cdf_and_vanishes_at_ipp():
    for p in (H, B.CATS["dementia"], B.CATS["child_1_3"], B.CATS["mountain_biker"]):
        r = np.linspace(0.0, 8.0, 160001)
        f = 2 * np.pi * r * B.ring_density_area(p, r)
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(r))])
        assert np.max(np.abs(cum - B.ring_cdf(p, r))) < 2e-3, p.name
        assert B.ring_density_area(p, 1e-4) < B.ring_density_area(p, 0.05)


def test_sampler_matches_rings():
    x = B.sample_ring_km(np.random.default_rng(1), H, size=200000)
    assert np.allclose(np.quantile(x, [.25, .5, .75, .95]), H.ring_mtn, rtol=0.03)
    assert abs((x < 0.25).mean() - B.ring_cdf(H, 0.25)) < 0.002


def test_hiker_near_ipp_mass_in_real_data_envelope():
    # envelope = [min - 0.01, max + 0.01] of YOSAR hikers (n 118; Doherty & Doke, Located layer) and the ISRID lognormal
    # hiker / temperate / mountain fit (MapScore table: mu 0.962, sigma 1.258 ln km)
    env = {0.25: (0.034, 0.031), 0.5: (0.059, 0.094), 1.0: (0.136, 0.222)}
    for r, refs in env.items():
        assert min(refs) - 0.01 <= float(B.ring_cdf(H, r)) <= max(refs) + 0.01, r
    mu, sig = B.ring_lognormal(tuple(H.ring_mtn))
    assert abs(sig - 1.258) < 0.15 and abs(mu - 0.962) < 0.15
    # the old linear-in-r ring gave 0.057 at 250 m; the in-grid renormalised worldpack 0.088
    assert B.ring_cdf(H, 0.25) < 0.04


def test_p_out_sane_and_matches_monte_carlo():
    rng = np.random.default_rng(3)
    for p in (H, B.CATS["dementia"], B.CATS["mountain_biker"]):
        for ipp in ((0.0, 0.0), (1500.0, 0.0)):
            po = B.p_out(p, ipp, HALF)
            r = B.sample_ring_km(rng, p, size=200000) * 1000
            th = rng.uniform(0, 2 * np.pi, r.size)
            x, y = ipp[0] + r * np.cos(th), ipp[1] + r * np.sin(th)
            mc = float(((np.abs(x) > HALF) | (np.abs(y) > HALF)).mean())
            assert 0 < po < 1 and abs(po - mc) < 0.006, (p.name, ipp)
    assert B.p_out(H, (1500.0, 0.0), HALF) > B.p_out(H, (0.0, 0.0), HALF)
    assert B.p_out(B.CATS["child_1_3"]) < B.p_out(H) < B.p_out(B.CATS["mountain_biker"])
    assert B.p_out(H, half_m=1e7) < 1e-3
    m = B.ring_cell_mass(H, (0.0, 0.0), S.N, S.RES)
    assert abs(float(m.sum()) - (1 - B.p_out(H, (0.0, 0.0), HALF))) < 0.003


def _synthetic_prior():
    X, Y = S.Site.cell_xy(*np.indices((S.N, S.N)))
    r = np.hypot(X, Y) + 1.0
    trail = np.abs(Y - 0.3 * X) < 60.0                  # a linear feature through the IPP region
    return (np.where(trail, 3.0, 1.0) / r).astype(np.float32), trail, X, Y


def _radial_cdf(p, ipp, X, Y, r_km):
    r = np.hypot(X - ipp[0], Y - ipp[1]).ravel() / 1000
    o = np.argsort(r)
    return np.interp(r_km, r[o], np.cumsum(np.asarray(p, float).ravel()[o]))


@pytest.mark.parametrize("cat", ["hiker", "dementia", "hunter"])
@pytest.mark.parametrize("ipp", [(0.0, 0.0), (1500.0, 0.0)])
def test_category_prior_normalised_radial_and_keeps_structure(cat, ipp):
    bp = B.CATS[cat]
    prior, trail, X, Y = _synthetic_prior()
    prior = E.shift_prior(prior, *ipp) if ipp != (0.0, 0.0) else prior
    cp = E.category_prior(prior, bp, ipp)
    assert cp.dtype == prior.dtype and np.all(np.isfinite(cp)) and np.all(cp >= 0)
    assert abs(float(cp.sum()) - 1) < 1e-5
    # radial profile = the category ring conditioned on the grid
    po = B.p_out(bp, ipp, HALF)
    rk = np.array([0.5, 1.0, 2.0, 3.0])
    want = np.array([np.mean(B.ring_cdf(bp, np.minimum(r, _edge_km(ipp)))) for r in rk]) / (1 - po)
    assert np.max(np.abs(_radial_cdf(cp, ipp, X, Y, rk) - want)) < 0.01
    # within-annulus structure kept: trail cells ~3x off-trail cells at the same distance (1.5-2.5 km annulus)
    if ipp == (0.0, 0.0):
        rr = np.hypot(X, Y)
        band = (rr > 1500) & (rr < 2500)
        ratio = cp[band & trail].mean() / cp[band & ~trail].mean()
        assert 2.6 < ratio < 3.4
    # deterministic
    assert np.array_equal(cp, E.category_prior(prior, bp, ipp))


def _edge_km(ipp, n=1440):
    th = (np.arange(n) + 0.5) / n * 2 * np.pi
    c, s = np.cos(th), np.sin(th)
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(c > 1e-12, (HALF - ipp[0]) / c, np.where(c < -1e-12, (-HALF - ipp[0]) / c, np.inf))
        ty = np.where(s > 1e-12, (HALF - ipp[1]) / s, np.where(s < -1e-12, (-HALF - ipp[1]) / s, np.inf))
    return np.minimum(tx, ty) / 1000


def test_category_prior_on_real_worldpack():
    f = f"{S.WP_DIRS['dev']}/E1a_smokies.npz"
    if not os.path.exists(f):
        pytest.skip("worldpack not present")
    z = np.load(f)
    pr, nf = z["in_prior"], z["in_near_frac"].astype(float)
    cp = E.category_prior(pr, H, (0.0, 0.0))
    assert abs(float(cp.sum()) - 1) < 1e-5
    X, Y = S.Site.cell_xy(*np.indices((S.N, S.N)))
    p250 = float(_radial_cdf(cp, (0.0, 0.0), X, Y, 0.25))
    assert abs(p250 - B.ring_cdf(H, 0.25) / (1 - B.p_out(H))) < 0.01          # was 0.088 before the fix
    near = float((cp * nf).sum()) / float((pr / pr.sum() * nf).sum())
    assert 0.95 < near < 1.05                                                  # near-feature share kept (~0.52)


def test_mixes():
    wi, wy = B.mix_weights(), B.mix_weights(lam=0.0)
    assert abs(sum(wi.values()) - 1) < 1e-9 and abs(sum(wy.values()) - 1) < 1e-9
    assert "hunter" not in wy and wy["hiker"] > 0.7
    wb = B.mix_weights(lam=0.5)
    assert abs(wb["hiker"] - 0.5 * (wi["hiker"] + wy["hiker"])) < 1e-12
