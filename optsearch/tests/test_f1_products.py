"""S1 tests: F1 product physics on planted inputs (no downloads). CPU, < 1 min, < 1 GB.
  JAX_PLATFORMS=cpu PYTHONPATH=. pytest -q optsearch/tests/test_f1_products.py
"""
import math
import numpy as np
import pytest

from optsearch.f1.params import P1, F1Params
from optsearch.f1.products import links as LK, detect as DT, energy as EN, terrain as TR
from optsearch.worldpack.linkmodel import fspl_db, flat_los_range_km


def _flat_surface(n=400, res=25.0, canopy=0.0, ground=100.0):
    dtm = np.full((n, n), ground, np.float32)
    can = np.full((n, n), canopy, np.float32)
    info = dict(x0=0.0, y0=n * res, res=res, n=n)
    return LK.Surface(dtm, info, can, info), info


# ---------------------------------------------------------------- links
def test_flat_fspl_range_matches_sim3():
    """Flat bare terrain, 60/60 m, 2.4 GHz, MAPL 115: P(up) = 0.5 at the analytic FSPL range (5.59 km, SIM-3 B5)."""
    s, info = _flat_surface(n=600, res=25.0)
    d = np.linspace(1000, 9000, 161)
    y = np.full_like(d, 7500.0)
    r = LK.path_losses(s, np.full_like(d, 500.0), y, 60.0, 500.0 + d, y, 60.0, (2.4,))
    pl = r[2.4]
    d50 = np.interp(115.0, pl, d) / 1000.0
    assert abs(d50 - flat_los_range_km(115.0, 2.4)) < 0.02
    assert np.allclose(pl, fspl_db(d, 2.4), atol=0.01)            # no diffraction on a clear flat path


def test_smooth_earth_los_for_all_f1_geometries():
    """Delta-Bullington correction is 0 because the smooth-earth path is LOS at <= 15 km for 3 m and >= 60 m ends."""
    d = np.linspace(0.1, 15.0, 100)
    assert LK.smooth_earth_los(d, 3.0, 60.0).all()
    assert LK.smooth_earth_los(d, 60.0, 60.0).all()


def test_bullington_single_knife_edge():
    """One planted edge: Bullington's J(nu) term equals the single knife-edge J(nu) (P.526 7.4), plus the documented
    (1 - e^{-L/6})(10 + 0.02 d) correction."""
    d_km, lam = 4.0, 0.125
    hts = hrs = 160.0
    h_edge = 220.0
    di = np.array([[2.0]])
    L = LK.bullington_db(np.array([[h_edge]]), di, np.array([d_km]), np.array([hts]), np.array([hrs]), lam)[0]
    Ce = 1 / (4 / 3 * 6371.0)
    hb = h_edge + 500 * Ce * 2.0 * 2.0
    nu = (hb - hts) * math.sqrt(0.002 * d_km / (lam * 2.0 * 2.0))
    J = float(LK.j_nu(np.array(nu)))
    assert L == pytest.approx(J + (1 - math.exp(-J / 6)) * (10 + 0.02 * d_km), rel=1e-9)
    assert J > 15


def test_no_double_count_foliage():
    """Flat DTM, uniform forest around a base under canopy: canopy inside the exclusion radius is not an obstacle, so
    PL = FSPL (+ foliage term added separately) exactly, for a drone above the canopy."""
    s, info = _flat_surface(canopy=25.0)
    d = np.array([800.0, 1500.0, 3000.0])
    y = np.full(3, 5000.0)
    excl = np.full(3, 5000.0)                    # whole path inside the stand: profile canopy fully excluded
    r = LK.path_losses(s, np.full(3, 1000.0), y, 3.0, 1000.0 + d, y, 120.0, (2.4,), excl_a=excl)
    assert np.allclose(r[2.4], fspl_db(np.hypot(d, 117.0), 2.4), atol=0.05)
    r2 = LK.path_losses(s, np.full(3, 1000.0), y, 3.0, 1000.0 + d, y, 120.0, (2.4,))
    assert (r2[2.4] > r[2.4] + 5).all()          # without exclusion the canopy would also diffract (double count)


def test_p833_saturates_and_levels_ordered():
    for f in (0.915, 2.4):
        am = P1.am_db("nom", f)
        a = LK.p833_db(np.array([0.0, 10.0, 100.0, 1e4]), am, P1.gamma(f))
        assert a[0] == 0 and np.all(np.diff(a) > 0) and a[-1] == pytest.approx(am, rel=1e-6)
    assert P1.am_db("low", 2.4) < P1.am_db("nom", 2.4)
    assert P1.am_db("low", 0.949) == pytest.approx(26.5)
    assert 50 < P1.am_db("low", 2.4) < 56                       # review 1.1: ~53 dB at 2.4 GHz


def test_foliage_depth_geometry():
    th = np.radians(np.array([2.0, 30.0, 89.0]))
    d = LK.foliage_depth_m(np.full(3, 100.0), 25.0, 3.0, th)
    assert d[0] == pytest.approx(100 / math.cos(th[0]), rel=1e-6)         # leaves through the stand edge
    assert d[2] == pytest.approx(22 / math.sin(th[2]), rel=1e-6)          # leaves through the canopy top
    assert LK.foliage_depth_m(np.array([100.0]), 25.0, 30.0, th[:1])[0] == 0.0      # antenna above canopy


def test_field_geometry_915_rough_consistency():
    """Review 1.1: at 915 MHz, FSPL(451 m) + Weissberger(400 m) ~ 129 dB, inside the 125-130 dB MAPL range."""
    tot = fspl_db(451.0, 0.915) + float(LK.foliage_db(np.array(400.0), "W", 0.915, P1))
    assert 126 < tot < 131


# ---------------------------------------------------------------- detection
def _gfun(x, y):
    return np.zeros_like(np.asarray(x, float))


def test_pd_sensor_anchor_and_monotone():
    pe = DT.px_eff(np.array([P1.pd_open_range_m]), 3.0, P1)
    assert DT.pd_sensor(pe, P1)[0] == pytest.approx(P1.pd_open, abs=1e-6)
    r = np.array([40.0, 60.0, 120.0, 200.0])
    pd = DT.pd_sensor(DT.px_eff(r, 15.0, P1), P1)
    assert np.all(np.diff(pd) < 0)
    assert DT.px_eff(np.array([60.0]), 15.0, P1)[0] < DT.px_eff(np.array([60.0]), 5.0, P1)[0]


def test_PC2_analytic_canopy_gap():
    """Planted CHM: opaque canopy (30 m) with one circular gap of radius rg over the subject. A ray at off-nadir
    angle phi leaves the crown layer (10.5-30 m) inside the gap iff 30 tan(phi) < rg: the ray-cast transmittance is
    1 inside and ~0 outside, matching the analytic cut-off."""
    p1 = F1Params(lad_kappa=5.0)
    n = 400
    chm = np.full((n, n), 30, np.uint8)
    yy, xx = np.mgrid[0:n, 0:n]
    rg = 12.0
    chm[(xx + 0.5 - 200) ** 2 + (yy + 0.5 - 200) ** 2 <= rg ** 2] = 0
    cinfo = dict(x0=0.0, y0=float(n), res=1.0)
    phis = np.radians(np.linspace(1, 40, 40))
    h = 60.0
    px = np.full_like(phis, 200.0)
    py = np.full_like(phis, 200.0)
    cx = 200.0 + (h - 0.5) * np.tan(phis)
    T = DT.transmittance(chm, cinfo, _gfun, px, py, np.full_like(phis, 0.5), cx, py, np.full_like(phis, h), p1, n_lv=200)
    pred = 29.5 * np.tan(phis) < rg
    edge = np.abs(29.5 * np.tan(phis) - rg) < 1.5
    assert np.all(T[pred & ~edge] > 0.999)
    assert np.all(T[~pred & ~edge] < 1e-3)


def test_opaque_crown_never_detected_from_nadir():
    """A subject under an opaque crown wider than the nadir view cone is never detected, whatever the pass count:
    q = 0 exactly for every latent sample, so 1 - (1 - q)^n = 0 for all n (persistent occlusion)."""
    p1 = F1Params(lad_kappa=50.0, hfov_deg=10.0, vfov_deg=10.0, n_subj_samples=4)
    n = 600
    chm = np.full((n, n), 40, np.uint8)
    cinfo = dict(x0=0.0, y0=float(n), res=1.0)
    q, w, vis = DT.block_tables(np.array([[300.0, 300.0]]), chm, cinfo, _gfun, lambda x, y: np.ones_like(x), (60.0, 120.0), p1,
                                block_m=40.0)
    assert np.all(q == 0.0)
    assert np.allclose(w.sum(1), 1.0)


def test_open_terrain_q_positive_and_slow_beats_fast():
    p1 = F1Params(n_subj_samples=4)
    n = 600
    chm = np.zeros((n, n), np.uint8)
    cinfo = dict(x0=0.0, y0=float(n), res=1.0)
    q, w, vis = DT.block_tables(np.array([[300.0, 300.0]]), chm, cinfo, _gfun, lambda x, y: np.ones_like(x), (60.0, 120.0), p1,
                                block_m=100.0)
    assert np.all(q > 0.5)
    assert np.all(q[..., 0] >= q[..., 1] - 1e-9) and np.all(q[..., 2] >= q[..., 3] - 1e-9)   # slow >= cruise
    assert np.all(vis > 0.99)


def test_sweep_time():
    assert 100 < DT.sweep_s(60.0, 15.0, P1) < 115
    assert 65 < DT.sweep_s(120.0, 15.0, P1) < 80
    assert DT.sweep_s(60.0, 7.0, P1) > 60.0                   # at most one sweep per minute at every class


# ---------------------------------------------------------------- energy (PC3)
def test_PC3_energy_curve():
    s = EN.summary(P1)
    assert s["P_hover_w"] > EN.power_w(s["v_min_power"], P1)                    # hover costs more than slow flight
    assert 0 < s["v_min_power"] < s["v_best_range"]
    vs = np.array([P1.v_slow, P1.v_cruise])
    rng_per_j = vs / EN.power_w(vs, P1)
    assert s["v_best_range"] / float(EN.power_w(s["v_best_range"], P1)) >= rng_per_j.max() - 1e-12
    assert EN.drain_rel(P1.v_cruise, P1) == pytest.approx(1.0)
    assert 10 < s["endurance_hover_min"] < 40


# ---------------------------------------------------------------- terrain motion (PC4)
def _planted_fields(kind):
    n = 400
    c = (np.arange(n) + 0.5) * 0.1 - 20.05
    X, Y = np.meshgrid(c, -c)
    if kind == "flat":
        dem = np.zeros((n, n))
        trail = np.full((n, n), 5000.0)
    else:                                         # V-valley along y (north-south), trail on the valley floor x = 0
        dem = 200.0 * np.abs(X)
        trail = np.abs(X) * 1000.0
    z = dict(dem=dem, dist_trail=trail, dist_road=np.full((n, n), 9e3), wc_class=np.full((n, n), 60, np.uint8),   # bare
             water=np.zeros((n, n), bool), slope=np.degrees(np.arctan(np.hypot(*np.gradient(dem, 100.0)))))
    return TR.fields(z)


def test_PC4_route_travellers_stay_on_valley_trail():
    from optsearch.f0.params import MOTION
    F = _planted_fields("valley")
    p1 = F1Params(strat_mix=(0, 1, 0, 0, 0, 0))
    mp = MOTION["fast"]
    rng = np.random.default_rng(0)
    X, Y = TR.simulate(F, rng.uniform(-0.3, 0.3, 500), rng.uniform(-2, 2, 500), 240, mp, p1, 1.0, seed=1)
    assert np.mean(np.abs(X[:, 60:]) < 0.1) > 0.8


def test_PC4_flat_terrain_net_speed_matches_f0():
    """On flat, open, featureless terrain, random-walk agents at scale 1 reproduce F0's net displacement within 3 %."""
    from optsearch.f0.params import MOTION
    F = _planted_fields("flat")
    p1 = F1Params(strat_mix=(1, 0, 0, 0, 0, 0))
    mp = MOTION["hashimoto"]
    n = 6000
    X, Y = TR.simulate(F, np.zeros(n), np.zeros(n), 120, mp, p1, 1.0, seed=3)
    got = float(np.hypot(X[:, -1], Y[:, -1]).mean())
    tgt = TR.f0_net_disp_km(mp, hours=(2,), n=n)[2]
    assert abs(got / tgt - 1) < 0.03


def test_propagate_conserves_mass():
    K = np.zeros((TR.LB * TR.LB, 9), np.float32)
    K[:, 4] = 0.6
    K[:, 1] = K[:, 7] = K[:, 3] = K[:, 5] = 0.1
    p0 = np.zeros(TR.LB * TR.LB)
    p0[TR.blk_tile(np.array([0.1]), np.array([0.1]))] = 1.0
    P, lost = TR.propagate(p0, K, np.full(61, 0.5))
    assert np.allclose(P.sum(1) + np.cumsum(lost), 1.0)
    assert (P >= 0).all()
