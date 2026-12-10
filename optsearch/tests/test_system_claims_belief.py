"""System claims, part 3: the person posterior and the look log (SYSTEM.md §4; belief/grid.py, belief/passlog.py,
sim/engine.py Knowledge). Run: PYTHONPATH=. pytest -q optsearch/tests/test_system_claims_belief.py"""
import math
from types import SimpleNamespace

import numpy as np
import pytest

import _system_claims_util as U
from optsearch.belief.grid import Belief, TAU_M
from optsearch.plan import greedy as G, model as M
from optsearch.sim import engine as E
from optsearch.world import detect as D, site as S


@pytest.fixture(scope="module")
def mission():
    w = U.world(("s", "s", "r"), seed=21, t_max=900)
    w.run(G.GreedyRate(responder=True))
    w._close_chunks()
    return w


def test_posterior_normalised_and_nonnegative(mission):
    w = mission
    B = Belief(w.prior)
    for k in range(w.N + 1):
        for t in (w.t, w.t + 2 * TAU_M):
            b, info = B.posterior(w.know[k], t)
            assert np.all(np.isfinite(b)) and b.min() >= 0.0
            assert abs(b.sum() - 1.0) < 1e-9, f"node {k}: posterior sums to {b.sum()}"
            assert 0.0 <= info["p_found_mass"] <= 1.0 and 0.0 <= info["w_stat"] <= 1.0


def test_posterior_without_looks_is_the_prior():
    w = U.world(("s", "s"), seed=22, t_max=600)
    B = Belief(w.prior)
    for t in (0, 5000):
        b, info = B.posterior(w.know[0], t)
        assert np.allclose(b, np.asarray(w.prior, float) / np.asarray(w.prior, float).sum(), rtol=1e-9, atol=1e-15)
        assert abs(info["p_found_mass"]) < 1e-12


def _one_pass(seed=23):
    w, (r, c), d, v = U.straight_pass("under", 5.0, seed, no_detect=True)
    w._close_chunks()
    return w


@pytest.mark.parametrize("t_eval", ["now", "late"])
def test_negative_information_lowers_mass_only_where_flown(t_eval):
    """after one pass, b / prior is the same on every unflown cell and strictly lower on every credited cell (both while
    the looks are recent and after TAU_M, when only the stationary hypothesis keeps them)."""
    w = _one_pass()
    kn = w.know[0]
    Mx = kn.miss()
    flown = Mx < 0
    assert flown.sum() >= 5
    prior = np.asarray(w.prior, float) / np.asarray(w.prior, float).sum()
    t = w.t if t_eval == "now" else w.t + 2 * TAU_M
    b, _ = Belief(w.prior).posterior(kn, t)
    pos = prior > 0
    ratio = b[pos] / prior[pos]
    un = ~flown[pos]
    assert np.ptp(ratio[un]) <= 1e-9 * ratio[un].max(), "unflown cells were reweighted unequally"
    assert ratio[un].min() >= 1.0, "unflown cells lost mass"
    assert np.all(ratio[flown[pos]] < ratio[un].min()), "a credited cell did not lose relative mass"


def test_knowledge_merge_is_idempotent_and_exact(mission):
    """look logs are exchanged as prefixes of each drone's chunk list: merging the same chunks twice, or in two steps,
    gives the same miss array as summing every known chunk once."""
    w = mission
    base = w.know[w.N]
    ref = np.zeros(S.N * S.N)
    for j in range(w.N):
        for kk, vv, _ in w.chunks[j][:base.m[j]]:
            np.add.at(ref, kk, vv)
    assert np.allclose(base.miss().ravel(), ref, atol=1e-9), "node miss() != sum of its known chunks"
    k2 = E.Knowledge(w.N, w.chunks)
    k2.m[:] = base.m // 2                          # first a shorter prefix ...
    k2.miss()
    k2.m[:] = np.maximum(k2.m, base.m)             # ... then the full one ...
    a1 = k2.miss().copy()
    k2.m[:] = np.maximum(k2.m, base.m)             # ... then the same chunks again
    a2 = k2.miss().copy()
    assert np.allclose(a1.ravel(), ref, atol=1e-9) and np.array_equal(a1, a2)
    b1 = Belief(w.prior).posterior(base, w.t)[0]
    b2 = Belief(w.prior).posterior(k2, w.t)[0]
    assert np.allclose(b1, b2, atol=1e-12)


def test_repeated_exchange_does_not_double_count(mission):
    """engine-level: re-running the link exchange with no new looks leaves every node's posterior unchanged."""
    w = mission
    before = [w.know[k].miss().copy() for k in range(w.N + 1)]
    for _ in range(3):
        w._links(); w._exchange()
    for k in range(w.N + 1):
        assert np.array_equal(before[k], w.know[k].miss()), f"node {k} look log changed on a repeated exchange"


def _expected_credit(w, r, c, oc, band, cams, xy_track):
    """log of the cell-mean JOINT miss prod_cam (1 - p_cam(u)) over the cell's lateral extent at centre offset oc, at the
    speed and height the look log must use for a plan-less segment: under the flown speed for v_under at the segment
    midpoint (World._move), above v_above at the height of the track point abeam the cell (World.agl_for)."""
    if band == "under":
        u = np.abs(np.linspace(oc - S.RES / 2, oc + S.RES / 2, 26))
        ext = float(w.n_t[r, c] * w.d_t[r, c] + D.KAPPA_UNDER)
        rm, cm = S.Site.xy_cell(*xy_track["mid"])
        v = float(M.flown_under(w.passlog.v_under, float(w.vsafe[1.0][rm, cm])))
        miss = np.ones(len(u))
        for cam in cams:
            b0 = w.cond.b0(band) if cam == "thermal" else 0.0
            miss *= 1 - np.array([M._lateral_pd_under(ext, x, v, cam, b0) for x in u])
    else:
        u = np.abs(np.linspace(oc - S.RES / 2, oc + S.RES / 2, 2501))
        h = w.agl_for("above", S.Site.cell_xy(r, c)[0], xy_track["y"])
        miss = np.ones(len(u))
        for cam in cams:
            b0 = w.cond.b0(band) if cam == "thermal" else 0.0
            pin = M._lateral_pd_above(float(w.vis_above[r, c]), 0.0, w.passlog.v_above, cam, h, b0)
            miss *= 1 - pin * (u <= M.footprint_w(h, cam) / 2)
    return math.log(max(float(np.mean(miss)), 1e-6))


@pytest.mark.parametrize("band", ["under", "above"])
def test_passlog_credit_equals_log_one_minus_model_pod(band):
    """PassLog.credit for one straight segment: each cell whose centre projects onto the segment gets log of the
    cell-mean joint miss prod_cam (1 - POD_cam) of the planner's lateral pass model, exactly once."""
    w = U.world(("s",), seed=24, t_max=600, cond_kw=dict(U.CALM, thermal="good"))
    r0, c0 = S.C0 + 8, S.C0 - 12
    xc, yc = S.Site.cell_xy(r0, c0)
    y_line = yc + 10.0                                       # rows r0, r0-1, r0+1, r0-2 at offsets 10, 15, 35, 40 m
    d = SimpleNamespace(miss={}, plan=None, spec=E.DroneSpec())
    cams = ["rgb", "thermal"]
    w.passlog.credit(d, (xc - 120.0, y_line), (xc + 120.0, y_line), band, cams)
    for dr, oc in ((0, 10.0), (-1, 15.0), (1, 35.0), (-2, 40.0)):
        for dc in (-2, 0, 3):
            r, c = r0 + dr, c0 + dc
            got = d.miss.get(int(r * S.N + c), 0.0)
            exp = _expected_credit(w, r, c, oc, band, cams, dict(mid=(xc, y_line), y=y_line))
            assert math.isclose(got, exp, rel_tol=0.03, abs_tol=2e-3), \
                f"{band} cell ({dr},{dc}) offset {oc}: credit {got:.4f} vs log(1 - POD) {exp:.4f}"


def test_engine_pass_credits_each_cell_once():
    """one straight under-canopy pass in the engine (1 s segments): the look log at cells beside the track equals a
    single PassLog credit of the whole pass (no double credit at segment joints)."""
    w = U.world(("s",), seed=25, t_max=10 ** 6, subj_prm=U.SU.SubjectParams(behavior=False),
                cond_kw=dict(U.CALM, thermal="good"))
    w.subject.x, w.subject.y = 4500.0, 4500.0
    r0, c0 = S.C0 + 8, S.C0 - 12
    xc, yc = S.Site.cell_xy(r0, c0)
    d = w.drones[0]
    d.x, d.y, d.band, d.agl = xc - 100.0, yc + 10.0, "under", E.UNDER_AGL
    w.set_plan(0, E.Plan([(xc + 100.0, yc + 10.0)], band="under", speed=2.0, sense=True))
    while d.wp_i < 1 and w.t < 400:
        w.step()
    w._close_chunks()
    got = w.know[0].miss()
    ref = SimpleNamespace(miss={}, plan=None, spec=E.DroneSpec())
    w.passlog.credit(ref, (xc - 100.0, yc + 10.0), (xc + 100.0, yc + 10.0), "under", ["rgb", "thermal"])
    for dr in (0, -1, 1):
        for dc in (-2, 0, 2):
            r, c = r0 + dr, c0 + dc
            exp = ref.miss.get(int(r * S.N + c), 0.0)
            # believed track drifts < 1 m off the straight line (0.6 % of path): small tolerance
            assert math.isclose(float(got[r, c]), exp, rel_tol=0.08, abs_tol=5e-3), \
                f"cell ({dr},{dc}): engine log {got[r, c]:.4f} vs one credit {exp:.4f}"


@pytest.mark.parametrize("band,v,R", [("under", 1.0, 12.0), ("under", 5.0, 12.0), ("above", 5.0, 6.0)])
def test_orbit_credit_not_above_one_pass(band, v, R):
    """the look log credits a cell once per pass (W17 coverage-bound finding: 1 s segments of an orbit each re-credited
    the centre cell). An orbit around a cell within one pass (gaps < T_PASS) credits it no more than one straight pass at
    the closest approach; a second orbit after more than T_PASS s is a new pass (independent pass effect) and adds."""
    w = U.world(("s",), seed=26, t_max=10 ** 6, cond_kw=dict(U.CALM, thermal="good"))
    r0, c0 = S.C0 + 6, S.C0 - 9
    xc, yc = S.Site.cell_xy(r0, c0)
    k = int(r0 * S.N + c0)
    cams = ["rgb", "thermal"]
    plan = E.Plan([(xc, yc)], band=band, speed=v)
    dth = v / R                                           # 1 s segments (chords) along the circle
    oc = R * math.cos(dth / 2)                            # closest approach of a chord to the centre
    ref = SimpleNamespace(miss={}, plan=plan, spec=E.DroneSpec())
    w.passlog.credit(ref, (xc - 60.0, yc + oc), (xc + 60.0, yc + oc), band, cams)
    one = ref.miss[k]
    assert one < 0
    d = SimpleNamespace(miss={}, plan=plan, spec=E.DroneSpec())
    n = int(3 * 2 * math.pi / dth)                        # three loops
    t0 = w.t
    for j in range(n):
        w.t = t0 + j
        a0, a1 = j * dth, (j + 1) * dth
        w.passlog.credit(d, (xc + R * math.cos(a0), yc + R * math.sin(a0)),
                         (xc + R * math.cos(a1), yc + R * math.sin(a1)), band, cams)
    orbit = d.miss[k]
    assert orbit >= one - 1e-9, f"{band} orbit credit {orbit:.4f} beyond one pass at the closest approach {one:.4f}"
    w.t = t0 + n + int(D.T_PASS) + 5                       # new pass after a gap
    for j in range(n):
        a0, a1 = j * dth, (j + 1) * dth
        w.passlog.credit(d, (xc + R * math.cos(a0), yc + R * math.sin(a0)),
                         (xc + R * math.cos(a1), yc + R * math.sin(a1)), band, cams)
        w.t += 1
    assert math.isclose(d.miss[k], 2 * orbit, rel_tol=1e-9), "a second pass after T_PASS must add independently"


@pytest.mark.parametrize("band,thermal", [("under", "good"), ("under", "poor"), ("above", "good")])
def test_passlog_swath_equals_model_joint_sweep_width(band, thermal):
    """W17 / F7 calib finding: summed over the cells beside a straight pass, the look log's detection share
    sum_cells (1 - exp(credit)) x 25 m per metre of track equals the planner's joint sweep width (1 - prod_cam (1 - p))
    integrated over the offset) in a uniform stand. Averaging each camera over the cell and then multiplying (the old
    log) gave a ~18 % too-wide swath under the canopy in good thermal; summing per-camera sweep widths in the planner
    (independent cameras) ~60 %."""
    w = U.world(("s",), seed=27, t_max=600, cond_kw=dict(U.CALM, thermal=thermal))
    cams = ["rgb", "thermal"]
    ext0, vis0 = 0.035, 0.6
    w.passlog.ext = np.full((S.N, S.N), ext0)
    w.vis_above = np.full((S.N, S.N), vis0)
    w.passlog.hgt_map = np.full((S.N, S.N), 38.0)
    w.passlog._refresh()
    r0, c0 = S.C0 + 4, S.C0 - 20
    xc, yc = S.Site.cell_xy(r0, c0)
    v = 2.0 if band == "under" else 8.0
    ws = []
    for f in np.linspace(-12.0, 12.0, 9):                 # track offsets across one cell: no alignment luck
        d = SimpleNamespace(miss={}, plan=E.Plan([(0.0, 0.0)], band=band, speed=v), spec=E.DroneSpec())
        w.passlog.credit(d, (xc - 100.0, yc + f), (xc + 100.0, yc + f), band, cams)
        col = [d.miss.get(int(r * S.N + c0), 0.0) for r in range(r0 - 4, r0 + 5)]
        ws.append(sum(1 - math.exp(x) for x in col) * S.RES)
    w_log = float(np.mean(ws))
    b0 = {"rgb": 0.0, "thermal": w.cond.b0(band)}
    if band == "under":
        vf = w.passlog.speed(d, "under", xc, yc + 12.0)
        w_mod = float(np.interp(ext0, M.EXTS, M.under_w_joint_table(cams, b0, vf)))
    else:
        w_mod = float(M.above_w_joint(cams, b0, v, 38.0, vis0))
    assert w_mod > 0.5
    assert abs(w_log - w_mod) <= 0.04 * w_mod, f"{band} {thermal}: log swath {w_log:.2f} m vs model joint W {w_mod:.2f} m"
