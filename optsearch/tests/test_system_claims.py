"""System claims, part 1: planner-truth model consistency (SYSTEM.md §2-§5) and the rollout's stated property (§5).

Every quantity the planner models must use the same function and parameters as the engine's truth (the class of the
12-06 responder false-alarm bug). Belief, engine-invariant and comms-baseline claims are in test_system_claims_*.py.
Run: PYTHONPATH=. pytest -q optsearch/tests/test_system_claims.py   (slow cases: OPTSEARCH_SLOW=1 ... -m slow)"""
import math
import sys

import numpy as np
import pytest

import _system_claims_util as U
from optsearch.belief import passlog as PLG
from optsearch.belief.grid import Belief
from optsearch.plan import comms_baselines as CB, common as C, greedy as G, model as M, respond as RS, rollout as RO
from optsearch.sim import engine as E
from optsearch.world import detect as D, flight as F, site as S


# ======================================================================================================================
# 1a. false-alarm rate: the responder's P(true) vs the engine's truth, per (camera, band, cover)
# ======================================================================================================================
def _fa_records(seeds=(1, 2, 3, 4, 5, 6), t_max=1200, team=("s", "s", "r")):
    """Run short missions with the responder. For every false detection packet record the engine's total confirmed-FA
    rate per look at the look that produced it and the rate the responder used in P(true) for that packet.
    World v1.1 (persistent clutter): a false packet is transient or from a clutter object (engine CLUTTER_*); both
    shares are drawn at the same look from the one fitted total fa_confirmed_per_look(cam, band, cover of the true
    nadir cell) that _look_under / _look_above evaluate (the split keeps the total: test_clutter.py), so that call is
    the engine's effective rate. The persistent field's own per-object lookups (_clutter_look) are not the rate."""
    eng_last, eng_rate, resp_rate, cur = {}, {}, {}, {}
    real_fa = D.fa_confirmed_per_look
    real_detect = E.World._detect
    real_ptrue = RS.Responder.p_true

    def fa_spy(cam, band, cover):
        v = real_fa(cam, band, cover)
        fr = sys._getframe(1)
        mod = fr.f_globals.get("__name__", "")
        if mod == "optsearch.sim.engine" and fr.f_code.co_name in ("_look_under", "_look_above"):
            eng_last[cam] = (v, band)
        elif mod == "optsearch.plan.respond" and "pkt" in cur:
            resp_rate[cur["pkt"]["id"]] = v
        return v

    def detect_spy(self, d, x, y, true, p, cam="rgb", **kw):   # **kw: engine extras (rng= for clutter, W20)
        real_detect(self, d, x, y, true, p, cam, **kw)
        if not true:
            pid = d.held[-1]["id"]
            eng_rate[pid] = (eng_last[cam][0], d.held[-1], S.Site.xy_cell(d.x, d.y), pid in self.clutter_obj)

    def ptrue_spy(self, i, pkt):
        cur["pkt"] = pkt
        try:
            return real_ptrue(self, i, pkt)
        finally:
            cur.pop("pkt", None)

    mp = pytest.MonkeyPatch()
    mp.setattr(D, "fa_confirmed_per_look", fa_spy)
    mp.setattr(E.World, "_detect", detect_spy)
    mp.setattr(RS.Responder, "p_true", ptrue_spy)
    try:
        for sd in seeds:
            w = U.world(team, seed=sd, t_max=t_max)
            pol = G.GreedyRate(responder=True)
            w.run(pol)
            # P(true)'s FA rate depends only on the packet (cam, band, position), so evaluate it for every false packet
            # of this mission, including those the planner never scored
            for pid, (fe, pkt, _, _) in list(eng_rate.items()):
                if pid not in resp_rate and pkt.get("_w") is None:
                    pkt["_w"] = sd
                    pol.R.p_true(pkt["src"], pkt)
    finally:
        mp.undo()
    out = []
    for pid, (fe, pkt, cell, clut) in eng_rate.items():
        if pid in resp_rate:
            out.append((pkt["band"], pkt["cam"], fe, resp_rate[pid], pkt, cell, clut))
    return out


@pytest.fixture(scope="module")
def fa_records():
    return _fa_records()


def test_fa_rate_responder_equals_engine_under_canopy_and_rgb(fa_records):
    """Responder P(true) uses the engine's confirmed-track FA rate (12-06 bug: fa_per_look x P_PERSIST was 1.6x off
    under the canopy, 5.7x above open ground)."""
    rows = [r for r in fa_records if r[0] == "under" or r[1] == "rgb"]
    assert len(rows) >= 20, f"too few false packets to test ({len(rows)})"
    bad = [r for r in rows if not math.isclose(r[2], r[3], rel_tol=1e-9)]
    assert not bad, f"{len(bad)}/{len(rows)} packets: responder FA != engine FA, e.g. {bad[:3]}"
    if E.CLUTTER_SHARE > 0:                                  # both shares exercised (world v1.1)
        assert any(r[6] for r in fa_records) and not all(r[6] for r in fa_records)


def test_fa_rate_responder_equals_engine_above_thermal(fa_records):
    """above-canopy thermal: the responder's FA rate is the confirmed-track rate at the cover of the reporting drone's
    believed cell at detection; it equals the engine's (true nadir cell) rate except where drift moved the believed
    position across a cell edge (above canopy GNSS error sd 2 m: a few % of packets)."""
    rows = [r for r in fa_records if r[0] == "above" and r[1] == "thermal"]
    if len(rows) < 20:
        pytest.fail(f"precondition: too few above-thermal false packets ({len(rows)})")
    cover = U.site().cells["cover"]
    nopos = [r for r in rows if r[4].get("pos") is None]
    assert not nopos, f"{len(nopos)}/{len(rows)} packets carry no reporter position"
    bad = [r for r in rows if not math.isclose(
        r[3], D.fa_confirmed_per_look("thermal", "above", float(cover[S.Site.xy_cell(*r[4]["pos"])])), rel_tol=1e-9)]
    assert not bad, f"{len(bad)}/{len(rows)}: responder FA != rate at the reporter's believed cell"
    same = [r for r in rows if tuple(S.Site.xy_cell(*r[4]["pos"])) == tuple(r[5])]
    assert all(math.isclose(r[2], r[3], rel_tol=1e-9) for r in same)
    assert len(same) >= 0.8 * len(rows), f"believed cell != true cell for {len(rows) - len(same)}/{len(rows)}"


@pytest.mark.parametrize("cam", ["rgb", "thermal"])
def test_engine_fa_rate_per_look_matches_model(cam):
    """The per-look confirmed-FA rate the planner assumes is what the engine realises per look (n_looks scaling):
    long under-canopy flight with the subject far away, FA count vs Poisson(rate x looks)."""
    w = U.world(("s",), seed=4, t_max=10 ** 6, cond_kw=dict(U.CALM, thermal="good"))
    w.subject.x, w.subject.y, w.subject.mobile = 4500.0, 4500.0, False
    w.drones[0].spec = E.DroneSpec(cams=(cam,))
    d = w.drones[0]
    looks = {"n": 0}
    real = w._track_look

    def tl(d_, c, hit, p, n=1):
        looks["n"] += n
        return real(d_, c, hit, p, n)
    w._track_look = tl
    d.x, d.y, d.band, d.agl = -1500.0, -300.0, "under", E.UNDER_AGL
    wps = [(-1500.0 + 300.0 * (k % 2), -300.0 + 20.0 * k) for k in range(40)]
    w.set_plan(0, E.Plan(wps, band="under", speed=2.0, sense=True))
    w.drones[0].energy = 1e12
    mp = pytest.MonkeyPatch()
    mp.setattr(F, "hazard_per_m", lambda v, vs, *a, **k: 0.0)     # no collision aborts: stay under the canopy
    try:
        for _ in range(4000):
            w.step()
    finally:
        mp.undo()
    assert d.band == "under"
    n_fa = w.stats["dets_false"]
    lam = D.fa_confirmed_per_look(cam, "under", 1.0) * looks["n"]
    assert looks["n"] > 5000
    assert abs(n_fa - lam) < 4 * math.sqrt(lam) + 1, f"{cam}: {n_fa} FA in {looks['n']} looks, model {lam:.1f}"


# ======================================================================================================================
# 1b. pass POD: planner lateral POD vs engine truth (calib_pod.py style), statistical
# ======================================================================================================================
def _pass_pod(band, off, thermal, n, seed0=20_000):
    found, model = [], []
    for k in range(n):
        w, (r, c), d, v = U.straight_pass(band, off, seed0 + k, thermal=thermal)
        found.append(int(w.stats["dets_true"] > 0))
        pods = []
        for cm in [c_ for c_ in d.spec.cams if not (c_ == "rgb" and w.night)]:
            b0 = w.cond.b0(band) if cm == "thermal" else 0.0
            if band == "under":
                pods.append(M._lateral_pd_under(float(w.n_t[r, c] * w.d_t[r, c] + D.KAPPA_UNDER), off,
                                                float(M.flown_under(v, float(w.vsafe[1.0][r, c]))), cm, b0))
            else:
                pods.append(M._lateral_pd_above(float(w.vis_above[r, c]), off, v, cm, d.agl, b0))
        model.append(1 - float(np.prod([1 - p for p in pods])))
    t, m = float(np.mean(found)), float(np.mean(model))
    se = math.sqrt(max(t * (1 - t), 0.01) / n)
    return t, m, se


@pytest.mark.parametrize("band,off", [("under", 10.0), ("above", 0.0)])
def test_pass_pod_model_matches_truth(band, off):
    """planner lateral POD (plan/model.py) vs P(confirmed true track in one pass) from engine looks; the most sensitive
    calib_pod rows (BENCHMARKS: under 10 m 0.60 vs 0.59; above 0 m 0.43 vs 0.44)."""
    t, m, se = _pass_pod(band, off, "good", 160)
    assert abs(t - m) < 3.5 * se + 0.02, f"{band} off {off}: truth {t:.3f} +- {1.96 * se:.3f} vs model {m:.3f}"


@U.slow
@pytest.mark.parametrize("band,off,th", [("under", 5.0, "good"), ("under", 20.0, "good"), ("under", 10.0, "poor"),
                                         ("above", 5.0, "good"), ("above", 10.0, "good"), ("above", 0.0, "poor")])
def test_pass_pod_model_matches_truth_more(band, off, th):
    t, m, se = _pass_pod(band, off, th, 300, seed0=30_000)
    assert abs(t - m) < 3.5 * se + 0.02, f"{band} off {off} {th}: truth {t:.3f} +- {1.96 * se:.3f} vs model {m:.3f}"


def _count_looks(band, off, seed=5, v=None):
    """engine looks with the subject in view, per camera, over one straight pass (detections suppressed)."""
    cnt = {"rgb": 0, "thermal": 0}
    agl = {"rgb": [], "thermal": []}
    real = E.World._pass_p

    def pp(self, d, cam, p):
        cnt[cam] += 1
        agl[cam].append(d.agl)
        return real(self, d, cam, p)
    mp = pytest.MonkeyPatch()
    mp.setattr(E.World, "_pass_p", pp)
    try:
        w, (r, c), d, _ = U.straight_pass(band, off, seed, no_detect=True, heading=0.3, v=v)
    finally:
        mp.undo()
    return cnt, w, agl


def test_frame_aspect_engine_footprint_matches_model():
    """above canopy the model counts FRAME_ASPECT x footprint width / DELTA_VIEW looks per pass (plan/model.py);
    the engine's nadir footprint (sim/engine.py _look_above) gives the same count at the height flown."""
    assert M.E is E and "E.FRAME_ASPECT" in open(M.__file__).read()
    cnt, w, agl = _count_looks("above", 0.0)
    for cam in ("rgb", "thermal"):
        hs = float(np.mean(agl[cam]))                    # flight height while the subject was in the footprint
        wd = 2 * hs * math.tan(math.radians(D.CAMS[cam]["hfov"]) / 2)
        n_model = int(round(E.FRAME_ASPECT * wd / E.DELTA_VIEW))
        assert abs(cnt[cam] - n_model) <= 2, f"{cam}: engine {cnt[cam]} looks in footprint, model {n_model}"


def test_under_canopy_look_density_close_to_model():
    """under canopy the engine takes v / DELTA_VIEW looks per step while advancing v / TORTUOSITY along the track; the
    model's along-track look spacing is DELTA_VIEW / TORTUOSITY (plan/model.py look_spacing)."""
    cnt, w, _ = _count_looks("under", 0.5)       # model spacing does not depend on speed below FPS_MAX
    for cam in ("rgb", "thermal"):
        a = np.arange(-E.R_DET_UNDER, E.R_DET_UNDER, M.look_spacing(2.0, "under"))
        hf = math.radians(D.CAMS[cam]["hfov"]) / 2
        rr = np.hypot(-a, 0.5)
        n_model = int(((-a > 0) & (np.arctan2(0.5, -a) < hf) & (rr < E.R_DET_UNDER) & (rr > 1)).sum())
        ratio = cnt[cam] / n_model
        assert 0.95 <= ratio <= 1.05, f"{cam}: engine {cnt[cam]} looks vs model {n_model}"


@pytest.mark.parametrize("v", [8.0, 12.0])
def test_above_canopy_look_density_matches_model(v):
    """looks per metre of above-canopy flight (engine, capped at FPS_MAX looks / s) vs the model's look spacing
    (plan/model.py look_spacing: max(DELTA_VIEW, v / FPS_MAX))."""
    w = U.world(("s",), seed=2, t_max=10 ** 6, cond_kw=dict(U.CALM, thermal="good"))
    w.subject.x, w.subject.y, w.subject.mobile = 4500.0, 4500.0, False
    d = w.drones[0]
    d.x, d.y, d.band = -1500.0, -300.0, "above"
    d.agl = w.agl_for("above", d.x, d.y)
    cnt = {"rgb": 0, "thermal": 0}
    real = w._track_look

    def tl(d_, cam, hit, p, n=1):
        cnt[cam] += n
        return real(d_, cam, hit, p, n)
    w._track_look = tl
    w.set_plan(0, E.Plan([(1500.0, -300.0)], band="above", speed=v, sense=True))
    for _ in range(150):
        w.step()
    for cam in ("rgb", "thermal"):
        dens = cnt[cam] / w.stats["dist_above"]
        sp = M.look_spacing(v, "above")
        assert abs(dens * sp - 1.0) < 0.05, f"{cam} at {v} m/s: {dens:.3f} looks/m, model {1 / sp:.3f}"
    assert M.n_looks_above(v, 35.0, "thermal") == round(E.FRAME_ASPECT * M.footprint_w(35.0, "thermal") / sp)


def _exact_w_above(vm, v, cam, h, b0=0.0):
    """exact above-canopy sweep width: fine offset grid over the step POD (independent of the tabulation)."""
    of = np.arange(0.0, 90.0, 0.01)
    return 2 * np.trapezoid([M._lateral_pd_above(vm, o, v, cam, h, b0) for o in of[of < M.footprint_w(h, cam) / 2 + 1]],
                            of[of < M.footprint_w(h, cam) / 2 + 1])


def _forest_cells(w, n=6, seed=0):
    rng = np.random.default_rng(seed)
    f = np.argwhere((w.site.cells["cover"] > 0.6) & (np.abs(np.indices((S.N, S.N)) - S.C0).max(0) < 120))
    return [tuple(f[k]) for k in rng.choice(len(f), n, replace=False)]


def test_planner_pod_tables_use_policy_speeds():
    """GreedyRate's v_under / v_above (tuned knobs) reach the planner's POD maps: per cell, W equals the model's sweep
    width at the commanded speed (under: capped by v_safe as World._move flies; above: blur and FPS-capped looks)."""
    w = U.world(("s",), seed=1, t_max=600, cond_kw=dict(U.CALM, thermal="good"))
    pl = G.GreedyRate(v_under=3.0, v_above=12.0)
    pl.reset(w)
    assert (pl.sm.v_under, pl.sm.v_above) == (3.0, 12.0)
    b0a, b0u = w.cond.b0("above"), w.cond.b0("under")
    for (r, c) in _forest_cells(w):
        h = w.agl_for("above", *S.Site.cell_xy(r, c))
        exact = _exact_w_above(float(w.vis_above[r, c]), 12.0, "thermal", h, b0a)
        got = float(pl.sm.Wc["thermal"]["above"][r, c])
        assert math.isclose(got, exact, rel_tol=0.02, abs_tol=0.02), f"above W at {r, c}: {got:.3f} vs {exact:.3f}"
        ext = float(w.n_t[r, c] * w.d_t[r, c] + D.KAPPA_UNDER)
        vu = float(M.flown_under(3.0, float(w.vsafe[1.0][r, c])))       # World._move flown speed
        of = np.arange(0.0, 45.0, 0.25)
        exact_u = 2 * np.trapezoid(M.lateral_pd_under_grid([ext], of, vu, "thermal", b0u)[0], of)
        got_u = float(pl.sm.Wc["thermal"]["under"][r, c])
        assert math.isclose(got_u, exact_u, rel_tol=0.02), f"under W at {r, c}: {got_u:.3f} vs {exact_u:.3f}"
    # the speeds matter (thermal above: ~9 / 7 / 5 m at 4 / 8 / 12 m/s at vis 0.3)
    ws = [float(M.above_w("thermal", 0.0, v, 35.0, 0.3)) for v in (4.0, 8.0, 12.0)]
    assert ws[0] > ws[1] * 1.1 > ws[2] * 1.2


def _exact_cell_credit_above(w, r, c, oc, v, cams, h):
    """log(1 - mean POD over the cell's lateral extent [oc - 12.5, oc + 12.5]) summed over cameras, fine grid."""
    o = np.abs(np.linspace(oc - S.RES / 2, oc + S.RES / 2, 2501))
    tot = 0.0
    for cam in cams:
        b0 = w.cond.b0("above") if cam == "thermal" else 0.0
        pin = M._lateral_pd_above(float(w.vis_above[r, c]), 0.0, v, cam, h, b0)
        pod = pin * float(np.mean(o <= M.footprint_w(h, cam) / 2))
        tot += math.log(max(1 - pod, 1e-6))
    return tot


@pytest.mark.parametrize("v", [4.0, 12.0])
def test_passlog_credit_uses_flown_speed(v):
    """an above-canopy pass is credited at the drone's commanded speed (plan.speed), not a fixed 8 m/s."""
    from types import SimpleNamespace
    w = U.world(("s",), seed=1, t_max=600, cond_kw=dict(U.CALM, thermal="good"))
    r0, c0 = S.C0 + 10, S.C0 + 10
    x0, y0 = S.Site.cell_xy(r0, c0)
    h = w.agl_for("above", x0, y0)
    for oc in (0.0, 5.0):
        d = SimpleNamespace(miss={}, plan=E.Plan([(x0 + 200.0, y0)], band="above", speed=v), spec=E.DroneSpec())
        w.passlog.credit(d, (x0 - 200.0, y0 + oc), (x0 + 200.0, y0 + oc), "above", ["thermal"])
        got = d.miss.get(int(r0 * S.N + c0), 0.0)
        exp = _exact_cell_credit_above(w, r0, c0, oc, v, ["thermal"], h)
        assert math.isclose(got, exp, rel_tol=0.03), f"credited {got:.4f} at {v} m/s vs model at {v} m/s {exp:.4f}"


def test_planner_above_sweep_width_equals_exact_integral():
    """above canopy the lateral POD is a step at the footprint half-width: the planner's sweep width is w x POD_in
    exactly (no 1 m offset-grid smoothing of the edge, which over-stated thermal W by 4.7 %)."""
    for cam in ("thermal", "rgb"):
        T = M.sweep_width_tables(cam=cam, hgt=35.0)
        for vm in (0.3, 0.6):
            exact = _exact_w_above(vm, 8.0, cam, 35.0)
            for tab in (float(np.interp(vm, T["viss"], T["Wa"])), float(M.above_w(cam, 0.0, 8.0, 35.0, vm))):
                assert abs(tab - exact) <= 0.005 * exact + 1e-3, f"{cam} vis {vm}: W {tab:.3f} vs exact {exact:.3f}"


# ======================================================================================================================
# 1c. thermal contrast offset b0 per band and condition
# ======================================================================================================================
def test_thermal_b0_per_band_planner_engine_passlog():
    """With different contrast classes under / above the canopy, engine looks use cond.b0(band) (+ the subject's own
    offset, 0 for a healthy subject), and the planner's sweep-width tables and the look-log tables use the same band's
    offset. After a class change (Conditions.version) the planner and the pass log re-read their tables."""
    w = U.world(("s",), seed=7, t_max=10 ** 6, subj_prm=U.SU.SubjectParams(behavior=False),
                cond_kw=dict(U.CALM, thermal="good"))
    b0map = {"under": 0.0, "above": -4.0}
    w.cond.b0 = lambda band: b0map["under" if band == "under" else "above"]
    w.cond.version += 1
    seen = []
    real = D.p_frame

    def pf(*a, **k):
        if sys._getframe(1).f_globals.get("__name__") == "optsearch.sim.engine" and a[3] == "thermal":
            seen.append((k.get("band"), k.get("b0_off")))
        return real(*a, **k)
    mp = pytest.MonkeyPatch()
    mp.setattr(D, "p_frame", pf)
    try:
        for band in ("under", "above"):
            sb = w.subject
            d = w.drones[0]
            d.band, d.agl = band, w.agl_for(band, sb.x - 20, sb.y)
            d.x, d.y = sb.x - 20.0, sb.y + 2.0
            w._track_look = lambda d_, cam, hit, p, n=1: False
            w.set_plan(0, E.Plan([(sb.x + 30.0, sb.y + 2.0)], band=band, speed=2.0, sense=True))
            for _ in range(15):
                w.step()
    finally:
        mp.undo()
    off = w.subject.thermal_offset()
    assert off == 0.0
    for band in ("under", "above"):
        vals = {b0 for bd, b0 in seen if bd == band}
        assert vals == {b0map[band] + off}, f"engine {band} thermal looks used b0 {vals}"
    sm = M.SenseModel(w)
    assert np.allclose(sm.T["thermal"]["Wu"], M.under_w_table("thermal", b0map["under"], sm.v_under))
    assert sm.T["thermal"]["b0_above"] == b0map["above"]
    assert np.allclose(sm.Wc["thermal"]["above"],
                       M.above_w("thermal", b0map["above"], sm.v_above, M.above_hgt(w), w.vis_above))
    w.passlog._refresh()
    assert w.passlog.b0["thermal"] == (b0map["under"], b0map["above"]) and w.passlog.b0["rgb"] == (0.0, 0.0)
    # class change -> planner POD tables and pass-log tables are re-read
    pl = G.GreedyRate()
    pl.reset(w)
    pa0 = pl.pod["above"].copy()
    b0map["above"] = 0.0
    w.cond.version += 1
    pl._sense(w)
    w.passlog._refresh()
    assert not np.allclose(pa0, pl.pod["above"]), "planner did not re-read POD tables after a contrast class change"
    assert w.passlog.b0["thermal"] == (0.0, 0.0)


def test_planner_and_passlog_use_same_above_canopy_height():
    """above-canopy flight height: engine (World.agl_for: canopy p90 + ABOVE_CLEAR of the drone's cell), planner POD
    maps and look log all use the same per-cell height (E2b_olympic: 32-53 m)."""
    w = U.world(("s",), seed=1, t_max=600, sid="E2b_olympic", cond_kw=dict(U.CALM, thermal="good"))
    cells = _forest_cells(w, n=8, seed=3)
    hs = [w.agl_for("above", *S.Site.cell_xy(r, c)) for r, c in cells]
    assert max(hs) - min(hs) > 5.0, f"precondition: little height spread {hs}"
    hm = M.above_hgt(w)
    assert np.allclose(hm, w.passlog.hgt_map)
    pl = G.GreedyRate()
    pl.reset(w)
    b0a = w.cond.b0("above")
    for (r, c), h in zip(cells, hs):
        assert hm[r, c] == h
        exact = _exact_w_above(float(w.vis_above[r, c]), 8.0, "thermal", h, b0a)
        got = float(pl.sm.Wc["thermal"]["above"][r, c])
        assert math.isclose(got, exact, rel_tol=0.02, abs_tol=0.02), f"planner W at h {h:.1f}: {got:.3f} vs {exact:.3f}"
    # look log: a pass straight over a cell is credited at that cell's flight height
    from types import SimpleNamespace
    for (r, c), h in zip(cells, hs):
        x0, y0 = S.Site.cell_xy(r, c)
        d = SimpleNamespace(miss={}, plan=E.Plan([(x0 + 12.0, y0)], band="above", speed=8.0), spec=E.DroneSpec())
        w.passlog.credit(d, (x0 - 12.0, y0), (x0 + 12.0, y0), "above", ["thermal"])
        got = d.miss.get(int(r * S.N + c), 0.0)
        exp = _exact_cell_credit_above(w, r, c, 0.0, 8.0, ["thermal"], h)
        assert math.isclose(got, exp, rel_tol=0.03, abs_tol=1e-4), f"log at h {h:.1f}: {got:.4f} vs {exp:.4f}"
    # and the engine flies that height over the cell
    d = w.drones[0]
    r, c = cells[0]
    d.x, d.y = S.Site.cell_xy(r, c); d.x -= 30.0; d.band = "above"; d.agl = w.agl_for("above", d.x, d.y)
    w.set_plan(0, E.Plan([(d.x + 30.0, d.y)], band="above", speed=8.0, sense=False))
    for _ in range(4):
        w.step()
    assert S.Site.xy_cell(d.x, d.y) == (r, c) and d.agl == hs[0]


# ======================================================================================================================
# 1d. return energy (plan/common.return_energy) vs the engine's energy use for the same leg
# ======================================================================================================================
@pytest.mark.parametrize("band,wind,wdir", [("above", 0.0, 0.0), ("under", 0.0, 0.0), ("above", 9.0, 0.5),
                                            ("above", 9.0, 3.6), ("under", 9.0, 2.0)])
def test_return_energy_covers_engine_return(band, wind, wdir):
    """the RTB guard's energy (margin 1, minus its 30 s hover reserve) is >= what the engine spends flying the same
    return, and not more than 25 % above it in calm air."""
    w = U.world(("s",), seed=3, t_max=10 ** 6, cond_kw=dict(time_of_day="day", wind_ms=wind, temp_c=20.0))
    w.cond.wind_dir = wdir
    d = w.drones[0]
    d.x, d.y, d.band = 1300.0, 900.0, band
    d.agl = w.agl_for(band, d.x, d.y)
    d.energy = e0 = w.pack_j
    hover30 = float(F.power_w(w.cond.wind_band("above"), w.af)) * 30.0
    pred = C.return_energy(w, 0, margin=1.0) - hover30
    w.set_plan(0, E.Plan([(0.0, 0.0)], band="above", speed=8.0, sense=False, on_arrival="land", tag="rtb"))
    e_last = d.energy
    for _ in range(3000):
        e_last = d.energy
        w.step()
        if d.band == "ground":
            break
    assert d.band == "ground" and d.alive
    used = e0 - e_last
    assert used <= pred * 1.01, f"engine used {used / 3600:.2f} Wh > predicted {pred / 3600:.2f} Wh"
    if wind == 0.0:
        assert used >= pred / 1.25, f"prediction {pred / 3600:.2f} Wh far above engine use {used / 3600:.2f} Wh"


def test_rollout_in_model_return_energy_equals_executed_rule():
    """the rollout model's return guard is the executed rule's: an in-model searcher returns exactly when its energy is
    below GreedyRate.rtb_e (plan/common.return_energy: climb-out, full headwind, 3 drift sd, margin, 30 s reserve).
    Was 19.6 vs 24.0 Wh (18 % low) for an under-canopy searcher 1.4 km out in 6 m/s wind (fixed W16, 12-06)."""
    w = U.world(("s",), seed=3, t_max=10 ** 6, cond_kw=dict(time_of_day="day", wind_ms=6.0, temp_c=20.0))
    pl = RO.RolloutPlanner()
    pl.reset(w)
    d = w.drones[0]
    d.x, d.y, d.band, d.agl, d.drift_sd = 1200.0, 700.0, "under", E.UNDER_AGL, 5.0
    bx, by = d.believed
    executed = pl.rtb_e(w, 0)
    for f, want in ((0.99, True), (1.01, False)):
        a = pl._prep_agent(w, dict(x=bx, y=by, band="under", t=0.0, e=f * executed), d.drift_sd)
        assert abs(a["R"] - executed) <= 1e-6 * executed, \
            f"in-model return need {a['R'] / 3600:.2f} Wh vs executed rule {executed / 3600:.2f} Wh"
        assert pl._return_now(w, a) == want
    # block-centre table + drift offset = the executed rule at that position
    r, c = G.NB // 2 + 9, G.NB // 2 + 5
    d.x, d.y = float(pl.BX[r, c]) - d.err[0], float(pl.BY[r, c]) - d.err[1]
    e_tab = pl._ret_blk(w, r, c, "under")[0] + pl._prep_agent(w, dict(x=bx, y=by, band="under", t=0.0, e=0.0),
                                                              d.drift_sd)["dR"]
    assert abs(e_tab - pl.rtb_e(w, 0)) <= 1e-6 * e_tab


# ======================================================================================================================
# 1e. link prediction vs the engine's link model (mean over shadowing, fading and burst state)
# ======================================================================================================================
GEOMS = [("under", 250.0), ("under", 1200.0), ("above", 1200.0), ("above", 700.0)]


@pytest.fixture(scope="module")
def link_truth():
    """engine P(link up) searcher <-> base at fixed geometries: World._links() with fresh shadowing per draw."""
    w = U.world(("s",), seed=3, t_max=600)
    d = w.drones[0]
    out = []
    for band, dist in GEOMS:
        x, y = dist * 0.6, dist * 0.8
        d.x, d.y, d.band, d.transit_s, d.plan = x, y, band, 0.0, None
        d.agl = w.agl_for(band, x, y)
        up, n = 0, 1200
        for _ in range(n):
            w.shadow.clear(); w.fade_bad.clear()
            w._links()
            up += bool(w.adj[0, 1])
        pl = float(w.links.path_loss([[x, y]], d.agl, [[0.0, 0.0]], E.BASE_MAST)[0])
        out.append(dict(band=band, xy=(x, y), agl=d.agl, pl=pl, p=up / n, se=math.sqrt(max(up / n * (1 - up / n), 1e-3) / n)))
    return w, out


def test_comms_p_link_matches_engine_link_mean(link_truth):
    """comms baselines' p_link (3 dB margin + shadowing + 2 dB fade) matches the engine's link mean (burst ignored)."""
    w, rows = link_truth
    for r in rows:
        p = float(CB.p_link(r["pl"]))
        assert abs(p - r["p"]) < 4 * r["se"] + 0.03, f"{r['band']} {r['xy']}: comms p_link {p:.3f} vs engine {r['p']:.3f}"


def test_respond_p_link_matches_engine_link_mean(link_truth):
    """respond.p_link (Radio.p_up) equals the engine's link mean: 3 dB margin, shadowing, 2 dB per-update fade and the
    stationary burst share are all in Radio.p_up since W12 (12-06); was 0.78 vs 0.65 under canopy at 250 m."""
    w, rows = link_truth
    rs = RS.Responder(w)
    for r in rows:
        p = float(rs.p_link(r["xy"], r["agl"], 0)[0])
        assert abs(p - r["p"]) < 4 * r["se"] + 0.03, f"{r['band']} {r['xy']}: respond p_link {p:.3f} vs engine {r['p']:.3f}"


# ======================================================================================================================
# 2. rollout (plan/rollout.py): closed-form J equals Monte Carlo under the planning model; improvement over base
# ======================================================================================================================
@pytest.fixture(scope="module")
def ro_setup():
    w = U.world(("s", "s"), seed=11, t_max=3 * 3600, cond_kw=dict(U.CALM, thermal="good"))
    pl = RO.RolloutPlanner()
    pl.reset(w)
    mass = G.block_sum(Belief(w.prior).prior)
    top = np.argsort(-mass.ravel())[:40]
    m0 = np.zeros(mass.size)
    m0[top] = mass.ravel()[top]
    m0 = (m0 / m0.sum()).reshape(mass.shape)
    return w, pl, m0


def _trace(pl, w, agents, first, mass0):
    """visit sequence under the planning model, written from the module docstring (energy unconstrained): the base
    policy picks blocks on the miss-updated mass, with blocks another agent is still flying discounted to claim_disc of
    their pre-visit mass (GreedyRate's claim rule); per visit: block, POD, detection time (mid-search), delivery delay,
    hazard (under only)."""
    mass = mass0.copy()
    st = [dict(a, cur=None) for a in agents]
    used, vis = set(), []
    while True:
        k = min(range(len(st)), key=lambda q: st[q]["t"])
        a = st[k]
        if a["t"] >= pl.H:
            break
        fx = first.get(k) if k not in used else None
        used.add(k)
        view = mass.copy()
        for q in st:
            if q is not a and q["cur"] is not None and q["t"] > a["t"]:
                rc, p_q = q["cur"]
                view[rc] = mass[rc] / (1 - p_q) * pl.claim_disc
        band, (r, c) = pl._next_block(view, a["x"], a["y"], a["band"], fx)
        bx, by = pl.BX[r, c], pl.BY[r, c]
        v_tr = pl.va if band == "above" or a["band"] != "under" else pl.vu
        t_tr = math.hypot(bx - a["x"], by - a["y"]) / v_tr + (pl.switch_s if band != a["band"] else 0.0)
        t_s = float(pl.t_search[band][r, c])
        p = float(pl.pod[band][r, c])
        Dd = float((pl.LT.D_under if band == "under" else pl.LT.D_above)[r, c])
        vis.append(((r, c), band, p, a["t"] + t_tr + 0.5 * t_s, Dd, float(pl.haz_under[r, c]) if band == "under" else 0.0,
                    k))
        mass[r, c] *= 1 - p
        a["t"] += t_tr + t_s
        a["x"], a["y"], a["band"], a["cur"] = bx, by, band, ((r, c), p)
    return vis


def _mc_cost(pl, w, vis, mass0, n=200_000, seed=0, miss=None):
    """Monte Carlo of the objective under the planning model: subject block ~ mass0, one Bernoulli(POD) per visit of
    that block by a drone still flying, review fails with prob 1 - recall (+900 s), each under-canopy visit flown while
    still searching loses its drone with prob = hazard (a lost drone detects nothing afterwards and is not lost again;
    W16 12-06: was 'a lost drone keeps searching'), cost `miss` (default H + V_REM) if not found."""
    rng = np.random.default_rng(seed)
    nb = mass0.shape[0]
    blk = rng.choice(mass0.size, size=n, p=mass0.ravel())
    found = np.zeros(n, bool)
    cost = np.zeros(n)
    lost = np.zeros(n)
    alive = {}
    rev = w.review
    for (r, c), band, p, t_det, Dd, haz, k in vis:
        al = alive.setdefault(k, np.ones(n, bool))
        here = (blk == r * nb + c) & ~found & al
        hit = here & (rng.random(n) < p)
        fail = rng.random(n) < (1 - rev.recall_h)
        cost[hit] = t_det + Dd + rev.t_review_s + 900.0 * fail[hit]
        found |= hit
        gone = al & ~found & (rng.random(n) < haz)
        lost += gone
        al &= ~gone
    cost[~found] = pl.H + RO.V_REM if miss is None else miss
    tot = cost + pl.c_loss * lost
    return float(tot.mean()), float(tot.std() / math.sqrt(n))


@pytest.mark.parametrize("censor", [False, True])
@pytest.mark.parametrize("first_kind", ["base", "fixed_under", "fixed_above"])
def test_rollout_closed_form_J_equals_monte_carlo(ro_setup, first_kind, censor):
    """SYSTEM §5: until the find, the base policy's sequence is deterministic, so J (RolloutPlanner._simulate) is the
    exact expectation of the objective under the planning model. Checked against a Monte Carlo over subject position,
    detection per visit, review outcome and loss, for the base sequence and two forced first actions. censor=True: the
    engine's objective (time censored at t_max + v_miss per unit unfound at t_max) with the hazard-extrapolated
    cost-to-go (W16): unfound mass at the horizon H costs H + (1 - q) / lam + q v_miss, q = exp(-lam R),
    lam = -ln(P(miss by H) / total mass) / H, R = t_max - t - H. censor=False: legacy H + V_REM."""
    w, pl, m0 = ro_setup
    pl.censor = censor
    agents = [dict(x=0.0, y=0.0, band="ground", t=0.0, e=1e15), dict(x=300.0, y=-200.0, band="above", t=40.0, e=1e15)]
    first = {}
    if first_kind != "base":
        band = "under" if first_kind == "fixed_under" else "above"
        k = np.unravel_index(int(np.argsort(-m0.ravel())[3]), m0.shape)
        first = {0: (band, (int(k[0]), int(k[1])))}
    rec = []
    real_nb = pl._next_block

    def nb_spy(mass, x, y, band_now, fixed=None, pr=None):
        out = real_nb(mass, x, y, band_now, fixed, pr)
        rec.append((out[0], tuple(int(z) for z in out[1])))
        return out
    pl._next_block = nb_spy
    try:
        J = pl._simulate(w, agents, first, m0)
    finally:
        del pl._next_block
        pl.censor = False
    vis = _trace(pl, w, agents, first, m0)
    assert [(b, rc) for rc, b, *_ in vis] == rec, "test's planning-model trace diverged from _simulate's sequence"
    assert len(vis) >= 6
    sv, al = {}, {}                                          # P(not detected | in block), visits by surviving drones
    for rc, b, p, t_det, Dd, haz, k in vis:
        a_k = al.get(k, 1.0)
        sv[rc] = sv.get(rc, 1.0) * (1 - p * a_k)
        al[k] = a_k * (1 - haz)
    p_found = sum(m0[rc] * (1 - q) for rc, q in sv.items())
    assert p_found > 0.2, "test scenario too weak (little mass found within the horizon)"
    miss = None
    if censor:
        lam = -math.log((1 - p_found) / m0.sum()) / pl.H
        R = w.t_max - w.t - pl.H
        q = math.exp(-lam * R)
        miss = pl.H + (1 - q) / lam + q * w.v_miss_s          # censored time + v_miss per unit unfound at t_max
    Jmc, se = _mc_cost(pl, w, vis, m0, miss=miss)
    assert abs(J - Jmc) < 4 * se + 1e-6 * abs(J), f"closed-form J {J:.1f} vs MC {Jmc:.1f} +- {se:.1f}"


def test_rollout_closed_form_J_with_drone_losses_equals_monte_carlo(ro_setup):
    """with a large under-canopy hazard (0.15 per block visit) J still equals the Monte Carlo in which a lost drone
    stops detecting (W16 12-06: the model had a lost drone keep searching, overstating what a risky plan finds)."""
    w, pl, m0 = ro_setup
    save, bands = pl.haz_under, pl.bands
    pl.haz_under = np.full_like(save, 0.15)
    pl.bands = ("under",)
    pl.censor = False
    agents = [dict(x=0.0, y=0.0, band="ground", t=0.0, e=1e15), dict(x=300.0, y=-200.0, band="under", t=40.0, e=1e15)]
    try:
        J = pl._simulate(w, agents, {}, m0)
        vis = _trace(pl, w, agents, {}, m0)
    finally:
        pl.haz_under, pl.bands = save, bands
    assert len(vis) >= 6 and all(b == "under" for _, b, *_ in vis)
    Jmc, se = _mc_cost(pl, w, vis, m0)
    assert abs(J - Jmc) < 4 * se + 1e-6 * abs(J), f"closed-form J {J:.1f} vs MC {Jmc:.1f} +- {se:.1f}"


def test_rollout_choice_never_worse_than_base_under_model():
    """In every rollout decision of a short 2-searcher mission: the base policy's own first action is among the
    candidates scored, and the action issued has J <= J(base action) under the model (rollout improvement property)."""
    w = U.world(("s", "s", "r"), seed=12, t_max=1200)
    pl = RO.RolloutPlanner()
    calls, decisions = [], []
    real_sim = pl._simulate
    real_search = pl._search

    def sim_spy(w_, agents, first, mass0):
        J = real_sim(w_, agents, first, mass0)
        calls.append((agents, dict(first), mass0, J))
        return J

    def search_spy(w_, i):
        calls.clear()
        real_search(w_, i)
        me = next(iter(calls[0][1]))
        a = calls[0][0][me]
        mass0 = calls[0][2]
        base = pl._next_block(mass0.copy(), a["x"], a["y"], a["band"])
        base = (base[0], tuple(int(z) for z in base[1]))
        Js = {(f[me][0], tuple(int(z) for z in f[me][1])): J for _, f, _, J in calls}
        tag = w_.drones[i].plan.tag                      # blk{r},{c}{u|a}
        if not tag.startswith("blk"):                    # plan refused (failsafe): nothing issued
            return
        r, c = map(int, tag[3:-1].split(","))
        chosen = ({"u": "under", "a": "above"}[tag[-1]], (r, c))
        decisions.append((base, chosen, Js))
    pl._simulate, pl._search = sim_spy, search_spy
    w.run(pl)
    assert len(decisions) >= 4
    for base, chosen, Js in decisions:
        assert base in Js, f"base action {base} not among the rollout candidates"
        assert chosen in Js
        assert Js[chosen] <= Js[base] + 1e-9, f"rollout chose J {Js[chosen]:.1f} > base J {Js[base]:.1f}"
        assert Js[chosen] == min(Js.values())


@pytest.mark.parametrize("knobs", [dict(), dict(claim_disc=0.35, t_exp=1.3, w_under=1.5, switch_s=90.0),
                                   dict(claim_disc=0.35, c_haz=1.0, lam=0.5)])
def test_rollout_in_model_base_equals_greedy_choice(knobs):
    """the base policy inside the rollout model is the executed base policy: teammates' claimed blocks keep claim_disc
    of their mass in both (was a hard-coded 0.3 in rollout vs GreedyRate's claim_disc 0.1; fixed W16, 12-06), checked
    at the default knobs and at a non-default set (claimed block A then wins)."""
    w = U.world(("s", "s"), seed=13, t_max=600, cond_kw=dict(U.CALM, thermal="good"))
    gr, ro = G.GreedyRate(**knobs), RO.RolloutPlanner(**knobs)
    gr.reset(w); ro.reset(w)
    # synthetic prior: block A (claimed by teammate 1) and block B at the same distance from the base, with B's
    # unclaimed rule score = 0.2 x A's (between GreedyRate's claim_disc 0.1 and rollout's 0.3)
    rA, cA, rB, cB = G.NB // 2 - 3, G.NB // 2, G.NB // 2 + 3, G.NB // 2
    dist = np.hypot(gr.BX, gr.BY)
    f = gr.block_score(np.ones((G.NB, G.NB)), dist, "under", w.drones[0].band)[0]
    pr = np.full((S.N, S.N), 1e-12)
    pr[rA * 4:(rA + 1) * 4, cA * 4:(cA + 1) * 4] = 1.0
    pr[rB * 4:(rB + 1) * 4, cB * 4:(cB + 1) * 4] = 0.2 * f[rA, cA] / f[rB, cB]
    for pl in (gr, ro):
        pl.belief = Belief(pr)
        pl.claim = {1: ("blk", (rA, cA))}
        pl.bands = ("under",)
    # same knowledge for both: drone 0 at the base; teammate 1 known and alive
    w.know[0].last_contact[1] = 0.0
    gr._search(w, 0)
    g_tag = w.drones[0].plan.tag
    ro._search(w, 0)
    r_tag = w.drones[0].plan.tag
    mass0 = ro._base_mass(w, 0, G.block_sum(ro.belief.posterior(w.know[0], w.t)[0]))
    base = ro._next_block(mass0, 0.0, 0.0, w.drones[0].band)
    b_tag = f"blk{base[1][0]},{base[1][1]}{base[0][0]}"
    rX, cX = (rB, cB) if gr.claim_disc < 0.2 else (rA, cA)
    if not g_tag.startswith(f"blk{rX},{cX}"):                # precondition: GreedyRate goes to B (A if claim_disc > 0.2)
        pytest.fail(f"precondition: GreedyRate chose {g_tag}")
    assert b_tag == g_tag, f"rollout's in-model base action {b_tag} != GreedyRate's {g_tag} (rollout issued {r_tag})"


# ======================================================================================================================
# 3. rollout decisions added by W16 (12-06): role allocation (relay <-> searcher), pack draw of relay agents, executor
# ======================================================================================================================
def test_rollout_role_switch_never_worse_than_keeping_roles_under_model():
    """role allocation as a rollout decision: every role decision scores the current assignment (the base action) and
    each single relay <-> searcher flip of a non-perch drone (mean J over paired perturbations); the assignment issued
    has J <= J(current), and a flip is issued only when it clears the significance rule (so it is the minimum)."""
    w = U.world(("s", "s", "s", "r"), seed=21, t_max=1500)
    pl = RO.RolloutPlanner(roles=True, role_every=300.0, horizon=1800.0, censor=True, above_transit=True)
    w.run(pl)
    assert len(pl.role_log) >= 3
    for e in pl.role_log:
        assert e["alt"], "no alternative role assignment scored"
        Jc = e["keep"] if e["chosen"] is None else e["alt"][e["chosen"]]
        assert Jc <= e["keep"] + 1e-9
        if e["chosen"] is not None:
            assert Jc < e["keep"] * (1 - RO.RolloutPlanner.ROLE_EPS)
            assert Jc == min([e["keep"], *e["alt"].values()])


def test_rollout_role_flip_is_sent_to_the_engine():
    """a role flip issued by rollout reaches the engine (World.set_role -> role_now, which store-and-forward reads), so
    a spec relay turned searcher stops collecting teammates' packets; no flip leaves role_now at the spec roles."""
    w = U.world(("s", "s", "s", "r"), seed=21, t_max=1500)
    pl = RO.RolloutPlanner(roles=True, role_every=300.0, horizon=1800.0, censor=True, above_transit=True)
    pl.reset(w)
    w.know[w.N].last_contact[:] = 0.0
    pl.role_J = lambda w_, roles, mass0=None, jit=0: 1000.0 + jit - (500.0 if roles[3] == "searcher" else 0.0)
    pl._roles(w)
    assert pl.role[3] == "searcher" and w.role_now[3] == "searcher"
    assert w.role_now[:3] == ["searcher"] * 3
    w2 = U.world(("s", "s", "s", "r"), seed=21, t_max=1500)
    pl2 = RO.RolloutPlanner(roles=True, role_every=300.0, horizon=1800.0, censor=True, above_transit=True)
    pl2.reset(w2)
    w2.know[w2.N].last_contact[:] = 0.0
    pl2.role_J = lambda w_, roles, mass0=None, jit=0: 1000.0 + jit
    pl2._roles(w2)
    assert w2.role_now == [sp.role for sp in w2.team]


# ---- heterogeneous fleets (SYSTEM §13 I3): rollout's per-class model = the executed rule per class ----------------
def _mixed_world(seed=3, **kw):
    specs = [E.DroneSpec(), E.DroneSpec(airframe="C"), E.DroneSpec(airframe="E", cams=("thermal",)),
             E.DroneSpec(role="relay", airframe="F", cams=())]
    return E.World(U.site(U.SITE_ID), specs, seed=seed, t_max=10 ** 6, **kw)


@pytest.mark.parametrize("j,band", [(1, "under"), (1, "above"), (2, "above")])
def test_rollout_per_class_return_energy_equals_executed_rule(j, band):
    """for a class-C multirotor and a class-E fixed wing, the rollout model's return need at the drone's position is
    the executed rule's GreedyRate.rtb_e (plan/common.return_energy per class), and its block table + drift offset too."""
    w = _mixed_world(cond_kw=dict(time_of_day="day", wind_ms=6.0, temp_c=20.0))
    pl = RO.RolloutPlanner(**RO.VARIANTS["ro_xcra"])
    pl.reset(w)
    pr = pl._prof(w, j)
    assert pr.key is not None and pr.af.name == w.af_of(j).name
    d = w.drones[j]
    r, c = G.NB // 2 + 9, G.NB // 2 + 5
    d.band, d.agl, d.drift_sd = band, w.agl_for(band, 0.0, 0.0), 5.0
    d.x, d.y = float(pl.BX[r, c]) - d.err[0], float(pl.BY[r, c]) - d.err[1]
    bx, by = d.believed
    executed = pl.rtb_e(w, j)
    a = pl._prep_agent(w, dict(x=bx, y=by, band=band, t=0.0, e=executed, pr=pr), d.drift_sd)
    assert a["R"] == pytest.approx(executed, rel=1e-6)
    assert pl._ret_blk(w, r, c, band, pr)[0] + a["dR"] == pytest.approx(executed, rel=1e-6)
    assert pl._ret_blk(w, r, c, band, pr)[0] != pytest.approx(pl._ret_blk(w, r, c, band)[0], rel=1e-3), \
        "class return need should differ from the default airframe's"


@pytest.mark.parametrize("knobs", [dict(), dict(c_haz=1.0, lam=0.5)])
def test_rollout_per_class_base_choice_equals_rule_view(knobs):
    """the in-model base block choice of a non-default drone is the rule's choice for that drone (GreedyRate.view:
    its speeds, bands, POD and search-time tables, c_haz / lam terms), on the exact top-K fast path and the full grid;
    a fixed wing never picks an under-canopy block."""
    w = _mixed_world()
    pl = RO.RolloutPlanner(**RO.VARIANTS["ro_xcra"], **knobs)
    pl.reset(w)
    rng = np.random.default_rng(1)
    mass0 = G.block_sum(Belief(w.prior).prior)
    for j in (1, 2):
        pr, v = pl._prof(w, j), pl.view(w, j)
        for k in range(30):
            m = mass0 * rng.uniform(0, 1, mass0.shape) ** int(rng.integers(1, 4))
            x, y = rng.uniform(-1500, 1500, 2)
            bn = v.bands[k % len(v.bands)]
            if k % 2:                                        # exact top-K fast path (inside a simulation) or full grid
                pl._fast_prep(mass0)
            a = pl._next_block(m, x, y, bn, None, pr)
            pl._fast = None
            dist = np.hypot(pl.BX - x, pl.BY - y)
            best, b = -1.0, None
            for band in v.bands:
                sc = pl.block_score(m, dist, band, bn, v=v)[0]
                q = np.unravel_index(int(np.argmax(sc)), sc.shape)
                if sc[q] > best:
                    best, b = sc[q], (band, q)
            assert (a[0], tuple(map(int, a[1]))) == (b[0], tuple(map(int, b[1])))
            if j == 2:
                assert a[0] == "above"


def test_rollout_per_class_packs_and_tether():
    """packs are airframe-specific in the model (a class-C swap draws a C pack and charges at C's rate); a tethered
    relay never leaves the base in the model and is never flipped to searcher."""
    w = _mixed_world()
    pl = RO.RolloutPlanner(**RO.VARIANTS["ro_xcra"])
    pl.reset(w)
    prC = pl._prof(w, 1)
    packs = {"A": [0.0], "C": [500.0]}
    slots = [0.0] * 4
    a = dict(t=100.0, tR=50.0, e=prC.pack_j * 0.3, R=prC.pack_j * 0.2, pr=prC)
    pl._rtb_swap(w, a, packs, slots, w.cond.logistics)
    assert packs["A"] == [0.0] and len(packs["C"]) == 1          # took the C pack (ready 500), put its own on charge
    assert a["t"] == pytest.approx(500.0 + w.cond.logistics.swap_s) and a["e"] == prC.pack_j
    e_land = prC.pack_j * 0.3 - prC.pack_j * 0.2 / pl.rtb_margin
    assert packs["C"][0] == pytest.approx(150.0 + (prC.pack_j - e_land) / w.charge_rate_of(1))
    prF = pl._prof(w, 3)
    assert prF.tether
    w.know[w.N].last_contact[:] = 0.0
    pl.role_J = lambda w_, roles, mass0=None, jit=0: 1000.0 + jit - (500.0 if roles[3] == "searcher" else 0.0)
    pl._roles(w)
    assert pl.role[3] == "relay" and w.role_now[3] == "relay"


def test_rollout_abort_energy_comes_back_with_the_pack_like_the_engine():
    """abort_e_back (W16 12-06 fix of the block objective): the energy an expected failsafe abort removes from a sortie
    is not burnt, it lands with the pack, so the model's charger time at the swap is the engine's World._swap_pack
    charge for the energy actually used. Without the flag the model charges it as consumed (the old phantom charge,
    ~qab x (e - R) / charge per under-canopy visit). With price_aborts off no energy is removed and J is bit for bit."""
    w = U.world(("s", "s", "s", "r"), seed=3, t_max=3 * 3600)
    fix = RO.RolloutPlanner(**RO.VARIANTS["ro_xcraqe"])
    old = RO.RolloutPlanner(**{**RO.VARIANTS["ro_xcraq"], "abort_e_back": False})
    assert fix.abort_e_back and not old.abort_e_back and RO.RolloutPlanner().abort_e_back   # default-on (lead 12-06)
    for pl in (fix, old):
        pl.reset(w)
    pr = fix._prof(w, 0)
    pj = w.pack_j
    e_ab = 0.25 * pj
    e_land = 0.3 * pj - 0.2 * pj / fix.rtb_margin + e_ab                 # the drone lands with the aborted energy
    for pl, e_chg in ((fix, e_land), (old, e_land - e_ab)):
        a = dict(t=100.0, tR=50.0, e=0.3 * pj, R=0.2 * pj, pr=pr)
        if pl.abort_e_back:
            a["e_ab"] = e_ab
        packs, slots = {pr.pool: [0.0]}, [0.0] * 4
        pl._rtb_swap(w, a, packs, slots, w.cond.logistics)
        assert "e_ab" not in a and a["e"] == pr.pack_j
        assert max(slots) == pytest.approx(150.0 + (pj - e_chg) / w.charge_rate_of(0))
    d = w.drones[0]                                                     # the engine's charge for that landing
    save = (w.t, d.energy, list(w.slot_free), {k: list(v) for k, v in w.pack_pools.items()})
    try:
        w.t, d.energy = 150.0, e_land
        w.slot_free[:] = [0.0] * len(w.slot_free)
        w._swap_pack(d)
        assert max(w.slot_free) == pytest.approx(150.0 + (pj - e_land) / w.charge_rate_of(0))
    finally:
        w.t, d.energy, w.slot_free[:] = save[0], save[1], save[2]
        for k, v in save[3].items():                                    # in place (packs_ready aliases a pool)
            w.pack_pools[k][:] = v
    # no abort pricing -> nothing removed -> the flag changes nothing
    a_on = RO.RolloutPlanner(**{**RO.VARIANTS["ro_xcraq"], "price_aborts": False, "abort_e_back": True})
    a_off = RO.RolloutPlanner(**{**RO.VARIANTS["ro_xcraq"], "price_aborts": False, "abort_e_back": False})
    for pl in (a_on, a_off):
        pl.reset(w)
    mass0 = G.block_sum(Belief(w.prior).prior)
    agents, me = a_off._agents(w, 0)
    cands = a_off._candidates(w, w.drones[0], mass0, agents[me])
    for cd in cands[:3]:
        assert a_on._simulate(w, [dict(x) for x in agents], {me: cd}, mass0) == \
            a_off._simulate(w, [dict(x) for x in agents], {me: cd}, mass0)


def test_rollout_default_fleet_uses_team_level_profile():
    """default-class drones with the rule's cameras share the default profile, a live view of the planner's own
    attributes (the default fleet is computed exactly as before I3)."""
    w = U.world(("s", "s", "r"), seed=3, t_max=600)
    pl = RO.RolloutPlanner(**RO.VARIANTS["ro_xcra"])
    pl.reset(w)
    for j in range(w.N):
        pr = pl._prof(w, j)
        assert pr.key is None and pr.v is pl and pr.P == pl.P_hover and pr.haz is pl.haz_under
        assert pr.pack_j == w.pack_j


def test_relay_agent_changes_J_only_through_the_pack_pool(ro_setup):
    """a relay-role agent in the planning model searches nothing: with delivery delays held fixed, adding one leaves J
    unchanged when packs are unlimited; when packs are scarce it swaps on the shared pack pool (it competes for charged
    packs; J may move either way then, since the greedy base policy is not monotone in resources)."""
    w, pl, m0 = ro_setup
    save = (list(w.packs_ready), list(w.slot_free))
    e = w.pack_j
    srch = [dict(x=0.0, y=0.0, band="ground", t=0.0, e=e), dict(x=300.0, y=-200.0, band="above", t=40.0, e=0.6 * e)]
    rel = dict(x=200.0, y=100.0, band="above", t=0.0, e=0.5 * e, relay=True, hx=200.0, hy=100.0)
    D = (pl.LT.D_under, pl.LT.D_above)
    try:
        w.packs_ready[:] = [0.0] * 200
        assert abs(pl._simulate(w, srch + [rel], {}, m0, D=D) - pl._simulate(w, srch, {}, m0, D=D)) < 1e-6
        w.packs_ready[:] = [0.0]
        w.slot_free[:] = [0.0]
        swaps = []
        real = pl._rtb_swap

        def spy(w_, a, packs, slots, lg):
            swaps.append((bool(a.get("relay")), len(packs)))
            return real(w_, a, packs, slots, lg)
        pl._rtb_swap = spy
        J1 = pl._simulate(w, srch + [rel], {}, m0, D=D)
        assert any(r for r, _ in swaps), "relay agent never swapped a pack within the horizon"
        assert np.isfinite(J1)
    finally:
        w.packs_ready[:], w.slot_free[:] = save
        pl.__dict__.pop("_rtb_swap", None)


def test_above_transit_executor_reaches_far_under_block_above_the_canopy():
    """above-canopy transfer executor (GreedyRate(above_transit=True) = RuleAbove; RolloutPlanner(above_transit=True)
    issues through it): a searcher on the ground sent to an under-canopy block 1 km away flies the leg above the
    canopy, then the block's search plan is issued in the under band (GreedyRate._xfer_arrived)."""
    w = U.world(("s",), seed=5, t_max=3000, cond_kw=U.CALM)
    pl = RO.RuleAbove()
    pl.reset(w)
    r, c = G.NB // 2 - 10, G.NB // 2
    x0, y0 = pl.BX[r, c] - 50, pl.BY[r, c] - 50
    wps = RO.C.boustrophedon(x0, y0, x0 + 100, y0 + 100, pl.su, vertical=bool((r + c) % 2))
    pl._go(w, 0, E.Plan(wps, band="under", speed=pl.vu, tag=f"blk{r},{c}u"), ("blk", (r, c)))
    d = w.drones[0]
    assert d.plan.band == "above" and d.plan.tag.startswith("xfer")
    for _ in range(600):
        w.step()
        if d.wp_i >= len(d.plan.wps) and d.transit_s <= 0:
            break
    assert d.band == "above" and d.alive
    assert pl._xfer_arrived(w, 0) and d.plan.band == "under" and d.plan.tag == f"blk{r},{c}u"
    assert w.stats["dist_under"] == 0.0
    ro = RO.RolloutPlanner(above_transit=True)               # rollout issues blocks through the same executor
    w2 = U.world(("s",), seed=5, t_max=3000, cond_kw=U.CALM)
    ro.reset(w2)
    ro._issue(w2, 0, "under", r, c)
    assert w2.drones[0].plan.band == "above" and w2.drones[0].plan.tag == f"xferblk{r},{c}u"


def test_rollout_fast_block_choice_equals_full_grid(ro_setup):
    """the fast path of RolloutPlanner._next_block (top-K blocks by score bound, exact fallback) returns the same block
    as the full-grid argmax of GreedyRate.block_score, for depleted masses, positions and bands."""
    w, pl, m0 = ro_setup
    rng = np.random.default_rng(3)
    mass0 = G.block_sum(Belief(w.prior).prior)
    try:
        for k in range(200):
            m = mass0 * rng.uniform(0, 1, mass0.shape) ** int(rng.integers(1, 6))
            x, y = rng.uniform(-1500, 1500, 2)
            bn = ("under", "above", "ground")[k % 3]
            pl._fast_prep(mass0)
            a = pl._next_block(m, x, y, bn)
            pl._fast = None
            b = pl._next_block(m, x, y, bn)
            assert (a[0], tuple(map(int, a[1]))) == (b[0], tuple(map(int, b[1])))
    finally:
        pl._fast = None


@pytest.mark.parametrize("knobs", [dict(c_haz=1.0), dict(lam=0.5), dict(c_haz=3.0, lam=1.0, t_exp=1.3, w_under=1.5),
                                   dict(above_transit=True), dict(above_transit=True, c_haz=1.0, lam=0.5, switch_s=90.0)])
def test_rollout_fast_block_choice_equals_rule_score_with_risk_overhead_knobs(knobs):
    """with the rule's c_haz (loss-risk price), lam (sortie-overhead share) and above_transit (under -> under legs over
    the canopy in block_time) knobs on, the rollout's in-model base block choice (fast path included) is still the
    argmax of GreedyRate.block_score with the same knobs, so a tuned rule's knobs carry into the simulated base policy
    (the fast path had scored mass x POD / t^t_exp without the penalty; W16 12-06)."""
    w = U.world(("s", "s"), seed=11, t_max=3 * 3600, cond_kw=dict(U.CALM, thermal="good"))
    gr, pl = G.GreedyRate(**knobs), RO.RolloutPlanner(**knobs)
    gr.reset(w); pl.reset(w)
    rng = np.random.default_rng(5)
    mass0 = G.block_sum(Belief(w.prior).prior)
    n_under = 0
    for k in range(150):
        m = mass0 * rng.uniform(0, 1, mass0.shape) ** int(rng.integers(1, 6))
        x, y = rng.uniform(-1500, 1500, 2)
        bn = ("under", "above", "ground")[k % 3]
        pl._fast_prep(mass0)
        a = pl._next_block(m, x, y, bn)
        pl._fast = None
        dist = np.hypot(gr.BX - x, gr.BY - y)
        best, b = -1.0, None
        for band in gr.bands:
            sc = gr.block_score(m, dist, band, bn)[0]
            j = np.unravel_index(int(np.argmax(sc)), sc.shape)
            if sc[j] > best:
                best, b = sc[j], (band, j)
        assert (a[0], tuple(map(int, a[1]))) == (b[0], tuple(map(int, b[1])))
        n_under += a[0] == "under"
    assert 0 < n_under < 150, "both bands should be chosen somewhere"


def test_rollout_queue_model_fluid_priority_semantics():
    """review-queue model (W16 12-06), synthetic queue: a true chip waits for the workload ranked above it, including
    higher-ranked chips that arrive after it; it is dropped past max_wait_s and unconfirmed if confirmed after t_max."""
    w = U.world(("s",), seed=4, t_max=3 * 3600, cond_kw=U.CALM)
    pl = RO.RolloutPlanner(queue=True, censor=False)
    pl.reset(w)
    rv = w.review
    G_ = len(RO.Q_EDGES) + 1
    W0 = np.full(G_, 1000.0); W0[-1] = 0.0                 # 40 chips' workload ranked above every bin but the top
    top = np.zeros(G_); top[-1] = 10.0                       # 10 chips in the top bin arrive at t = 200
    Q = [(100.0, np.zeros(G_), 1.0, np.array([5]), 90.0), (200.0, top, 0.0, np.array([5]), 190.0)]
    c = pl._queue_cost(w, Q, W0, miss=5e4)
    # W_5(100) = 900; at 200: 800 + 10 x 25 = 1050 -> zero at 1250; review done 1275
    assert c == pytest.approx(1250.0 + rv.t_review_s + (1 - rv.recall_h) * 900.0)
    W0d = np.full(G_, rv.max_wait_s); W0d[-1] = 0.0          # backlog above it never clears within the 2 h drop
    assert pl._queue_cost(w, Q, W0d, miss=5e4) == pytest.approx(5e4)
    pl.censor = True                                          # confirmed after t_max: censored time + v_miss
    w.t = w.t_max - 1000
    assert pl._queue_cost(w, Q, W0, miss=5e4) == pytest.approx(1000.0 + w.v_miss_s)


def test_rollout_queue_model_reduces_to_unloaded_reviewer(ro_setup):
    """with no backlog and no false alarms the queue model's J equals the unloaded-reviewer J; a backlog ranked above
    every true chip raises J (true finds are confirmed later)."""
    w, _, m0 = ro_setup
    pl0, pl = RO.RolloutPlanner(censor=False), RO.RolloutPlanner(queue=True, censor=False)
    pl0.reset(w); pl.reset(w)
    agents = [dict(x=0.0, y=0.0, band="ground", t=0.0, e=1e15), dict(x=300.0, y=-200.0, band="above", t=40.0, e=1e15)]
    J0 = pl0._simulate(w, agents, {}, m0)
    for cam in pl.q_fa:
        for band in pl.q_fa[cam]:
            pl.q_fa[cam][band] = np.zeros_like(pl.q_fa[cam][band]) + 1e-30
    G_ = len(RO.Q_EDGES) + 1
    pl._qb = ((w.t, w.N), np.zeros(G_))
    assert pl._simulate(w, agents, {}, m0) == pytest.approx(J0, rel=1e-9)
    pl._qb = ((w.t, w.N), np.full(G_, 1800.0))        # (no FAs: true chips score ~1, top bin; backlog above all)
    assert pl._simulate(w, agents, {}, m0) > J0 + 100.0


@pytest.mark.parametrize("cam,band", [("thermal", "above"), ("rgb", "under"), ("thermal", "under")])
def test_review_score_v2_is_rate_ratio_per_metre(cam, band):
    """respond.P_TRUE_MODEL 'v2' (W16 12-06): P(true | chip) = r_t lt / (r_t lt + r_f lf), with true chips per metre
    r_t = posterior density in the sd window x the camera's track-level sweep width at the estimate (SenseModel), false
    chips per metre r_f = the engine's confirmed FAs per look at the cover flown over / DELTA_VIEW, and the engine's
    confidence likelihoods. 'v1' stays the default (paper-world-v1)."""
    assert RS.P_TRUE_MODEL == "v1"
    w = U.world(("s", "s"), seed=3, t_max=600)
    g = G.GreedyRate(responder=True)
    g.reset(w)
    pkt = dict(est=(120.0, -60.0), sd=4.0, conf=0.55, cam=cam, band=band, pos=(110.0, -50.0))
    v1 = g.R.p_true(w.N, pkt)
    try:
        RS.P_TRUE_MODEL = "v2"
        got = g.R.p_true(w.N, pkt)
    finally:
        RS.P_TRUE_MODEL = "v1"
    b = g.R._post(w.N)
    r, c = S.Site.xy_cell(*pkt["est"])
    win = b[r - 1:r + 2, c - 1:c + 2]
    W = np.broadcast_to(np.asarray(M.SenseModel(w, cams=(cam,)).Wc[cam][band], float), (S.N, S.N))[r, c]
    pr, pc = S.Site.xy_cell(*pkt["pos"])
    r_t = float(win.sum()) / (9 * S.RES ** 2) * W
    r_f = D.fa_confirmed_per_look(cam, band, float(w.site.cells["cover"][pr, pc])) / E.DELTA_VIEW
    lt, lf = RS.conf_lik(pkt["conf"], True), RS.conf_lik(pkt["conf"], False)
    assert got == pytest.approx(r_t * lt / (r_t * lt + r_f * lf), rel=1e-9)
    assert g.R.p_true(w.N, pkt) == v1


def test_responder_confirm_cost_follows_drone_class():
    """respond.confirm_model (W16 12-06): a multirotor's confirm is the 12 m, 1 m/s under-canopy orbit (CONFIRM_S,
    CONFIRM_LOOKS; default fleets unchanged); a fixed wing's is the racetrack re-overflight the rule executes, priced by
    greedy.fw_confirm_model at the chip's sd; a tether never confirms (choose offers no confirm option)."""
    w = _mixed_world(cond_kw=dict(time_of_day="day", wind_ms=3.0, temp_c=20.0))
    g = G.GreedyRate(responder=True)
    g.reset(w)
    est = (150.0, -80.0)
    assert g.R.confirm_model(0, est) == (RS.CONFIRM_S, RS.CONFIRM_LOOKS)
    assert g.R.confirm_model(1, est) == (RS.CONFIRM_S, RS.CONFIRM_LOOKS)
    assert g.R.confirm_model(2, est, sd=5.0) == G.fw_confirm_model(w, 2, est, sd=5.0)
    assert g.R.confirm_model(2, est, sd=5.0)[1] > 0
    assert g.R.confirm_model(3, est) is None
    w.drones[3].held = []
    best, info = g.R.choose(3, dict(id=1, est=est, sd=3.0, conf=0.6, cam="thermal", band="above", pos=est), 3)
    assert not any(k.startswith("confirm") for k in info["opts"])


def _mem_world():
    w = U.world(("s", "s"), seed=3, t_max=600)
    g = G.GreedyRate(responder=True)
    g.reset(w)
    kn = w.know[w.N]
    for k, xy, cf in ((900, (105.0, 52.0), 0.75), (902, (98.0, 47.0), 0.4), (903, (400.0, 400.0), 0.4)):
        kn.dets[k] = dict(id=k, est=xy, sd=3.0, conf=cf, cam="thermal", band="above", pos=(xy[0], xy[1] - 10.0))
        kn.reviewed[k] = False
    pk = dict(id=901, est=(100.0, 50.0), sd=3.0, conf=0.6, cam="thermal", band="above", pos=(100.0, 40.0))
    return w, g, pk


@pytest.mark.parametrize("model", ["v1", "v2"])
@pytest.mark.parametrize("sp", [0.0, 0.5])
def test_reviewer_memory_prices_person_and_persistent_clutter_at_rejected_spots(model, sp, monkeypatch):
    """reviewer memory (respond.REV_MEMORY_M; off by default): for a chip within the radius of chips the operator
    rejected, hypotheses for the spot person / persistent object / transients with priors p0 (most person-like rejected
    chip, no memory), (1 - p0) s_p, (1 - p0)(1 - s_p); n rejections weigh (1 - recall_h)^n vs (1 - fa_h)^n and n
    co-located chips under transients eps^(n-1). The window mass becomes pi + (1 - pi) mass (v1; v2: density) and the FA
    rate per look gains P(object) x p_c / looks per pass. Memory off or chips beyond the radius: unchanged."""
    w, g, pk = _mem_world()
    w.clutter_share = sp
    monkeypatch.setattr(RS, "P_TRUE_MODEL", model)
    base = g.R.p_true(w.N, pk)
    kn = w.know[w.N]
    p0 = max(g.R.p_true(w.N, kn.dets[k]) for k in (900, 902))
    monkeypatch.setattr(RS, "REV_MEMORY_M", 15.0)
    got = g.R.p_true(w.N, pk)
    # independent recomputation
    rv = w.review
    cell = S.Site.xy_cell(100.0, 40.0)
    lam_f = D.fa_confirmed_per_look("thermal", "above", float(w.site.cells["cover"][cell]))
    hfov = math.radians(D.CAMS["thermal"]["hfov"])
    wf = 2 * (float(w.canopy_top[cell]) + E.ABOVE_CLEAR) * math.tan(hfov / 2)
    la = D.aspect("thermal", E.FRAME_ASPECT) * wf / 2
    n_view, a_view = 2 * la / E.DELTA_VIEW, wf * 2 * la
    q = (w._clutter_pc("thermal", n_view) if sp > 0 else E.CLUTTER_PC) / n_view
    rad = max(15.0, 2 * math.hypot(3.0, 3.0))
    f_bg = lam_f * min(math.pi * rad ** 2 / a_view, 1.0)
    eps = f_bg / (f_bg + q)
    hp = p0 * (1 - rv.recall_h) ** 2
    ho = (1 - p0) * sp * (1 - rv.fa_h) ** 2
    ht = (1 - p0) * (1 - sp) * (1 - rv.fa_h) ** 2 * eps
    pi, po = hp / (hp + ho + ht), ho / (hp + ho + ht)
    b = g.R._post(w.N)
    r, c = S.Site.xy_cell(*pk["est"])
    win = b[r - 1:r + 2, c - 1:c + 2]
    lt, lf = RS.conf_lik(pk["conf"], True), RS.conf_lik(pk["conf"], False)
    if model == "v1":
        mass = pi + (1 - pi) * float(win.sum())
        l_t = mass * float(D.p_track(RS.p_look_from_conf(pk["conf"])))
        l_f = lam_f + po * q
    else:
        W = np.broadcast_to(np.asarray(M.SenseModel(w, cams=("thermal",)).Wc["thermal"]["above"], float), (S.N, S.N))[r, c]
        rho = pi / (9 * S.RES ** 2) + (1 - pi) * float(win.sum()) / (9 * S.RES ** 2)
        l_t, l_f = rho * W, (lam_f + po * q) / E.DELTA_VIEW
    assert got == pytest.approx(l_t * lt / (l_t * lt + l_f * lf), rel=1e-6)
    if sp == 0.0:
        assert got > base                     # a rejected chip may have been the person: miss risk raises the spot
    pk_far = dict(pk, est=(-600.0, -600.0), pos=(-600.0, -610.0))
    monkeypatch.setattr(RS, "REV_MEMORY_M", None)
    far0 = g.R.p_true(w.N, pk_far)
    assert g.R.p_true(w.N, pk) == base
    monkeypatch.setattr(RS, "REV_MEMORY_M", 15.0)
    assert g.R.p_true(w.N, pk_far) == far0


def test_reviewer_memory_suppresses_spot_rejected_many_times_under_clutter(monkeypatch):
    """with persistent clutter, repeated rejections at one spot point to an object: the score of a new chip there falls
    below its no-memory score (the person hypothesis decays as 0.31^n vs 0.95^n)."""
    w, g, pk = _mem_world()
    w.clutter_share = 0.8
    kn = w.know[w.N]
    for k in range(910, 916):
        kn.dets[k] = dict(id=k, est=(100.0 + k % 3, 50.0), sd=3.0, conf=0.4, cam="thermal", band="above",
                          pos=(100.0, 40.0))
        kn.reviewed[k] = False
    base = g.R.p_true(w.N, pk)
    monkeypatch.setattr(RS, "REV_MEMORY_M", 15.0)
    assert g.R.p_true(w.N, pk) < base


def test_rollout_in_model_loss_rate_equals_engine_loss_rate():
    """the rollout's in-model loss probability for an under-canopy block visit = the engine's per-metre hazard-event
    rate at the flown speed (min(v_under, v_safe)) x the share of events that destroy the drone (E.P_CRASH; the rest
    are failsafe aborts) x the boustrophedon path length. Was the event rate alone (1 / P_CRASH too high; W16 12-06)."""
    w = U.world(("s",), seed=4, t_max=600, cond_kw=U.CALM)
    pl = RO.RolloutPlanner()
    pl.reset(w)
    vs = w.vsafe[1.0]
    per_m = F.hazard_per_m(np.minimum(pl.vu, vs), vs) * E.P_CRASH          # engine: loss iff event and rng < P_CRASH
    want = G.block_mean(per_m) * (100.0 * 100.0 / pl.su) * E.TORTUOSITY
    assert np.allclose(pl.haz_under, want, rtol=1e-5)


def test_rejected_leads_p_person_equals_memory_hypothesis():
    """respond.rejected_leads (entry point for the re-check of rejected leads): one cluster per rejected spot, its
    p_person = the reviewer-memory posterior of that spot (_spot_hyp), > 0 for a person-like rejected chip."""
    w, g, pk = _mem_world()
    w.clutter_share = 0.5
    L = g.R.rejected_leads(w.N, rad_m=15.0)
    assert sorted(l["n"] for l in L) == [1, 2]
    kn = w.know[w.N]
    two = next(l for l in L if l["n"] == 2)
    assert set(two["ids"]) == {900, 902} and two["est"] == kn.dets[900]["est"]
    cell = S.Site.xy_cell(*kn.dets[900]["pos"])
    lam_f = D.fa_confirmed_per_look("thermal", "above", float(w.site.cells["cover"][cell]))
    pi, po, _ = g.R._spot_hyp(w.N, [kn.dets[900], kn.dets[902]], lam_f, "thermal", "above", cell,
                              max(15.0, 2 * math.hypot(3.0, 3.0)))
    assert two["p_person"] == pytest.approx(pi) and two["p_object"] == pytest.approx(po) and 0 < pi < 1


def test_spot_posterior_from_cached_p0_equals_rejected_leads():
    """respond.spot_posterior(i, near, p0) (W15's incremental re-check): the same (p_person, p_object) as rejected_leads
    when given the seed chip's memory-off score as p0; rejected_radius is the clustering rule."""
    w, g, pk = _mem_world()
    w.clutter_share = 0.5
    kn = w.know[w.N]
    L = {l["n"]: l for l in g.R.rejected_leads(w.N, rad_m=15.0)}
    near = [kn.dets[k] for k in L[2]["ids"]]
    assert near[0]["id"] == 900
    p0 = g.R.p_true(w.N, kn.dets[900])
    assert g.R.spot_posterior(w.N, near, p0, rad_m=15.0) == pytest.approx((L[2]["p_person"], L[2]["p_object"]))
    assert L[2]["p0"] == pytest.approx(p0)
    assert RS.Responder.rejected_radius(kn.dets[902], kn.dets[900], 15.0) == pytest.approx(max(15.0, 2 * math.hypot(3.0, 3.0)))


def test_lead_value_prices_confirm_benefit_against_search_rate():
    """respond.lead_value (value rule for lead confirmation, off by default): benefit = P(true) x (1-recall)^n_known x
    (1 - (1-recall)^extra chips), cost = POS rate x (detour + confirm time); both in probability of finding."""
    assert RS.LEAD_VALUE is False
    w = U.world(("s", "s"), seed=3, t_max=600)
    g = G.GreedyRate(responder=True)
    g.reset(w)
    pk = dict(id=5, est=(120.0, -60.0), sd=4.0, conf=0.7, cam="rgb", band="under", pos=(110.0, -50.0))
    b, c = g.R.lead_value(0, pk, t_detour=200.0, pos_rate=1e-5, n_known=1)
    miss = 1 - w.review.recall_h
    extra = (1 - (1 - RS.p_look_from_conf(0.7)) ** RS.CONFIRM_LOOKS) * 1.5
    assert b == pytest.approx(g.R.p_true(0, pk) * miss * (1 - miss ** extra))
    assert c == pytest.approx(1e-5 * (200.0 + RS.CONFIRM_S))


def test_reviewer_memory_uses_difficulty_tied_recall(monkeypatch):
    """with world review.REV_RECALL_B > 0 the person hypothesis's rejection likelihood is prod (1 - recall_of_p(p_k)),
    p_k = the planner's per-look estimate from each chip's conf (p_look_from_conf); b = 0 is (1 - recall_h)^n."""
    import optsearch.world.review as RVm
    w, g, pk = _mem_world()
    near = [w.know[w.N].dets[k] for k in (900, 902)]
    assert g.R._miss_person(2, [o["conf"] for o in near]) == pytest.approx((1 - w.review.recall_h) ** 2)
    monkeypatch.setattr(RVm, "REV_RECALL_B", 1.0)
    want = np.prod([1 - RVm.recall_of_p(RS.p_look_from_conf(o["conf"]), recall_h=w.review.recall_h) for o in near])
    assert g.R._miss_person(2, [o["conf"] for o in near]) == pytest.approx(want)
    assert want != pytest.approx((1 - w.review.recall_h) ** 2)


# ======================================================================================================================
# W23 adversary findings on rollout / respond (W16 12-06): regression tests
# ======================================================================================================================
def _ro_roles_world(radio="halow"):
    specs = [E.DroneSpec(radio=radio) for _ in range(3)] + [E.DroneSpec(role="relay", radio=radio)]
    w = E.World(U.site(U.SITE_ID), specs, seed=5, t_max=3 * 3600)
    pl = RO.RolloutPlanner(**RO.VARIANTS["ro_xcraq"])
    pl.reset(w)
    for _ in range(30):                                   # take off and exchange telemetry for a few link ticks
        if w.t % 10 == 0:
            pl.decide(w)
        w.step()
    return w, pl


def test_rollout_never_reads_teammate_truth_state():
    """W23 F4a: a silent failure (truth alive = False, nothing heard yet) changes nothing the rollout computes: role J,
    relay delivery tables and the teammate agents come from TeamStatus and telemetry snapshots, never w.drones[j]
    live state. The status filter (gone) is what removes a teammate."""
    w, pl = _ro_roles_world()
    j = 3
    w.know[w.N].last_contact[:w.N] = w.t                  # everybody heard at this exchange
    pl._note_tele(w)
    roles = dict(pl.role)
    J0 = [pl.role_J(w, roles, jit=k) for k in range(2)]
    D0 = pl._D_now(w)
    ag0 = pl._teammate(w, w.know[0], 1, 0)
    dj, d1 = w.drones[j], w.drones[1]
    save = (dj.alive, d1.energy, d1.band)
    try:
        dj.alive = False                                  # silent failure of the relay
        d1.energy, d1.band = 1.0, "ground"                # and a teammate's live state changes after its telemetry
        assert [pl.role_J(w, roles, jit=k) for k in range(2)] == J0
        D1 = pl._D_now(w)
        assert all(np.array_equal(a, b) for a, b in zip(D0, D1))
        ag1 = pl._teammate(w, w.know[0], 1, 0)
        assert ag1["e"] == ag0["e"] and ag1["band"] == ag0["band"]
    finally:
        dj.alive, d1.energy, d1.band = save
    real = pl.gone
    try:
        pl.gone = lambda w_, i, k: k == j or real(w_, i, k)   # the status filter says the relay failed
        assert pl._D_now(w) == (pl.LT.D_under, pl.LT.D_above)
    finally:
        pl.__dict__.pop("gone", None)


def test_responder_links_skip_failed_and_reroled_relays():
    """W23 F4d: Responder.p_link / best_tx count a relay only while it holds the relay role (World.role_now) and the
    planner's status filter does not believe it failed."""
    w = U.world(("s", "r"), seed=3, t_max=600)
    w.know[0].last_contact[1] = 0.0
    w.know[0].last_pos[1] = (1100.0, 0.0)
    xy, agl = np.array([[1200.0, 0.0]]), E.UNDER_AGL           # under the canopy: no link to the base, one via the relay
    base = float(RS.Responder(w).rad.p_up(w.links.path_loss(xy, agl, [[0.0, 0.0]], E.BASE_MAST))[0])
    rs = RS.Responder(w)
    assert float(rs.p_link(xy, agl, 0)[0]) > base + 0.05
    assert [r[0] for r in rs.relays_known(0)] == [1]
    rs_dead = RS.Responder(w, status=lambda i, j: j == 1)
    assert float(rs_dead.p_link(xy, agl, 0)[0]) == pytest.approx(base) and rs_dead.relays_known(0) == []
    w.set_role(1, "searcher")
    assert float(rs.p_link(xy, agl, 0)[0]) == pytest.approx(base) and rs.relays_known(0) == []


def test_responder_prices_chip_transfer_and_releases_report_leg():
    """W23 F2: the transmit option waits out the transfer of the chip and the chips ahead of it (bytes x airtime per
    byte at the transmit point: 8 / E[goodput] under p_up's fade distribution), as lost search time; continue pays it
    as delay only. A transmit choice starts a report leg that ends once those chips are delivered (later chips do
    not extend it) or when it overruns 2 x predicted + 60 s (cannot drain): search resumes with the evidence held."""
    from optsearch.world import radio as R
    for radio in ("halow", "lora"):
        w = E.World(U.site(U.SITE_ID), [E.DroneSpec(radio=radio), E.DroneSpec(radio=radio)], seed=3, t_max=600)
        rs = RS.Responder(w)
        assert rs.rad_of(0) is R.RADIOS[radio]
        assert RO.LinkTables(w).radio == radio
        pl = float(w.links.path_loss(np.array([[300.0, 0.0]]), 40.0, [[0.0, 0.0]], E.BASE_MAST)[0])
        g = float(RS.exp_goodput(R.RADIOS[radio], pl))
        assert rs.t_transfer(0, (300.0, 0.0), 40.0, 8000.0) == pytest.approx(8 * 8000.0 / g)
        if radio == "lora":
            assert 10.0 < rs.t_transfer(0, (300.0, 0.0), 40.0, 8000.0) < 60.0      # SF7 ~16 s for an 8 KB chip
        else:
            assert rs.t_transfer(0, (300.0, 0.0), 40.0, 8000.0) < 1.0
    # w is the LoRa world: a held queue of FA chips ahead of the new one
    d = w.drones[0]
    held = [dict(id=50 + k, t=0.0, src=0, est=(200.0 + k, 0.0), sd=3.0, conf=0.3, true=False, bytes=E.B_DET,
                 sent=0.0, cam="thermal", band="under", pos=(200.0, 0.0)) for k in range(4)]
    pkt = dict(held[0], id=60, conf=0.9, est=(250.0, 0.0))
    d.held[:] = held + [pkt]
    w.know[0].dets.update({p["id"]: p for p in d.held})
    choice, info = rs.choose(0, pkt, 2)
    nb = rs.bytes_ahead(0, pkt)
    assert nb == pytest.approx(5 * E.B_DET)
    xy = info["xy_tx"]
    r_, c_ = S.Site.xy_cell(*xy)
    assert info["x_tx"] == pytest.approx(rs.t_transfer(0, xy, float(w.canopy_top[r_, c_]) + E.ABOVE_CLEAR, nb))
    pt, rev = info["p_true"], w.review
    fail = (1 - rev.recall_h)
    want = pt * (info["t_tx"] + info["x_tx"] + rev.t_review_s + fail * RS.V_FAIL) + \
        (1 - pt) * (info["t_tx"] + info["x_tx"]) / 2
    assert info["opts"]["transmit"] == pytest.approx(want)
    # report leg
    rs.report_start(0, pkt, t_pred=30.0)
    late = dict(held[0], id=61)
    d.held.append(late)
    assert rs.report_active(0)
    d.held[:] = [late]                                    # pkt and the chips ahead of it delivered
    assert not rs.report_active(0)
    d.held[:] = held + [pkt]
    rs.report_start(0, pkt, t_pred=30.0)
    t0 = w.t
    w.t = t0 + 2 * 30.0 + 61.0                            # overrun: the link cannot drain the queue
    assert not rs.report_active(0) and len(d.held) == 5   # released with the evidence held
    w.t = t0


def test_link_table_caches_keyed_on_radio_model_and_foliage():
    """W23 F2: LinkTables / RelayTables caches are keyed on (site, radio, radio MODEL_VERSION, foliage parameters)."""
    from optsearch.world import radio as R
    wh = E.World(U.site(U.SITE_ID), [E.DroneSpec()], seed=3, t_max=600)
    wl = E.World(U.site(U.SITE_ID), [E.DroneSpec(radio="lora")], seed=3, t_max=600)
    kh, kl = RO.links_key(wh, "halow"), RO.links_key(wl, "lora")
    assert kh[0] == kl[0] and kh[1] != kl[1] and kh[2] == R.MODEL_VERSION and kh[3] == repr(wh.links.fol)
    assert RO.LinkTables(wh).radio == "halow" and RO.LinkTables(wl).radio == "lora"
    assert not np.array_equal(RO.LinkTables(wh).pu_under, RO.LinkTables(wl).pu_under)


def test_ro_roles_keeps_rule_blocks_without_computing_block_J():
    """ro_roles (the method: rollout over roles, the rule's block selection) issues the base block without evaluating
    the block candidates' J; the mission is identical to evaluating them and reverting (dev_margin = inf, logged)."""
    out = []
    for kw in ({}, {"log": True}):
        specs = [E.DroneSpec() for _ in range(3)] + [E.DroneSpec(role="relay")]
        w = E.World(U.site(U.SITE_ID), specs, seed=7, t_max=900, blank=True)
        pl = RO.RolloutPlanner(**{**RO.VARIANTS["ro_roles"], **kw})
        n_sim = [0]
        real = pl._simulate

        def spy(*a, **k):
            n_sim[0] += 1
            return real(*a, **k)
        pl._simulate = spy
        pl.reset(w)
        while not w.done:
            if w.t % 10 == 0:
                pl.decide(w)
            w.step()
        out.append((w.result()["obj_rb"], [(d.plan.tag if d.plan else None) for d in w.drones], n_sim[0], pl.dlog))
    assert out[0][0] == out[1][0] and out[0][1] == out[1][1]
    assert out[0][2] < out[1][2]                  # block J not computed (role J still is)


@pytest.mark.parametrize("base", ["connected", "returnrule"])
def test_role_over_wraps_comms_baseline_and_base_sees_flipped_roles(base):
    """RoleOver (rollout over roles around any GreedyRate-family base): the role rollout's flip reaches the base, which
    then runs the flipped drone with the new role (relay -> searcher here) through the team list; the base keeps its
    own review ordering and claims."""
    specs = [E.DroneSpec() for _ in range(3)] + [E.DroneSpec(role="relay")]
    w = E.World(U.site(U.SITE_ID), specs, seed=5, t_max=1200, blank=True)
    pol = RO.role_over(base, {})
    pol.reset(w)
    assert pol.ro.claim is pol.base.claim
    pol.ro.role_J = lambda w_, roles, mass0=None, jit=0: 1000.0 + jit - (500.0 if roles[3] == "searcher" else 0.0)
    seen = []
    real = pol.base.decide

    tags = []

    def spy(w_):
        seen.append(w_.team[3].role)
        out = real(w_)
        p = w_.drones[3].plan
        tags.append((w_.team[3].role, p.tag if p is not None else None))
        return out
    pol.base.decide = spy
    while not w.done:
        if w.t % 10 == 0:
            pol.decide(w)
        w.step()
    assert pol.ro.role[3] == "searcher" and w.role_now[3] == "searcher"
    assert seen[0] == "relay" and seen[-1] == "searcher" and w.team[3].role == "relay"   # spec untouched
    assert any(r == "searcher" and t is not None and t.startswith(("blk", "xferblk")) for r, t in tags)   # it searches
