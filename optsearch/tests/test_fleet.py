"""Heterogeneous fleets (SYSTEM.md §13 I1/I2; W20 12-06): airframe classes, fixed wing, tether, sensor tiers.
Default-fleet bit-for-bit equivalence is in test_fleet_equivalence.py."""
import math
import os
import sys
from dataclasses import replace

import numpy as np
import pytest

from optsearch.sim import engine as E
from optsearch.world import detect as D, flight as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "scripts"))
SITE = "E1a_smokies"


def _rule():
    import tune_rule as T
    return T.make("rule", T.defaults(T.space("rule")))


def _run_tracked(team, seed=5, t_max=1800):
    """rule policy mission recording every drone's band, position and energy each step."""
    w = E.World(SITE, team, seed=seed, t_max=t_max, blank=True)
    pol = _rule()
    pol.reset(w)
    trace = []
    while not w.done:
        if w.t % 10 == 0:
            pol.decide(w)
        w.step()
        trace.append([(d.band, d.x, d.y, d.energy, d.agl, d.alive, d.transit_s, d.turn_s) for d in w.drones])
    return w, trace


_MIX = {}


def _mixed():
    """2 A searchers + E fixed wing (RGB) + F tether relay, rule policy (which orders E under the canopy and F out)."""
    if "w" not in _MIX:
        team = [E.DroneSpec(), E.DroneSpec(), E.DroneSpec(airframe="E", cams=("rgb",)),
                E.DroneSpec(role="relay", airframe="F")]
        _MIX["w"], _MIX["tr"] = _run_tracked(team)
    return _MIX["w"], _MIX["tr"]


# ---- endurance -------------------------------------------------------------------------------------------------------
_CHECK = {**F.CLASSES, "D0": F.D_NO_PAYLOAD}      # D0: M350 without payload, the only D datasheet anchor (55 min)
_DS = [(k, f) for k, a in _CHECK.items() for f in ("hover", "flight") if getattr(a, f + "_min_ds") is not None]


@pytest.mark.parametrize("name,kind", _DS)
def test_class_endurance_within_10pct_of_datasheet(name, kind):
    """model vs datasheet "to 0 %" figures at reserve 0 (FLEET §9): multirotor hover Wh x kappa / P_hover and max
    flight at the min-power speed; fixed wing flight time at cruise after the VTOL take-off + landing energy."""
    af = _CHECK[name]
    m = F.class_summary(af)[kind + "_full_min"]
    ds = getattr(af, kind + "_min_ds")
    assert abs(m - ds) / ds < 0.10, (name, kind, m, ds)


def test_endurance_checked_classes():
    """A / B are custom builds (model-only, SOURCES), DN is derived from D (+ nav kit), tethers are unlimited."""
    unchecked = sorted(k for k, a in F.CLASSES.items()
                       if a.hover_min_ds is None and a.flight_min_ds is None and a.tether is None)
    assert set(unchecked) <= {"A", "B", "D", "DN"}, unchecked
    assert ("D0", "flight") in _DS and ("C", "hover") in _DS and ("E", "flight") in _DS


def test_mission_endurance_convention():
    """engine pack = Wh x kappa x (1 - reserve) (FLEET §2/§3 mission rows): C 28.0, C2 33.6, D 29.1 (not 45-55),
    E 69 cruise / 82 loiter after the VTOL energy."""
    su = {k: F.class_summary(F.CLASSES[k]) for k in ("C", "C2", "D", "E")}
    assert su["C"]["hover_mission_min"] == pytest.approx(28.0, abs=0.2)
    assert su["C2"]["hover_mission_min"] == pytest.approx(33.6, abs=0.2)
    assert su["D"]["hover_mission_min"] == pytest.approx(29.1, abs=0.2)
    assert su["E"]["flight_mission_min"] == pytest.approx(69.0, abs=1.0)
    e = F.CLASSES["E"]
    assert (F.usable_j(e) - e.fw.e_vtol_j) / F.hover_w(e) / 60 == pytest.approx(82.0, abs=1.0)


def test_make_multirotor_reproduces_A():
    a = F.make_multirotor("A'", F.AF.mass_kg, 0.1778, 4, F.AF.battery_wh, F.AF.width_m, kappa=F.AF.kappa)
    assert abs(a.p0_w + a.pi_w - (F.AF.p0_w + F.AF.pi_w)) / 314.0 < 0.01 and abs(a.v0 - F.AF.v0) < 0.05


# ---- safe speed and hazard per class -------------------------------------------------------------------------------
def test_vsafe_decreases_with_width():
    widths = np.linspace(0.3, 2.0, 12)
    for n_t, d_t in ((0.02, 0.25), (0.10, 0.18), (0.22, 0.13)):
        vs = [float(F.v_safe(n_t, d_t, replace(F.AF, width_m=wd))) for wd in widths]
        assert all(a > b for a, b in zip(vs, vs[1:])), (n_t, vs)
        hz = [float(F.hazard_per_m(2.0, v)) for v in vs]
        assert all(a < b for a, b in zip(hz, hz[1:]))


def test_vsafe_cached_per_class():
    w = E.World(SITE, [E.DroneSpec(), E.DroneSpec(airframe="D"), E.DroneSpec(airframe="C")], seed=1, t_max=10)
    assert w.vsafe_of(0) is w.vsafe[1.0] and w.vsafe_of(0, 0.0) is w.vsafe[0.0]
    assert w.vsafe_of(1) is w.vsafe_of(1)
    m = np.asarray(w.n_t) > 0.05
    assert np.all(w.vsafe_of(1)[m] < w.vsafe_of(0)[m])          # D (1.17 m) slower than A (0.45 m) in real stands


# ---- default-class accessors -----------------------------------------------------------------------------------------
def test_default_accessors_are_the_world_values():
    w = E.World(SITE, [E.DroneSpec(), E.DroneSpec(role="relay")], seed=2, t_max=10)
    for i in range(w.N):
        assert w.af_of(i) is w.af and w.nav_of(i) is w.nav and w.pack_j_of(i) == w.pack_j
        assert w.cams_of(i) == ("rgb", "thermal") and w.bands_of(i) == ("under", "above")
        assert w.drones[i].energy == w.pack_j
    assert w.packs_ready is w.pack_pools["A"]


def test_bad_specs_raise():
    with pytest.raises(ValueError):
        E.World(SITE, [E.DroneSpec(airframe="Z")], seed=0, t_max=10)
    with pytest.raises(ValueError):
        E.World(SITE, [E.DroneSpec(airframe="F")], seed=0, t_max=10)               # tether cannot search
    with pytest.raises(ValueError):
        E.World(SITE, [E.DroneSpec(airframe="E", cams=("thermal_1280t",))], seed=0, t_max=10)   # not an E payload
    with pytest.raises(ValueError):
        E.World(SITE, [E.DroneSpec(cams=("thermal_1280t",))], seed=0, t_max=10)    # tiled 1280 saturates the Nano
    with pytest.raises(ValueError):
        E.World(SITE, [E.DroneSpec(airframe="D", cams=("thermal_1280t",))], seed=0, t_max=10)
    w = E.World(SITE, [E.DroneSpec(airframe="D", cams=("thermal_1280t",), compute="orin_agx_opt")], seed=0, t_max=10)
    assert w.nav_of(0).rho_det == pytest.approx(4 * F.COMPUTE["orin_agx_opt"]["rho_det"])
    with pytest.raises(ValueError):
        E.World(SITE, [E.DroneSpec(airframe="E", cams=("rgb",), role="relay", perch=True)], seed=0, t_max=10)


# ---- fixed wing --------------------------------------------------------------------------------------------------------
def test_fixed_wing_never_under_canopy():
    w, tr = _mixed()
    assert all(step[2][0] != "under" for step in tr)
    assert w.stats["dist_above"] > 0
    # the engine refuses an under-canopy order for E (planners may already respect bands_of; then no clamps above)
    w2 = E.World(SITE, [E.DroneSpec(airframe="E", cams=("rgb",))], seed=3, t_max=100)
    w2.set_plan(0, E.Plan([(100.0, 0.0)], band="under", speed=2.0))
    assert w2.drones[0].plan.band == "above" and w2.stats["clamps"] == 1
    assert any(e[1] == "clamp" and e[2] == 0 and e[3] == "band:under" for e in w2.events)


def test_fixed_wing_speed_and_no_hover():
    w, tr = _mixed()
    af = w.af_of(2)
    wind = max(math.hypot(*w.cond.wind_vec("above")), 0.0)
    moving = 0
    for a, b in zip(tr, tr[1:]):
        s = math.hypot(b[2][1] - a[2][1], b[2][2] - a[2][2])
        assert s <= af.fw.v_max + wind + 1e-6
        if b[2][0] == "above" and a[2][0] == "above" and s > 0:
            moving += 1
            assert a[2][3] - b[2][3] >= F.fw_power_w(af.fw.v_min, af) - 1e-6 or b[2][3] > a[2][3]   # never below loiter power
    assert moving > 100


def test_fixed_wing_vtol_and_turn_costs():
    w = E.World(SITE, [E.DroneSpec(airframe="E", cams=("rgb",))], seed=3, t_max=10)
    d = w.drones[0]
    t, e = w.transit_cost(d, "above")
    af = w.af_of(0)
    assert e == pytest.approx(0.5 * af.fw.e_vtol_j) and t > af.fw.t_transition_s
    assert af.fw.turn_radius(af.fw.v_cruise) == pytest.approx(51.0, abs=1.0)
    assert F.hover_w(af) == pytest.approx(128.0, abs=0.5) and float(F.power_w(17.0, af)) == pytest.approx(152.0, abs=0.5)
    assert af.fw.e_vtol_j == 77e3


# ---- tether -------------------------------------------------------------------------------------------------------------
def test_tether_never_moves_or_runs_out():
    w, tr = _mixed()
    for step in tr:
        band, x, y, en, agl, alive, *_ = step[3]
        assert x == 0.0 and y == 0.0 and alive and math.isinf(en)
        assert agl <= F.CLASSES["F"].tether.h_max_m + 1e-9
    assert any(step[3][0] == "above" for step in tr)                 # it did go up as a relay
    assert w.drones[3].alive and not w.drones[3].lost_cause


# ---- mixed team -----------------------------------------------------------------------------------------------------------
def test_mixed_2A_1C_end_to_end():
    team = [E.DroneSpec(), E.DroneSpec(), E.DroneSpec(airframe="C", cams=("rgb", "thermal_640"))]
    w, tr = _run_tracked(team, seed=8)
    r = w.result()
    assert {"pos_T", "obj_rb", "lost"} <= set(r) and r["pos_T"] >= 0
    assert w.pack_j_of(2) != w.pack_j_of(0)
    assert tr[0][2][3] != tr[0][0][3]                                # per-drone energies differ from the start
    assert set(w.pack_pools) == {"A", "C"}
    assert any(step[2][3] < w.pack_j_of(2) - 1e3 for step in tr)    # C flew on its own pack
    assert w.charge_rate_of(2) == pytest.approx(154.0 * 3600 / 3600.0) and w.charge_rate_of(0) == pytest.approx(
        w.cond.logistics.charge_w * w.cond.logistics.charge_eff)


# ---- sensor tiers ----------------------------------------------------------------------------------------------------------
def test_px_on_target_scales_with_focal_px():
    r = np.array([5.0, 20.0, 60.0])
    for tier in [c for c in D.CAMS if c.startswith("thermal_")]:
        c, c0 = D.CAMS[tier], D.CAMS["thermal"]
        f, f0 = (x["w_px"] / (2 * math.tan(math.radians(x["hfov"] / 2))) for x in (c, c0))
        np.testing.assert_allclose(D.px_on_target(r, tier) / D.px_on_target(r, "thermal"), f / f0, rtol=1e-12)
        assert D.mod_of(tier) == "thermal" and D.coef_for(tier, "above") == D.coef_for("thermal", "above")


def test_tier_tables_default_identical_and_resolution_helps():
    from optsearch.plan import model as M
    a, b = M.above_pod_table("thermal", 0.0, 8.0), M.above_pod_table("thermal_640", 0.0, 8.0)
    np.testing.assert_array_equal(a, b)                              # same geometry -> same table
    hi = M.above_pod_table("thermal_1280t", 0.0, 8.0)
    # at engine heights >= 30 m more pixels win; very low (10 m at 8 m/s) blur in px (x2 at 1280) costs more than the
    # extra px gain under the fitted coefficients (reported, not asserted)
    m = (M.H_GRID >= 30.0)[:, None] & (a > 1e-3)
    assert np.all(hi[m] >= a[m] - 1e-9) and hi.mean() > a.mean()
    assert M.under_w_table("thermal_1280t", 0.0, 2.0).mean() > M.under_w_table("thermal", 0.0, 2.0).mean()


def test_fa_tier_factor():
    """confirmed FA x fa_n ** 0.65: tiled 2 x 2 -> 4^0.65; lower-res (w_px / 640)^0.65; same-res tiers unscaled."""
    for band, cover in (("under", 1.0), ("above", 0.5)):
        base = D.fa_confirmed_per_look("thermal", band, cover)
        assert D.fa_confirmed_per_look("thermal_640", band, cover) == base
        assert D.fa_confirmed_per_look("thermal_1280r", band, cover) == base
        assert D.fa_confirmed_per_look("thermal_1280t", band, cover) == pytest.approx(base * 4 ** 0.65)
        assert D.fa_confirmed_per_look("thermal_320", band, cover) == pytest.approx(base * 0.5 ** 0.65)


def test_percolation_passability_by_width():
    """FLEET §5.2: D (1.17 m) blocked in the Karhunen difficult plot (2220/ha, QMD 0.13), A passes; dev-forest-like
    stands (330/ha, 0.30) pass for every class."""
    assert not F.passable(0.222, 0.13, F.CLASSES["D"]) and F.passable(0.222, 0.13, F.AF)
    assert all(F.passable(0.033, 0.30, F.CLASSES[k]) for k in ("A", "C", "D"))


# ---- planner-assigned roles (W16 request) -----------------------------------------------------------------------------
def test_set_role_moves_store_and_forward_and_clamps_illegal():
    def held_after(roles):
        w = E.World(SITE, [E.DroneSpec(), E.DroneSpec(role="relay"), E.DroneSpec(role="relay", airframe="F")],
                    seed=4, t_max=100, comm="none")
        for i, r in roles.items():
            w.set_role(i, r)
        for d in w.drones:                                   # both multirotors airborne, far from the base, linked
            d.band, d.x, d.y, d.agl = "above", 2000.0, 0.0, 40.0
        w.drones[2].band = "ground"
        w.adj[:] = False
        w.adj[0, 1] = w.adj[1, 0] = True
        w.drones[0].held.append(dict(id=0)); w.drones[1].held.append(dict(id=1))
        w._close_chunks()
        comp = w._components
        w._components = lambda: np.array([0, 0, 1, 2])          # 0-1 linked, F and base apart
        try:
            w._exchange()
        finally:
            w._components = comp
        return [len(d.held) for d in w.drones], w
    h, _ = held_after({})
    assert h[:2] == [0, 2]                                   # spec roles: the relay holds
    h, _ = held_after({0: "relay", 1: "searcher"})
    assert h[:2] == [2, 0]                                   # swapped roles: drone 0 holds
    _, w = held_after({2: "searcher"})
    assert w.role_now[2] == "relay" and w.stats["clamps"] == 1   # a tether cannot search


# ---- px-on-target sensitivity and transit-power multiplier (lead request, FLEET §11) ----------------------------------
def test_px_model_switch():
    px = np.array([5.0, 10.0, 30.0, 60.0])
    p0 = D.p_frame(px, 0.8, 0.5, "thermal", band="above")
    try:
        D.PX_MODEL = "sat"
        ps = D.p_frame(px, 0.8, 0.5, "thermal", band="above")
        assert ps[2] == ps[3] == ps[1] and ps[0] < ps[1]            # p(30 px) == p(60 px); slope below PX_SAT
        D.PX_MODEL = "flat"
        pf = D.p_frame(px, 0.8, 0.5, "thermal", band="above")
        assert np.ptp(pf) == pytest.approx(0.0, abs=1e-12)
        D.PX_MODEL = "fit"; D.PX_SLOPE_SCALE = 0.5
        ph = D.p_frame(px, 0.8, 0.5, "thermal", band="above")
        assert ph[0] > p0[0] and ph[3] < p0[3]
        np.testing.assert_array_equal(D.p_frame(px, 0.8, 0.5, "rgb", band="above"),
                                      D.p_frame(px, 0.8, 0.5, "rgb", band="above"))
    finally:
        D.PX_MODEL = "fit"; D.PX_SLOPE_SCALE = 1.0
    np.testing.assert_array_equal(D.p_frame(px, 0.8, 0.5, "thermal", band="above"), p0)
    # re-centring: every variant keeps p at the fit data's median px
    ref = D.PX_REF["thermal"]
    base = float(D.p_frame(ref, 0.8, 0.5, "thermal", band="above"))
    for mode, sc in (("flat", 1.0), ("sat", 1.0), ("fit", 0.3)):
        try:
            D.PX_MODEL, D.PX_SLOPE_SCALE = mode, sc
            assert float(D.p_frame(ref, 0.8, 0.5, "thermal", band="above")) == pytest.approx(base, rel=1e-12)
        finally:
            D.PX_MODEL = "fit"; D.PX_SLOPE_SCALE = 1.0


def test_px_model_reaches_planner_tables():
    from optsearch.plan import model as M
    a = M.above_pod_table("thermal", 0.0, 8.0)
    try:
        D.PX_MODEL = "flat"
        b = M.above_pod_table("thermal", 0.0, 8.0)
    finally:
        D.PX_MODEL = "fit"
    assert not np.array_equal(a, b)
    np.testing.assert_array_equal(M.above_pod_table("thermal", 0.0, 8.0), a)


def test_above_power_multiplier():
    w = E.World(SITE, [E.DroneSpec(airframe="C")], seed=1, t_max=10)
    a = w.af_of(0)
    assert w.power_w_of(0, 10.0, band="above") == F.power_w(10.0, a)
    import dataclasses
    w._cls[w._ckey(0)] = dataclasses.replace(w.cls_of(0), af=dataclasses.replace(a, p_above_mult=1.06))
    assert w.power_w_of(0, 10.0, band="above") == pytest.approx(1.06 * float(F.power_w(10.0, a)))
    assert w.power_w_of(0, 1.0, band="under") == pytest.approx(float(F.power_w(1.0, a)))


# ---- per-class wind limits, swap time, packs (FLEET §9) -----------------------------------------------------------------
def test_class_wind_limits_recall_and_hold():
    from optsearch.world import conditions as CO
    team = [E.DroneSpec(), E.DroneSpec(airframe="C"), E.DroneSpec(airframe="E", cams=("rgb",)),
            E.DroneSpec(airframe="E", cams=("rgb",))]
    w = E.World(SITE, team, seed=3, t_max=100)
    assert w._class_wind and w.wind_limits_of(0) == (CO.WIND_LIMIT, CO.WIND_LIMIT)
    assert w.wind_limits_of(1) == (12.8, 12.8) and w.wind_limits_of(2) == (9.0, 12.0)
    for d in w.drones[:3]:
        d.band, d.x, d.y, d.agl = "above", 500.0, 0.0, 40.0
        d.plan = E.Plan([(600.0, 0.0)], band="above")
    w.cond.precip_mm_h = 0.0
    w.cond.wind_ms = 11.0 / CO.WIND_ABOVE_FRAC                   # 11 m/s at flight altitude
    w._weather_by_class()
    assert w.drones[0].failsafe and not w.drones[1].failsafe and not w.drones[2].failsafe   # A recalled; C, E fly on
    assert w.drones[3].swap_until >= w.t + E.WEATHER_DT                                     # E on the ground: held
    assert w.stats["weather_recalls"] == 1 and w.stats["grounded_s"] == E.WEATHER_DT


def test_class_swap_time_and_single_pack():
    w = E.World(SITE, [E.DroneSpec(airframe="D"), E.DroneSpec(airframe="E", cams=("rgb",))], seed=3, t_max=100)
    assert len(w.pack_pools["D"]) == w.cond.logistics.packs_per_drone - 1 and w.pack_pools["E"] == []
    dD, dE = w.drones
    dD.energy = 0.5 * w.pack_j_of(0)
    assert w._swap_pack(dD) == pytest.approx(w.t + 45.0)                  # spare ready: hot swap 45 s
    dE.energy = 0.5 * w.pack_j_of(1)
    t_ready = 0.5 * w.pack_j_of(1) / w.charge_rate_of(1)
    assert w._swap_pack(dE) == pytest.approx(w.t + t_ready + 120.0)       # its only pack charges first


def test_class_prices_set():
    assert all(a.price_usd for a in F.CLASSES.values())
    assert F.AF.price_usd == 7500.0


# ---- evaluation-only actionable time (lead request) ---------------------------------------------------------------------
def test_act_metric_reduces_to_rb_with_instant_review_and_links():
    from optsearch.world import review as RV
    old = D.FA_SCALE
    try:
        D.FA_SCALE = 0.0                                        # no false chips: empty queue
        w = E.World(SITE, [E.DroneSpec(), E.DroneSpec(), E.DroneSpec()], seed=11, t_max=1800, blank=True,
                    comm="perfect", review=RV.Review(t_review_s=0.0, recall_h=1.0))
        r = w.run(_rule())
    finally:
        D.FA_SCALE = old
    assert r["pos_T"] > 0 and r["pos_act_T"] == pytest.approx(r["pos_T"], rel=1e-12)
    assert r["etd_act_rb"] == pytest.approx(r["etd_rb"], abs=1.0)      # links: chip bytes at 1 MB/s, < 0.1 s
    assert r["obj_act_rb"] == pytest.approx(r["obj_rb"], abs=1.0)
    w._act = [(t, 0.0, 0.0, False) for t, *_ in w._act]               # exact algebra with L = W0 = 0
    m = w._act_metrics()
    assert m["etd_act_rb"] == pytest.approx(w._etd_rb(), rel=1e-12) and m["pos_act_T"] == pytest.approx(r["pos_T"])


def test_act_metric_no_rng_and_queue_wait():
    w = E.World(SITE, [E.DroneSpec(), E.DroneSpec(role="relay")], seed=12, t_max=600, blank=True)
    st = w.rng.bit_generator.state
    w.review.queue = [(0.0, dict(true=False), 0.0)] * 10
    wait, dropped = w._act_wait(0.0)
    assert wait == pytest.approx(11 * w.review.t_review_s) and not dropped          # FIFO: behind all 10
    w.review.score = lambda pkt: 0.5
    w.review.queue = [(0.0, dict(true=False), 0.9)] * 4 + [(0.0, dict(true=False), 0.1)] * 4
    w._act_true_scores = [0.5] * 5                                                    # true chips score 0.5
    assert w._act_wait(0.0)[0] == pytest.approx(5 * w.review.t_review_s)            # only the 4 higher ones ahead
    w.review.queue = [(0.0, dict(true=False), 0.9)] * 400                             # 400 x 25 s > 2 h: dropped
    assert w._act_wait(0.0)[1]
    assert w.rng.bit_generator.state == st


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("OPTSEARCH_SLOW"), reason="slow: set OPTSEARCH_SLOW=1")
def test_act_metric_real_3p1_mission_tracks_review_queue():
    """real 3+1, 3 h, rule (seed 774016): the predicted first-review wait of every true chip at its delivery matches the
    realised review end (true chips rank near the front of the scored queue: ACT_TRUE_SCORES), and the actionable
    objective is no smaller than the reach-based one."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "scripts"))
    import tune_rule as T
    seed = 774016
    w = E.World(T.SITES[seed % 6], [E.DroneSpec()] * 3 + [E.DroneSpec(role="relay")], seed=seed, t_max=10800)
    pred, orig = [], w.review.submit

    def sub(t, pkt):
        if pkt["true"]:
            pred.append((float(t), w._act_wait(float(t))[0]))
        return orig(t, pkt)
    w.review.submit = sub
    r = w.run(T.make("rule", T.defaults(T.space("rule"))))
    done = sorted(e[0] for e in w.events if e[1] == "review" and e[3])
    assert pred and done
    t0, wait = pred[0]
    real = min(t for t in done if t >= t0) - t0
    assert abs(wait - real) < max(60.0, 0.5 * real), (wait, real)
    assert r["etd_act_rb"] >= r["etd_rb"] and r["obj_act_rb"] >= r["obj_rb"] and r["act_wait_mean_s"] > 0
