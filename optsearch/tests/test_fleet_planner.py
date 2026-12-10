"""Planner side of heterogeneous fleets (SYSTEM.md §13 I3; W15 12-06): per-class views of the rule, class-aware return
energy / band transit, role choice, fixed-wing confirm orbit, tethered static relay. Default-fleet bit-for-bit runs are
in test_fleet_equivalence_baselines.py."""
import math

import numpy as np
import pytest

from optsearch.plan import common as C, greedy as G
from optsearch.sim import engine as E
from optsearch.world import flight as F

SITE = "E1a_smokies"


def _mixed(**kw):
    team = [E.DroneSpec(), E.DroneSpec(airframe="D"), E.DroneSpec(airframe="E", cams=("rgb",)),
            E.DroneSpec(role="relay", airframe="F"), E.DroneSpec(role="relay")]
    return E.World(SITE, team, seed=11, t_max=kw.pop("t_max", 10), **kw)


def test_default_view_is_the_policy_itself():
    w = E.World(SITE, [E.DroneSpec(), E.DroneSpec(), E.DroneSpec(role="relay")], seed=1, t_max=10)
    p = G.GreedyRate(); p.reset(w)
    assert p.view(w, 0) is p and p.view(w, 1) is p
    m = G.block_sum(w.prior); d = np.hypot(p.BX, p.BY)
    for b in p.bands:
        a, v = p.block_score(m, d, b, "ground"), p.block_score(m, d, b, "ground", p.view(w, 0))
        assert all(np.array_equal(x, y) for x, y in zip(a, v))


def test_class_views():
    w = _mixed()
    p = G.GreedyRate(c_haz=1.0, lam=1.0); p.reset(w)
    assert p.view(w, 0) is p
    vd, ve = p.view(w, 1), p.view(w, 2)
    assert vd is not p and vd is p.view(w, 1)                       # cached per class
    assert vd.bands == ("under", "above")
    fw = w.af_of(2).fw
    assert ve.bands == ("above",) and fw.v_min <= ve.va <= fw.v_max
    assert ve.sa >= 2 * fw.turn_radius(ve.va) - 1e-9                # lanes: a lane change is one 180 deg turn
    assert float(ve.t_search["above"][0, 0]) > (100.0 * 100.0 / ve.sa) / ve.va      # turn time charged
    assert np.isfinite(p.block_score(G.block_sum(w.prior), np.hypot(p.BX, p.BY), "above", "ground", ve)[0]).all()
    w.cond.version += 1
    p._sense(w)
    assert p._views == {}                                            # conditions changed: views rebuilt


def test_return_energy_and_transit_per_class():
    w = _mixed()
    for d in w.drones:
        d.x, d.y = 800.0, 0.0
        d.band, d.agl = "above", 40.0
    assert C.return_energy(w, 3) == 0.0                              # tether never returns
    fw = w.af_of(2).fw
    e_fw = C.return_energy(w, 2)
    assert e_fw > 0.5 * fw.e_vtol_j
    assert C.transit_cost(w, w.drones[3], "above")[1] == 0.0
    assert C.transit_cost(w, w.drones[2], "ground") == ((w.drones[2].agl - 0.5) / E.V_CLIMB + fw.t_transition_s,
                                                       0.5 * fw.e_vtol_j)
    for i in (0, 1):                                                 # multirotor: same rule as the engine at truth
        d = w.drones[i]
        d.band, d.agl = "under", E.UNDER_AGL
        assert C.transit_cost(w, d, "above") == pytest.approx(w.transit_cost(d, "above"))


def test_rule_respects_classes_without_clamps():
    w = _mixed(t_max=900, blank=True)
    p = G.GreedyRate(responder=True, above_transit=True); p.reset(w)
    while not w.done:
        if w.t % 10 == 0:
            p.decide(w)
        w.step()
    assert w.stats.get("clamps", 0) == 0                             # no under order to E, no move order to F
    assert math.hypot(w.drones[3].x, w.drones[3].y) < 1.0


def test_fixed_wing_confirm_is_a_racetrack_reoverflight():
    w = _mixed()
    p = G.GreedyRate(); p.reset(w)
    fw = w.af_of(2).fw
    R = fw.turn_radius(fw.v_min)
    pl = p._fw_reoverfly(w, 2, 100.0, 50.0, "confirm7")
    assert pl.band == "above" and pl.speed == fw.v_min and len(pl.wps) == 2 + 4 * (G.FW_PASSES - 1)
    a, b = np.asarray(pl.wps[0]), np.asarray(pl.wps[1])
    assert np.linalg.norm((a + b) / 2 - [100.0, 50.0]) < 1e-9 and np.linalg.norm(b - a) == pytest.approx(2 * R)
    t, n = G.fw_confirm_model(w, 2, (100.0, 50.0), sd=0.0)
    assert n > 0 and t > 0                                          # the chip passes through the nadir footprint


def test_fixed_wing_confirm_looks_planner_equals_engine():
    """planner looks (fw_confirm_model) vs executed looks with the subject inside the footprint (World._look_above
    reaching _pass_p), Monte Carlo over the estimate error, wind 0."""
    from optsearch.world import subject as SU
    sd, n_mc = 5.0, 30
    w = E.World(SITE, [E.DroneSpec(airframe="E", cams=("rgb",))], seed=4, t_max=10 ** 6, clutter_share=0.0,
                subj_prm=SU.SubjectParams(behavior=False),
                cond_kw=dict(time_of_day="day", wind_ms=0.0, temp_c=20.0, thermal="good"))
    est = (300.0, -200.0)
    count = [0]

    def spy(self, d, cam, p_marg):
        count[0] += 1
        return 0.0                                                  # no detection: every in-footprint look counts
    mp = pytest.MonkeyPatch()
    mp.setattr(E.World, "_pass_p", spy)
    rng = np.random.default_rng(0)
    got = []
    try:
        for k in range(n_mc):
            hd = rng.uniform(0, 2 * math.pi)
            w.subject.x, w.subject.y = est[0] + rng.normal(0, sd), est[1] + rng.normal(0, sd)
            d = w.drones[0]
            d.x, d.y = est[0] - 150 * math.cos(hd), est[1] - 150 * math.sin(hd)
            d.err[:] = 0; d.band = "above"; d.agl = w.agl_for("above", d.x, d.y); d.energy = 1e9
            d.transit_s = 0; d.turn_s = 0; d.held = []
            d.plan = E.Plan([(est[0] - 100 * math.cos(hd), est[1] - 100 * math.sin(hd))], band="above", speed=14.0)
            d.wp_i = 0
            w.set_plan(0, G.GreedyRate._fw_reoverfly(w, 0, est[0], est[1], "confirm1"))
            count[0] = 0
            for _ in range(600):
                if d.wp_i >= len(d.plan.wps) and d.turn_s <= 0:
                    break
                w.step()
            got.append(count[0])
    finally:
        mp.undo()
    _, n_model = G.fw_confirm_model(w, 0, est, sd=sd)
    m, se = float(np.mean(got)), float(np.std(got, ddof=1)) / math.sqrt(n_mc)
    assert m > 0
    assert abs(m - n_model) < 3 * se + 0.02 * n_model, (m, se, n_model)


def test_role_choice_gives_relay_duty_by_station_time():
    w = _mixed()
    p = G.GreedyRate(role_choice=True); p.reset(w)
    assert w.role_now[3] == "relay"                                  # tether: cannot search
    assert sum(r == "relay" for r in w.role_now) == 2                # the team's relay count is kept
    # the other relay is the drone with the most station time per unit search rate
    wind = w.cond.wind_band("above")
    def score(i):
        v = p.view(w, i)
        rate = max(float(np.mean(v.pod[b])) / float(np.mean(v.t_search[b])) for b in v.bands)
        return w.pack_j_of(i) / w.hover_w_of(i, wind) / rate
    other = [i for i in range(w.N) if i != 3 and w.role_now[i] == "relay"][0]
    assert score(other) == max(score(i) for i in (0, 1, 2, 4))
    w2 = _mixed()
    G.GreedyRate().reset(w2)
    assert w2.role_now == [sp.role for sp in w2.team]                # off by default


@pytest.mark.parametrize("pol", ["connected", "rendezvous", "returnrule"])
def test_comms_baselines_respect_classes_without_clamps(pol):
    from optsearch.plan import comms_baselines as CB
    w = _mixed(t_max=600, blank=True)
    p = {"connected": CB.Connected, "rendezvous": CB.Rendezvous, "returnrule": CB.ReturnRule}[pol](above_transit=True)
    w.run(p)
    assert w.stats.get("clamps", 0) == 0
    assert math.hypot(w.drones[3].x, w.drones[3].y) < 1.0


# ---- re-check rejected leads (belief.grid.RECHECK_REJECTED) -------------------------------------------------------------
def _rejected_world(conf=0.95):
    from optsearch.belief import grid as GB
    w = E.World(SITE, [E.DroneSpec(), E.DroneSpec()], seed=3, t_max=600, clutter_share=0.0)
    g = G.GreedyRate(responder=True)
    g.reset(w)
    b = w.prior / w.prior.sum()
    r, c = np.unravel_index(np.argmax(b), b.shape)
    from optsearch.world import site as S
    est = tuple(float(x) for x in S.Site.cell_xy(r, c))
    kn = w.know[0]
    pk = dict(id=900, t=0, src=1, est=est, sd=3.0, conf=conf, cam="thermal", band="under", pos=est, true=True)
    kn.dets[900] = pk
    kn.reviewed[900] = False
    return w, g, pk, GB


def test_rejected_chip_keeps_lead_mass_at_sp0():
    """a high-score rejected chip at s_p 0 keeps lead mass p0 (1 - recall) / (p0 (1 - recall) + (1 - p0)(1 - fa_h))
    (= p0 0.31 / (p0 0.31 + (1 - p0) 0.95) at recall 0.69, fa_h 0.05)."""
    w, g, pk, GB = _rejected_world()
    g.R._nomem = True
    try:
        p0 = g.R.p_true(0, pk)
    finally:
        g.R._nomem = False
    rv = w.review
    exp = p0 * (1 - rv.recall_h) / (p0 * (1 - rv.recall_h) + (1 - p0) * (1 - rv.fa_h))
    spots = g._rejected_spots(w, 0)
    assert len(spots) == 1 and spots[0]["ids"] == [900] and spots[0]["rejected"]
    assert spots[0]["p_person"] == pytest.approx(exp, rel=1e-9)
    assert g._recheck_p(w, 0, spots[0]) == pytest.approx(exp, rel=1e-9)    # no looks there since the chip
    if (rv.recall_h, rv.fa_h) == (0.69, 0.05):
        assert exp == pytest.approx(p0 * 0.31 / (p0 * 0.31 + (1 - p0) * 0.95))
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(GB, "RECHECK_REJECTED", False)
        assert g._lead_for(w, 0) is None                              # flag off: rejected chips are not leads
        mp.setattr(GB, "RECHECK_REJECTED", True)
        g.p_confirm_lead = min(g.p_confirm_lead, 0.5 * exp)
        g.lead_r = 1e6
        lead = g._lead_for(w, 0)
        assert lead is not None and lead["id"] == "rej900" and lead["src"] == -1
    finally:
        mp.undo()


def test_rejected_spot_mass_falls_with_later_misses():
    w, g, pk, GB = _rejected_world()
    sp = g._rejected_spots(w, 0)[0]
    p1 = g._recheck_p(w, 0, sp)
    kn = w.know[0]
    from optsearch.world import site as S
    r, c = S.Site.xy_cell(*sp["est"])
    real = type(kn).miss
    arr = np.array(real(kn), copy=True)
    arr[r, c] += math.log(0.2)                                        # a later pass: P(miss | person) 0.2 at the spot
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(type(kn), "miss", lambda self: arr)
        p2 = g._recheck_p(w, 0, sp)
    finally:
        mp.undo()
    assert p2 == pytest.approx(p1 * 0.2 / (p1 * 0.2 + 1 - p1), rel=1e-9)


def test_rejected_spots_incremental_equals_rejected_leads():
    """at first sight the incremental spots equal Responder.rejected_leads (same clusters, p0, P(person)); a later
    rejection reclusters without re-scoring the chips already known (p0 cached)."""
    w, g, pk, GB = _rejected_world()
    kn = w.know[0]
    ex, ey = pk["est"]
    for k, dx, cf in ((901, 6.0, 0.6), (902, 400.0, 0.7)):
        kn.dets[k] = dict(pk, id=k, est=(ex + dx, ey), conf=cf, pos=(ex + dx, ey), true=False)
        kn.reviewed[k] = False
    ref = g.R.rejected_leads(0)
    got = g._rejected_spots(w, 0)
    key = lambda s: s["ids"][0]
    assert len(got) == len(ref) == 2
    for a, b in zip(sorted(got, key=key), sorted(ref, key=key)):
        assert a["ids"] == b["ids"] and a["est"] == b["est"]
        assert a["p_person"] == pytest.approx(b["p_person"], rel=1e-12) and a["p0"] == pytest.approx(b["p0"], rel=1e-12)
    calls = [0]
    real = type(g.R).p_true
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(type(g.R), "p_true", lambda self, i, p: (calls.__setitem__(0, calls[0] + 1), real(self, i, p))[1])
        assert g._rejected_spots(w, 0) is got and calls[0] == 0          # nothing new: cached
        kn.dets[903] = dict(pk, id=903, est=(ex - 5.0, ey), conf=0.5, pos=(ex - 5.0, ey), true=False)
        kn.reviewed[903] = False
        sp = g._rejected_spots(w, 0)
        assert calls[0] == 1                                            # only the new chip is scored
        assert sorted(len(s["ids"]) for s in sp) == [1, 3]
    finally:
        mp.undo()


def test_lead_value_hook():
    """respond.LEAD_VALUE (W16): a teammate lead is confirmed iff R.lead_value's benefit > cost, with the rule's travel
    time to the lead and its best block rate; off = the P(true) threshold, untouched."""
    from optsearch.plan import respond as RS
    w = E.World(SITE, [E.DroneSpec(), E.DroneSpec()], seed=3, t_max=600, clutter_share=0.0)
    g = G.GreedyRate(responder=True)
    g.reset(w)
    kn = w.know[0]
    pk = dict(id=950, t=0, src=1, est=(120.0, -60.0), sd=4.0, conf=0.9, cam="thermal", band="under", pos=(120.0, -60.0),
              true=True)
    kn.dets[950] = pk
    d = w.drones[0]
    dist = math.hypot(pk["est"][0] - d.believed[0], pk["est"][1] - d.believed[1])
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(RS, "LEAD_VALUE", True)
        b, c = g.R.lead_value(0, pk, g._t_detour(w, 0, pk, dist), g._pos_rate(w, 0), n_known=1)
        got = g._lead_for(w, 0)
        assert (got is pk) == (b > c)
        assert g._pos_rate(w, 0) > 0 and g._t_detour(w, 0, pk, dist) > 0
        mp.setattr(g.R, "lead_value", lambda *a, **k: (1.0, 0.0))
        assert g._lead_for(w, 0) is pk
        mp.setattr(g.R, "lead_value", lambda *a, **k: (0.0, 1.0))
        assert g._lead_for(w, 0) is None
    finally:
        mp.undo()
