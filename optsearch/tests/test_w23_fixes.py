"""Regression tests for the adversary's (W23) planner / baseline findings, 12-07:
F3  Lawnmower mowed a square around the base, not the IPP (and left a quarter of it unassigned for 3 searchers);
F4b GreedyRate.claim was one dict shared by all nodes: out-of-contact teammates' claims were known instantly;
F4c TeamStatus.e_contact was global across nodes (and never filled: it tested last_contact == t at a decision);
F2  comms baselines / TeamStatus / Responder predicted links with HaLow whatever radio the team flew."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from optsearch.plan import baselines as B, common as C, greedy as G
from optsearch.sim import engine as E
from optsearch.world import radio as R


@pytest.fixture(scope="module")
def site():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "results", "scripts"))
    import tune_rule as T
    return T._site("E1a_smokies")


def _team(radio="halow"):
    return [E.DroneSpec(radio=radio) for _ in range(3)] + [E.DroneSpec(role="relay", radio=radio)]


# ---- F3 --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8])
def test_sectors_cover_square_equal_area(n):
    half, cx, cy = 600.0, 1500.0, -200.0
    s = C.sectors(n, half, cx, cy)
    assert len(s) == n
    a = [(x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in s]
    assert sum(a) == pytest.approx((2 * half) ** 2)               # nothing unassigned (n = 3 left a quarter out)
    assert max(a) == pytest.approx(min(a))
    assert min(x0 for x0, _, _, _ in s) == pytest.approx(cx - half)
    assert max(y1 for _, _, _, y1 in s) == pytest.approx(cy + half)


def test_lawnmower_mows_around_ipp_with_transfer(site):
    w = E.World(site, _team(), seed=3, t_max=600, ipp_offset=(1500.0, 0.0))
    mow = B.Lawnmower("under")
    mow.reset(w)
    for path in mow.paths.values():
        xy = np.array(path)
        assert np.all(np.abs(xy[:, 0] - 1500.0) <= mow.half + 1e-6) and np.all(np.abs(xy[:, 1]) <= mow.half + 1e-6)
    mow.decide(w)                                                  # from the base: above-canopy transfer legs first
    tags = [w.drones[i].plan.tag for i, sp in enumerate(w.team) if sp.role == "searcher" and w.drones[i].plan]
    assert tags and all(t.startswith("xmow") for t in tags)
    assert all(w.drones[i].plan.band == "above" for i, sp in enumerate(w.team) if sp.role == "searcher")


def test_lawnmower_ipp_base_unchanged_square(site):
    """IPP at the base: the same 2 x 2 tiling as before for 4 searchers (old grid), centred on the origin."""
    assert C.sectors(4, 600.0) == [(-600.0, -600.0, 0.0, 0.0), (0.0, -600.0, 600.0, 0.0),
                                   (-600.0, 0.0, 0.0, 600.0), (0.0, 0.0, 600.0, 600.0)]


# ---- F4b -------------------------------------------------------------------------------------------------------------
def _fake_world(n=3):
    kn = [SimpleNamespace(last_contact=np.full(n, -1.0)) for _ in range(n + 1)]
    return SimpleNamespace(t=0, know=kn, N=n)


def test_claimbook_contact_gated():
    w = _fake_world()
    cb = G.ClaimBook(w)
    w.t = 100; cb.set(1, ("blk", (3, 4)), t_end=400)
    w.t = 200; cb.set(1, ("blk", (9, 9)), t_end=500)
    w.t = 300
    w.know[0].last_contact[1] = 150                                # node 0 last heard drone 1 at t = 150
    assert cb.seen_by(0) == {1: ("blk", (3, 4))}                   # the claim made before that contact only
    w.know[0].last_contact[1] = w.t - E.DT_LINK                    # in contact at the last exchange: current claim
    assert cb.seen_by(0) == {1: ("blk", (9, 9))}
    w.know[0].last_contact[1] = 150; w.t = 401                     # predicted end of the heard task passed
    assert cb.seen_by(0) == {}
    w.know[2].last_contact[1] = -1                                 # never heard from: nothing
    assert cb.seen_by(2) == {}
    assert cb.seen_by(1) == {}                                     # own claim is not a teammate's
    w.t = 410; cb.pop(1)
    w.know[0].last_contact[1] = w.t - E.DT_LINK
    assert cb.seen_by(0) == {}


def test_greedy_ignores_unheard_claim(site):
    """a block drone 1 claimed after node 0's last contact with it does not discount node 0's mass; the oracle dict
    still holds it (the old reads used it)."""
    w = E.World(site, _team(), seed=4, t_max=600)
    p = G.GreedyRate(responder=False)
    p.reset(w)
    w.t = 500
    w.know[0].last_contact[1] = 300
    p._claim_set(w, 1, ("blk", (20, 20)), None)
    assert dict(p.claim) == {1: ("blk", (20, 20))}
    assert 1 not in p.claims_seen(w, 0)
    w.know[0].last_contact[1] = w.t - E.DT_LINK
    assert p.claims_seen(w, 0) == {1: ("blk", (20, 20))}


def test_first_decision_sees_teammates_claims(site):
    """N1 (W23): at t = 0 (before the first link exchange, last_contact = -1) the searchers still see each other's
    claims (team together on the pad) and take different first blocks."""
    from optsearch.plan import comms_baselines as CB
    for mk in (lambda: G.GreedyRate(responder=True), lambda: CB.Connected(responder=True)):
        w = E.World(site, _team(), seed=800000, t_max=600)
        p = mk()
        p.reset(w)
        assert w.t == 0 and all(w.know[0].last_contact[j] < 0 for j in range(1, w.N))
        p.decide(w)
        blk = [c[1] for j, c in p.claim.items() if c[0] == "blk"]
        assert len(blk) >= 2 and len(set(blk)) == len(blk), blk
    w = _fake_world()
    cb = G.ClaimBook(w)
    cb.set(1, ("blk", (1, 1)))
    assert cb.seen_by(0) == {1: ("blk", (1, 1))}                   # t = 0 < DT_LINK, never heard: still seen
    w.t = E.DT_LINK
    assert cb.seen_by(0) == {}                                     # after the first exchange: contact-gated


def test_comms_baselines_keep_claimbook(site):
    from optsearch.plan import comms_baselines as CB
    w = E.World(site, _team(), seed=4, t_max=60)
    p = CB.Connected()
    p.reset(w)
    assert isinstance(p.claim, G.ClaimBook)


# ---- F4c -------------------------------------------------------------------------------------------------------------
def test_team_status_per_node_and_filled(site):
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "results", "scripts"))
    import tune_rule as T
    w = E.World(site, _team(), seed=5, t_max=900)
    p = T.make("rule", T.defaults(T.space("rule")))
    w.run(p)
    ec = p.TS.e_contact
    assert any(len(v) for v in ec.values())                       # filled (was always empty)
    for i, rec in ec.items():
        for j, (t0, e0) in rec.items():
            assert t0 <= w.know[i].last_contact[j] + 1e-9          # never fresher than node i's contact with j
            assert 0.0 <= e0 <= w.pack_j_of(j) + 1e-6
    # a node that has not heard from j since has no newer record than its own contact (per node, not global)
    w2 = SimpleNamespace(t=1000, N=2, know=[SimpleNamespace(last_contact=np.array([-1.0, 998.0])),
                                            SimpleNamespace(last_contact=np.array([400.0, -1.0]))],
                         drones=[SimpleNamespace(energy=1.0), SimpleNamespace(energy=2.0)])
    from optsearch.belief.team import TeamStatus
    ts = TeamStatus.__new__(TeamStatus); ts.w = w2; ts.e_contact = {}
    ts.note_contact(0)                                             # node 0 hears drone 1 now
    ts.note_contact(1)                                             # node 1 last heard drone 0 at 400: no record
    assert ts.e_contact[0] == {1: (998.0, 2.0)}
    assert ts.e_contact[1] == {}


# ---- F2 --------------------------------------------------------------------------------------------------------------
def test_team_radio_everywhere(site):
    from optsearch.plan import comms_baselines as CB
    w = E.World(site, _team("lora"), seed=6, t_max=60)
    assert C.team_radio(w) is R.LORA
    p = CB.Connected(responder=True)
    p.reset(w)
    pl = np.array([100.0, 120.0, 130.0, 140.0])
    assert np.allclose(p._p_link(pl), R.LORA.p_up(pl))
    assert not np.allclose(R.LORA.p_up(pl), R.HALOW.p_up(pl))
    assert p.TS.rad is R.LORA and p.R.rad is R.LORA
    g = G.GreedyRate(responder=True)
    g.reset(w)
    assert g.TS.rad is R.LORA and g.R.rad is R.LORA
    m = B.Lawnmower("under", review_score=True)
    m.reset(w)
    assert m.R.rad is R.LORA


# ---- above-only multirotor confirm (lead 12-07, W21: class C2 was sent under the canopy to confirm and clamped) ------
def test_above_only_class_confirms_above_without_clamps():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "results", "scripts"))
    import eval_final as EF
    from optsearch.world import detect as D
    cfg = EF.regime_cfg("c", {"c": dict(team="4C2", tmax=1200, base="alt")})
    prm, _ = EF.tuned_knobs("rule", False)
    D.set_threshold(prm["thr"])
    for pol in ("rule", "connected"):
        w, _, _ = EF.make_world(cfg, 760000, blank=True)
        p = EF.make_policy(pol, prm if pol == "rule" else EF.tuned_knobs(pol, False)[0])
        w.run(p)
        assert [e for e in w.events if e[1] == "clamp"] == [], pol
    w, _, _ = EF.make_world(cfg, 760000, blank=True)
    g = G.GreedyRate(responder=True); g.reset(w)
    pl = g._confirm_plan(w, 0, 100.0, 50.0, "confirm1")
    assert pl.band == "above" and pl.wps == G.mr_above_orbit(100.0, 50.0)
    pl2 = g._confirm_plan(w, 0, 100.0, 50.0, "confirm1", sd=20.0)          # a teammate's lead: the same orbit above
    assert pl2.band == "above"


def test_above_only_confirm_looks_planner_equals_engine(site):
    """planner looks (mr_above_confirm_model) vs executed looks with the subject in the footprint (World._look_above
    reaching _pass_p), Monte Carlo over the estimate error, wind 0 (as the fixed-wing test)."""
    from optsearch.eval import fleet as FL
    from optsearch.world import subject as SU
    sd, n_mc = 8.0, 20
    w = E.World(site, FL.make_team("1C2"), seed=4, t_max=10 ** 6, clutter_share=0.0,
                subj_prm=SU.SubjectParams(behavior=False),
                cond_kw=dict(time_of_day="day", wind_ms=0.0, temp_c=20.0, thermal="good"))
    est = (300.0, -200.0)
    count = {}

    def spy(self, d, cam, p_marg):
        count[cam] = count.get(cam, 0) + 1
        return 0.0
    mp = pytest.MonkeyPatch()
    mp.setattr(E.World, "_pass_p", spy)
    rng = np.random.default_rng(0)
    got = []
    try:
        for k in range(n_mc):
            w.subject.x, w.subject.y = est[0] + rng.normal(0, sd), est[1] + rng.normal(0, sd)
            orb = G.mr_above_orbit(*est)
            d = w.drones[0]
            d.x, d.y = orb[0]
            d.err[:] = 0; d.band = "above"; d.agl = w.agl_for("above", d.x, d.y); d.energy = 1e9
            d.transit_s = 0; d.turn_s = 0; d.held = []
            w.set_plan(0, E.Plan(orb, band="above", speed=G.MR_CONFIRM_V, tag="confirm1"))
            count.clear()
            for _ in range(400):
                if d.wp_i >= len(d.plan.wps):
                    break
                w.step()
            got.append(max(count.values(), default=0))              # the best camera's looks (the model's)
    finally:
        mp.undo()
    t_model, n_model = G.mr_above_confirm_model(w, 0, est, sd=sd)
    m, se = float(np.mean(got)), float(np.std(got, ddof=1)) / math.sqrt(n_mc)
    assert m > 0 and t_model > 0
    assert abs(m - n_model) < 3 * se + 0.05 * n_model, (m, se, n_model)
