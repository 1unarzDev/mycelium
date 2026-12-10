"""Prior mismatch (W32, plan audit item 6): World(truth="flat" | "far") draws the subject from a true distribution that
differs from the team's ISRID / category prior, and scores the evaluation-only quantities (blank POS curve, etd,
obj_act, coverage bound, coverage metrics) against it. The planners keep w.prior; no planner or belief code may read
the truth (static grep of plan/ and belief/, plus a runtime trace of every prior_true read during a mission)."""
import os
import re
import sys

import numpy as np
import pytest

from optsearch.sim import engine as E
from optsearch.world import site as S

SITE = "E1a_smokies"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "..", "results", "scripts"))
TRUTH_NAMES = re.compile(r"prior_true|_prior_true|true_prior|TRUTH_FLAT_M|TRUTH_FAR_STRETCH|\.truth\b|_god_prior")


def _w(truth=None, seed=600201, ipp_offset=None, t_max=1800):
    kw = dict(ipp_offset=ipp_offset) if ipp_offset is not None else {}
    return E.World(SITE, [E.DroneSpec(), E.DroneSpec(), E.DroneSpec(), E.DroneSpec(role="relay")], seed=seed,
                   t_max=t_max, blank=True, truth=truth, **kw)


def test_no_planner_reads_the_truth():
    """static: no file under plan/ or belief/ names the true distribution (or the engine's POS-record copy of it)."""
    hits = []
    for sub in ("plan", "belief"):
        for dp, _, fs in os.walk(os.path.join(ROOT, sub)):
            for f in fs:
                if f.endswith(".py"):
                    for n, line in enumerate(open(os.path.join(dp, f)), 1):
                        if TRUTH_NAMES.search(line):
                            hits.append(f"{sub}/{f}:{n}: {line.strip()}")
    assert not hits, "planner / belief code reads the truth:\n" + "\n".join(hits)


def test_truth_none_is_the_team_prior():
    w0 = E.World(SITE, [E.DroneSpec()], seed=600200, t_max=600, blank=True)
    w1 = _w(None, seed=600200)
    assert w0.truth is None and w0.prior_true is w0.prior                      # same object, read live
    assert (w0.subject.x, w0.subject.y) == (w1.subject.x, w1.subject.y)
    w0.prior = w0.prior * 0 + 1.0                                               # a scenario replacing the team prior
    assert w0.prior_true is w0.prior


@pytest.mark.parametrize("kind", ["flat", "far"])
def test_truth_differs_and_planners_keep_the_prior(kind):
    w0, w1 = _w(None), _w(kind)
    assert np.array_equal(np.asarray(w0.prior), np.asarray(w1.prior))          # the team's prior is unchanged
    pt = np.asarray(w1.prior_true, float)
    assert pt.shape == (S.N, S.N) and abs(pt.sum() - 1.0) < 1e-9 and (pt >= 0).all()
    p = np.asarray(w1.prior, float); p = p / p.sum()
    assert np.abs(pt - p).sum() > 0.1                                          # a real mismatch (L1 distance)
    X, Y = S.Site.cell_xy(*np.indices((S.N, S.N)))
    r = np.hypot(X - w1.ipp[0], Y - w1.ipp[1])
    assert (pt * r).sum() > (p * r).sum()                                      # both variants push mass outwards
    assert repr(w0.cond) == repr(w1.cond) and w0.category == w1.category       # the rest of the world is the same draw


def test_flat_mixture_and_far_stretch_exact():
    w = _w(None)
    p = np.asarray(w.prior, float); p = p / p.sum()
    fl = E.true_prior(w.prior, "flat", w.ipp, m=0.5)
    sup = p > 0
    assert np.allclose(fl, 0.5 * p + 0.5 * sup / sup.sum())
    assert E.true_prior(w.prior, "far", w.ipp, stretch=1.0) == pytest.approx(p, abs=1e-12)   # identity stretch
    far = E.true_prior(w.prior, "far", w.ipp, stretch=2.0)
    i = S.C0 + 40                                                               # cell 1 km east of the IPP (ipp 0)
    assert far[S.C0, i] / far[S.C0, S.C0] == pytest.approx(p[S.C0, S.C0 + 20] / p[S.C0, S.C0], rel=1e-9)
    with pytest.raises(ValueError):
        _w("nope")


def test_far_stretch_is_about_the_ipp():
    w = _w("far", ipp_offset=(1500.0, 0.0))
    p = np.asarray(w.prior, float); p = p / p.sum()
    pt = np.asarray(w.prior_true)
    ic = S.C0 + 60                                                              # IPP column (1500 m / 25 m)
    assert pt[S.C0, ic + 30] / pt[S.C0, ic] == pytest.approx(p[S.C0, ic + 20] / p[S.C0, ic], rel=1e-6)


def test_runtime_no_planner_reads_prior_true(monkeypatch):
    """runtime: every read of World.prior_true during a mission (rule and mow_under) comes from the engine or the
    evaluation modules, never from plan/ or belief/."""
    import inspect
    import tune_rule as T
    callers = []
    prop = E.World.prior_true

    def traced(self):
        callers.append(inspect.stack()[1].filename)
        return prop.fget(self)
    monkeypatch.setattr(E.World, "prior_true", property(traced))
    for pol in ("rule", "mow_under"):
        w = _w("flat", t_max=900)
        w.run(T.make(pol, T.defaults(T.space(pol))))
        assert w.pos_curve
    bad = [f for f in callers if os.sep + "plan" + os.sep in f or os.sep + "belief" + os.sep in f]
    assert callers and not bad, bad


def test_pos_is_scored_against_the_truth():
    """same flown passes, POS record against prior_true: recomputing with the team prior gives a different number."""
    import tune_rule as T
    w = _w("flat", t_max=900)
    w.run(T.make("rule", T.defaults(T.space("rule"))))
    mis = np.exp(w._god.miss())
    pt = np.asarray(w.prior_true, float); pt = pt / pt.sum()
    p = np.asarray(w.prior, float); p = p / p.sum()
    assert w.pos_curve[-1][1] == pytest.approx(1.0 - (pt * mis).sum(), abs=1e-12)
    assert abs((1.0 - (p * mis).sum()) - w.pos_curve[-1][1]) > 1e-4
