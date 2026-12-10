"""Glimpse-start battery (results/scripts/glimpse_battery.py; W29): seed-block guards, fixed-response arms, analyser,
and (OPTSEARCH_SLOW=1) one dev episode whose deepcopy branch reproduces the uncopied run bit for bit."""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "results", "scripts"))
import eval_final as EF                                              # noqa: E402
import glimpse_battery as G                                          # noqa: E402


def test_glimpse_blocks_declared_and_disjoint():
    B = EF.SEED_BLOCKS
    assert B["glimpse_dev"]["kind"] == "dev" and B["glimpse_dev"]["lo"] == 680000
    assert B["glimpse_fresh"]["kind"] == "fresh" and (B["glimpse_fresh"]["lo"], B["glimpse_fresh"]["hi"]) == (1020000, 1029999)
    bs = sorted((b["lo"], b["hi"]) for b in B.values())
    assert all(a[1] < b[0] for a, b in zip(bs, bs[1:]))


def test_glimpse_guards(monkeypatch):
    from optsearch.world import site as S
    monkeypatch.setattr(S, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("site read")))
    dev = G.cfg_for("glimpse_dev")
    assert EF.guard_run("glimpse_dev", [680000, 699999], [dev])["kind"] == "dev"
    with pytest.raises(EF.GuardError):                     # fresh block refuses dev forests
        EF.guard_run("glimpse_fresh", [1020000], [dev])
    with pytest.raises(EF.GuardError):                     # dev run cannot burn glimpse_fresh seeds
        EF.guard_run("glimpse_dev", [1020001], [dev])
    with pytest.raises(EF.GuardError):                     # dev block refuses held-out forests
        EF.guard_run("glimpse_dev", [680001], [G.cfg_for("glimpse_fresh")])
    with pytest.raises(EF.GuardError):                     # worker-side guard, before any world is built
        G.episode(dict(cfg=dev, seed=1020002, prm={}, pipe=EF.PIPE_FINAL, block="glimpse_dev"))
    with pytest.raises(EF.GuardError):
        G.ptrue_job(dict(cfg=dev, seed=1020002, prm={}, pipe=EF.PIPE_FINAL, block="glimpse_dev"))


class _R:
    def __init__(self):
        self.rep, self.w, self.calls = {}, type("W", (), {"t": 100})(), []

    def choose(self, i, pkt, n):
        self.rep[i] = "value-leg"
        return "transmit", dict(t_tx=30.0, x_tx=5.0, xy_tx=(1.0, 2.0))

    def confirm_model(self, i, est, sd=0.0):
        return 90.0, 20.0

    def report_start(self, i, pkt, t_pred=None, t0=None):
        self.calls.append((i, t_pred, t0))


@pytest.mark.parametrize("arm,want,leg", [("continue", "continue", None), ("confirm", "confirm+continue", None),
                                          ("transmit", "transmit", (0, 35.0, 100)),
                                          ("confirm_tx", "confirm+transmit", (0, 35.0, 190.0))])
def test_fixed_arms_override_choice_and_report_leg(arm, want, leg):
    R = _R()
    G._fixed_choose(R, G.FIXED[arm], gid=7)
    assert R.choose(0, dict(id=8, est=(0, 0), sd=3.0), 3)[0] == "transmit"     # other chips: the value rule
    R.calls.clear()
    ch, info = R.choose(0, dict(id=7, est=(0, 0), sd=3.0), 3)
    assert ch == want and info["value_choice"] == "transmit"
    assert 0 not in R.rep                                  # the value rule's own leg is undone
    assert (R.calls[-1] if R.calls else None) == leg


def _rows():
    rows = []
    rng = np.random.default_rng(1)
    for s in range(40):
        st = "true" if s % 3 else "false"
        for a in ("planner", "continue"):
            f = int(rng.random() < (0.8 if a == "planner" else 0.6)) if st == "true" else 0
            rows.append(dict(seed=s, arm=a, stratum=st, found=f, t_rep=300.0 if f else None, cost=1000.0 * (1 - f),
                             fd=0, lost=0, off_s=10, dpos=0.001, t_dlv=50 if f else None, ep_cpu_s=60.0,
                             arm_cpu_s=20.0, warm_cpu_s=20.0))
    rows.append(dict(seed=99, arm=None, void=1))
    return rows


def test_analyse_strata_and_mixed_cost():
    S = G.analyse(_rows(), 0.1)
    assert S["n_true"] + S["n_false"] == 40 and S["n_void"] == 1
    m = S["mixed"]["1x"]
    ct, cf = S["arms"]["true:planner"]["cost"], S["arms"]["false:planner"]["cost"]
    assert math.isclose(m["cost"]["planner"], 0.1 * ct + 0.9 * cf)
    assert S["mixed"]["2x"]["p"] == pytest.approx(0.2) and S["mixed"]["0.5x"]["p"] == pytest.approx(0.05)
    assert "true:continue-planner" in S["paired"]


@pytest.mark.skipif(not os.environ.get("OPTSEARCH_SLOW"), reason="slow: one dev episode (OPTSEARCH_SLOW=1)")
@pytest.mark.parametrize("sched", [False, True])
def test_branch_reproduces_uncopied_run(sched):
    cfg, prm = G.cfg_for("glimpse_dev"), G.knobs()
    rows = G.episode(dict(cfg=cfg, seed=680001, prm=prm, pipe=dict(EF.PIPE_FINAL, report_sched=sched),
                          block="glimpse_dev", arms=["planner", "planner"]))
    assert not rows[0].get("error"), rows[0].get("error")
    if rows[0].get("void"):
        pytest.skip("void episode")
    keys = ("found", "t_rep", "t_end", "lost", "fd", "dpos", "cost", "off_s", "t_dlv", "dets_true", "dets_false")
    assert [rows[0][k] for k in keys] == [rows[1][k] for k in keys]
