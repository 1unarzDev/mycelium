"""W30 report scheduling (respond.py module note; GreedyRate(report_sched=True)): value-ordered chip queue, the continue
option without a plan, and the report leg as a stopping decision on measured goodput."""
import numpy as np
import pytest

from optsearch.plan import respond as RS
from optsearch.sim import engine as E
import _system_claims_util as U


def _world():
    w = E.World(U.site(U.SITE_ID), [E.DroneSpec(radio="lora"), E.DroneSpec(radio="lora")], seed=3, t_max=600)
    rs = RS.Responder(w)
    rs.sched = True
    rs.rtb_e = lambda i: 0.0
    d = w.drones[0]
    held = [dict(id=50 + k, t=0.0, src=0, est=(200.0 + k, 0.0), sd=3.0, conf=0.3, true=False, bytes=E.B_DET,
                 sent=0.0, cam="thermal", band="under", pos=(200.0, 0.0)) for k in range(4)]
    pkt = dict(held[0], id=60, conf=0.9, est=(250.0, 0.0))
    d.held[:] = held + [pkt]
    w.know[0].dets.update({p["id"]: p for p in d.held})
    return w, rs, d, pkt


def test_queue_ordered_by_p_true_and_continue_exists_without_plan():
    w, rs, d, pkt = _world()
    rs.order_queue(0)
    p = [rs.pt_cached(0, q) for q in d.held]
    assert p == sorted(p, reverse=True)
    assert rs.bytes_ahead(0, d.held[0]) == pytest.approx(E.B_DET)
    d.plan = None
    assert rs.continue_point(0) is None
    t, xy, agl = rs.next_contact(0)
    assert t > 0 and xy == (0.0, 0.0)
    rs.sched = False
    _, info0 = rs.choose(0, pkt, 2)
    assert "continue" not in info0["opts"]                     # the old rule: transmit is the only option
    rs.sched = True
    _, info1 = rs.choose(0, pkt, 2)
    assert "continue" in info1["opts"] and info1["t_cont"] == pytest.approx(t)


def test_report_leg_stops_when_measured_goodput_cannot_pay():
    w, rs, d, pkt = _world()
    rs.order_queue(0)
    best = d.held[0]
    d.plan = E.Plan([(d.x, d.y)], band="above", speed=8.0, sense=False, tag="report")
    d.wp_i, d.transit_s = 1, 0.0
    rs.report_start(0, best, t_pred=20.0, pt=rs.pt_cached(0, best), n=2, td_alt=100.0)
    assert rs.report_active(0)                                 # arrival recorded
    w.t += 1
    assert rs.report_active(0)                                 # < one link slot: no measurement yet
    w.t += 9
    assert not rs.report_active(0) and len(d.held) == 5        # nothing sent in 10 s: released, evidence held
    assert rs.share[0] >= 1.0


def test_flag_off_by_default_and_read_at_construction():
    w, _, _, _ = _world()
    assert RS.REPORT_SCHED is False and RS.Responder(w).sched is False
    RS.REPORT_SCHED = True
    try:
        assert RS.Responder(w).sched is True
    finally:
        RS.REPORT_SCHED = False


def test_comms_baselines_drain_gate():
    """under the flag the comms baselines' report hover / reconnect leg waits only for chips at or above conf_report;
    flag off: every held chip (drain-all, as designed)."""
    from types import SimpleNamespace
    from optsearch.plan import comms_baselines as CB
    d = SimpleNamespace(held=[dict(conf=0.3), dict(conf=0.2)])
    off = SimpleNamespace(use_resp=True, R=SimpleNamespace(sched=False), conf_report=0.5)
    on = SimpleNamespace(use_resp=True, R=SimpleNamespace(sched=True), conf_report=0.5)
    assert CB._CommsGreedy._must_drain(off, d) is True
    assert CB._CommsGreedy._must_drain(on, d) is False
    d.held.append(dict(conf=0.7))
    assert CB._CommsGreedy._must_drain(on, d) is True
