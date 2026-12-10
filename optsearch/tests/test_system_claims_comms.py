"""System claims, part 5: communication-aware baselines (plan/comms_baselines.py; SYSTEM.md §5 base policies).
Run: PYTHONPATH=. pytest -q optsearch/tests/test_system_claims_comms.py"""
import math

import numpy as np
import pytest

import _system_claims_util as U
from optsearch.plan import comms_baselines as CB
from optsearch.sim import engine as E
from optsearch.world import site as S


def _p_mesh_block(w, pol, i, r, c, band):
    """independent recomputation (path loss straight from world.links, not the cached tables) of the predicted
    P(link to the mesh) at block (r, c) in `band`: max over the base and the relay stations drone i believes are on
    station, with the comms p_link model."""
    bx, by = float(pol.BX[r, c]), float(pol.BY[r, c])
    rr, cc = S.Site.xy_cell(bx, by)
    agl = E.UNDER_AGL if band == "under" else float(w.canopy_top[rr, cc]) + E.ABOVE_CLEAR
    p = 0.0
    if math.hypot(bx, by) <= CB.R_BASE:
        p = float(CB.p_link(w.links.path_loss([[bx, by]], agl, [[0.0, 0.0]], E.BASE_MAST)[0]))
    for st in pol._relay_nodes(w, i):
        qx, qy = float(pol.bxf[st]), float(pol.byf[st])
        if math.hypot(bx - qx, by - qy) > CB.R_RELAY:
            continue
        r2, c2 = S.Site.xy_cell(qx, qy)
        hq = float(w.canopy_top[r2, c2]) + E.ABOVE_CLEAR
        p = max(p, float(CB.p_link(w.links.path_loss([[bx, by]], agl, [[qx, qy]], hq)[0])))
    return p


@pytest.mark.parametrize("seed,eps", [(41, 0.1), (42, 0.3)])
def test_connected_never_plans_a_block_predicted_disconnected(seed, eps):
    """B1 chance constraint: every search block and confirm target Connected issues to a searcher has predicted
    P(link to the mesh) >= 1 - eps at decision time (recomputed independently of the policy's tables)."""
    w = U.world(("s", "s", "r"), seed=seed, t_max=1200, ipp_offset=(1200.0, 0.0))
    pol = CB.Connected(eps=eps)
    issued, bad = [], []
    real_set = w.set_plan

    def set_plan(i, plan):
        if w.team[i].role == "searcher" and (plan.tag.startswith("blk") or plan.tag.startswith("confirm")):
            if plan.tag.startswith("blk"):
                r, c = map(int, plan.tag[3:-1].split(","))
                band = plan.band
            else:
                r, c = pol._blk_of(*np.mean(plan.wps, axis=0))
                band = "under"
            p = _p_mesh_block(w, pol, i, r, c, band)
            issued.append((w.t, i, plan.tag, p))
            if p < 1 - eps - 1e-6:
                bad.append((w.t, i, plan.tag, round(p, 3)))
        return real_set(i, plan)
    w.set_plan = set_plan
    w.run(pol)
    assert len([x for x in issued if x[2].startswith("blk")]) >= 3, f"too few search blocks issued: {issued}"
    assert not bad, f"{len(bad)}/{len(issued)} plans predicted disconnected beyond eps={eps}: {bad[:5]}"


@pytest.mark.parametrize("seed", [41, 42])
def test_rendezvous_meets_at_each_period_within_window(seed):
    """B2: with period T = 300 s and window W = 60 s, every alive searcher is in a component with the base or a relay
    (own BFS on the link graph, or on the ground at the base) at some time in [kT - W, kT + W] for every deadline kT.
    Remote IPP, no relay: searchers do leave the mesh between deadlines."""
    T, Wn = 300.0, 60.0
    w = U.world(("s", "s"), seed=seed, t_max=1500, ipp_offset=(2000.0, 0.0))
    pol = CB.Rendezvous(T=T, window=Wn)
    rec = {0: [], 1: []}

    def chk(w):
        for i in (0, 1):
            d = w.drones[i]
            ok, seen = U.reach_base(w.adj, i, w.N)
            relay = any(j < w.N and j != i and w.team[j].role in ("relay", "anchor") for j in seen)
            rec[i].append((w.t - 1, d.alive, ok or relay or d.band == "ground"))
    U.run_checked(w, pol, chk)
    out_of_mesh = sum(1 for i in rec for t, a, m in rec[i] if a and not m)
    assert out_of_mesh > 100, "searchers never left the mesh: the rendezvous rule was not exercised"
    for i in rec:
        for k in range(1, int(w.t // T)):
            dl = k * T
            win = [m for t, a, m in rec[i] if dl - Wn <= t <= dl + Wn and a]
            if not win:
                continue                                   # drone lost
            assert any(win), f"searcher {i} out of contact throughout [{dl - Wn}, {dl + Wn}]"
