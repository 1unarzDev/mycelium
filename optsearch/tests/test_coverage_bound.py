"""Coverage bound (optsearch/bound/coverage.py) and the final evaluation harness (results/scripts/eval_final.py).

Claims tested:
1. the lattice credit width is a valid supremum (>= the integral, >= every sampled alignment, exact on the
   footprint profile along the axis);
2. the nested water-filling solver is optimal (matches a fine discrete greedy on small problems; dual >= primal);
3. the per-cell rates bound the look log's credit per second (and per joule) for straight runs in any direction,
   boustrophedon blocks, at every speed, under and above the canopy;
4. the bound is monotone in t and in team size;
5. the bound is >= the engine's POS(t) record of the rule and both lawnmowers on blank missions (paired worlds);
6. the harness runs a blank + real + bound job on one world and its summary is consistent.
"""
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "results", "scripts"))

from _pool import _site  # noqa: E402

from optsearch.bound import coverage as CB  # noqa: E402
from optsearch.sim import engine as E  # noqa: E402
from optsearch.world import detect as D, flight as F, site as S  # noqa: E402

SITE = "E1a_smokies"


def _team(ns, nr):
    return [E.DroneSpec() for _ in range(ns)] + [E.DroneSpec(role="relay") for _ in range(nr)]


def _world(ns=3, nr=1, seed=650000, t_max=1800, sid=SITE, remote=False):
    D.set_threshold(0.25)
    kw = {"ipp_offset": (1500.0, 0.0)} if remote else {}
    return E.World(_site(sid), _team(ns, nr), seed=seed, t_max=t_max, blank=True, **kw)


_BC = {}


def _bound(ns=3, nr=1, seed=650000, t_max=1800, sid=SITE, remote=False):
    k = (ns, nr, seed, t_max, sid, remote)
    if k not in _BC:
        w = _world(ns, nr, seed, t_max, sid, remote)
        _BC[k] = (w, CB.CoverageBound(w))
    return _BC[k]


# ---- 1. lattice width -------------------------------------------------------------------------------------------------
def test_lattice_width_is_a_supremum():
    o = np.arange(0.0, 60.0, 0.05)
    f = np.interp(o, [0, 10, 30, 45, 57.5], [3.0, 2.5, 1.0, 0.2, 0.0])
    W = CB.lattice_width(o, f)
    assert W >= 2 * np.trapezoid(f, o) - 1e-9
    rng = np.random.default_rng(0)
    for _ in range(200):                    # random alignments in a few lattice directions
        p, q = [(1, 0), (1, 1), (2, 1), (3, 2), (5, 3)][rng.integers(5)]
        h = 25.0 / math.hypot(p, q)
        phi = rng.uniform(0, h)
        k = np.arange(-40, 41)
        s = h * np.interp(np.abs(phi + k * h), o, f, right=0.0).sum()
        assert s <= W + 1e-9


def test_footprint_profile_axis_exact():
    """cell-mean footprint share sums to exactly w per 25 m along the axis, so W_eff is w plus a small excess."""
    for wf in (20.0, 37.3, 64.0, 90.5):
        W, o, fr = CB._frac_width(wf)
        assert wf - 1e-6 <= W <= wf + 0.12 * 25.0


# ---- 2. solver ----------------------------------------------------------------------------------------------------------
def _toy(seed, n_rings=3, n=12):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(n * n_rings))
    rho = rng.uniform(0.2, 3.0, n * n_rings)
    ring = np.repeat(np.arange(n_rings), n)
    C = np.sort(rng.uniform(0.3, 3.0, n_rings))[::-1]            # nonincreasing outward
    b = CB.CoverageBound.__new__(CB.CoverageBound)
    b._cells = {"T": CB.CoverageBound._prep(p, rho, ring)}
    b.capacity = lambda t, kind: C.copy()
    return b, p, rho, ring, C


def _greedy(p, rho, ring, C, du=2e-4):
    u = np.zeros(len(p))
    used = np.zeros(len(C))                                      # resource per ring
    while True:
        marg = p * rho * np.exp(-rho * u)
        order = np.argsort(-marg)
        for c in order:
            g = ring[c]
            if all(used[j:].sum() + du <= C[j] + 1e-12 for j in range(g + 1)):
                u[c] += du; used[g] += du
                break
        else:
            return float((p * (1 - np.exp(-rho * u))).sum())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_solver_matches_discrete_greedy(seed):
    b, p, rho, ring, C = _toy(seed)
    primal, dual = b._solve(1.0, "T")
    g = _greedy(p, rho, ring, C)
    assert dual >= primal - 1e-9
    assert abs(dual - primal) < 1e-7
    assert g <= dual + 1e-9 and dual - g < 2e-3


# ---- 3. per-cell rates vs the look log ------------------------------------------------------------------------------------
def _fly(w, wps, band, s_cmd):
    """step a fake drone along wps at the engine's speeds; return (sum_c credit_c / rho_T(c), seconds, energy J,
    sum_c credit_c / rho_E(c))."""
    d = E.Drone(i=0, spec=E.DroneSpec(), plan=E.Plan(list(wps), band=band, speed=s_cmd))
    cams = ["thermal"] if w.night else ["rgb", "thermal"]
    x, y = wps[0]
    steps, ej = 0, 0.0
    for tx, ty in wps[1:]:
        while True:
            dist = math.hypot(tx - x, ty - y)
            if dist < 1e-6:
                break
            if band == "under":
                r, c = S.Site.xy_cell(x, y)
                vraw = min(s_cmd, float(w.vsafe[1.0][r, c]))
                v = vraw / E.TORTUOSITY
            else:
                vraw = v = min(s_cmd, w.af.v_max)
            st = min(v, dist)
            nx, ny = x + (tx - x) / dist * st, y + (ty - y) / dist * st
            w.passlog.credit(d, (x, y), (nx, ny), band, cams)
            x, y = nx, ny
            steps += 1
            ej += float(F.power_w(vraw, w.af))
    return d.miss, steps, ej


def _use(b, miss):
    k = np.array(list(miss.keys())); v = -np.array(list(miss.values()))
    return float((v / b.rho_T.ravel()[k]).sum()), float((v / b.rho_E.ravel()[k]).sum())


@pytest.mark.parametrize("band,speeds", [("under", (1.0, 2.0, 3.5, 6.0)), ("above", (3.0, 8.0, 12.0))])
def test_rates_bound_lookl_log_credit(band, speeds):
    from optsearch.plan import common as C
    w, b = _bound(remote=True)                   # remote base: open cells inside the grid, mixed above/under
    rng = np.random.default_rng(1)
    for sp in speeds:
        paths = []
        for _ in range(3):
            a = rng.uniform(0, 2 * math.pi); x0, y0 = rng.uniform(-2500, 2500, 2)
            paths.append([(x0, y0), (x0 + 700 * math.cos(a), y0 + 700 * math.sin(a))])
        paths.append([(0.0, 12.5), (700.0, 12.5)])                                    # axis, on a cell row
        paths.append([(-300.0, -300.0), (200.0, 200.0)])                              # diagonal
        paths.append(C.boustrophedon(1000, -300, 1100, -200, 30.0))                   # the rule's block pattern
        for wps in paths:
            miss, steps, ej = _fly(w, wps, band, sp)
            uT, uE = _use(b, miss)
            assert uT <= steps, (band, sp, wps[:2], uT, steps)
            assert uE <= ej, (band, sp, wps[:2], uE, ej)


# ---- 4. monotonicity --------------------------------------------------------------------------------------------------------
def test_bound_monotone_in_t_and_team():
    ts = [0, 300, 900, 1800, 3600, 7200, 10800]
    curves = []
    for ns in (2, 4, 8):
        w = _world(ns=ns, nr=0, seed=650002, t_max=10800)
        curves.append(CB.CoverageBound(w).curve(ts))
    for cv in curves:
        assert cv[0] == 0.0
        assert np.all(np.diff(cv) >= -1e-9), cv
        assert np.all(cv <= 1.0)
    assert np.all(curves[0] <= curves[1] + 1e-9) and np.all(curves[1] <= curves[2] + 1e-9), curves


# ---- 5. bound >= POS of realised plans ---------------------------------------------------------------------------------------
def _policies():
    from optsearch.plan import greedy as G, baselines as B
    return {"rule": lambda: G.GreedyRate(responder=True), "mow_under": lambda: B.Lawnmower("under"),
            "mow_above": lambda: B.Lawnmower("above")}


@pytest.mark.parametrize("seed,remote", [(650000, False), (650001, True)])
def test_bound_dominates_pos_on_blank_missions(seed, remote):
    t_max = 2400
    _, b = _bound(seed=seed, t_max=t_max, remote=remote)
    for name, mk in _policies().items():
        w = _world(seed=seed, t_max=t_max, remote=remote)
        w.run(mk())
        assert w.pos_curve, name
        for t, pos in w.pos_curve:
            assert pos <= b.pos(float(t)) + 1e-9, (name, t, pos, b.pos(float(t)))


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("OPTSEARCH_SLOW"), reason="slow: set OPTSEARCH_SLOW=1")
@pytest.mark.parametrize("seed", [650010, 650011, 650012, 650013])
def test_bound_dominates_pos_3h(seed):
    _, b = _bound(seed=seed, t_max=10800, sid=CB_SITES[seed % len(CB_SITES)], remote=bool(seed % 2))
    for name, mk in _policies().items():
        w = _world(seed=seed, t_max=10800, sid=CB_SITES[seed % len(CB_SITES)], remote=bool(seed % 2))
        w.run(mk())
        for t, pos in w.pos_curve:
            assert pos <= b.pos(float(t)) + 1e-9, (name, t, pos)


CB_SITES = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia"]


# ---- 6. harness ---------------------------------------------------------------------------------------------------------------
def test_harness_one_world(tmp_path):
    import eval_final as EF
    regs = {"tiny": dict(team="N2R0", tmax=600, base="alt")}
    jobs = EF.build_jobs(regs, ["tiny"], ["rule", "mow_under"], [650000, 650001], False, ["blank", "real"])
    assert len(jobs) == 2 * 2 * 2 + 2                  # (pol x seed x mode) + bound per seed (one threshold)
    from _pool import _key
    sh = [EF.shard(jobs, f"{i}/3") for i in range(3)]
    assert sorted(_key(j) for s_ in sh for j in s_) == sorted(_key(j) for j in jobs)    # shards partition the jobs
    rows = [EF.job_fn(j) for j in jobs if j["seed"] == 650000 or j["kind"] == "bound"]
    for r in rows:
        if r["kind"] == "blank":
            bd = next(x for x in rows if x["kind"] == "bound" and x["seed"] == r["seed"])
            assert all(p <= q + 1e-9 for p, q in zip(r["pos_curve"], bd["bound_curve"]))
    real = {r["pol"]: r for r in rows if r["kind"] == "real"}
    blank = {r["pol"]: r for r in rows if r["kind"] == "blank"}
    for pol in real:                                     # a real mission is the blank trajectory until a true find
        if not real[pol]["found"]:
            assert real[pol]["pos_T"] == blank[pol]["pos_T"]
    S = EF.write_outputs(str(tmp_path), rows, "rule")
    assert "rule" in S["tiny"] and "pos_over_bound" in S["tiny"]["rule"]
    for f in ("missions.csv", "bound.csv", "summary.json", "curves.json", "table.csv"):
        assert (tmp_path / f).exists()


def test_harness_error_rows_and_preflight():
    import eval_final as EF
    cfg = EF.regime_cfg("t", {"t": dict(team="N2R0", tmax=60)})
    r = EF.job_fn(dict(kind="blank", cfg=cfg, seed=650000, pol="no_such_policy", prm={}, src="default"))
    assert "error" in r and r["kind"] == "blank"
    assert EF.preflight([cfg]) == []                                   # dev forests have every input
    assert EF.parse_team("N4R0A1") == (4, 0, 1)
