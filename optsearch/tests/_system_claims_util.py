"""Shared helpers for the system-claims tests (test_system_claims*.py). Not a test module."""
import copy
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if os.path.join(ROOT, "results", "scripts") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "results", "scripts"))

from _pool import _site  # noqa: E402

from optsearch.sim import engine as E  # noqa: E402
from optsearch.world import detect as D, site as S, subject as SU  # noqa: E402

SITE_ID = "E1a_smokies"


def slow(f):
    """long statistical test: marked `slow` and skipped unless OPTSEARCH_SLOW=1."""
    return pytest.mark.slow(pytest.mark.skipif(not os.environ.get("OPTSEARCH_SLOW"),
                                               reason="slow: set OPTSEARCH_SLOW=1")(f))


CALM = dict(time_of_day="day", wind_ms=0.0, temp_c=20.0)


def site(sid=SITE_ID):
    return _site(sid)


def world(team=("s", "r"), seed=1, t_max=600, sid=SITE_ID, **kw):
    """team: string codes s = searcher, r = relay."""
    specs = [E.DroneSpec() if c == "s" else E.DroneSpec(role="relay") for c in team]
    return E.World(site(sid), specs, seed=seed, t_max=t_max, **kw)


def run_checked(w, pol, check=None, decide_every=10):
    """World.run with a per-step callback check(w) after every step."""
    pol.reset(w)
    while not w.done:
        if w.t % decide_every == 0:
            pol.decide(w)
        w.step()
        if check is not None:
            check(w)
    return w.result()


def reach_base(adj, k, n_base):
    """nodes reachable from k in the adjacency matrix (own BFS, independent of World._components)."""
    seen, todo = {k}, [k]
    while todo:
        u = todo.pop()
        for v in np.nonzero(adj[u])[0]:
            v = int(v)
            if v not in seen:
                seen.add(v); todo.append(v)
    return n_base in seen, seen


class DetectorState:
    """save / restore the detector module's mutable operating point (set_threshold, FA_SCALE, rgb-above mode)."""

    def __enter__(self):
        self.s = (copy.deepcopy(D.COEF), copy.deepcopy(D.CTX), D.THR, D.FA_SCALE, D.RGB_ABOVE)
        return self

    def __exit__(self, *a):
        D.COEF, ctx, D.THR, D.FA_SCALE, D.RGB_ABOVE = self.s[0], self.s[1], self.s[2], self.s[3], self.s[4]
        D.CTX.clear(); D.CTX.update(ctx)
        return False


def straight_pass(band, off, seed, thermal="good", sid=SITE_ID, L=70.0, no_detect=False, heading=None, v=None):
    """calib_pod.py-style single pass: stationary subject in a forest cell, one drone flown straight past it at lateral
    offset `off`. Returns (world, subject cell (r, c), drone, speed)."""
    s = site(sid)
    w = E.World(s, [E.DroneSpec()], seed=seed, t_max=10 ** 6, subj_prm=SU.SubjectParams(behavior=False),
                cond_kw=dict(CALM, thermal=thermal))
    rng = np.random.default_rng(seed + 17)
    forest = np.argwhere((s.cells["cover"] > 0.7) & (np.abs(np.indices((S.N, S.N)) - S.C0).max(0) < 120))
    r, c = forest[rng.integers(len(forest))]
    sx, sy = S.Site.cell_xy(r, c)
    sx += rng.uniform(-8, 8); sy += rng.uniform(-8, 8)
    sb = w.subject
    sb.x, sb.y, sb.mobile, sb.responsive = float(sx), float(sy), False, False
    hd = rng.uniform(0, 2 * math.pi) if heading is None else heading
    ux, uy = math.cos(hd), math.sin(hd)
    nx, ny = -uy, ux
    x0, y0 = sx - L * ux + off * nx, sy - L * uy + off * ny
    x1, y1 = sx + L * ux + off * nx, sy + L * uy + off * ny
    d = w.drones[0]
    d.x, d.y, d.band = x0, y0, band
    d.agl = w.agl_for(band, x0, y0)
    v = v or (2.0 if band == "under" else 8.0)
    if no_detect:
        w._track_look = lambda d_, cam, hit, p, n=1: False
    w.set_plan(0, E.Plan([(x1, y1)], band=band, speed=v, sense=True, on_arrival="hover"))
    from optsearch.world import flight as F
    mp = pytest.MonkeyPatch()
    mp.setattr(F, "hazard_per_m", lambda v_, vs_, *a_, **k_: 0.0 * np.asarray(v_, float))   # sensing only: no aborts
    try:
        for _ in range(int(4 * L / (v / (E.TORTUOSITY if band == "under" else 1.0))) + 5):   # to the end of the pass
            w.step()
            if d.wp_i >= 1:
                break
    finally:
        mp.undo()
    return w, (int(r), int(c)), d, v
