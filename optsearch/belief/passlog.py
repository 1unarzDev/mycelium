"""Pass-level look log (team knowledge written by the engine as drones fly).

Each planning cell a drone passes is credited with log(1 - POD), where POD is the planner's lateral pass POD
(plan/model.py: same detector, track rule, per-pass look correlation, look spacing and team visibility model), averaged
over the cell's lateral extent, at the cell centre's offset from the flown segment. The credit is applied once, when the
segment passes the cell centre's projection, and once per pass: a cell the same drone re-credits within T_PASS s (orbit,
turn, re-look) keeps its best single-approach credit for that pass (truth: one pass effect). calib_pod.py checks the
pass POD against truth.

Same inputs as the planner model and the engine (tests/test_system_claims*.py):
- speed: the drone's commanded speed (plan.speed, binned to model.V_BIN); under the canopy the flown speed World._move
  gives for it at the believed position (model.flown_under), above capped by the airframe v_max.
- above-canopy height: canopy p90 + ABOVE_CLEAR at the track point abeam each cell (World.agl_for).
- cameras are combined BEFORE the within-cell average: the per-pass factor is the cell mean of prod_c (1 - p_c(u))
  (uniform prior within the cell), accumulated in log space across passes.
- above the canopy the lateral POD is a step at each camera's footprint half-width (nested footprints), so the cell
  mean is exact over the overlap lengths (no offset-grid smoothing of the edge).

Logs are in the drone's believed frame (drift included), per camera summed (independent cameras)."""
import math

import numpy as np

from optsearch.world import site as S, detect as D

OFFS = np.arange(0.0, 71.0, 1.0)            # lateral offsets for the under-canopy point POD (m)
OC = np.arange(0.0, 58.0, 2.5)              # cell-centre offsets for the cell-averaged under-canopy log
EXTS = np.linspace(0.0, 0.08, 33)           # under-canopy extinction (stems x dbh + understorey), 1/m
HALF = S.RES / 2
_CACHE = {}


def _cell_avg_miss(miss_o):
    """log(mean point miss over a cell's lateral extent [oc - 12.5, oc + 12.5]) for each OC."""
    out = np.empty(len(OC))
    for k, oc in enumerate(OC):
        o = np.abs(np.linspace(oc - HALF, oc + HALF, 26))
        out[k] = math.log(max(float(np.mean(np.interp(o, OFFS, miss_o))), 1e-6))
    return out


def _cell_avg(pod_o):
    """log(1 - mean POD over a cell's lateral extent) for each OC (one camera)."""
    return _cell_avg_miss(1 - np.asarray(pod_o, float))


def under_table(cams, b0s, v):
    """log(cell-mean joint miss) on (EXTS, OC) for under-canopy passes at speed bin model.vbin(v). The miss is
    prod_c (1 - p_c(u)) at each lateral point u, THEN averaged over the cell (uniform prior within the cell): the
    cameras see the same subject from the same place, so averaging each camera over the cell before multiplying
    over-credits cells near the track (~18 % too wide a log swath under the canopy in good thermal)."""
    from optsearch.plan import model as M          # lazy: model imports the engine
    if isinstance(cams, str):
        cams, b0s = (cams,), {cams: float(b0s)}
    cams = tuple(sorted(cams))
    key = (cams, tuple(float(b0s[c]) for c in cams), M.vbin(v), tuple(M._state_key(c, "under") for c in cams))
    if key not in _CACHE:
        miss = 1.0
        for c in cams:
            miss = miss * (1 - M.lateral_pd_under_grid(EXTS, OFFS, max(M.vbin(v), M.V_BIN), c, b0s[c]))
        _CACHE[key] = np.array([_cell_avg_miss(row) for row in miss])
    return _CACHE[key]


def _overlap(o, h):
    """length of [o - 12.5, o + 12.5] inside [-h, h]."""
    return np.clip(np.minimum(o + HALF, h) - np.maximum(o - HALF, -h), 0.0, None)


def above_credit(cams, b0s, v, hgt, vis, o, pins=None):
    """log(cell-mean joint miss) for above-canopy passes: cell centres at lateral offset o, flight height hgt, team
    visible fraction vis (arrays). Nested nadir footprints (narrowest first, half-widths h_k), exact edges:
    mean miss = sum_k (ov(h_k) - ov(h_{k-1})) prod_{j >= k} (1 - POD_in_j) / 25 + (25 - ov(h_n)) / 25."""
    from optsearch.plan import model as M
    if isinstance(cams, str):
        cams, b0s = (cams,), {cams: float(b0s)}
    o = np.abs(np.asarray(o, float))
    cs = M.cams_by_width(cams)
    if pins is None:
        pins = {c: M.interp_hv(M.above_pod_table(c, b0s[c], v), hgt, vis) for c in cs}
    ovs = [_overlap(o, M.footprint_w(hgt, c) / 2) for c in cs]
    mean, ov_prev = S.RES - ovs[-1], 0.0
    for k in range(len(cs)):
        m = 1.0
        for j in range(k, len(cs)):
            m = m * (1 - pins[cs[j]])
        mean = mean + (ovs[k] - ov_prev) * m
        ov_prev = ovs[k]
    return np.log(np.maximum(mean / S.RES, 1e-6))


def _interp2(T, xg, x, o):
    xi = np.clip(np.interp(x, xg, np.arange(len(xg))), 0, len(xg) - 1)
    oi = np.clip(np.interp(o, OC, np.arange(len(OC))), 0, len(OC) - 1)
    x0 = np.floor(xi).astype(int); o0 = np.floor(oi).astype(int)
    x1 = np.minimum(x0 + 1, len(xg) - 1); o1 = np.minimum(o0 + 1, len(OC) - 1)
    fx, fo = xi - x0, oi - o0
    return ((1 - fx) * (1 - fo) * T[x0, o0] + fx * (1 - fo) * T[x1, o0] + (1 - fx) * fo * T[x0, o1]
            + fx * fo * T[x1, o1])


_DRONE = []


def E_Drone():
    """engine Drone class (lazy: the engine imports this module)."""
    if not _DRONE:
        from optsearch.sim.engine import Drone
        _DRONE.append(Drone)
    return _DRONE[0]


class PassLog:
    def __init__(self, world, v_under=2.0, v_above=8.0):
        """v_under / v_above: speeds credited when a segment has no plan (direct calls); engine passes use plan.speed."""
        from optsearch.plan import model as M
        self._M = M
        self.w = world
        self.ext = world.n_t * world.d_t + D.KAPPA_UNDER
        self.hgt_map = M.above_hgt(world)                  # World.agl_for('above') per cell
        self.v_under, self.v_above = v_under, v_above
        self.reach_above = float(max(M.footprint_w(self.hgt_map.max(), c) for c in D.CAMS)) / 2 + HALF
        self.reach_under = OC[-1] + HALF
        self._ih = 1.0 / (M.H_GRID[1] - M.H_GRID[0])
        self._tanh = {c: math.tan(math.radians(D.CAMS[c]["hfov"]) / 2) for c in D.CAMS}     # half-width / height
        self._v = None
        self._refresh()

    def _refresh(self):
        """tables for the current contrast classes (weather cycle: re-read when Conditions.version changes)."""
        c = self.w.cond
        if self._v == c.version:
            return
        self._v = c.version
        self.b0 = {cam: ((c.b0("under"), c.b0("above")) if D.mod_of(cam) == "thermal" else (0.0, 0.0)) for cam in D.CAMS}
        self.T = {}

    def speed(self, d, band, x, y):
        """speed credited for drone d's segment: commanded plan speed (World._move caps)."""
        p = getattr(d, "plan", None)
        w = self.w
        per = hasattr(w, "af_of") and isinstance(d, E_Drone())        # per drone class (SYSTEM §13 I3)
        if band == "under":
            v = p.speed if p is not None else self.v_under
            r, c = S.Site.xy_cell(x, y)
            vs = w.vsafe_of(d, 1.0) if per else w.vsafe[1.0]
            return float(self._M.flown_under(float(v), float(vs[r, c])))
        v = p.speed if p is not None else self.v_above
        af = w.af_of(d) if per else w.af
        if af.fw is not None:                                  # fixed wing: airspeed held in [v_min, v_max]
            return min(max(float(v), float(af.fw.v_min)), float(af.fw.v_max))
        return min(float(v), float(af.v_max))

    def _under_T(self, cams, v):
        from optsearch.plan import model as M
        k = (tuple(cams), "under", M.vbin(v))
        if k not in self.T:
            self.T[k] = under_table(cams, {c: self.b0[c][0] for c in cams}, v)
        return self.T[k]

    def _above_T(self, cam, v):
        from optsearch.plan import model as M
        k = (cam, "above", M.vbin(v))
        if k not in self.T:
            self.T[k] = M.above_pod_table(cam, self.b0[cam][1], v)
        return self.T[k]

    def credit(self, d, p0, p1, band, cams):
        x0, y0 = p0; x1, y1 = p1
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-6 or band not in ("under", "above"):
            return
        self._refresh()
        v = self.speed(d, band, (x0 + x1) / 2, (y0 + y1) / 2)
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        reach = self.reach_under if band == "under" else self.reach_above
        r_a, c_a = S.Site.xy_cell(min(x0, x1) - reach, max(y0, y1) + reach)
        r_b, c_b = S.Site.xy_cell(max(x0, x1) + reach, min(y0, y1) - reach)
        rr, cc = np.mgrid[max(min(r_a, r_b), 0):min(max(r_a, r_b), S.N - 1) + 1,
                          max(min(c_a, c_b), 0):min(max(c_a, c_b), S.N - 1) + 1]
        X, Y = S.Site.cell_xy(rr, cc)
        t = (X - x0) * ux + (Y - y0) * uy
        o = np.abs(-(X - x0) * uy + (Y - y0) * ux)
        sel = (t >= 0) & (t < L) & (o <= reach - HALF)
        if not sel.any():
            return
        r_s, c_s, o_s = rr[sel], cc[sel], o[sel]
        val = np.zeros(len(r_s))
        if not cams:
            return
        if band == "under":
            val += _interp2(self._under_T(cams, v), EXTS, self.ext[r_s, c_s], o_s)
        else:                                                 # same arithmetic as above_credit, indices shared by cams
            from optsearch.plan import model as M
            t_s = t[sel]
            rp, cp = S.Site.xy_cell(x0 + t_s * ux, y0 + t_s * uy)      # track point abeam each cell
            h_s = self.hgt_map[rp, cp]
            hi = np.clip((h_s - M.H_GRID[0]) * self._ih, 0, len(M.H_GRID) - 1)
            vi = np.clip(self.w.vis_above[r_s, c_s] * (len(M.VIS_GRID) - 1), 0, len(M.VIS_GRID) - 1)
            h0 = np.minimum(hi.astype(int), len(M.H_GRID) - 2); v0 = np.minimum(vi.astype(int), len(M.VIS_GRID) - 2)
            fh, fv = hi - h0, vi - v0
            w00, w10, w01, w11 = (1 - fh) * (1 - fv), fh * (1 - fv), (1 - fh) * fv, fh * fv
            lo, hi_o = o_s - HALF, o_s + HALF
            cs = self._M.cams_by_width(cams)                  # joint miss over nested footprints (above_credit)
            mm = []
            for cam in cs:
                T = self._above_T(cam, v)
                mm.append(1 - (w00 * T[h0, v0] + w10 * T[h0 + 1, v0] + w01 * T[h0, v0 + 1] + w11 * T[h0 + 1, v0 + 1]))
            ovs = [np.clip(np.minimum(hi_o, h_s * self._tanh[c]) - np.maximum(lo, -h_s * self._tanh[c]), 0.0, None)
                   for c in cs]
            mean, ov_prev = S.RES - ovs[-1], 0.0
            for k in range(len(cs)):
                m = mm[k]
                for j in range(k + 1, len(cs)):
                    m = m * mm[j]
                mean = mean + (ovs[k] - ov_prev) * m
                ov_prev = ovs[k]
            val += np.log(np.maximum(mean * (1.0 / S.RES), 1e-6))
        # one pass = one credit per cell: segments of the same drone that re-credit a cell within T_PASS s of its last
        # credit (orbit, turn, re-look) belong to the same pass (truth: same pass effect z, engine _pass_p), so the
        # cell's total for that pass is the best single-approach credit, not the sum. New passes add independently.
        now = float(getattr(self.w, "t", 0.0))
        ps = getattr(d, "_lp", None)
        if ps is None:
            ps = {}
            try:
                d._lp = ps
            except AttributeError:
                pass
        if len(ps) > 4096:                                     # drop finished passes
            for kk in [k for k, (tl, _) in ps.items() if now - tl > D.T_PASS]:
                del ps[kk]
        miss = d.miss
        for kk, vv in zip((r_s * S.N + c_s).tolist(), val.tolist()):
            if vv == 0.0:
                continue
            prev = ps.get(kk)
            if prev is not None and now - prev[0] <= D.T_PASS:
                inc = vv - prev[1]                             # only the part beyond this pass's best credit
                if inc < 0.0:
                    miss[kk] = miss.get(kk, 0.0) + inc
                    ps[kk] = (now, vv)
                else:
                    ps[kk] = (now, prev[1])
            else:
                miss[kk] = miss.get(kk, 0.0) + vv
                ps[kk] = (now, vv)
