"""Coverage-efficiency metrics of a finished mission (SYSTEM.md §13, I6). EVALUATION ONLY: computed after the run from
the engine's look log against the true prior; no policy reads them, no RNG is used, the mission is not changed.

Input: the look log as the engine writes it. `World.chunks[k]` is drone k's append-only list of (cells, credits, t):
the pass-level credits log(1 - POD) (<= 0, belief/passlog.py) a drone wrote since its previous chunk, closed every
DT_LINK s at time t (`World._close_chunks`). That is already per drone and time-stamped (2 s resolution), so no engine
hook is needed; credits still in `Drone.miss` at the end are added at w.t. The engine's POS record uses exactly these
credits: POS(t) = 1 - sum_c p_c exp(M_c(t)), p = the true in-grid prior normalised, M_c(t) = sum of credits by t.

Duplicate share. Order every credit entry by (t, drone). For entry e on cell c with credit v and M_before = the sum of
all earlier entries on c by any drone,
    effective gain  g_e = p_c [exp(M_before) - exp(M_before + v)]      (sum over all entries = POS exactly).
A pass is one drone's consecutive entries on one cell with gaps <= detect.T_PASS (the look log's pass rule: re-credits
inside T_PASS refine one pass), credit V = sum of its entries:
    nominal gain    n_p = p_c (1 - exp(V))                              (the gain if the cell were unsearched),
    effective gain  g_p = sum of its entries' g_e,      duplicate loss  l_p = n_p - g_p >= 0.
duplicate share = 1 - sum g / sum n = sum l / sum n. The loss of a pass is split between the same drone and other
drones in proportion to the log credit each had put on the cell before it: same-drone credit before the pass's first
entry, other-drone credit before its last entry (other drones may credit the cell during the pass).
dup_self + dup_other = dup_share.

Missed mass. A drone of class k can fly out r and back from the base on one pack if 2 r e_k <= pack_k, where pack_k =
usable energy (airframe usable_frac: rate-capacity factor x (1 - landing reserve) x cold derate) x the mission's
starting capacity factor, and e_k = min over airspeeds of P(v) / v (J/m, still air, the airframe's power model). Reach
R_k = pack_k / (2 e_k); straight line, no sensing margin, no wind (an optimistic reach: missed mass is then an upper
estimate of what a plan could have covered). Tethered craft (no search) are excluded. missed_mass(t) = prior mass of
cells within the fleet's reach (union over searching classes) whose POD(t) = 1 - exp(M_c(t)) < POD_MISS (0.1).

Splits: per drone and per class (airframe letter; `DroneSpec.airframe` when present, else "A"); time course every
DT_COURSE (1800 s): POS, duplicate share of passes ended by t, missed mass, per-class POS share.
"""
import math

import numpy as np

from optsearch.world import detect as D, flight as F, site as S

POD_MISS = 0.1
DT_COURSE = 1800


# ---------------------------------------------------------------------------------------------------------------------
def entries_from_chunks(chunks, extra=None, t_extra=None):
    """flatten the look log: arrays (t, drone, cell, credit), sorted by (t, drone) (stable within a chunk).
    chunks[k] = [(keys, vals, t), ...]; extra = per-drone dicts {cell: credit} not yet closed (at t_extra)."""
    T, Dr, C, V = [], [], [], []
    for k, ch in enumerate(chunks):
        for keys, vals, t in ch:
            keys = np.asarray(keys, np.int64); vals = np.asarray(vals, float)
            T.append(np.full(len(keys), float(t))); Dr.append(np.full(len(keys), k, np.int64)); C.append(keys); V.append(vals)
    if extra is not None:
        for k, m in enumerate(extra):
            if m:
                keys = np.fromiter(m.keys(), np.int64); vals = np.fromiter(m.values(), float)
                T.append(np.full(len(keys), float(t_extra))); Dr.append(np.full(len(keys), k, np.int64))
                C.append(keys); V.append(vals)
    if not T:
        z = np.zeros(0)
        return z, z.astype(np.int64), z.astype(np.int64), z
    t, d, c, v = (np.concatenate(a) for a in (T, Dr, C, V))
    keep = v < 0.0
    t, d, c, v = t[keep], d[keep], c[keep], v[keep]
    o = np.lexsort((d, t))
    return t[o], d[o], c[o], v[o]


def _group_cumsum(x, starts_mask):
    """cumulative sum within consecutive groups (starts_mask True at each group's first element)."""
    cs = np.cumsum(x)
    first = np.flatnonzero(starts_mask)
    base = np.repeat(cs[first] - x[first], np.diff(np.append(first, len(x))))
    return cs - base


def compute(t, d, c, v, prior, n_drones, classes=None, reach_masks=None, t_end=None, t_pass=None,
            dt_course=DT_COURSE, pod_miss=POD_MISS):
    """metrics from look-log entries (sorted by (t, drone)). prior: (N, N) or flat, normalised here.
    classes: list of class labels per drone (default all "A"); reach_masks: {class: flat bool mask} (searching classes;
    default: no missed-mass metric)."""
    p = np.asarray(prior, float).ravel(); p = p / p.sum()
    t_pass = D.T_PASS if t_pass is None else t_pass
    classes = list(classes) if classes is not None else ["A"] * n_drones
    n = len(v)
    out = dict(n_entries=int(n))
    order = np.arange(n)
    # ---- entry-level effective gain (cells grouped, global order inside) ----------------------------------------------
    oc = np.lexsort((order, c))
    cc, vv = c[oc], v[oc]
    st = np.ones(n, bool); st[1:] = cc[1:] != cc[:-1]
    Ma = _group_cumsum(vv, st); Mb = Ma - vv
    g = np.empty(n); g[oc] = p[cc] * (np.exp(Mb) - np.exp(Ma))
    Mb_all = np.empty(n); Mb_all[oc] = Mb
    # ---- same-drone credit before each entry, passes ---------------------------------------------------------------------
    od = np.lexsort((order, d, c))
    cd, dd, vd, td = c[od], d[od], v[od], t[od]
    st2 = np.ones(n, bool); st2[1:] = (cd[1:] != cd[:-1]) | (dd[1:] != dd[:-1])
    Ms = _group_cumsum(vd, st2) - vd
    newp = st2.copy(); newp[1:] |= (td[1:] - td[:-1]) > t_pass
    pid_sorted = np.cumsum(newp) - 1
    npass = int(pid_sorted[-1] + 1) if n else 0
    pid = np.empty(n, np.int64); pid[od] = pid_sorted
    Ms_all = np.empty(n); Ms_all[od] = Ms
    Mo_all = Mb_all - Ms_all
    Vp = np.bincount(pid, v, npass)
    gp = np.bincount(pid, g, npass)
    first = od[newp]                                   # entry index of each pass's first entry (pass order)
    lastmask = np.ones(n, bool); lastmask[:-1] = newp[1:]
    last = od[lastmask]
    cp, dp = c[first], d[first]
    tp_end = t[last]
    nom = p[cp] * (1.0 - np.exp(Vp))
    loss = np.maximum(nom - gp, 0.0)
    ms, mo = Ms_all[first], Mo_all[last]
    den = ms + mo
    fs = np.where(den < 0, ms / np.where(den < 0, den, -1.0), 0.0)
    l_self, l_other = loss * fs, loss * (1.0 - fs)
    # ---- totals --------------------------------------------------------------------------------------------------------
    G, Nn = float(g.sum()), float(nom.sum())
    out.update(pos=G, nominal=Nn, n_passes=npass,
               dup_share=(1.0 - G / Nn) if Nn > 0 else 0.0,
               dup_self=float(l_self.sum() / Nn) if Nn > 0 else 0.0,
               dup_other=float(l_other.sum() / Nn) if Nn > 0 else 0.0)
    # ---- per drone / per class -----------------------------------------------------------------------------------------
    gd = np.bincount(d, g, n_drones); nd = np.bincount(dp, nom, n_drones)
    lsd = np.bincount(dp, l_self, n_drones); lod = np.bincount(dp, l_other, n_drones)
    npd = np.bincount(dp, minlength=n_drones)

    def _row(gg, nn, ls, lo, k):
        return dict(eff=float(gg), nominal=float(nn), pos_share=float(gg / G) if G > 0 else 0.0,
                    dup_share=float(1 - gg / nn) if nn > 0 else 0.0, dup_self=float(ls / nn) if nn > 0 else 0.0,
                    dup_other=float(lo / nn) if nn > 0 else 0.0, n_passes=int(k))
    out["per_drone"] = [dict(i=i, cls=classes[i], **_row(gd[i], nd[i], lsd[i], lod[i], npd[i])) for i in range(n_drones)]
    cls_names = sorted(set(classes))
    out["per_class"] = {}
    for k in cls_names:
        ii = [i for i in range(n_drones) if classes[i] == k]
        out["per_class"][k] = dict(n_drones=len(ii), **_row(gd[ii].sum(), nd[ii].sum(), lsd[ii].sum(), lod[ii].sum(),
                                                             npd[ii].sum()))
    # ---- missed mass and time course -----------------------------------------------------------------------------------
    t_end = float(t_end if t_end is not None else (t.max() if n else 0.0))
    grid = np.arange(0.0, t_end + 1e-9, dt_course)
    if len(grid) == 0 or grid[-1] < t_end:
        grid = np.append(grid, t_end)
    fleet = None
    if reach_masks:
        fleet = np.zeros(p.shape, bool)
        for m in reach_masks.values():
            fleet |= np.asarray(m, bool).ravel()
    cls_idx = np.array([cls_names.index(classes[i]) for i in range(n_drones)], np.int64) if n_drones else np.zeros(0, int)
    course = dict(t=grid.tolist(), pos=[], dup_share=[], missed_mass=[], class_pos_share={k: [] for k in cls_names})
    for T_ in grid:
        sel = t <= T_
        M = np.bincount(c[sel], v[sel], len(p))
        Gt = float((p * (1.0 - np.exp(M))).sum())
        course["pos"].append(Gt)
        ps = tp_end <= T_
        nt = float(nom[ps].sum())
        course["dup_share"].append(float(1 - gp[ps].sum() / nt) if nt > 0 else 0.0)
        gc = np.bincount(cls_idx[d[sel]], g[sel], len(cls_names)) if sel.any() else np.zeros(len(cls_names))
        for j, k in enumerate(cls_names):
            course["class_pos_share"][k].append(float(gc[j] / Gt) if Gt > 0 else 0.0)
        if fleet is not None:
            pod = 1.0 - np.exp(M)
            course["missed_mass"].append(float(p[fleet & (pod < pod_miss)].sum()))
    out["course"] = course
    if fleet is not None:
        M = np.bincount(c, v, len(p))
        pod = 1.0 - np.exp(M)
        low = pod < pod_miss
        out["reach_mass"] = float(p[fleet].sum())
        out["missed_mass"] = float(p[fleet & low].sum())
        out["missed_share"] = out["missed_mass"] / out["reach_mass"] if out["reach_mass"] > 0 else 0.0
        for k, m in reach_masks.items():
            m = np.asarray(m, bool).ravel()
            if k in out["per_class"]:
                out["per_class"][k].update(reach_mass=float(p[m].sum()), missed_mass=float(p[m & low].sum()))
    return out


# ---------------------------------------------------------------------------------------------------------------------
def drone_class(w, i):
    return str(getattr(w.team[i], "airframe", None) or "A")


def drone_af(w, i):
    f = getattr(w, "af_of", None)
    return f(i) if callable(f) else w.af


def is_tether(w, i):
    f = getattr(w, "is_tether", None)
    return bool(f(i)) if callable(f) else getattr(drone_af(w, i), "tether", None) is not None


def e_per_m(af, v_range=None):
    """least electrical energy per metre (J/m) over commanded airspeeds (still air) for the airframe's power model
    (flight.power_w is class-correct, fixed wing included)."""
    lo, hi = v_range if v_range is not None else (0.0, float(af.v_max))
    vg = np.linspace(max(float(lo), 0.5), float(hi), 400)
    return float(np.min(np.asarray(F.power_w(vg, af), float) / vg))


def reach_m(w, i):
    """one-pack out-and-back radius (m) of drone i (see module docstring)."""
    af = drone_af(w, i)
    f = getattr(w, "pack_j_of", None)
    pack = float(f(i)) if callable(f) else F.usable_j(af) * float(w.cond.cap_factor)
    vr = getattr(w, "v_range_of", None)
    return pack / (2.0 * e_per_m(af, vr(i) if callable(vr) else None))


def reach_masks(w):
    """{class: flat bool mask of cells within that class's reach of the base (origin)}, searching classes only."""
    rr, cc = np.mgrid[0:S.N, 0:S.N]
    X, Y = S.Site.cell_xy(rr, cc)
    dist = np.hypot(X, Y).ravel()
    R = {}
    for i in range(len(w.team)):
        if is_tether(w, i):
            continue
        k = drone_class(w, i)
        R[k] = max(R.get(k, 0.0), reach_m(w, i))
    return {k: dist <= r for k, r in R.items()}, R


def from_world(w, dt_course=DT_COURSE):
    """all metrics of a finished (or running) mission. Pure read of w."""
    t, d, c, v = entries_from_chunks(w.chunks, extra=[dr.miss for dr in w.drones], t_extra=float(w.t))
    masks, R = reach_masks(w)
    out = compute(t, d, c, v, getattr(w, "prior_true", w.prior), len(w.team),     # the truth (World.truth)
                  classes=[drone_class(w, i) for i in range(len(w.team))],
                  reach_masks=masks, t_end=float(w.t), dt_course=dt_course)
    out["reach_m"] = {k: round(r, 1) for k, r in R.items()}
    for row in out["per_drone"]:
        row["role"] = w.team[row["i"]].role
    return out


# ---------------------------------------------------------------------------------------------------------------------
class LatencyProbe:
    """detection -> actionable latency of the first true detection, split by link state (evaluation only).

    Wraps World._exchange (pure observation, no RNG): at every link update while a true detection is held by a drone,
    the step counts as 'route' if that holder's comms component contains the base (bytes moving, bandwidth-bound) and as
    'hold' otherwise (no route: the packet waits for a link or for the carrier to fly into range). From the first true
    detection to its first true delivery: hold_s + route_s = t_deliver - t_det (exact while a true packet is held; less if
    the carrier is lost); actionable
    latency = t_found - t_det = delivery + base review. link_share = (t_deliver - t_det) / (t_found - t_det)."""

    def __init__(self, w):
        self.w = w
        self.hold_s = 0.0
        self.route_s = 0.0
        self.active = False
        self.done = False
        self._last = -1e9
        self._tdet = 0.0
        self._orig = w._exchange
        w._exchange = self._exchange

    def _exchange(self):
        w = self.w
        if not self.done:
            held = [(k, pk["t"]) for k, dr in enumerate(w.drones) if dr.alive for pk in dr.held if pk["true"]]
            if held:
                if not self.active:
                    self.active = True
                    self._tdet = min(t for _, t in held)
                dt = float(w.t) - max(self._last, self._tdet)      # time since the previous link update (or detection)
                comp = w._components()
                if any(comp[k] == comp[w.N] for k, _ in held):
                    self.route_s += dt
                else:
                    self.hold_s += dt
        self._last = float(w.t)
        n0 = len(w.events)
        self._orig()
        if self.active and not self.done and any(e[1] == "deliver" and e[3] for e in w.events[n0:]):
            self.done = True

    def result(self):
        w = self.w
        tdet = min([e[0] for e in w.events if e[1] == "det" and e[3]], default=None)
        tdel = min([e[0] for e in w.events if e[1] == "deliver" and e[3]], default=None)
        tf = w.t_found
        out = dict(t_first_true_det=tdet, t_first_true_deliver=tdel, lat_hold_s=None, lat_route_s=None,
                   lat_deliver_s=None, lat_review_s=None, lat_actionable_s=None, link_share=None, hold_share=None)
        if tdet is None or tdel is None:
            return out
        out.update(lat_hold_s=self.hold_s, lat_route_s=self.route_s, lat_deliver_s=float(tdel - tdet))
        if tf is not None:
            act = float(tf - tdet)
            out.update(lat_actionable_s=act, lat_review_s=float(tf - tdel),
                       link_share=(float(tdel - tdet) / act) if act > 0 else 0.0,
                       hold_share=(self.hold_s / act) if act > 0 else 0.0)
        return out
