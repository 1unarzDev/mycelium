"""Posterior-rate base policy (SYSTEM.md §5 'greedy-rate', extended with confirm / report / relay rules).
Each idle searcher picks the 100 m block x band maximising  mass x POD / (travel + search time)  under its own
knowledge, excluding blocks teammates are known to be searching. Leads are confirmed by the nearest searcher that knows
of them; a searcher holding an undelivered detection climbs to report when `report` is on. Relays hover above the
searchers' centroid, clamped to `relay_r` from the base. All decisions use node knowledge only."""
import math
from types import SimpleNamespace

import numpy as np

from optsearch.belief import grid as GB
from optsearch.belief.grid import Belief
from optsearch.plan import common as C
from optsearch.plan.model import SenseModel, under_speed
from optsearch.sim import engine as E
from optsearch.world import detect as D, site as S

BLK = 4                      # cells per block side (100 m)
NB = S.N // BLK


def block_sum(a):
    return a.reshape(NB, BLK, NB, BLK).sum((1, 3))


def block_mean(a):
    return a.reshape(NB, BLK, NB, BLK).mean((1, 3))


CLAIMS_PER_NODE = True   # W23 F4b fix (ClaimBook.seen_by); False: the old shared view (equivalence with the tag refs)
CLAIMS_T0_CONTACT = True  # W23 N1 fix: before the first link exchange the team counts as in contact (on the pad)


class ClaimBook(dict):
    """the team's block / lead claims, as each node knows them (W23 F4b: a single shared dict let every node see the
    claims of out-of-contact teammates instantly, so coordination bypassed the comms graph). Writes (drone j's planner
    setting its own claim) are logged with the time; node i sees teammate j's claim only as of its last contact with j
    (w.know[i].last_contact[j]: the engine's store-and-forward path, the same as last_plan / last_pos and the look logs):
    - in contact at the last link exchange (last_contact >= t - DT_LINK): j's current claim (claims made earlier in the
      same decision round included, as before: the messages cross a connected component well within a link tick);
      also before the first exchange (t < DT_LINK: the team is on the pad together; N1, W23: without this every drone
      saw no claims at t = 0 and the searchers took the same first block);
    - out of contact: j's last claim made at or before that contact, predicted from its last known plan: kept until the
      claimed task's predicted end (t_end, set by the claimer from the plan; None = until heard from again).
    Reads for a decision of node i: seen_by(i). Iterating the dict itself is the global (oracle) view: diagnostics only."""

    def __init__(self, w):
        super().__init__()
        self.w = w
        self.hist = {}                  # j -> ([t], [(claim, t_end)]) in time order

    def __setitem__(self, j, c):
        self.set(j, c, None)

    def set(self, j, c, t_end=None):
        dict.__setitem__(self, j, c)
        h = self.hist.setdefault(j, ([], []))
        h[0].append(self.w.t); h[1].append((c, t_end))

    def pop(self, j, *a):
        if dict.__contains__(self, j):
            h = self.hist.setdefault(j, ([], []))
            h[0].append(self.w.t); h[1].append((None, None))
        return dict.pop(self, j, *a)

    def seen_by(self, i):
        """{j: claim} of the teammates j != i as node i knows them now."""
        import bisect
        if not CLAIMS_PER_NODE:
            return {j: c for j, c in self.items() if j != i}
        w = self.w
        lc_all = w.know[i].last_contact
        t_ex = w.t - E.DT_LINK
        out = {}
        pre = CLAIMS_T0_CONTACT and w.t < E.DT_LINK   # before the first link exchange: team together at the base (N1)
        for j, (ts, es) in self.hist.items():
            if j == i:
                continue
            lc = lc_all[j]
            if lc < 0 and not pre:
                continue
            if pre or lc >= t_ex:
                c = dict.get(self, j)
                if c is not None:
                    out[j] = c
                continue
            k = bisect.bisect_right(ts, lc) - 1
            if k < 0:
                continue
            c, t_end = es[k]
            if c is not None and (t_end is None or w.t <= t_end):
                out[j] = c
        return out


FW_PASSES = 2            # fixed-wing confirm: racetrack overflights of the chip (k)


def fw_racetrack(fw, ex, ey, hd, k=FW_PASSES):
    """waypoints of k overflights of (ex, ey) along heading hd: lane A -> B through the chip with lead-in / lead-out
    L = turn radius R on each side, then (between overflights) a 2R lateral step, the parallel return leg and the 2R
    step back (World._move charges R dpsi / v per corner, no progress and no looks while turning)."""
    R = fw.turn_radius(fw.v_min)
    L = R
    ux, uy = math.cos(hd), math.sin(hd)
    nx, ny = -uy, ux
    A = (ex - L * ux, ey - L * uy)
    B = (ex + L * ux, ey + L * uy)
    C = (B[0] + 2 * R * nx, B[1] + 2 * R * ny)
    Dp = (A[0] + 2 * R * nx, A[1] + 2 * R * ny)
    wps = [A, B]
    for _ in range(int(k) - 1):
        wps += [C, Dp, A, B]
    return [(float(x), float(y)) for x, y in wps]


def fw_confirm_model(w, i, est, sd=0.0, k=FW_PASSES):
    """(duration s from the first lane point A, expected looks with the subject in the nadir footprint) of drone i's
    fixed-wing confirm (fw_racetrack at v_min), the planner side of GreedyRate._fw_reoverfly. Per overflight the
    footprint (cross-track w = 2 h tan(hfov / 2), h = canopy top + ABOVE_CLEAR averaged over the drone positions while
    the chip is in view (disc of radius la + v / 2 around the estimate), along-track 2 la,
    la = aspect x w / 2: World._look_above) passes over the subject; looks while it is inside = 2 la x min(1 /
    DELTA_VIEW, FPS_MAX / v) (World._sense), if its cross-track offset |o| < w / 2, o ~ N(0, sd) (estimate error).
    Best camera of the class. Duration: straight legs / v plus 4 corners of round(R (pi / 2) / v) s per extra pass."""
    fw = w.af_of(i).fw
    v = fw.v_min
    R = fw.turn_radius(v)
    L = R
    t = 2 * L / v + (int(k) - 1) * ((4 * L + 4 * R) / v + 4 * round(R * (math.pi / 2) / v))
    h0 = w.agl_for("above", *est)
    best = 0.0
    for cam in w.cams_of(i):
        # footprint height: the drone's own height (canopy under it + ABOVE_CLEAR) while the chip is in view, i.e. over
        # the drone positions within la + v / 2 of the chip (looks are taken back along each 1 s step), any heading
        rad = D.aspect(cam, E.FRAME_ASPECT) * h0 * math.tan(math.radians(D.CAMS[cam]["hfov"]) / 2) + v / 2
        hgt = float(np.mean([w.agl_for("above", est[0] + r * math.cos(a), est[1] + r * math.sin(a))
                             for r in np.linspace(0.0, rad, 6) for a in np.linspace(0, 2 * math.pi, 13)[:-1]]))
        wc = 2 * hgt * math.tan(math.radians(D.CAMS[cam]["hfov"]) / 2)
        la = D.aspect(cam, E.FRAME_ASPECT) * wc / 2
        n = 2 * la * min(1.0 / E.DELTA_VIEW, E.FPS_MAX / v)
        p_in = math.erf(wc / 2 / (math.sqrt(2) * sd)) if sd > 0 else 1.0
        best = max(best, n * p_in)
    return t, int(k) * best


MR_CONFIRM_R = 12.0      # m: confirm orbit radius of a multirotor (under the canopy: _respond's orbit; above: same)
MR_CONFIRM_V = 1.0       # m/s


def mr_above_orbit(ex, ey, r=MR_CONFIRM_R):
    """confirm orbit of an above-only multirotor class (no under-canopy band, e.g. C2; lead 12-07, W21's dry run: the
    under-canopy orbit was clamped): two slow revolutions of radius r around the chip above the canopy (13 points, as
    the under-canopy orbit), hovering-speed nadir looks."""
    return [(ex + r * math.cos(a), ey + r * math.sin(a)) for a in np.linspace(0, 4 * np.pi, 13)]


def mr_above_confirm_model(w, i, est, sd=0.0, v=MR_CONFIRM_V, r=MR_CONFIRM_R):
    """(duration s from the orbit's first point, expected looks with the subject in the nadir footprint) of the above-
    canopy confirm orbit (mr_above_orbit at v): the planner / responder side of the executed orbit. Along the path,
    every DELTA_VIEW m (<= FPS_MAX / s) one look; the footprint (cross-track 2 h tan(hfov / 2), along-track 2 la,
    h = canopy top + ABOVE_CLEAR under the drone, yawed with the heading: World._look_above) contains the subject
    s = est + o, o ~ N(0, sd^2 I), with probability = product of the two axis-interval probabilities. Best camera."""
    from math import erf, sqrt
    pts = np.asarray(mr_above_orbit(est[0], est[1], r), float)
    seg = np.diff(pts, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    tot = float(L.sum())
    per_m = min(1.0 / E.DELTA_VIEW, E.FPS_MAX / v)
    s = np.arange(0.5, tot, 1.0)
    cum = np.r_[0.0, np.cumsum(L)]
    k = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(L) - 1)
    px = pts[k, 0] + seg[k, 0] * (s - cum[k]) / L[k]
    py = pts[k, 1] + seg[k, 1] * (s - cum[k]) / L[k]
    ux, uy = seg[k, 0] / L[k], seg[k, 1] / L[k]
    ex, ey = est[0] - px, est[1] - py
    a = -ex * uy + ey * ux                                     # cross-track offset of the estimate
    b = ex * ux + ey * uy                                      # along-track
    h = np.array([w.agl_for("above", x, y) for x, y in zip(px, py)])

    def interval(c, half):
        if sd <= 0:
            return (np.abs(c) < half).astype(float)
        z = sqrt(2) * sd
        return 0.5 * (np.vectorize(erf)((half - c) / z) - np.vectorize(erf)((-half - c) / z))
    best = 0.0
    for cam in w.cams_of(i):
        wc = 2 * h * math.tan(math.radians(D.CAMS[cam]["hfov"]) / 2)
        la = D.aspect(cam, E.FRAME_ASPECT) * wc / 2
        best = max(best, float(per_m * np.sum(interval(a, wc / 2) * interval(b, la))))
    return tot / v, best


def _RS():
    from optsearch.plan import respond
    return respond


class GreedyRate:
    def __init__(self, bands=("under", "above"), v_under=2.0, v_above=8.0, report=True, conf_report=0.5,
                 confirm=True, relay_r=600.0, spacing_under=30.0, spacing_above=40.0, horizon_blocks=60,
                 responder=False, p_confirm_lead=0.5, w_under=1.0, switch_s=30.0, claim_disc=0.1, t_exp=1.0,
                 rtb_margin=1.3, lead_r=1500.0, confirm_v=1.0, c_haz=0.0, lam=0.0, above_transit=False,
                 role_choice=False, recheck_min=None):
        """rule knobs (tuned by results/scripts/tune_rule.py; defaults = the hand-set rule): w_under multiplies the score
        of under-canopy blocks; switch_s is the band-change penalty in the time estimate; claim_disc the mass kept on
        blocks a teammate is searching; t_exp the exponent on time (mass x POD / t^t_exp); rtb_margin the return
        energy margin; lead_r the furthest teammate lead a searcher goes to confirm; confirm_v the confirm speed.
        c_haz prices the loss risk: t += c_haz x c_loss_s x P(loss on the under-canopy path to and through the block)
        (engine hazard: P_CRASH x hazard_per_m(min(v, v_safe), v_safe) x TORTUOSITY per straight metre). lam charges the
        sortie overhead by energy share: t += lam x (swap_s + flight home from the block) x E_action / E_pack.
        Both default 0 (the paper-world-v1 rule, bit for bit).
        above_transit: executor fix (W16's rollout.AboveTransit, applied to the rule and every comms baseline): an
        under-canopy plan (block or confirm) whose first waypoint is > XFER_MIN away is reached above the canopy when
        that is faster under the rule's own model (always from the ground / above; from under when 2 switch_s + d / v_above
        < d / v_under), and block_time prices under -> under legs the same way. Default off (paper-world-v1).
        role_choice: relay duty by station time (SYSTEM §13 I3). At reset the team keeps its number of relays (spec role
        'relay'), but the duty goes to the drones with the most station time per unit of search rate: score = (pack /
        holding power) / (best mean POD / t_search over its class view's bands); drones that cannot search (tether)
        take relay duty first, drones that cannot relay never do. Roles are set with World.set_role (store-and-forward
        reads them). Default off: DroneSpec.role decides (paper-world-v1)."""
        self.w_under, self.switch_s, self.claim_disc, self.t_exp = w_under, switch_s, claim_disc, t_exp
        self.rtb_margin, self.lead_r, self.confirm_v = rtb_margin, lead_r, confirm_v
        self.bands, self.vu, self.va = bands, v_under, v_above
        self.report, self.conf_report, self.confirm = report, conf_report, confirm
        self.relay_r, self.su, self.sa = relay_r, spacing_under, spacing_above
        self.hb = horizon_blocks
        self.use_resp, self.p_confirm_lead = responder, p_confirm_lead
        self.c_haz, self.lam = c_haz, lam
        self._ax = bool(above_transit)
        self.role_choice = bool(role_choice)
        self.recheck_min = recheck_min          # P(person) a rejected spot needs to be re-checked (None: p_confirm_lead)

    def reset(self, w):
        self.belief = Belief(w.prior)
        self._sense(w)
        vs = under_speed(w, self.vu) / E.TORTUOSITY                 # flown speed (World._move), straight-line rate
        self.t_search = {"under": block_mean((S.RES ** 2 / self.su) / np.maximum(vs, 0.2)) * BLK * BLK,
                         "above": np.full((NB, NB), (100.0 * 100.0 / self.sa) / self.va)}
        bx = (np.arange(NB) - NB / 2 + 0.5) * 100.0 - S.RES / 2
        self.BX, self.BY = np.meshgrid(bx, -bx)
        if self.c_haz or self.lam:
            self._risk_overhead_tables(w, vs * E.TORTUOSITY)
        self._views = {}
        self._cams0 = tuple(sorted({c for sp in w.team if sp.role == "searcher" for c in sp.cams})) or ("rgb",)
        self.mode = {}
        self.claim = ClaimBook(w)
        self._xpend = {}
        self.decided = set()
        self.tx_after = {}
        from optsearch.belief.team import TeamStatus
        self.TS = TeamStatus(w, C.team_radio_name(w))
        if self.use_resp:
            from optsearch.plan.respond import Responder
            self.R = Responder(w, C.team_radio_name(w), status=lambda i, j, w=w: self.gone(w, i, j))   # F4d (W16)
            if getattr(self, "review_priority", True):     # base orders the review queue by its P(true)
                w.review.score = lambda pkt, R=self.R, w=w: R.p_true(w.N, pkt)
            self.n_s = sum(1 for sp in w.team if sp.role == "searcher")
            self.R.rtb_e = lambda i, w=w: self.rtb_e(w, i)   # report scheduling's next-contact estimate
        if self.role_choice:
            self._assign_roles(w)
            if self.use_resp:
                self.n_s = sum(1 for i in range(w.N) if w.role_now[i] == "searcher")

    def _role(self, w, i):
        return w.role_now[i] if self.role_choice else w.team[i].role

    def _assign_roles(self, w):
        """role_choice: relay duty by station time per unit search rate (see __init__)."""
        n_rel = sum(1 for sp in w.team if sp.role == "relay")
        wind = w.cond.wind_band("above")
        forced, free = [], []
        for i in range(w.N):
            if w.team[i].role not in ("searcher", "relay"):
                continue                                         # anchors keep their role
            roles = w.af_of(i).roles
            if "searcher" not in roles:
                forced.append(i)
            elif "relay" in roles:
                hw = w.hover_w_of(i, wind)
                station = w.pack_j_of(i) / hw if hw > 0 else float("inf")
                v = self.view(w, i)
                rate = max((float(np.mean(v.pod[b])) / float(np.mean(v.t_search[b])) for b in v.bands), default=0.0)
                free.append((-station / max(rate, 1e-12), i))
        relays = set(forced) | {i for _, i in sorted(free)[:max(n_rel - len(forced), 0)]}
        for i in range(w.N):
            if w.team[i].role not in ("searcher", "relay"):
                continue
            role = "relay" if i in relays else "searcher"
            if role != w.role_now[i] and role in w.af_of(i).roles:
                w.set_role(i, role)

    # ---------------------------------------------------------------------------------------------------------
    def _sense(self, w):
        """block POD tables for the current conditions; re-read when the weather cycle changes a contrast class or
        day/night (Conditions.version)."""
        if getattr(self, "_cond_v", None) == w.cond.version and hasattr(self, "pod"):
            return
        self._cond_v = w.cond.version
        self.sm = SenseModel(w, v_under=self.vu, v_above=self.va)      # tables at the rule's (tuned) speeds
        self.pod = {"under": block_mean(self.sm.pod("under", self.su)), "above": block_mean(self.sm.pod("above", self.sa))}
        self._views = {}                                               # per-class views carry POD: rebuild

    # ---- per-class view (SYSTEM §13 I3) -----------------------------------------------------------------------------
    def view(self, w, i):
        """the rule's tables for drone i's class: namespace with vu, va (clamped to v_range_of(i)), bands (self.bands n
        bands_of(i)), pod[band], t_search[band] (at the class's cameras, speeds and vsafe_of(i)), su, sa, sm, and for the
        c_haz / lam knobs loss_m, len_search, p_band, t_home_blk, pack_i. Cached per (class key, cameras); rebuilt when
        the conditions change. The default class with the rule's cameras gets the policy object itself, so its view IS
        today's attributes, object for object (default fleets bit for bit)."""
        ck = getattr(w, "_ckey", None)
        if ck is None:
            return self
        cams = tuple(sorted(w.cams_of(i)))
        key = (ck(i), cams)
        if key[0] == E.DEFAULT_KEY and cams == self._cams0:
            return self
        v = self._views.get(key)
        if v is None:
            v = self._views[key] = self._make_view(w, i, cams)
        return v

    def _make_view(self, w, i, cams):
        from optsearch.world import flight as F
        lo, hi = w.v_range_of(i)
        af = w.af_of(i)
        vu, va = min(max(self.vu, lo), hi), min(max(self.va, lo), hi)
        ok = w.bands_of(i)
        bands = tuple(b for b in self.bands if b in ok) or tuple(b for b in ok if b in ("under", "above"))[:1]
        vsr = np.asarray(w.vsafe_of(i, 1.0), float)
        sm = SenseModel(w, cams=cams, v_under=vu, v_above=va, vsafe=vsr, v_max=hi)
        pod, t_search = {}, {}
        v_fly = under_speed(w, vu, vsr)
        sa = self.sa
        if "under" in bands:
            pod["under"] = block_mean(sm.pod("under", self.su))
            t_search["under"] = block_mean((S.RES ** 2 / self.su) / np.maximum(v_fly / E.TORTUOSITY, 0.2)) * BLK * BLK
        if "above" in bands:
            if af.fw is not None:
                # fixed-wing lanes: spacing >= 2 turn radii (a lane change is one 180 deg turn), each lane = 100 m + the
                # connector + two 90 deg turns at R (World._move: R dpsi / v, no progress, no looks)
                R = af.fw.turn_radius(va)
                sa = max(self.sa, 2.0 * R)
                n_l = len(np.arange(sa / 2, 100.0, sa))
                t_search["above"] = np.full((NB, NB), n_l * (100.0 + sa + math.pi * R) / va)
            else:
                t_search["above"] = np.full((NB, NB), (100.0 * 100.0 / self.sa) / va)
            pod["above"] = block_mean(sm.pod("above", sa))
        v = SimpleNamespace(key=(w._ckey(i), cams), vu=vu, va=va, bands=bands, pod=pod, t_search=t_search,
                            su=self.su, sa=sa, sm=sm, pack_i=int(i), loss_m=None, len_search=None, p_band=None,
                            t_home_blk=None)
        if self.c_haz or self.lam:
            v_cmd = np.minimum(vu, vsr)
            v.loss_m = block_mean(E.P_CRASH * np.asarray(F.hazard_per_m(v_cmd, np.maximum(vsr, 0.3)), float)
                                  * E.TORTUOSITY)
            v.len_search = {"under": 100.0 * 100.0 / self.su, "above": 100.0 * 100.0 / sa}
            v.p_band = {"under": block_mean(np.asarray(F.power_w(v_fly, af), float)),
                        "above": float(w.power_w_of(i, va, "above"))}
            v_home = 8.0 if af.fw is None else (af.fw.v_cruise if 8.0 < lo else min(8.0, hi))
            v.t_home_blk = np.hypot(self.BX, self.BY) / v_home
        return v

    def rtb_e(self, w, i):
        return C.return_energy(w, i, margin=self.rtb_margin)

    def block_time(self, dist, band, band_now, v=None):
        """(travel, travel + search) time to block(s) at distance dist in band, from band_now. v: a class view
        (view(w, i)); None = the default class (the policy's own tables)."""
        v = self if v is None else v
        v_tr = v.va if band == "above" or band_now != "under" else v.vu
        t_tr = dist / v_tr + (self.switch_s if band != band_now else 0.0)
        if self._ax and band == "under" and band_now == "under":     # executor: long legs over the canopy
            t_tr = np.where(dist > self.XFER_MIN, np.minimum(t_tr, 2 * self.switch_s + dist / v.va), t_tr)
        return t_tr, t_tr + v.t_search[band]

    # ---- above-canopy transfer executor (above_transit) ---------------------------------------------------------
    XFER_MIN = 150.0          # m: shorter legs are flown in the plan's band (W16 AboveTransit)

    def _go(self, w, i, plan, claim=None):
        """issue `plan`; with above_transit, a far under-canopy plan starts with an above-canopy leg to its first waypoint
        (the plan itself is issued on arrival, _xfer_arrived)."""
        d = w.drones[i]
        if self._ax and plan.band == "under":
            bx, by = d.believed
            v = self.view(w, i)
            dist = math.hypot(plan.wps[0][0] - bx, plan.wps[0][1] - by)
            if dist > self.XFER_MIN and (d.band != "under" or 2 * self.switch_s + dist / v.va < dist / v.vu):
                w.set_plan(i, E.Plan([plan.wps[0]], band="above", speed=v.va, sense=True, tag="xfer" + plan.tag))
                self._xpend[i] = (plan, claim)
                if claim is not None:
                    self._claim_set(w, i, claim, plan)
                return
        self._xpend.pop(i, None)
        w.set_plan(i, plan)
        if claim is not None:
            self._claim_set(w, i, claim, plan)

    def _xfer_arrived(self, w, i):
        """True if drone i just finished an above-canopy transfer leg and its pending plan was issued now. A pending plan
        is dropped when another plan replaced the transfer leg (RTB, report, reconnect)."""
        p = self._xpend.get(i)
        if p is None:
            return False
        d = w.drones[i]
        if d.plan is None or not d.plan.tag.startswith("xfer"):
            self._xpend.pop(i, None)
            return False
        if d.wp_i < len(d.plan.wps) or d.transit_s > 0:
            return False
        plan, claim = self._xpend.pop(i)
        w.set_plan(i, plan)
        if claim is not None:
            self._claim_set(w, i, claim, plan)
        return True

    def _claim_set(self, w, i, claim, plan=None):
        """record drone i's claim (ClaimBook) with the predicted end of its task, used by teammates out of contact:
        the plan's path from i's believed position at its speed (straight-line rate under the canopy), +50 % + 60 s."""
        t_end = None
        if plan is not None and plan.wps:
            bx, by = w.drones[i].believed
            pts = np.array([(bx, by)] + [tuple(p) for p in plan.wps], float)
            L = float(np.hypot(*np.diff(pts, axis=0).T).sum())
            v = max(plan.speed / (E.TORTUOSITY if plan.band == "under" else 1.0), 0.3)
            t_end = w.t + 1.5 * L / v + 60.0
        if isinstance(self.claim, ClaimBook):
            self.claim.set(i, claim, t_end)
        else:
            self.claim[i] = claim

    def claims_seen(self, w, i):
        """teammates' claims {j: claim} as node i knows them (ClaimBook.seen_by)."""
        return self.claim.seen_by(i) if isinstance(self.claim, ClaimBook) else \
            {j: c for j, c in self.claim.items() if j != i}

    def _in_xfer(self, d):
        return self._ax and d.plan is not None and d.plan.tag.startswith("xfer")

    def _risk_overhead_tables(self, w, v_fly):
        """per-block tables for the c_haz / lam knobs (SYSTEM §13; per drone class via vsafe_of once available)."""
        from optsearch.world import flight as F
        vsr = np.asarray(w.vsafe[1.0], float)
        v_cmd = np.minimum(self.vu, vsr)                          # engine hazard uses the commanded (capped) speed
        h = E.P_CRASH * np.asarray(F.hazard_per_m(v_cmd, np.maximum(vsr, 0.3)), float) * E.TORTUOSITY
        self.loss_m = block_mean(h)                               # P(loss) per straight metre under canopy
        self.len_search = {"under": 100.0 * 100.0 / self.su, "above": 100.0 * 100.0 / self.sa}
        self.p_band = {"under": block_mean(np.asarray(F.power_w(v_fly, w.af), float)),
                       "above": float(F.power_w(self.va, w.af))}
        self.t_home_blk = np.hypot(self.BX, self.BY) / 8.0        # return leg at the standard return speed
        self._w = w

    def _penalty(self, dist, band, band_now, t, v=None):
        """extra seconds from the c_haz and lam knobs (0 when both are 0); v: class view (None = default)."""
        v = self if v is None else v
        pen = 0.0
        if self.c_haz and band == "under":
            path = v.len_search["under"] + (dist if band_now == "under" else 0.0)
            pen = pen + self.c_haz * self._w.c_loss_s * (1.0 - np.exp(-v.loss_m * path))
        if self.lam:
            e_act = v.p_band[band] * t
            pk = self._w.pack_j if v is self else self._w.pack_j_of(v.pack_i)    # inf for a tether: no overhead
            pen = pen + self.lam * (self._w.cond.logistics.swap_s + v.t_home_blk) * e_act / max(pk, 1.0)
        return pen

    def block_score(self, mass, dist, band, band_now, v=None):
        """the rule's block score mass x POD / t^t_exp (x w_under under canopy); returns (score, t_travel, t).
        With c_haz / lam > 0 the time in the score carries the loss-risk and sortie-overhead terms (t returned raw).
        v: class view (view(w, i)); None = the default class."""
        v = self if v is None else v
        t_tr, t = self.block_time(dist, band, band_now, v)
        te = t + self._penalty(dist, band, band_now, t, v) if (self.c_haz or self.lam) else t
        sc = mass * v.pod[band] / (te if self.t_exp == 1.0 else te ** self.t_exp)
        return (sc * self.w_under if band == "under" else sc), t_tr, t

    def gone(self, w, i, j):
        """node i believes teammate j has failed (status filter)."""
        rule = getattr(self, "status", "filter")
        if rule == "filter":
            return self.TS.p_failed(i, j) > 0.5
        if rule == "never":
            return False
        if rule.startswith("timeout:"):                   # silence-timeout rule (B4 baseline)
            kn = w.know[i]
            return kn.last_contact[j] >= 0 and w.t - kn.last_contact[j] > float(rule.split(":")[1])
        raise ValueError(rule)

    def decide(self, w):
        self._sense(w)
        for i in range(w.N):
            self.TS.note_contact(i)
        if self.role_choice:
            searchers = [i for i in range(w.N) if w.role_now[i] == "searcher"]
        else:
            searchers = [i for i, sp in enumerate(w.team) if sp.role == "searcher"]
        for i, d in enumerate(w.drones):
            if not d.alive or w.t < d.swap_until:
                continue
            kn = w.know[i]
            if self.use_resp and d.held and self.R.sched:
                self.R.order_queue(i)                      # report scheduling (a): value-ordered chip queue
            if self._role(w, i) != "searcher":
                self._relay(w, i, searchers)
                continue
            if self.mode.get(i) == "rtb":
                if d.plan is None:
                    self.mode[i] = None
                else:
                    continue
            if d.band != "ground" and d.energy < self.rtb_e(w, i):
                self.mode[i] = "rtb"
                w.set_plan(i, E.Plan([(0.0, 0.0)], band="above", speed=8.0, sense=False, on_arrival="land", tag="rtb"))
                continue
            if self._ax and self._xfer_arrived(w, i):
                continue
            if self.use_resp:
                if self._respond(w, i):
                    continue
            # report: holding an undelivered confident detection and no route to the base
            elif self.report and d.held and max(p["conf"] for p in d.held) >= self.conf_report:
                if kn.last_contact[i] < w.t - 4 and self.mode.get(i) != "report":
                    bx, by = d.believed
                    self.mode[i] = "report"
                    w.set_plan(i, E.Plan([(bx, by)], band="above", speed=4.0, sense=False, tag="report"))
                    continue
            if self.mode.get(i) == "report":
                if (self.R.report_active(i) if self.use_resp else d.held):   # W16: release on the leg's chips / overrun
                    continue
                self.mode[i] = None
                d.plan = None
            if self.mode.get(i) == "confirm_tx" and d.plan is not None and d.plan.tag.startswith("confirm") \
                    and d.wp_i >= len(d.plan.wps):
                self.mode[i] = "report"
                w.set_plan(i, E.Plan([self.tx_after[i]], band="above", speed=8.0, sense=False, tag="report"))
                continue
            # confirm a known unresolved lead (not one already confirmed by a teammate's plan)
            if self.confirm and (d.plan is None or not d.plan.tag.startswith("confirm")) and not \
                    (self._in_xfer(d) and d.plan.tag.startswith("xferconfirm")):
                lead = self._lead_for(w, i)
                if lead is not None:
                    ex, ey = lead["est"]
                    plan = self._confirm_plan(w, i, ex, ey, f"confirm{lead['id']}", sd=lead["sd"])
                    if self._ax:
                        self._go(w, i, plan, ("lead", lead["id"]))
                    else:
                        w.set_plan(i, plan)
                        self._claim_set(w, i, ("lead", lead["id"]), plan)
                    continue
            if d.plan is None or (d.wp_i >= len(d.plan.wps) and d.transit_s <= 0):
                self._search(w, i)

    def _respond(self, w, i):
        """planner component: choose continue / transmit / confirm(+transmit) for a newly held detection."""
        d = w.drones[i]
        new = [p for p in d.held if p["id"] not in self.decided]
        if not new or self.mode.get(i) in ("report", "confirm_tx"):
            return False
        pkt = max(new, key=lambda p: p["conf"])
        for p in new:
            self.decided.add(p["id"])
        choice, info = self.R.choose(i, pkt, self.n_s)
        if choice == "transmit":
            self.mode[i] = "report"
            w.set_plan(i, E.Plan([info["xy_tx"]], band="above", speed=8.0, sense=False, tag="report"))
            return True
        if choice.startswith("confirm"):
            ex, ey = pkt["est"]
            w.set_plan(i, self._confirm_plan(w, i, ex, ey, f"confirm{pkt['id']}"))
            self._claim_set(w, i, ("lead", pkt["id"]), w.drones[i].plan)
            if choice.endswith("transmit"):
                self.mode[i] = "confirm_tx"; self.tx_after[i] = info["xy_tx"]
            return True
        return False

    def _confirm_plan(self, w, i, ex, ey, tag, sd=None):
        """confirm plan of drone i at (ex, ey), by class (planner and responder confirm models agree: respond.confirm_model):
        fixed wing: racetrack re-overflight (fw_confirm_model); a multirotor class without the under-canopy band: the
        above-canopy orbit (mr_above_orbit, mr_above_confirm_model); otherwise the under-canopy pattern -- a teammate's
        lead (sd given): rings at 0.3 / 0.7 / 1 x r, r = sd clipped to 10-60 m, at confirm_v; own chip: the 12 m, 1 m/s
        orbit (respond.CONFIRM_S / CONFIRM_LOOKS)."""
        if getattr(w, "is_fixed_wing", None) is not None and w.is_fixed_wing(i):
            return self._fw_reoverfly(w, i, ex, ey, tag)
        bands = w.bands_of(i) if hasattr(w, "bands_of") else ("under", "above")
        if "under" not in bands:
            return E.Plan(mr_above_orbit(ex, ey), band="above", speed=MR_CONFIRM_V, tag=tag)
        if sd is not None:
            r = min(max(sd, 10.0), 60.0)
            wps = [(ex + r * math.cos(a) * f, ey + r * math.sin(a) * f)
                   for f in (0.3, 0.7, 1.0) for a in np.linspace(0, 2 * np.pi, 7)[:-1]]
            return E.Plan(wps, band="under", speed=self.confirm_v, tag=tag)
        orb = [(ex + MR_CONFIRM_R * math.cos(a), ey + MR_CONFIRM_R * math.sin(a)) for a in np.linspace(0, 4 * np.pi, 13)]
        return E.Plan(orb, band="under", speed=MR_CONFIRM_V, tag=tag)

    @staticmethod
    def _fw_reoverfly(w, i, ex, ey, tag, k=None):
        """fixed-wing confirm (nadir-fixed payload: an orbit at the turn radius never has the chip in the footprint):
        racetrack re-overflights at v_min (fw_racetrack). Lane heading: the drone's current leg if it has one ahead,
        else the direction from its believed position to the chip."""
        d = w.drones[i]
        bx, by = d.believed
        p = d.plan
        if p is not None and d.wp_i < len(p.wps) and math.hypot(p.wps[d.wp_i][0] - bx, p.wps[d.wp_i][1] - by) > 1.0:
            hd = math.atan2(p.wps[d.wp_i][1] - by, p.wps[d.wp_i][0] - bx)
        elif math.hypot(ex - bx, ey - by) > 1.0:
            hd = math.atan2(ey - by, ex - bx)
        else:
            hd = 0.0
        fw = w.af_of(i).fw
        wps = fw_racetrack(fw, ex, ey, hd, FW_PASSES if k is None else k)
        return E.Plan(wps, band="above", speed=fw.v_min, tag=tag)

    def _lead_for(self, w, i):
        # nearest teammate lead that passes the filter, if within lead_r. Leads are walked in distance order and the
        # (expensive) P(true) filter is evaluated lazily: same choice as filtering all leads first.
        kn = w.know[i]
        taken = {c[1] for j, c in self.claims_seen(w, i).items() if c[0] == "lead"}
        bx, by = w.drones[i].believed
        leads = Belief.leads(kn)                          # (W29: computed once; was re-listed per candidate below)
        cand = sorted(((math.hypot(p["est"][0] - bx, p["est"][1] - by), n, p) for n, p in enumerate(leads)
                       if p["src"] != i and p["id"] not in taken), key=lambda z: (z[0], z[1]))
        lead_xy = None
        if GB.RECHECK_REJECTED and self.use_resp and hasattr(self.R, "spot_posterior"):
            n0 = len(cand)
            cand = sorted(cand + [(math.hypot(p["est"][0] - bx, p["est"][1] - by), n0 + n, p)
                                  for n, p in enumerate(self._rejected_spots(w, i)) if p["id"] not in taken],
                          key=lambda z: (z[0], z[1]))
        for dist, _, p in cand:
            if dist > self.lead_r:
                return None
            if p.get("rejected"):
                if self._recheck_p(w, i, p) >= (self.p_confirm_lead if self.recheck_min is None else self.recheck_min):
                    return p
                continue
            if self.use_resp and _RS().LEAD_VALUE:            # value rule (W16, respond.LEAD_VALUE; default off)
                if lead_xy is None:                       # W29: one array of the known leads' estimates (was an
                    lead_xy = np.array([q["est"] for q in leads], float).reshape(-1, 2)   # O(L) Python loop per lead)
                n_known = int(np.count_nonzero(np.hypot(lead_xy[:, 0] - p["est"][0], lead_xy[:, 1] - p["est"][1]) < 30.0))
                b, c = self.R.lead_value(i, p, self._t_detour(w, i, p, dist), self._pos_rate(w, i), n_known=n_known)
                if b > c:
                    return p
                continue
            if (self.R.p_true(i, p) >= self.p_confirm_lead) if self.use_resp else (p["conf"] >= 0.3):
                return p
        return None

    def _t_detour(self, w, i, p, dist):
        """travel time to a lead (block_time's travel part, band switch included): under canopy for a multirotor's
        confirm, above for a fixed wing's re-overflight."""
        band = "above" if (getattr(w, "is_fixed_wing", None) is not None and w.is_fixed_wing(i)) else "under"
        v = self.view(w, i)
        if band not in v.t_search:
            band = v.bands[0]
        t_tr, _ = self.block_time(np.float64(dist), band, w.drones[i].band, v)
        return float(t_tr)

    def _pos_rate(self, w, i):
        """drone i's best block value per second now (POS / s): max over its bands of mass x POD / t (t = travel +
        search, block_time; t_exp = 1), claimed blocks discounted as in _search. Cached per (drone, t)."""
        c = self.__dict__.setdefault("_pr_cache", {})
        hit = c.get(i)
        if hit is not None and hit[0] == w.t:
            return hit[1]
        d = w.drones[i]
        b, _ = self.belief.posterior(w.know[i], w.t)
        mass = block_sum(b)
        for j, cl in self.claims_seen(w, i).items():
            if cl[0] == "blk" and not self.gone(w, i, j):
                mass[cl[1]] *= self.claim_disc
        bx, by = d.believed
        dist = np.hypot(self.BX - bx, self.BY - by)
        v = self.view(w, i)
        best = 0.0
        for band in v.bands:
            _, t = self.block_time(dist, band, d.band, v)
            best = max(best, float(np.max(mass * v.pod[band] / t)))
        c[i] = (w.t, best)
        return best

    # ---- re-check rejected leads (belief.grid.RECHECK_REJECTED) -------------------------------------------------------
    def _rejected_spots(self, w, i):
        """node i's rejected spots as pseudo-leads, incremental: each rejected chip's spot prior p0 (memory-off P(true),
        Responder.p_true) is computed once, when node i first knows of the rejection, together with node i's look-log
        miss at its cell then; spots (Responder.rejected_radius clusters seeded in p0 order, as rejected_leads) and their
        P(person | rejections) (Responder.spot_posterior, W16's formula) are rebuilt only when a new rejection arrives.
        Later looks enter through _recheck_p (miss since the seed's p0)."""
        kn = w.know[i]
        st = self.__dict__.setdefault("_rej_state", {}).get(i)
        if st is None:
            st = self._rej_state[i] = dict(p0={}, base={}, n=-1, spots=[])
        rej = [k for k, ok in kn.reviewed.items() if not ok and k in kn.dets]
        if len(rej) == st["n"]:
            return st["spots"]
        R, M = self.R, None
        for k in rej:
            if k in st["p0"]:
                continue
            o = kn.dets[k]
            R._nomem = True
            try:
                st["p0"][k] = R.p_true(i, dict(o, cam=o.get("cam", "rgb"), band=o.get("band", "under")))
            finally:
                R._nomem = False
            if M is None:
                M = kn.miss()
            r, c = S.Site.xy_cell(*o["est"])
            st["base"][k] = float(M[min(max(r, 0), S.N - 1), min(max(c, 0), S.N - 1)])
        order = sorted(rej, key=lambda k: -st["p0"][k])         # seeds in p0 order (stable, as rejected_leads)
        P = np.array([kn.dets[k]["est"] for k in order], float).reshape(-1, 2)
        SD = np.array([kn.dets[k]["sd"] for k in order], float)
        rad0 = R.rejected_radius(dict(sd=0.0), dict(sd=0.0))      # Responder.rejected_radius, vectorised below
        left = np.arange(len(order))
        cache = st.setdefault("post", {})
        spots = []
        while left.size:
            j0 = left[0]
            rad = np.maximum(rad0, 2.0 * np.hypot(SD[left], SD[j0]))
            inn = np.hypot(P[left, 0] - P[j0, 0], P[left, 1] - P[j0, 1]) <= rad
            near_j, left = left[inn], left[~inn]
            near = [kn.dets[order[j]] for j in near_j]
            o0 = near[0]
            k0 = o0["id"]
            ck = (k0, frozenset(o["id"] for o in near))
            if ck not in cache:                                    # P(person | rejections) per cluster membership
                cache[ck] = R.spot_posterior(i, near, st["p0"][k0])
            pi, po = cache[ck]
            t0 = max(o["t"] for o in near) + D.T_PASS
            spots.append(dict(est=tuple(o0["est"]), sd=float(o0["sd"]), p_person=pi, p_object=po, n=len(near),
                              ids=[o["id"] for o in near], p0=st["p0"][k0], base=st["base"][k0],
                              id=f"rej{min(o['id'] for o in near)}", src=-1, conf=0.0, rejected=True, t0=t0))
        st["n"], st["spots"] = len(rej), spots
        return spots

    def _recheck_p(self, w, i, sp):
        """P(person at the rejected spot) after the looks node i made there since the seed's p0 was computed: prior
        p_person, likelihood of the later misses exp(M_now - M_then) at the seed cell (look log: log P(miss | person))."""
        r, c = S.Site.xy_cell(*sp["est"])
        r, c = min(max(r, 0), S.N - 1), min(max(c, 0), S.N - 1)
        m = math.exp(min(float(w.know[i].miss()[r, c]) - sp["base"], 0.0))
        p = sp["p_person"]
        return p * m / (p * m + (1.0 - p) + 1e-12)

    def _search(self, w, i):
        d = w.drones[i]
        b, _ = self.belief.posterior(w.know[i], w.t)
        mass = block_sum(b)
        for j, c in self.claims_seen(w, i).items():
            if c[0] == "blk" and not self.gone(w, i, j):
                mass[c[1]] *= self.claim_disc
        bx, by = d.believed
        dist = np.hypot(self.BX - bx, self.BY - by)
        best, arg = -1.0, None
        v = self.view(w, i)
        for band in v.bands:
            score, _, _ = self.block_score(mass, dist, band, d.band, v)
            k = np.unravel_index(np.argmax(score), score.shape)
            if score[k] > best:
                best, arg = score[k], (band, k)
        band, (r, c) = arg
        x0, y0 = self.BX[r, c] - 50, self.BY[r, c] - 50
        sp = v.su if band == "under" else v.sa
        wps = C.boustrophedon(x0, y0, x0 + 100, y0 + 100, sp, vertical=bool((r + c) % 2))
        plan = E.Plan(wps, band=band, speed=v.vu if band == "under" else v.va, tag=f"blk{r},{c}{band[0]}")
        if self._ax:
            self._go(w, i, plan, ("blk", (r, c)))
            return
        w.set_plan(i, plan)
        self._claim_set(w, i, ("blk", (r, c)), plan)

    def _relay(self, w, i, searchers):
        d = w.drones[i]
        if d.band != "ground" and d.energy < self.rtb_e(w, i):
            if d.plan is None or d.plan.on_arrival != "land":
                w.set_plan(i, E.Plan([(0.0, 0.0)], band="above", speed=8.0, sense=False, on_arrival="land", tag="rtb"))
            return
        if d.plan is not None and d.plan.on_arrival == "land":
            return
        if getattr(w, "is_tether", None) is not None and w.is_tether(i):    # tethered relay: static at the base
            if d.plan is None:
                w.set_plan(i, E.Plan([(0.0, 0.0)], band="above", speed=1.0, sense=False, on_arrival="hover",
                                     tag="relay"))
            return
        kn = w.know[i]
        pos = [kn.last_pos[j] for j in searchers if kn.last_contact[j] >= 0 and not self.gone(w, i, j)]
        if pos:
            cx, cy = np.mean(pos, axis=0)
        else:
            cx, cy = 0.0, 60.0
        r = math.hypot(cx, cy)
        if r > self.relay_r:
            cx, cy = cx * self.relay_r / r, cy * self.relay_r / r
        if d.plan is None or w.t % 60 == 0:
            w.set_plan(i, E.Plan([(float(cx), float(cy))], band="above", speed=8.0, sense=True,
                                 on_arrival="perch" if w.team[i].perch else "hover", tag="relay"))
