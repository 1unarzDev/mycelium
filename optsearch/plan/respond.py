"""Glimpse response planner (SYSTEM.md §5; owner #20). When a searcher holds an undelivered detection it chooses,
by expected cost under its own knowledge and the link model's predictions:
  continue           keep its plan; deliver at the first point on the plan with a predicted link
  transmit(p)        go to transmit point p (climb out where possible, fly above the canopy to p): p is the cheapest
                     point in a 600 m disc whose predicted link to the base or a known relay is up with prob >= P_TX
  confirm+X          slow orbit over the reported position first (more chips for review), then X
Cost J = P(true) * E[time to actionable | true] + (1 - P(true)) * (searcher time lost) / N_searchers,
E[time | true] = T_deliver + T_review + (1 - P(review ok))^n_chips * V_FAIL.
P(true) = Bayes on the detection confidence: prior from the posterior mass near the reported position x the per-look
detection probability, against the false-alarm rate. Everything uses node knowledge and predictions, never truth."""
import functools
import math

import numpy as np

from optsearch.belief.grid import Belief
from optsearch.plan import common as C, model as M
from optsearch.sim import engine as E
from optsearch.world import detect as D, flight as F, radio as R, review as RV, site as S

P_TX = 0.7            # predicted link probability that counts as a transmit point
# P(true) model behind the review-queue priority and the glimpse / confirm decisions (W16 12-06):
#  'v1' (default, paper-world-v1): mass in a window around the estimate x p_track(per-look p inferred from conf) x
#       conf likelihood, against the confirmed FA rate per look x conf likelihood;
#  'v2': rate ratio per metre flown: posterior density at the estimate x the camera's track-level sweep width there
#       (planner SenseModel) x conf likelihood, against confirmed FAs per look x looks per metre x conf likelihood.
P_TRUE_MODEL = "v1"
# Reviewer memory (W16 12-06; off by default): a chip within REV_MEMORY_M (or 2 combined position sd, if larger) of
# chips the operator rejected is scored with what those rejections say about that spot. Hypotheses for the spot: the
# person (prior p0 = the most person-like rejected chip's score without memory), a persistent clutter object
# ((1 - p0) s_p) or transient FAs only ((1 - p0)(1 - s_p)); likelihood of n rejections (1 - recall_h)^n vs
# (1 - fa_h)^n, and of n co-located chips under transients only eps^(n-1), eps = background FA chance in the memory disc
# per look / (that + the source's re-fire rate). The new chip then has P(person) mixed into its window mass and an
# object's re-fire rate per look in view (p_c / looks per pass, world clutter model, W20) added to the FA rate. The miss
# risk is priced: a rejected chip may have been the person (31 % of true chips are rejected), which raises later chips
# there; with s_p = 0 that is all memory does. Applies to every policy (p_true is the team's one posterior).
REV_MEMORY_M = None
# W23 fixes (W16 12-06), on by default; all False = paper-world-v1 responder (equivalence runs):
XFER_PRICE = True       # F2: transmit / continue priced with the chip queue's transfer time; transmit starts a report leg
REPORT_RELEASE = True   # F2: a report leg ends when its chips are through or it overruns (report_active)
RELAY_FILTER = True     # F4d: relays = role_now relay / anchor not believed failed (else: spec role, heard once)
# Report scheduling (W30 12-07; pipeline flag REPORT_SCHED, read when a Responder is built; eval_final PIPE key
# 'report_sched', applied to every family; default off = the responder as before). Three parts, all from quantities
# the planner already has, no new knobs:
#  (a) value-ordered queue: a drone sends its held chips in descending P(true) (the responder's score at first sight),
#      so a transmit leg waits only for chips worth more than the one it was started for (was: FIFO behind every
#      earlier chip; at thr 0.25 a LoRa searcher holds 5-55 chips of P(true) ~1e-4);
#  (b) the continue option always exists: with no plan left (between blocks, the moment most chips are decided) it is
#      "resume searching, deliver at the next predicted contact" = sortie energy left over the planner's return
#      reserve at hover power + flight home (was: transmit was the only option, so ~20 legs per LoRa mission were
#      started for chips of P(true) ~1e-4);
#  (c) a report leg is a stopping decision: at the transmit point it stays while
#      t_stay (P + (1 - P)/N) <= P td_alt   (choose()'s transmit-vs-continue comparison on the remaining part),
#      with t_stay = bytes still ahead of the leg's most valuable chip / the goodput the drone has measured since it
#      arrived (shared airtime included), td_alt = choose()'s continue delivery time; the ratio measured / predicted
#      transfer time of a leg released this way prices the next choose() (x_tx, x_cont) for that drone (replaces
#      REPORT_SLACK / REPORT_PAD_S for these legs). With HaLow a leg drains within one link slot, so (c) rarely acts.
#  Reach: (a) runs in GreedyRate.decide, _CommsGreedy.decide and Lawnmower.decide (every family with a responder; mow
#  with its review-score responder); (b) and (c) live in choose() / report_active(), which only the rule and the
#  rollouts over it call. The comms baselines keep their own report mechanic (Connected's report hover, Rendezvous'
#  and ReturnRule's reconnect legs); under the flag those end once no held chip is at or above conf_report (the
#  report trigger) instead of draining every held chip (_CommsGreedy._must_drain); the rest go at the next contact.
REPORT_SCHED = False


def exp_goodput(rad, pl_db):
    """expected goodput (bps) over a link of median path loss pl_db, under the distribution Radio.p_up integrates
    (shadow N(0, sigma) + fade N(0, step_fade) + burst_db at its stationary share; mode = fastest whose budget closes
    with margin_db, Radio.goodput). 0-goodput (down) outcomes count as 0."""
    from scipy.special import ndtr
    pl = np.asarray(pl_db, float)
    thr = rad.ptx_dbm + 2 * rad.g_ant_dbi - rad.margin_db
    sd = math.hypot(rad.sigma_db, rad.step_fade_db)
    out, p_prev = np.zeros_like(pl), np.zeros_like(pl)
    for bps, sens in rad.modes:                                    # best first: closing thresholds grow
        L = thr - sens
        p_k = (1.0 - rad.p_bad) * ndtr((L - pl) / sd) + rad.p_bad * ndtr((L - rad.burst_db - pl) / sd)
        out += bps * np.maximum(p_k - p_prev, 0.0)
        p_prev = np.maximum(p_k, p_prev)
    return out


def clutter_params(w):
    """s_p, the world's persistent share of confirmed FAs (World.clutter_share, W20 world v1.1); 0 = transient false
    alarms only (paper-world-v1, or a world without the clutter model)."""
    return float(getattr(w, "clutter_share", 0.0) or 0.0)


def _mod(cam):
    f = getattr(D, "mod_of", None)
    return f(cam) if f is not None else ("thermal" if "thermal" in cam else "rgb")


# Lead confirmation by value (W16 12-06; off by default, the rule's p_confirm_lead threshold stays): a searcher goes to
# confirm a teammate's lead iff P(person) x dP(accepted | its extra chips) > the POS it would have gained searching in
# the time the detour takes (the planner's current best-block POS rate x detour s). Both sides are probability of
# finding the subject, so the objective's V_MISS_S scale cancels.
LEAD_VALUE = False
V_FAIL = 900.0        # extra time if review rejects every chip (go back, re-find, re-deliver) (ASSUMED)
CONFIRM_S = 90.0
CONFIRM_LOOKS = 20.0  # independent looks at the subject during one confirm orbit (12 m radius, 1 m/s, ~1/4 in view)


def _beta_pdf(x, a, b):
    x = min(max(x, 1e-9), 1 - 1e-9)
    return math.exp((a - 1) * math.log(x) + (b - 1) * math.log1p(-x) + math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b))


_PS = np.linspace(0.05, 0.6, 12)


@functools.lru_cache(maxsize=65536)
def conf_lik(c, true):
    """likelihood of confidence c under the engine's score model (Beta(2+6p,3) true, Beta(2,4) false); p integrated
    over U(0.05, 0.6) for true detections."""
    if true:
        return float(np.mean([_beta_pdf(c, 2 + 6 * p, 3) for p in _PS]))
    return _beta_pdf(c, 2, 4)


def p_look_from_conf(c):
    return float(np.clip((5 * c - 2) / (6 - 6 * c), 0.02, 0.9))


class Responder:
    def __init__(self, w, radio=None, status=None):
        """radio: None = each drone's own radio (spec.radio; the default team radio is HaLow). status(i, j) -> True
        when node i believes teammate j has failed (the planner's TeamStatus filter, GreedyRate.gone); None = no
        filter. Relays are those the planner has assigned the relay role (World.role_now)."""
        self.w = w
        self.radio = radio
        self.rad = R.RADIOS[radio or C.team_radio_name(w)]
        self.status = status
        self.rep = {}                      # drone -> report leg in progress (report_start / report_active)
        self.share = {}                    # drone -> measured / predicted transfer time of its last leg (sched)
        self.sched = bool(REPORT_SCHED)    # report scheduling (module note)
        self.belief = Belief(w.prior)
        ang = np.linspace(0, 2 * np.pi, 13)[:-1]
        rr = np.array([0.0, 150.0, 300.0, 450.0, 600.0])
        self.ring = np.array([(r * math.cos(a), r * math.sin(a)) for r in rr for a in (ang if r > 0 else [0.0])])

    # ---- predictions ------------------------------------------------------------------------------------------
    def rad_of(self, i):
        """drone i's radio (links from i use the sender's radio, World._links)."""
        if self.radio is None and 0 <= i < self.w.N:
            return R.RADIOS[getattr(self.w.team[i], "radio", "halow")]
        return self.rad

    def relays_known(self, i):
        """relays node i can count on: assigned the relay / anchor role (World.role_now, else spec), heard at least once,
        and not believed failed by the planner's status filter (W23 F4d). [(j, x, y, hover height)] at last known xy."""
        w, kn = self.w, self.w.know[i]
        roles = getattr(w, "role_now", None) if RELAY_FILTER else None
        out = []
        for j, sp in enumerate(w.team):
            role = roles[j] if roles is not None else sp.role
            if role not in ("relay", "anchor") or kn.last_contact[j] < 0 or (j == i and RELAY_FILTER):
                continue
            if RELAY_FILTER and self.status is not None and self.status(i, j):
                continue
            rx, ry = map(float, kn.last_pos[j])
            r_, c_ = S.Site.xy_cell(rx, ry)
            out.append((j, rx, ry, float(w.canopy_top[r_, c_]) + E.ABOVE_CLEAR))
        return out

    def p_link(self, xy, agl, i):
        """predicted P(up) from points xy at height agl to the base or any relay node i can count on."""
        w = self.w
        rad = self.rad_of(i)
        xy = np.atleast_2d(xy)
        best = rad.p_up(w.links.path_loss(xy, agl, [[0.0, 0.0]], E.BASE_MAST))
        for _, rx, ry, h in self.relays_known(i):
            best = np.maximum(best, rad.p_up(w.links.path_loss(xy, agl, [[rx, ry]], h)))
        return best

    def t_transfer(self, i, xy, agl, nbytes):
        """predicted time (s) to send nbytes from xy at height agl: bytes x airtime per byte on the cheapest route,
        direct to the base or via one relay node i counts on (every hop re-sends: sum_h 8 / E[goodput_h], the engine's
        airtime accounting, World._airtime_budgets). The airtime share with other senders is not known to the node
        and not priced (a lone sender's time; a lower bound when teammates also hold chips)."""
        if nbytes <= 0:
            return 0.0
        w = self.w
        rad = self.rad_of(i)
        xy = np.atleast_2d(np.asarray(xy, float))[:1]
        cost = 8.0 / max(float(exp_goodput(rad, w.links.path_loss(xy, agl, [[0.0, 0.0]], E.BASE_MAST))[0]), 1e-9)
        for j, rx, ry, h in self.relays_known(i):
            rj = R.RADIOS[getattr(w.team[j], "radio", "halow")] if self.radio is None else rad
            g1 = float(exp_goodput(rad, w.links.path_loss(xy, agl, [[rx, ry]], h))[0])
            g2 = float(exp_goodput(rj, w.links.path_loss(np.array([[rx, ry]]), h, [[0.0, 0.0]], E.BASE_MAST))[0])
            cost = min(cost, 8.0 / max(g1, 1e-9) + 8.0 / max(g2, 1e-9))
        return float(nbytes * cost)

    def bytes_ahead(self, i, pkt):
        """bytes drone i must send to deliver pkt: its held chips are sent in order (World._links), pkt included."""
        tot = 0.0
        for q in self.w.drones[i].held:
            tot += float(q.get("bytes", 0.0)) - float(q.get("sent", 0.0))
            if q is pkt:
                break
        return tot

    # ---- report leg (W23 F2) -------------------------------------------------------------------------------------
    REPORT_SLACK = 2.0     # a report leg is abandoned (search resumes, evidence held) after REPORT_SLACK x its
    REPORT_PAD_S = 60.0    # predicted duration + REPORT_PAD_S s

    rtb_e = None           # callable i -> the planner's return energy reserve (J), set by GreedyRate

    def report_start(self, i, pkt=None, t_pred=None, t0=None, **kw):
        """drone i commits to a report leg for pkt (and the chips ahead of it; None = everything it holds now).
        kw (report scheduling): pt, td_alt, n of the choose() decision."""
        ids = []
        for q in self.w.drones[i].held:
            ids.append(q["id"])
            if q is pkt:
                break
        self.rep[i] = dict(ids=set(ids), t0=float(self.w.t if t0 is None else t0), t_pred=t_pred, **kw)

    # ---- report scheduling (W30; Responder.sched) -------------------------------------------------------------------
    def pt_cached(self, i, pkt):
        """P(true) of a held chip, scored once by its holder at first sight (queue order key)."""
        c = self.__dict__.setdefault("_ptc", {})
        k = pkt["id"]
        if k not in c:
            c[k] = float(self.p_true(i, pkt))
        return c[k]

    def order_queue(self, i):
        """(a): drone i's held chips in descending P(true) (stable; partly sent chips keep their sent bytes)."""
        h = self.w.drones[i].held
        if len(h) > 1:
            h.sort(key=lambda q: -self.pt_cached(i, q))

    def next_contact(self, i):
        """(b): (time, xy, agl) of delivery when drone i resumes searching with no plan: the rest of its sortie (energy
        over the planner's return reserve at hover power, a long-sortie side estimate) + the flight home (as
        continue_point's no-link case)."""
        w = self.w; d = w.drones[i]
        bx, by = d.believed
        t_home = (E.UNDER_AGL + 20) / E.V_CLIMB + math.hypot(bx, by) / 8.0
        e_left = float(d.energy) - (float(self.rtb_e(i)) if self.rtb_e is not None else 0.0)
        return max(e_left, 0.0) / max(float(w.hover_w_of(i)), 1e-9) + t_home, (0.0, 0.0), 40.0

    def _outstanding(self, i):
        return sum(float(q.get("bytes", 0.0)) - float(q.get("sent", 0.0)) for q in self.w.drones[i].held)

    def _sched_active(self, i, r, rem):
        """(c): keep hovering at the transmit point? (see the module note)."""
        w = self.w; d = w.drones[i]
        if d.plan is None or not d.plan.tag.startswith("report") or d.wp_i < len(d.plan.wps) or d.transit_s > 0:
            return True                                    # still flying to the transmit point
        out = self._outstanding(i)
        if "t_arr" not in r:
            r.update(t_arr=float(w.t), b_arr=out)
            return True
        el = float(w.t) - r["t_arr"]
        if el < E.DT_LINK:
            return True
        sent = max(r["b_arr"] - out, 0.0)
        k = max(rem, key=lambda q: self.pt_cached(i, q))
        need = self.bytes_ahead(i, k)
        t_stay = need * el / sent if sent > 0 else float("inf")
        pt, n = self.pt_cached(i, k), max(r.get("n", 1), 1)
        if t_stay * (pt + (1.0 - pt) / n) <= pt * r["td_alt"]:
            return True
        agl = float(d.agl)
        pred = self.t_transfer(i, d.believed, agl, sent if sent > 0 else need)
        if pred > 0:                                       # measured / predicted transfer time (shared airtime)
            self.share[i] = el / pred if sent > 0 else max(el / pred, self.share.get(i, 1.0))
        return False

    def report_active(self, i):
        """keep flying the report leg? Until the chips it was started for are delivered (chips found later do not
        extend it), or until it overruns REPORT_SLACK x its predicted duration + REPORT_PAD_S (the link cannot drain
        the queue: search resumes with the evidence held; it goes at the next contact). A leg started without
        report_start (legacy rule paths) runs until nothing is held, as before."""
        d = self.w.drones[i]
        r = self.rep.get(i)
        if not d.held:
            self.rep.pop(i, None)
            return False
        if r is None or not REPORT_RELEASE:
            return True
        if not any(q["id"] in r["ids"] for q in d.held):
            self.rep.pop(i, None)
            return False
        if self.sched and "td_alt" in r:
            if self._sched_active(i, r, [q for q in d.held if q["id"] in r["ids"]]):
                return True
            self.rep.pop(i, None)
            return False
        if r["t_pred"] is not None and self.w.t - r["t0"] > self.REPORT_SLACK * r["t_pred"] + self.REPORT_PAD_S:
            self.rep.pop(i, None)
            return False
        return True

    def _post(self, i):
        """node i's posterior, cached per (node, time, knowledge version)."""
        w = self.w
        kn = w.know[i]
        key = (i, w.t, tuple(kn.m))
        c = getattr(self, "_pc", {})
        if key not in c:
            if len(c) > 64:
                c.clear()
            c[key] = self.belief.posterior(kn, w.t)[0]
            self._pc = c
        return c[key]

    def p_true(self, i, pkt):
        if P_TRUE_MODEL == "v2":
            return self.p_true_v2(i, pkt)
        w = self.w
        b = self._post(i)
        r, c = S.Site.xy_cell(*pkt["est"])
        rad = max(1, int(math.ceil(max(pkt["sd"], 10.0) / S.RES)))
        mass = float(b[max(r - rad, 0):r + rad + 1, max(c - rad, 0):c + rad + 1].sum())
        pl = p_look_from_conf(pkt["conf"])
        cam, band = pkt.get("cam", "rgb"), pkt.get("band", "under")
        band = band if band in ("under", "above") else "under"
        # the FA rate depends on the cover of the cell the reporting drone flew over (engine _look_above: the drone's own
        # nadir cell), so use the reporter's believed position at detection (pkt['pos']); packets without it: est
        pr, pc = S.Site.xy_cell(*pkt["pos"]) if pkt.get("pos") is not None else (r, c)
        cov = float(w.site.cells["cover"][min(max(pr, 0), w.site.cells["cover"].shape[0] - 1),
                                          min(max(pc, 0), w.site.cells["cover"].shape[1] - 1)])
        lam_f = D.fa_confirmed_per_look(cam, band, cov)   # same confirmed-track FA model as the engine (truth)
        pi, df = self._memory(i, pkt, lam_f, cam, band, (pr, pc))
        lam_f = lam_f + df
        mass = pi + (1.0 - pi) * mass             # reviewer memory: P(the person is at a rejected spot here)
        pl = float(D.p_track(pl))                 # both sides at track level
        lam_t = mass * pl                         # per-look chance of a confirmed true track in this window
        lt, lf = conf_lik(pkt["conf"], True), conf_lik(pkt["conf"], False)
        return lam_t * lt / (lam_t * lt + lam_f * lf + 1e-12)

    def _view_geom(self, cam, band, cell):
        """(looks a ground point stays in view per straight pass, view area m^2) of camera `cam` in `band` (engine
        _look / _clutter_look geometry; above: nadir footprint at canopy top + ABOVE_CLEAR over the given cell)."""
        hfov = math.radians(D.CAMS[cam]["hfov"])
        if band == "under":
            h = min(hfov / 2, math.pi / 2)
            return E._sector_chord(E.R_DET_UNDER, h) / E.DELTA_VIEW, h * E.R_DET_UNDER ** 2
        w = self.w
        r, c = min(max(cell[0], 0), S.N - 1), min(max(cell[1], 0), S.N - 1)
        hgt = float(w.canopy_top[r, c]) + E.ABOVE_CLEAR
        wf = 2 * hgt * math.tan(hfov / 2)
        la = D.aspect(cam, E.FRAME_ASPECT) * wf / 2
        return 2 * la / E.DELTA_VIEW, wf * 2 * la

    def _memory(self, i, pkt, lam_f, cam, band, cell):
        """reviewer memory (see REV_MEMORY_M): (P(person at a rejected spot near the chip), extra FA rate per look from
        a persistent object there). (0, 0) with memory off or no rejected chip node i knows of nearby."""
        if REV_MEMORY_M is None or getattr(self, "_nomem", False):
            return 0.0, 0.0
        w = self.w
        kn = w.know[i]
        ex, ey = pkt["est"]
        near, rad_max = [], REV_MEMORY_M
        for k, ok in kn.reviewed.items():
            if ok or k == pkt.get("id"):
                continue
            o = kn.dets.get(k)
            if o is None:
                continue
            rad = max(REV_MEMORY_M, 2.0 * math.hypot(o["sd"], pkt["sd"]))
            if math.hypot(o["est"][0] - ex, o["est"][1] - ey) <= rad:
                near.append(o)
                rad_max = max(rad_max, rad)
        if not near:
            return 0.0, 0.0
        pi, po, q = self._spot_hyp(i, near, lam_f, cam, band, cell, rad_max)
        same = any(_mod(o.get("cam", "rgb")) == _mod(cam) for o in near)   # objects are person-like per modality
        return pi, po * q if same else 0.0

    def _p0(self, i, near):
        """spot prior: the most person-like of the rejected chips `near`, scored by p_true with memory off, now."""
        self._nomem = True
        try:
            p0 = max(self.p_true(i, dict(o, cam=o.get("cam", "rgb"), band=o.get("band", "under"))) for o in near)
        finally:
            self._nomem = False
        return min(max(p0, 0.0), 1.0)

    def _spot_hyp(self, i, near, lam_f, cam, band, cell, rad):
        """(P(person), P(persistent object), object re-fire chance per look in view) for a spot where node i knows the
        chips `near` were rejected (see REV_MEMORY_M); lam_f, cam, band, cell: the confirmed FA rate per look, camera,
        band and reporter cell the spot is seen with; rad: the spot radius (m)."""
        return self._hyp_from_p0(self._p0(i, near), len(near), lam_f, cam, band, cell, rad,
                                 confs=[o.get("conf") for o in near])

    def _miss_person(self, n, confs=None):
        """P(the operator rejects all n chips | they are the person): prod (1 - recall_k). recall_k = recall_h, or with
        difficulty-tied recall (world review.REV_RECALL_B > 0) review.recall_of_p at the planner's own per-look p
        estimate from the chip's confidence (p_look_from_conf; the engine's p_look is evaluation only)."""
        rv = self.w.review
        b = getattr(RV, "REV_RECALL_B", 0.0)
        if not b or confs is None or not hasattr(RV, "recall_of_p"):
            return (1.0 - rv.recall_h) ** n
        out = 1.0
        for c in confs:
            out *= 1.0 - (RV.recall_of_p(p_look_from_conf(c), recall_h=rv.recall_h) if c is not None else rv.recall_h)
        return out

    def _hyp_from_p0(self, p0, n, lam_f, cam, band, cell, rad, confs=None):
        """the reviewer-memory hypothesis maths (see REV_MEMORY_M) for n rejected chips (confidences confs) and spot
        prior p0."""
        w = self.w
        p0 = min(max(float(p0), 0.0), 1.0)
        sp = clutter_params(w)
        rv = w.review
        n_view, a_view = self._view_geom(cam, band, cell)
        pc = w._clutter_pc(cam, n_view) if sp > 0.0 and hasattr(w, "_clutter_pc") else float(getattr(E, "CLUTTER_PC", 0.7) or 0.7)
        q = pc / max(n_view, 1.0)                      # an object's re-fire chance per look in view
        f_bg = lam_f * min(math.pi * rad ** 2 / a_view, 1.0)
        eps = f_bg / (f_bg + q) if n > 1 else 1.0
        h_p = p0 * self._miss_person(n, confs)
        h_o = (1.0 - p0) * sp * (1.0 - rv.fa_h) ** n
        h_t = (1.0 - p0) * (1.0 - sp) * (1.0 - rv.fa_h) ** n * eps ** (n - 1)
        z = h_p + h_o + h_t
        if z <= 0.0:
            return 0.0, 0.0, q
        return h_p / z, h_o / z, q

    @staticmethod
    def rejected_radius(o, o0, rad_m=None):
        """cluster radius (m) between rejected chip o and seed o0: max(rad0, 2 hypot(sd_o, sd_seed)), rad0 = rad_m,
        else REV_MEMORY_M, else 15 m."""
        rad0 = float(rad_m if rad_m is not None else (REV_MEMORY_M if REV_MEMORY_M is not None else 15.0))
        return max(rad0, 2.0 * math.hypot(o["sd"], o0["sd"]))

    def _seed_view(self, o0):
        """(confirmed FA rate per look, cam, band, reporter cell) a rejected spot is seen with: its seed chip's."""
        w = self.w
        cam, band = o0.get("cam", "rgb"), o0.get("band", "under")
        band = band if band in ("under", "above") else "under"
        r, c = S.Site.xy_cell(*o0["est"])
        cr, cc = S.Site.xy_cell(*o0["pos"]) if o0.get("pos") is not None else (r, c)
        cov = float(w.site.cells["cover"][min(max(cr, 0), S.N - 1), min(max(cc, 0), S.N - 1)])
        return D.fa_confirmed_per_look(cam, band, cov), cam, band, (cr, cc)

    def spot_posterior(self, i, near, p0, rad_m=None):
        """(p_person, p_object) for rejected chips `near` (near[0] = seed: its cam / band / pos give the FA rate, view
        geometry and cell) with the spot prior p0 given (no p_true call); radius as rejected_leads (rejected_radius)."""
        o0 = near[0]
        rad = max(self.rejected_radius(o, o0, rad_m) for o in near)
        lam_f, cam, band, cell = self._seed_view(o0)
        pi, po, _ = self._hyp_from_p0(p0, len(near), lam_f, cam, band, cell, rad, confs=[o.get("conf") for o in near])
        return pi, po

    def rejected_leads(self, i, rad_m=None):
        """rejected spots node i knows of, as leads for a second look (W15 re-check flag): clusters of operator-rejected
        chips (seeded by the most person-like chip, radius rejected_radius), each dict(est, sd, p_person, p_object, n,
        ids, cam, band, p0). p_person is the reviewer-memory posterior (spot_posterior; the same formula as the review
        score with memory on), seen with the seed chip's camera / band."""
        w = self.w
        kn = w.know[i]
        rej = [kn.dets[k] for k, ok in kn.reviewed.items() if not ok and k in kn.dets]
        if not rej:
            return []
        self._nomem = True
        try:
            sc = {o["id"]: self.p_true(i, dict(o, cam=o.get("cam", "rgb"), band=o.get("band", "under"))) for o in rej}
        finally:
            self._nomem = False
        left = sorted(rej, key=lambda o: -sc[o["id"]])
        out = []
        while left:
            o0 = left[0]
            near, rest = [], []
            for o in left:
                d = math.hypot(o["est"][0] - o0["est"][0], o["est"][1] - o0["est"][1])
                (near if d <= self.rejected_radius(o, o0, rad_m) else rest).append(o)
            left = rest
            p0 = min(max(sc[o0["id"]], 0.0), 1.0)          # seed = the most person-like chip of the cluster
            pi, po = self.spot_posterior(i, near, p0, rad_m)
            out.append(dict(est=tuple(o0["est"]), sd=float(o0["sd"]), p_person=pi, p_object=po, n=len(near),
                            ids=[o["id"] for o in near], cam=o0.get("cam", "rgb"), band=self._seed_view(o0)[2], p0=p0))
        return out

    def _sweep(self, cam, band):
        """track-level sweep width (m) of camera `cam` in `band` per cell (planner SenseModel at the rule's default
        speeds), cached per camera and conditions version."""
        w = self.w
        key = (cam, band, w.cond.version)
        c = getattr(self, "_sw", None)
        if c is None or c.get("_v") != w.cond.version:
            c = self._sw = {"_v": w.cond.version}
        if key not in c:
            sm = M.SenseModel(w, cams=(cam,))
            c[key] = np.broadcast_to(np.asarray(sm.Wc[cam][band], float), (S.N, S.N))
        return c[key]

    def p_true_v2(self, i, pkt):
        """P(true | chip) as a ratio of chip rates per metre flown (Bayes on what node i knows, never truth):
        true chips per metre = posterior density at the estimate (mass of the sd window / its area) x the camera's
        track-level sweep width there (SenseModel); false chips per metre = confirmed FAs per look (cover flown over)
        x looks per metre (1 / DELTA_VIEW, World._sense); both x the confidence likelihood (engine score model)."""
        w = self.w
        b = self._post(i)
        r, c = S.Site.xy_cell(*pkt["est"])
        r, c = min(max(r, 0), S.N - 1), min(max(c, 0), S.N - 1)
        rad = max(1, int(math.ceil(max(pkt["sd"], 10.0) / S.RES)))
        win = b[max(r - rad, 0):r + rad + 1, max(c - rad, 0):c + rad + 1]
        rho = float(win.sum()) / (win.size * S.RES * S.RES)
        cam, band = pkt.get("cam", "rgb"), pkt.get("band", "under")
        band = band if band in ("under", "above") else "under"
        pr, pc = S.Site.xy_cell(*pkt["pos"]) if pkt.get("pos") is not None else (r, c)
        cov = float(w.site.cells["cover"][min(max(pr, 0), S.N - 1), min(max(pc, 0), S.N - 1)])
        lam_f = D.fa_confirmed_per_look(cam, band, cov)
        pi, df = self._memory(i, pkt, lam_f, cam, band, (pr, pc))
        lam_f = (lam_f + df) / E.DELTA_VIEW
        rho = pi / (win.size * S.RES * S.RES) + (1.0 - pi) * rho    # reviewer memory (see REV_MEMORY_M)
        lam_t = rho * float(self._sweep(cam, band)[r, c])
        lt, lf = conf_lik(pkt["conf"], True), conf_lik(pkt["conf"], False)
        return lam_t * lt / (lam_t * lt + lam_f * lf + 1e-30)

    # ---- options ----------------------------------------------------------------------------------------------
    def t_continue(self, i):
        r = self.continue_point(i)
        return None if r is None else r[0]

    def continue_point(self, i):
        """(time, xy, agl) of delivery when continuing the plan: the first plan point with a predicted link, else the
        base after the plan ends (None without a plan)."""
        w = self.w; d = w.drones[i]
        p = d.plan
        if p is None or d.wp_i >= len(p.wps):
            return None
        pts = np.array(p.wps[d.wp_i:])
        bx, by = d.believed
        seg = np.r_[math.hypot(pts[0, 0] - bx, pts[0, 1] - by), np.hypot(*np.diff(pts, axis=0).T)]
        if p.band == "under":                       # flown speed at the believed cell (World._move), straight-line rate
            r_, c_ = S.Site.xy_cell(bx, by)
            v = float(M.flown_under(p.speed, float(w.vsafe[1.0 if p.sense else 0.0][r_, c_]))) / E.TORTUOSITY
        else:
            v = p.speed
        agl = E.UNDER_AGL if p.band == "under" else 40.0
        pu = self.p_link(pts, agl, i)
        k = np.nonzero(pu >= P_TX)[0]
        cum = np.cumsum(seg)
        if len(k) == 0:                    # no link on the plan: deliver on the way home after it ends
            ex, ey = pts[-1]
            t_home = (E.UNDER_AGL + 20) / E.V_CLIMB + math.hypot(ex, ey) / 8.0
            return float(cum[-1] / max(v, 0.3) + t_home), (0.0, 0.0), 40.0
        return float(cum[k[0]] / max(v, 0.3)), (float(pts[k[0], 0]), float(pts[k[0], 1])), agl

    def best_tx(self, i):
        """cheapest transmit point: (time, xy) climbing out near the drone and flying above the canopy."""
        w = self.w; d = w.drones[i]
        bx, by = d.believed
        pts = self.ring + np.array([bx, by])
        lim = (S.C0 - 2) * S.RES
        pts = pts[(np.abs(pts) < lim).all(1)]
        rr, cc = S.Site.xy_cell(pts[:, 0], pts[:, 1])
        agl = w.canopy_top[rr, cc] + E.ABOVE_CLEAR
        rad = self.rad_of(i)
        pu = rad.p_up(w.links.path_loss(pts, agl, [[0.0, 0.0]], E.BASE_MAST))
        for _, rx, ry, h in self.relays_known(i):
            pu = np.maximum(pu, rad.p_up(w.links.path_loss(pts, agl, [[rx, ry]], h)))
        t_out = C.transit_cost(w, d, "above")[0] if d.band == "under" else 0.0
        t = t_out + np.hypot(pts[:, 0] - bx, pts[:, 1] - by) / 8.0
        ok = pu >= P_TX
        if ok.any():
            k = int(np.argmin(np.where(ok, t, np.inf)))
            return float(t[k]), (float(pts[k, 0]), float(pts[k, 1]))
        return t_out + math.hypot(bx, by) / 8.0, (0.0, 0.0)     # fall back: fly home

    def confirm_model(self, i, est, sd=0.0):
        """(duration s, expected independent looks with the subject in view) of drone i's confirm, by class; None =
        cannot confirm. Multirotor: the 12 m, 1 m/s under-canopy orbit (CONFIRM_S, CONFIRM_LOOKS). Fixed wing: the
        racetrack re-overflight the rule flies (greedy._fw_reoverfly), priced by greedy.fw_confirm_model with the
        chip's position sd. Above-only multirotor class: the above-canopy orbit (greedy.mr_above_confirm_model).
        Tethered relay: None."""
        w = self.w
        if getattr(w, "is_tether", None) is not None and w.is_tether(i):
            return None
        from optsearch.plan import greedy as G
        if getattr(w, "is_fixed_wing", None) is not None and w.is_fixed_wing(i):
            return G.fw_confirm_model(w, i, est, sd=sd)
        if hasattr(w, "bands_of") and "under" not in w.bands_of(i):     # above-only multirotor: above-canopy orbit
            return G.mr_above_confirm_model(w, i, est, sd=sd)
        return CONFIRM_S, CONFIRM_LOOKS

    def lead_value(self, i, pkt, t_detour, pos_rate, n_known=1):
        """(benefit, cost) of drone i confirming lead pkt, in probability of finding (see LEAD_VALUE): benefit =
        P(true) x (1 - recall_h)^n_known x (1 - (1 - recall_h)^extra), extra = expected chips from i's confirm
        (confirm_model looks, as choose); cost = pos_rate (POS / s of the planner's best block) x (t_detour + confirm s)."""
        cm = self.confirm_model(i, pkt["est"], sd=float(pkt.get("sd", 0.0) or 0.0))
        if cm is None:
            return 0.0, float("inf")
        t_conf, n_conf = cm
        pl = p_look_from_conf(pkt["conf"])
        extra = (1 - (1 - pl) ** n_conf) * 1.5
        miss = self._miss_person(1, [pkt["conf"]])         # 1 - recall (difficulty-tied when review.REV_RECALL_B > 0)
        benefit = self.p_true(i, pkt) * miss ** n_known * (1.0 - miss ** extra)
        return benefit, pos_rate * (t_detour + t_conf)

    def choose(self, i, pkt, n_searchers):
        w = self.w; d = w.drones[i]
        pt = self.p_true(i, pkt)
        pl = p_look_from_conf(pkt["conf"])
        n_chips0 = 1 + sum(1 for q in d.held if q is not pkt and math.hypot(q["est"][0] - pkt["est"][0],
                                                                         q["est"][1] - pkt["est"][1]) < 30)
        cm = self.confirm_model(i, pkt["est"], sd=float(pkt.get("sd", 0.0) or 0.0))
        t_conf, n_conf = cm if cm is not None else (0.0, 0.0)
        extra = (1 - (1 - pl) ** n_conf) * 1.5                             # expected extra chips from one orbit
        rev = w.review
        t_tx, xy_tx = self.best_tx(i)
        cp = self.continue_point(i)
        if cp is None and self.sched:                      # (b) resume searching, deliver at the next contact
            cp = self.next_contact(i)
        t_cont = None if cp is None else cp[0]
        # transfer time of pkt and the chips ahead of it (W23 F2): a transmit leg waits it out at the transmit point
        # (lost search time); when continuing, it only delays delivery (sent while searching).
        x_tx = x_cont = 0.0
        if XFER_PRICE:
            nb = self.bytes_ahead(i, pkt)
            r_, c_ = S.Site.xy_cell(*xy_tx)
            x_tx = self.t_transfer(i, xy_tx, float(w.canopy_top[r_, c_]) + E.ABOVE_CLEAR, nb)
            x_cont = self.t_transfer(i, cp[1], cp[2], nb) if cp is not None else 0.0
            if self.sched:                                 # (c) measured channel share of this drone's last leg
                x_tx, x_cont = x_tx * self.share.get(i, 1.0), x_cont * self.share.get(i, 1.0)
        opts = {}
        for conf_first in ((False, True) if cm is not None else (False,)):
            n = n_chips0 + (extra if conf_first else 0.0)
            t0 = t_conf if conf_first else 0.0
            fail = (1 - rev.recall_h) ** n
            for name, td, lost in (("continue", None if t_cont is None else t_cont + x_cont, 0.0),
                                   ("transmit", t_tx + x_tx, t_tx + x_tx)):
                if td is None:
                    continue
                e_true = t0 + td + rev.t_review_s + fail * V_FAIL
                lost_t = t0 + lost
                key = ("confirm+" if conf_first else "") + name
                opts[key] = pt * e_true + (1 - pt) * lost_t / max(n_searchers, 1)
        # energy feasibility: transmit point must be reachable with return reserve (common return rule covers rest)
        best = min(opts, key=opts.get)
        if best.endswith("transmit") and XFER_PRICE:        # the report leg ends when pkt is through (report_active)
            kw = {}
            if self.sched and t_cont is not None:
                kw = dict(pt=pt, n=max(n_searchers, 1), td_alt=t_cont + x_cont)
            self.report_start(i, pkt, t_pred=t_tx + x_tx, t0=w.t + (t_conf if best.startswith("confirm") else 0.0), **kw)
        return best, dict(p_true=pt, opts=opts, xy_tx=xy_tx, t_tx=t_tx, t_cont=t_cont, x_tx=x_tx, x_cont=x_cont)
