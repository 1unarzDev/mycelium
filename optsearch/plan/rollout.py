"""Multi-agent rollout over search macro-actions (SYSTEM.md §5; Bertsekas one-agent-at-a-time rollout).

Planning model (fast tier, 100 m blocks). Until the person is found, the team's belief changes only by misses, which
are the same in every not-yet-found scenario; so the base policy's action sequence is deterministic and the expected
cost of a candidate is an exact expectation, with no sampling:
    J = sum_j m_j sum_k P(first detection on visit k of block j) (t_k + D_j + T_rev + F V_FAIL)
        + P(not found within H) V_H + c_loss E[drones lost]
m_j posterior block mass; visit k of block j ends at t_k with POD p_k (band-specific); D_j = predicted delay to put
the find through to the base from block j (0 if the under-canopy link is predicted up, else climb + flight to the
nearest block whose above-canopy link is predicted up); F = (1 - human recall); hazard from flight.hazard_per_m;
V_H = cost of unfound mass at the horizon (_terminal: the engine's objective, censored at t_max + v_miss).
Agent i chooses among the base policy's top-M blocks per band with agents < i fixed to their choices and agents > i
on the base policy (greedy rate), which keeps rollout's improvement property over the base policy under this model.

W16 (12-06): the in-model base policy is the executed rule with all its knobs (claim_disc on blocks other agents are
flying, block_score's w_under / t_exp / switch_s, speeds; return guard = GreedyRate.rtb_e exactly, with the part-way
abort the executed guard produces; packs and charger slots as World._swap_pack). Options: censor (objective
E[min(T, t_max)], horizon to the mission end or a hazard-extrapolated cost-to-go), above_transit (AboveTransit
executor: far under-canopy blocks are reached above the canopy; also RuleAbove, the rule with that executor),
candidate sets (far high-mass, finishable blocks, return-and-swap now), teammate telemetry, and role allocation
(relay <-> searcher by rollout, `roles`). VARIANTS names the configurations evaluated.
"""
import math
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import distance_transform_edt

from optsearch.plan import common as C, greedy as G
from optsearch.sim import engine as E
from optsearch.world import flight as F, radio as R, site as S

NB, BLK = G.NB, G.BLK
H_S = 1800.0          # rollout horizon (s)
V_REM = 3600.0        # cost-to-go if not found within the horizon (ASSUMED; to be learned: expert iteration)
M_CAND = 4            # candidates per band per agent
P_TX = 0.7

# review queue model (queue=True): score bins over log10 P(true), conf quantile atoms per chip class
Q_EDGES = np.linspace(-7.0, 0.0, 36)          # 37 bins, 0.2 decade
Q_K = 6

# named configurations for experiments (results/scripts/w16_diag.py --pol ro_*)
VARIANTS = {
    "ro": dict(censor=False),                                                  # fixed original (H 1800 s, V_REM)
    "ro_x": dict(above_transit=True, censor=False),                            # + above-canopy transfer executor
    "ro_xc": dict(above_transit=True, censor=True, horizon=10800.0),           # + mission-length horizon, censored J
    "ro_xcr": dict(above_transit=True, censor=True, horizon=10800.0, roles=True),  # + role allocation
    "ro_xcra": dict(above_transit=True, censor=True, horizon=10800.0, roles=True, price_aborts=True),  # + abort pricing
    "ro_xcraq": dict(above_transit=True, censor=True, horizon=10800.0, roles=True, price_aborts=True, queue=True),
    "ro_xcraqe": dict(above_transit=True, censor=True, horizon=10800.0, roles=True, price_aborts=True, queue=True,
                      abort_e_back=True),                                # = ro_xcraq since abort_e_back is default-on
    # the method (lead 12-06): rollout over roles, the rule's block selection (block-level deviations never taken)
    "ro_roles": dict(above_transit=True, censor=True, horizon=10800.0, roles=True, price_aborts=True, queue=True,
                     dev_margin=1e18),
    "ro_xca": dict(above_transit=True, censor=True, horizon=10800.0, price_aborts=True),
    "ro_xc1h": dict(above_transit=True, censor=True, horizon=3600.0),          # 1 h horizon + hazard cost-to-go
    "ro_xcr1h": dict(above_transit=True, censor=True, horizon=3600.0, roles=True),
    "ro_xce": dict(above_transit=True, censor=True, horizon=10800.0, cand="ext", rtb_cand=True),
    "ro_xcer": dict(above_transit=True, censor=True, horizon=10800.0, cand="ext", rtb_cand=True, roles=True),
}


class _DefaultProfile:
    """the default drone class's planning profile: a live view of the planner's team-level attributes (so the default
    fleet is computed exactly as before, and tests that set e.g. pl.haz_under or pl.pod see the change)."""
    key, tether, fw, cams = None, False, False, None

    def __init__(self, pl, w):
        self._pl, self._w = pl, w

    v = property(lambda s: s._pl)                     # vu, va, bands, pod, t_search, su, sa of the rule itself
    P = property(lambda s: s._pl.P_hover)
    P_relay = property(lambda s: s._pl.P_hover)
    pack_j = property(lambda s: s._w.pack_j)
    charge = property(lambda s: s._w.cond.logistics.charge_w * s._w.cond.logistics.charge_eff)
    pool = property(lambda s: getattr(s._w.af, "name", "A"))
    haz = property(lambda s: s._pl.haz_under)
    qab = property(lambda s: s._pl.q_abort)
    ret = property(lambda s: s._pl._ret)
    af = property(lambda s: s._w.af)
    vsafe = property(lambda s: s._w.vsafe)


def q_pod(held, rc, st):
    """POD of the in-progress visit to block rc (the agent flying it)."""
    for q in st:
        if q["blk"] is not None and q["blk"][0] == rc:
            return q["p"]
    return 0.0


def links_key(w, radio):
    """cache key of link-derived tables: site, radio, link-model version and foliage parameters (W23 F2)."""
    fol = getattr(getattr(w, "links", None), "fol", None)
    return (w.site.id, radio, getattr(R, "MODEL_VERSION", ""), repr(fol))


class LinkTables:
    """per-block predicted P(up) to the base: under canopy (5 m) and above canopy, and the delivery delay D_j."""

    _cache = {}

    def __init__(self, w, radio=None):
        radio = radio or C.team_radio_name(w)
        key = links_key(w, radio)
        if key in self._cache:
            self.__dict__.update(self._cache[key].__dict__); return
        self.radio = radio
        rad = R.RADIOS[radio]
        bx = (np.arange(NB) - NB / 2 + 0.5) * 100.0 - S.RES / 2
        BX, BY = np.meshgrid(bx, -bx)
        pts = np.c_[BX.ravel(), BY.ravel()]
        rr, cc = S.Site.xy_cell(pts[:, 0], pts[:, 1])
        hab = w.canopy_top[rr, cc] + E.ABOVE_CLEAR
        pu_u = np.zeros(len(pts)); pu_a = np.zeros(len(pts))
        d = np.hypot(pts[:, 0], pts[:, 1])
        near = d < 4000                                   # beyond: treated as no direct link to the base
        idx = np.nonzero(near)[0]
        for k0 in range(0, len(idx), 400):
            k = idx[k0:k0 + 400]
            pu_u[k] = rad.p_up(w.links.path_loss(pts[k], E.UNDER_AGL, [[0.0, 0.0]], E.BASE_MAST))
            pu_a[k] = rad.p_up(w.links.path_loss(pts[k], hab[k], [[0.0, 0.0]], E.BASE_MAST))
        self.pu_under = pu_u.reshape(NB, NB); self.pu_above = pu_a.reshape(NB, NB)
        tx = self.pu_above >= P_TX
        dist_tx = distance_transform_edt(~tx) * 100.0 if tx.any() else np.full((NB, NB), 5000.0)
        t_climb = (E.UNDER_AGL + 20.0) / E.V_CLIMB + 15.0
        self.D_under = np.where(self.pu_under >= P_TX, 0.0, t_climb + dist_tx / 8.0)
        self.D_above = np.where(self.pu_above >= P_TX, 0.0, dist_tx / 8.0)
        self._cache[key] = self


class AboveTransit:
    """Executor fix (W16, 12-06), now GreedyRate(above_transit=True) (W15 moved it into the rule and the comms
    baselines; plan/greedy.py _go / _xfer_arrived): a far under-canopy block is reached above the canopy and the search
    plan is issued at the block. GreedyRate's time model (block_time) assumed above-canopy transit while its executor
    descended at the drone's position and flew the whole leg under the crowns (blank diagnostics: with the base 1.5 km
    from the IPP the rule's searchers spent 0 % of their time searching). This mixin keeps rollout's helpers on top of
    the rule's executor: block plans go through GreedyRate._go, and the planning model's transit time is block_time's
    (so the in-model base, the executed rule and rollout price and fly legs identically)."""

    def _block_wps(self, band, r, c):
        x0, y0 = self.BX[r, c] - 50, self.BY[r, c] - 50
        sp = self.su if band == "under" else self.sa
        return C.boustrophedon(x0, y0, x0 + 100, y0 + 100, sp, vertical=bool((r + c) % 2))

    def _issue(self, w, i, band, r, c):
        v = self._prof(w, i).v if hasattr(self, "_prof") else self       # the drone's class speeds / spacing
        x0, y0 = self.BX[r, c] - 50, self.BY[r, c] - 50
        sp = v.su if band == "under" else v.sa
        wps = C.boustrophedon(x0, y0, x0 + 100, y0 + 100, sp, vertical=bool((r + c) % 2))
        plan = E.Plan(wps, band=band, speed=v.vu if band == "under" else v.va, tag=f"blk{r},{c}{band[0]}")
        if self._ax:
            self._go(w, i, plan, ("blk", (r, c)))
            return
        w.set_plan(i, plan)
        self._claim_set(w, i, ("blk", (r, c)), plan)          # with the task's predicted end (ClaimBook)

    def _pending(self, w, i):
        """kept for callers: the transfer leg's end is handled by GreedyRate.decide (_xfer_arrived)."""
        return False

    def _t_travel(self, dist, band, band_now, pr=None):
        """travel part of GreedyRate.block_time for any dist shape (block_time adds the full t_search grid): band speed,
        switch_s on a band change, and with above_transit under -> under legs > XFER_MIN over the canopy when faster.
        Equality with block_time: tests (fast block choice vs GreedyRate.block_score, above_transit knobs)."""
        v = self if pr is None or pr.key is None else pr.v
        v_tr = v.va if band == "above" or band_now != "under" else v.vu
        t_tr = dist / v_tr + (self.switch_s if band != band_now else 0.0)
        if self._ax and band == "under" and band_now == "under":
            t_tr = np.where(dist > self.XFER_MIN, np.minimum(t_tr, 2 * self.switch_s + dist / v.va), t_tr)
        return t_tr

    def _t_transit(self, band_now, band, dist, pr=None):
        """transit time to a block in the planning model: the rule's own travel time (executor-consistent)."""
        return float(self._t_travel(dist, band, band_now, pr))


def RuleAbove(**kw):
    """the rule with the above-canopy transfer executor: GreedyRate(responder=True, above_transit=True, **kw) (W15's
    flag; was a W16 mixin with the same executor). The fair base policy and reference for rollout."""
    kw.setdefault("responder", True)
    kw.setdefault("above_transit", True)
    return G.GreedyRate(**kw)


class RolloutPlanner(AboveTransit, G.GreedyRate):
    """GreedyRate's machinery (energy, relays, responder for glimpses) with block/band choice by multi-agent rollout."""

    def __init__(self, horizon=H_S, m_cand=M_CAND, c_loss=None, log=False, censor=True, above_transit=False,
                 cand="base", m_far=2, rtb_cand=False, roles=False, role_every=300.0, price_aborts=False, v_miss=None,
                 queue=False, block_K=1, dev_margin=0.0, abort_e_back=True, **kw):
        """horizon: simulated seconds (capped at the mission end when censor); censor: the engine's objective (time
        censored at t_max + v_miss per unit unfound at t_max, hazard-extrapolated past the horizon: _terminal) instead
        of the legacy constant V_REM; above_transit: AboveTransit
        executor (and its transit times in the model); cand: 'base' = top-m_cand blocks per band by the rule's score,
        'ext' adds the m_far highest mass x POD blocks per band (far high-mass blocks) and the m_far best-scored blocks
        the drone can finish on its current pack; rtb_cand: 'return and swap now' is a candidate (pack rotation);
        roles: relay <-> searcher switching by rollout every role_every s (non-perch drones); price_aborts: failsafe
        aborts of under-canopy hazard events truncate the sortie in expectation; queue: the base's review queue
        (backlog, priority by P(true), review time, 2 h drop) sets when a true detection is confirmed (_queue_*)."""
        kw.setdefault("responder", True)
        super().__init__(above_transit=above_transit, **kw)      # the rule's executor and time model (W15 flag)
        self.H, self.M, self.c_loss, self.censor = horizon, m_cand, c_loss, censor
        self.above_transit, self.cand, self.m_far, self.rtb_cand = above_transit, cand, m_far, rtb_cand
        self.roles_on, self.role_every, self.price_aborts = roles, role_every, price_aborts
        # block decision noise control (W16 12-06; defaults = the plain argmin): block_K paired perturbations of the
        # teammates' free times (ROLE_JIT offsets, as _roles) with a deviation from the base block only if its mean
        # paired gain clears 2 se; dev_margin (s): a deviation must also gain more than this in J
        self.block_K, self.dev_margin = int(block_K), float(dev_margin)
        # abort_e_back (W16 12-06 fix): the expected sortie truncation by failsafe aborts removes energy from the agent
        # (it returns sooner), but an aborted pack lands with that energy still in it and the engine charges only the
        # energy used (World._swap_pack); the removed energy is given back at the swap, so it is not charged as burnt.
        self.abort_e_back = bool(abort_e_back)
        self.v_miss = v_miss
        self.queue_on = queue
        import inspect
        self._bs_v = "v" in inspect.signature(G.GreedyRate.block_score).parameters   # W15's per-class block_score
        self.log_on, self.dlog = log, []

    def reset(self, w):
        super().reset(w)
        self._role0 = False
        self.pend = {}
        self._dcache = {}
        self._tele = {}                    # (node, teammate) -> telemetry snapshot (_note_tele)
        self.role = {i: sp.role for i, sp in enumerate(w.team)}
        self.role_log = []
        self.LT = LinkTables(w)
        self.c_loss = w.c_loss_s if self.c_loss is None else self.c_loss
        vs = np.minimum(w.vsafe[1.0], self.vu)
        # in-model loss probability per under-canopy block visit: the engine's hazard events per metre x the share of
        # events that destroy the drone (E.P_CRASH; the rest are failsafe aborts). Was the event rate itself, which
        # priced under-canopy flight 1 / P_CRASH too high (3.3x at P_CRASH 0.3): rollout then avoided under-canopy
        # blocks and preferred turning searchers into relays (W16, 12-06).
        self.haz_ev = G.block_mean(F.hazard_per_m(vs, w.vsafe[1.0])) * (100.0 * 100.0 / self.su) * E.TORTUOSITY
        self.haz_under = self.haz_ev * E.P_CRASH
        # the other hazard events are failsafe aborts (brake, climb out, return on GNSS): the rest of the sortie is lost.
        # Priced in expectation: an under-canopy visit removes q_abort x (energy above the return need) from the agent.
        self.q_abort = self.haz_ev * (1.0 - E.P_CRASH) if self.price_aborts else np.zeros_like(self.haz_ev)
        self._ro_cond_v = None
        self._sense(w)
        self.order_t = -1
        self._qscore, self._qb, self._q_node = {}, None, w.N
        self._profs = {}
        if self.queue_on:
            self._queue_tables(w)

    def _sense(self, w):
        """GreedyRate's POD tables plus the in-model power and return-energy tables, re-read when the weather cycle
        changes conditions (Conditions.version)."""
        super()._sense(w)
        if getattr(self, "_ro_cond_v", None) == w.cond.version:
            return
        self._ro_cond_v = w.cond.version
        wind = w.cond.wind_band("above")
        self.P_hover = float(F.power_w(wind, w.af)); self.P_above = float(F.power_w(self.va + 0.5 * wind, w.af))
        self._ret = {}
        self._profs = {}

    # ---- the executed return rule, at a hypothetical position -------------------------------------------------------
    def ret_need(self, w, x, y, band, drift_sd=0.0, pr=None):
        """(energy, time) of the executed rule's return from believed (x, y) in `band`: the energy is exactly
        GreedyRate.rtb_e (plan/common.return_energy: climb-out, full headwind, 3 drift sd, margin, 30 s reserve); the
        time is the climb-out transit plus the flight home at the return speed."""
        agl = w.agl_for(band, x, y) if band in ("under", "above") else 0.0
        dr = SimpleNamespace(x=x, y=y, believed=(x, y), band=band, agl=agl, drift_sd=drift_sd)
        if pr is None or pr.key is None:
            shim = SimpleNamespace(drones=[dr], cond=w.cond, af=w.af, transit_cost=w.transit_cost, agl_for=w.agl_for,
                                   dist_gap=w.dist_gap, vsafe=w.vsafe)
        else:                                            # a drone of class pr (per-drone accessors for common.py)
            if pr.tether:
                return 0.0, 0.0
            shim = SimpleNamespace(drones=[dr], cond=w.cond, af=pr.af, transit_cost=w.transit_cost,
                                   agl_for=w.agl_for, dist_gap=w.dist_gap, vsafe=pr.vsafe, N=1,
                                   af_of=lambda x: pr.af, vsafe_of=lambda x, det_on=1.0: pr.vsafe[det_on],
                                   pack_j_of=lambda x: pr.pack_j, _ckey=lambda x: pr.key,
                                   power_w_of=lambda x, v, band=None: float(F.power_w(v, pr.af)) * (
                                       pr.af.p_above_mult if band == "above" else 1.0),
                                   hover_w_of=lambda x, wind=0.0: float(F.hover_w(pr.af, wind)),
                                   is_fixed_wing=lambda x: pr.fw, is_tether=lambda x: pr.tether)
        e = C.return_energy(shim, 0, margin=self.rtb_margin)
        tc = getattr(C, "transit_cost", None)            # policy-side transit (believed position), plan/common
        wt = w if pr is None or pr.key is None else shim              # class shim: that class's transit (common.py)
        t_tr = (tc(wt, dr, "above") if tc is not None else w.transit_cost(dr, "above"))[0] if band == "under" else 0.0
        return e, math.hypot(x, y) / 8.0 + t_tr

    def _ret_blk(self, w, r, c, band, pr=None):
        k = (r, c, band)
        cache = self._ret if pr is None or pr.key is None else pr.ret
        v = cache.get(k)
        if v is None:
            v = cache[k] = self.ret_need(w, float(self.BX[r, c]), float(self.BY[r, c]), band, pr=pr)
        return v

    # ---- deterministic sequence under the base policy -----------------------------------------------------------
    K_FAST = 256          # blocks per band scored on the fast path of _next_block

    def _fast_prep(self, mass0):
        """for the exact fast path of _next_block: per band, the K_FAST blocks with the largest score bound
        mass0 x POD (x w_under) / t_search^t_exp (travel >= 0, c_haz / lam penalties >= 0, and in-model mass never
        exceeds mass0), and the largest bound outside them. Default class now; other classes (their view's tables)
        on first use in this simulation."""
        self._fast = self._fast_tables(mass0, self)
        self._fast_m0, self._fastc = mass0, {}

    def _fast_tables(self, mass0, v):
        out = {}
        for band in v.bands:
            ub = mass0 * v.pod[band] / v.t_search[band] ** self.t_exp
            ub = (ub * self.w_under if band == "under" else ub).ravel()
            K = min(self.K_FAST, ub.size - 1)
            idx = np.argpartition(-ub, K)[:K]
            idx.sort()                                       # flattened order: argmax tie-breaking as on the full grid
            rest = np.ones(ub.size, bool); rest[idx] = False
            out[band] = (idx, float(ub[rest].max()), self.BX.ravel()[idx], self.BY.ravel()[idx],
                         v.pod[band].ravel()[idx], v.t_search[band].ravel()[idx])
        return out

    def _penalty_idx(self, idx, dist, band, band_now, t, v=None):
        """GreedyRate._penalty (c_haz loss-risk + lam sortie-overhead seconds) for flattened blocks idx at distances
        dist and times t (same arithmetic, per-block tables indexed); v: class view (None = default)."""
        v = self if v is None else v
        pen = 0.0
        if self.c_haz and band == "under":
            path = v.len_search["under"] + (dist if band_now == "under" else 0.0)
            pen = pen + self.c_haz * self._w.c_loss_s * (1.0 - np.exp(-v.loss_m.ravel()[idx] * path))
        if self.lam:
            e_act = (v.p_band[band].ravel()[idx] if band == "under" else v.p_band[band]) * t
            pk = self._w.pack_j if v is self else self._w.pack_j_of(v.pack_i)
            pen = pen + self.lam * (self._w.cond.logistics.swap_s + v.t_home_blk.ravel()[idx]) * e_act / max(pk, 1.0)
        return pen

    def _next_block(self, mass, x, y, band_now, fixed=None, pr=None):
        if fixed is not None:
            return fixed
        other = pr is not None and pr.key is not None          # other drone class: its view's tables
        v = pr.v if other else self
        fp = getattr(self, "_fast", None)
        if fp is not None and other:
            fp = self._fastc.get(pr.key)
            if fp is None:
                fp = self._fastc[pr.key] = self._fast_tables(self._fast_m0, v)
        if fp is not None:
            best, arg, bound = -1.0, None, 0.0
            mr = mass.ravel()
            for band in v.bands:
                idx, ub_out, bxs, bys, pod, ts = fp[band]
                dk = np.hypot(bxs - x, bys - y)
                t = self._t_travel(dk, band, band_now, pr) + ts      # the rule's travel time (above_transit legs)
                if self.c_haz or self.lam:                   # GreedyRate._penalty on the K blocks (>= 0: bound holds)
                    t = t + self._penalty_idx(idx, dk, band, band_now, t, v if other else None)
                sc = mr[idx] * pod / (t if self.t_exp == 1.0 else t ** self.t_exp)
                if band == "under":
                    sc = sc * self.w_under
                k = int(np.argmax(sc))
                if sc[k] > best:
                    best, arg = sc[k], (band, np.unravel_index(int(idx[k]), mass.shape))
                bound = max(bound, ub_out)
            if best > bound:
                return arg
        dist = np.hypot(self.BX - x, self.BY - y)
        best, arg = -1.0, None
        for band in v.bands:
            sc, _, _ = self._bscore(mass, dist, band, band_now, pr) if other else \
                self.block_score(mass, dist, band, band_now)
            k = np.unravel_index(int(np.argmax(sc)), sc.shape)
            if sc[k] > best:
                best, arg = sc[k], (band, k)
        return arg

    def _simulate(self, w, agents, first, mass0, D=None):
        """agents: list of dicts (x, y, band, t, e). first: {agent_idx: (band, (r, c))} fixed first actions.
        Returns expected cost J under the planning model (mission-relative time, 0 = now).
        Base policy in the model = the executed rule: block choice by GreedyRate.block_score on the miss-updated mass,
        with blocks other agents are flying discounted by claim_disc while in progress; return when energy < rtb_e
        (aborting the block part-way, as the executed guard does); swap on the base pack pool."""
        mass = mass0.copy()
        surv = np.ones((NB, NB))        # P(not yet detected | person in block)
        cost = 0.0
        e_loss = 0.0
        st = [self._prep_agent(w, a) for a in agents]
        for a in st:
            a["blk"] = None
            a["alive"] = 1.0           # P(agent not lost yet): a lost drone detects nothing and is not lost again
        used_first = set()
        rev = w.review
        F_rev = 1 - rev.recall_h
        packs = {n: list(v) for n, v in (getattr(w, "pack_pools", None) or {}).items()}   # per airframe (team knowledge)
        packs[getattr(w.af, "name", "A")] = list(w.packs_ready)     # default airframe's pool (as World exposes it)
        slots = list(w.slot_free)                                  # charger ports (shared), simulated
        lg = w.cond.logistics
        H = self._horizon(w)
        cd = self.claim_disc
        Du, Da = D if D is not None else self._D_now(w)
        self._fast_prep(mass0)
        Q = [] if self.queue_on else None               # visits for the review-queue model
        if Q is not None:
            q_cams, m_tr = self._q_cams(w), float(mass0.mean())
        while True:
            k = min(range(len(st)), key=lambda q: st[q]["t"])
            a = st[k]
            if a["t"] >= H:
                break
            pr = a["pr"]
            if a.get("relay"):                                     # relay role: hover until rtb_e, swap, fly back out
                if pr.tether:                                      # tethered relay: at the base for the mission
                    a["t"] = float("inf")
                    continue
                if a["band"] == "ground":
                    t_out = math.hypot(a["hx"], a["hy"]) / pr.v.va
                    a["t"] += t_out; a["e"] -= t_out * pr.P
                    a["band"], a["x"], a["y"] = "above", a["hx"], a["hy"]
                    a["R"], a["tR"] = self.ret_need(w, a["x"], a["y"], "above", pr=pr)
                    continue
                a["t"] += max(a["e"] - a["R"], 0.0) / pr.P_relay
                a["e"] = min(a["e"], a["R"])
                self._rtb_swap(w, a, packs, slots, lg)
                continue
            fx = first.get(k) if k not in used_first else None
            used_first.add(k)
            a["blk"] = None
            if fx is None:
                # claims: blocks other agents are still flying keep claim_disc of their pre-visit mass (GreedyRate)
                held = [(q["blk"][0], mass[q["blk"][0]]) for q in st if q["blk"] is not None and q["t"] > a["t"]]
                for rc, m in held:
                    mass[rc] = m / max(1.0 - q_pod(held, rc, st), 1e-9) * cd
                band, (r, c) = self._next_block(mass, a["x"], a["y"], a["band"], None, pr)
                for rc, m in held:
                    mass[rc] = m
            else:
                band, (r, c) = self._next_block(mass, a["x"], a["y"], a["band"], fx, pr)
            if band == "rtb":                                      # candidate: return and swap now
                self._rtb_swap(w, a, packs, slots, lg)
                continue
            bx, by = self.BX[r, c], self.BY[r, c]
            dist = math.hypot(bx - a["x"], by - a["y"])
            t_tr = self._t_transit(a["band"], band, dist, pr)
            t_s = float(pr.v.t_search[band][r, c])
            e_tr, e_s = t_tr * pr.P, t_s * pr.P
            if self._return_now(w, a):                             # executed rule: energy < rtb_e -> return, swap
                self._rtb_swap(w, a, packs, slots, lg)
                continue
            R_blk = self._ret_blk(w, r, c, band, pr)[0] + a.get("dR", 0.0)
            frac = 1.0 if a["e"] - e_tr - e_s >= R_blk else (a["e"] - e_tr - R_blk) / e_s
            if frac <= 0.0:                                        # aborts in transit (the rule has no can-finish check)
                tw = min(max(a["e"] - a["R"], 0.0) / pr.P, t_tr)
                fr = tw / max(t_tr, 1e-9)
                a["t"] += tw; a["e"] -= tw * pr.P
                a["x"] += fr * (bx - a["x"]); a["y"] += fr * (by - a["y"])
                a["R"], a["tR"] = self.ret_need(w, a["x"], a["y"], a["band"], pr=pr)
                a["R"] += a.get("dR", 0.0)
                self._rtb_swap(w, a, packs, slots, lg)
                continue
            t_s *= frac
            t_end = a["t"] + t_tr + t_s
            p = float(pr.v.pod[band][r, c]) * frac                 # aborted visit: the flown share of the block
            Dj = float((Du if band == "under" else Da)[r, c])
            # first detections in this visit (only if the agent is still flying: the visit sequence is the base
            # policy's as if every agent survives; each visit detects with P(agent alive))
            pa = p * a["alive"]
            pf = mass0[r, c] * surv[r, c] * pa
            t_det = a["t"] + t_tr + 0.5 * t_s
            if Q is None:
                cost += pf * (t_det + Dj + rev.t_review_s + F_rev * 900.0)
            else:                                           # sensed transit: above when flown above (rule's model)
                vv = pr.v
                v_up = band == "above" or a["band"] != "under" or (
                    self._ax and band == "under" and dist > self.XFER_MIN
                    and 2 * self.switch_s + dist / vv.va < dist / vv.vu)
                t_sense = dist / (vv.va if v_up else vv.vu)
                cnt, tb = self._queue_visit(self._q_cams(w, pr.cams) if pr.cams else q_cams, r, c, band, t_s,
                                            t_sense, "above" if v_up else "under", float(mass[r, c]), m_tr)
                Q.append((t_det + Dj, cnt, pf, tb, t_det))
            surv[r, c] *= (1 - pa)
            mass[r, c] *= (1 - p)
            if band == "under":                                    # lost if alive and still searching
                h = float(pr.haz[r, c]) * frac
                e_loss += h * a["alive"] * float(surv.ravel() @ mass0.ravel())
                a["alive"] *= 1.0 - h
            a["t"], a["x"], a["y"], a["band"] = t_end, bx, by, band
            a["blk"], a["p"] = ((r, c), band), p
            a["e"] -= (t_tr + t_s) * pr.P
            a["R"], a["tR"] = self._ret_blk(w, r, c, band, pr)
            a["R"] += a.get("dR", 0.0)
            if band == "under":                                    # expected sortie truncation by failsafe aborts
                de = float(pr.qab[r, c]) * frac * max(a["e"] - a["R"], 0.0)
                a["e"] -= de
                if self.abort_e_back:
                    a["e_ab"] = a.get("e_ab", 0.0) + de
            if frac < 1.0:
                a["blk"] = None
                self._rtb_swap(w, a, packs, slots, lg)
        self._fast = None
        p_miss = float((mass0 * surv).sum())
        self._miss_cost = self._terminal(w, H, p_miss, float(mass0.sum()))
        if Q is not None:
            cost += self._queue_cost(w, Q, self._queue_backlog(w, self._q_node), self._miss_cost)
        return cost + p_miss * self._miss_cost + self.c_loss * e_loss

    # ---- review queue model (queue=True; W16 12-06) ------------------------------------------------------------------
    # The base's operator reviews one chip per t_review_s, highest P(true) first (Responder.p_true at submission), and
    # drops chips older than max_wait_s (world/review.py). Every searched block (and every sensed above-canopy transit)
    # sends false-alarm chips to that queue at the engine's rate (looks/s from DELTA_VIEW / T_VIEW / FPS_MAX x confirmed
    # FA per look, per camera, by the cover flown over); a true detection is confirmed only after the higher-priority
    # chips ahead of it. Fluid priority queue on score bins: the workload ranked above bin g, W_g(t), drains at 1 s/s and
    # grows by t_review x (chips arriving in bins > g); a true chip of bin g arriving at t_a is reviewed when W_g first
    # reaches 0 after t_a, dropped if that is later than max_wait_s, and unconfirmed (miss) if after t_max.
    def _queue_tables(self, w):
        """per block and band: confirmed FA per look by camera and looks per second flown; conf atoms of false and true
        chips with the Responder's likelihood terms (score = m pt lt / (m pt lt + fa lf), respond.Responder.p_true)."""
        from optsearch.plan.model import under_speed
        from optsearch.plan.respond import conf_lik, p_look_from_conf
        from optsearch.world import detect as D
        rng = np.random.default_rng(0)
        q = (np.arange(Q_K) + 0.5) / Q_K
        cf = np.quantile(rng.beta(2, 4, 20000), q)                          # engine _detect: false conf ~ Beta(2, 4)
        cp = rng.uniform(0.05, 0.6, 20000)                                  # true: Beta(2 + 6p, 3), p as conf_lik
        ct = np.quantile(rng.beta(2 + 6 * cp, 3), q)

        def terms(cs):
            a = np.array([float(D.p_track(p_look_from_conf(x))) * conf_lik(x, True) for x in cs])
            return a, np.array([conf_lik(x, False) for x in cs])
        self.q_af, self.q_bf = terms(cf)
        self.q_at, self.q_bt = terms(ct)
        # respond.P_TRUE_MODEL 'v2': pure likelihoods (no p_track(conf) factor) and per-camera sweep widths
        self.q_lf_f = np.array([conf_lik(x, True) for x in cf]); self.q_lt_t = np.array([conf_lik(x, True) for x in ct])
        from optsearch.plan.model import SenseModel
        self.q_W = {}
        lps = lambda v: np.clip(np.asarray(v, float) / E.DELTA_VIEW, 1.0 / E.T_VIEW, E.FPS_MAX)   # World._sense
        self.q_lps = {"under": G.block_mean(lps(under_speed(w, self.vu))), "above": np.full((NB, NB), float(lps(self.va)))}
        cov = np.asarray(w.site.cells["cover"], float)
        ucov, inv = np.unique(np.round(cov, 3), return_inverse=True)
        cams = sorted({c for sp in w.team for c in sp.cams})
        mod_of = getattr(D, "mod_of", lambda c: "thermal" if "thermal" in c else "rgb")   # (tag: no mod_of)
        self.q_fa, self.q_mod = {}, {c: mod_of(c) for c in cams}
        for cam in cams:                                                    # World._look_under / _look_above
            sm = SenseModel(w, cams=(cam,))
            self.q_W[cam] = {b: G.block_mean(np.broadcast_to(np.asarray(sm.Wc[cam][b], float), cov.shape))
                             for b in ("under", "above")}
            fa_a = np.array([D.fa_confirmed_per_look(cam, "above", float(v)) for v in ucov])[inv].reshape(cov.shape)
            self.q_fa[cam] = {"under": np.full((NB, NB), float(D.fa_confirmed_per_look(cam, "under", 1.0))),
                              "above": G.block_mean(fa_a)}

    def _q_cams(self, w, cams=None):
        """cameras that look now (RGB is off at night: World._sense); cams = a drone's own (default: the team's)."""
        night = bool(getattr(w, "night", False))
        base = sorted(self.q_fa) if cams is None else [c for c in cams if c in self.q_fa]
        out = [c for c in base if not (night and self.q_mod[c] == "rgb")]
        return out or base

    @staticmethod
    def _q_bin(s):
        return np.digitize(np.log10(np.maximum(s, 1e-12)), Q_EDGES)

    def _queue_backlog(self, w, i):
        """W_g at t = 0: the review backlog as node i knows it (detections it knows of with no known review result, not
        older than the 2 h drop), each scored by the Responder's P(true) as the base does, as the workload ranked above
        each score bin, plus half a review in progress."""
        key = (w.t, i)
        if self._qb is not None and self._qb[0] == key:
            return self._qb[1]
        kn, rv = w.know[i], w.review
        cnt = np.zeros(len(Q_EDGES) + 1)
        for k, pkt in kn.dets.items():
            if k in kn.reviewed or w.t - pkt["t"] > rv.max_wait_s:
                continue
            g = self._qscore.get(k)
            if g is None:
                sc = float(self.R.p_true(i if i < w.N else w.N, pkt)) if self.use_resp else 0.0
                g = self._qscore[k] = int(self._q_bin(sc))
            cnt[g] += 1
        W0 = rv.t_review_s * (cnt[::-1].cumsum()[::-1] - cnt) + (0.5 * rv.t_review_s if cnt.sum() else 0.0)
        W0 = np.minimum(W0, rv.max_wait_s)
        self._qb = (key, W0)
        return W0

    def _queue_visit(self, cams, r, c, band, t_s, t_sense, tr_band, m_blk, m_tr):
        """false chips by score bin sent by one visit (search t_s in band; sensed transit t_sense in tr_band) and the
        score bins of a true chip from it (Q_K conf atoms per camera, equal weight). Local mass of the 3 x 3-cell window
        the Responder sums: 9/16 of the block's in-model mass (transit chips: m_tr)."""
        cnt = np.zeros(len(Q_EDGES) + 1)
        tb = []
        from optsearch.plan import respond as RS
        if getattr(RS, "P_TRUE_MODEL", "v1") == "v2":   # respond.p_true_v2: density x sweep width vs FA per metre
            for cam in cams:
                fa, W = float(self.q_fa[cam][band][r, c]), float(self.q_W[cam][band][r, c])
                ft = fa / E.DELTA_VIEW
                n = t_s * float(self.q_lps[band][r, c]) * fa
                lt = (m_blk / 1e4) * W
                np.add.at(cnt, self._q_bin(lt * self.q_lf_f / (lt * self.q_lf_f + ft * self.q_bf + 1e-300)), n / Q_K)
                if t_sense > 0.0:
                    fa2, W2 = float(self.q_fa[cam][tr_band][r, c]), float(self.q_W[cam][tr_band][r, c])
                    nt = t_sense * float(self.q_lps[tr_band][r, c]) * fa2
                    l2 = (m_tr / 1e4) * W2
                    np.add.at(cnt, self._q_bin(l2 * self.q_lf_f / (l2 * self.q_lf_f + fa2 / E.DELTA_VIEW * self.q_bf
                                                                    + 1e-300)), nt / Q_K)
                tb.append(self._q_bin(lt * self.q_lt_t / (lt * self.q_lt_t + ft * self.q_bt + 1e-300)))
            return cnt, np.concatenate(tb)
        ml, mt = m_blk * (9.0 / 16.0), m_tr * (9.0 / 16.0)
        for cam in cams:
            fa = float(self.q_fa[cam][band][r, c])
            n = t_s * float(self.q_lps[band][r, c]) * fa
            np.add.at(cnt, self._q_bin(ml * self.q_af / (ml * self.q_af + fa * self.q_bf + 1e-300)), n / Q_K)
            if t_sense > 0.0:
                ft = float(self.q_fa[cam][tr_band][r, c])
                nt = t_sense * float(self.q_lps[tr_band][r, c]) * ft
                np.add.at(cnt, self._q_bin(mt * self.q_af / (mt * self.q_af + ft * self.q_bf + 1e-300)), nt / Q_K)
            tb.append(self._q_bin(ml * self.q_at / (ml * self.q_at + fa * self.q_bt + 1e-300)))
        return cnt, np.concatenate(tb)

    def _queue_cost(self, w, Q, W0, miss):
        """expected cost of the true detections in Q = [(t_arrival at base, false-chip bins, p_first, true bins, t_det)]
        through the review queue (fluid priority queue, see above)."""
        rv = w.review
        tr, mw, F_rev = rv.t_review_s, rv.max_wait_s, 1.0 - rv.recall_h
        T_rem = float(w.t_max - w.t) if self.censor else float("inf")
        vm = self._v_miss(w)
        order = sorted(range(len(Q)), key=lambda j: Q[j][0])
        A = len(order) + 1
        T = np.zeros(A)
        Wa = np.empty((A, len(W0)))
        W = W0.copy()
        Wa[0] = W
        for e, j in enumerate(order, 1):
            T[e] = Q[j][0]
            cnt = Q[j][1]
            W = np.minimum(np.maximum(W - (T[e] - T[e - 1]), 0.0) + tr * (cnt[::-1].cumsum()[::-1] - cnt), mw)
            Wa[e] = W
        Z = np.empty_like(Wa)
        Z[-1] = T[-1] + Wa[-1]
        for e in range(A - 2, -1, -1):
            z = T[e] + Wa[e]
            Z[e] = np.where(z <= T[e + 1], z, Z[e + 1])
        cost = 0.0
        self._q_stats = [0.0, 0.0, 0.0]          # expected (wait x p, dropped p, after-t_max p) for diagnostics
        for e, j in enumerate(order, 1):
            t_arr, _, pf, tb = Q[j][:4]
            if pf <= 0.0:
                continue
            wait = Z[e, tb] - t_arr
            t_conf = t_arr + wait + tr
            drop = wait >= mw
            late = ~drop & (t_conf > T_rem)
            c = np.where(drop, miss, np.where(late, T_rem + vm, t_conf + F_rev * 900.0))
            cost += pf * float(c.mean())
            self._q_stats[0] += pf * float(np.where(drop | late, 0.0, wait).mean())
            self._q_stats[1] += pf * float(drop.mean())
            self._q_stats[2] += pf * float(late.mean())
        return cost

    # ---- heterogeneous fleets (SYSTEM §13 I3; W16 12-06) ----------------------------------------------------------
    # Each planning-model agent carries its drone class's profile: in-model power, pack energy, charger rate and pack
    # pool (packs are airframe-specific), hazard and abort tables at the class's v_safe, return-energy cache, cameras,
    # and the rule's per-class view (speeds within the airframe's range, permitted bands, POD / search-time tables:
    # GreedyRate.view, W15; stub here until it lands). The default class's profile IS the team-level attributes, so the
    # default fleet is computed exactly as before. Tethered relays never leave the base; fixed wings loiter at v_min.
    def _key(self, w, j):
        """profile key of drone j: None for the default class with the rule's cameras (GreedyRate.view returns the
        policy itself), else (class key, cameras) as GreedyRate.view keys its views."""
        if j is None or not hasattr(w, "_ckey") or not 0 <= j < w.N:
            return None
        if hasattr(self, "view"):
            return None if self.view(w, j) is self else (w._ckey(j), tuple(sorted(w.cams_of(j))))
        k = w._ckey(j)
        return None if k == getattr(E, "DEFAULT_KEY", None) else (k, tuple(sorted(w.cams_of(j))))

    def _view(self, w, j):
        """the rule's per-class view of drone j (GreedyRate.view when present, else a stub: speeds clamped to the
        airframe's range, bands restricted to the airframe's, default POD / search-time tables)."""
        if hasattr(self, "view") and j is not None:
            return self.view(w, j)
        if self._key(w, j) is None:
            return SimpleNamespace(vu=self.vu, va=self.va, bands=self.bands, pod=self.pod, t_search=self.t_search,
                                   su=self.su, sa=self.sa)
        lo, hi = w.v_range_of(j)
        bands = tuple(b for b in self.bands if b in w.bands_of(j)) or ("above",)
        return SimpleNamespace(vu=min(self.vu, hi), va=min(max(self.va, lo), hi), bands=bands, pod=self.pod,
                               t_search=self.t_search, su=self.su, sa=self.sa)

    def _prof(self, w, j=None):
        """planning profile of drone j's class (cached per class; cleared when the weather changes)."""
        k = self._key(w, j)
        p = self._profs.get(k)
        if p is not None:
            return p
        lg = w.cond.logistics
        if k is None:
            p = _DefaultProfile(self, w)
        else:
            af, v = w.af_of(j), self._view(w, j)
            wind = w.cond.wind_band("above")
            fw, teth = af.fw is not None, af.tether is not None
            vsr = {1.0: w.vsafe_of(j, 1.0), 0.0: w.vsafe_of(j, 0.0)}
            if fw:                                   # no hover: cruise / loiter at the airframe's speeds
                P = float(w.power_w_of(j, max(v.va, af.fw.v_min) + 0.5 * wind, "above"))
                P_rel = float(w.power_w_of(j, af.fw.v_min + 0.5 * wind, "above"))
            else:
                P = P_rel = float(w.hover_w_of(j, wind))
            if "under" in v.bands:
                vs = np.minimum(vsr[1.0], v.vu)
                ev = G.block_mean(F.hazard_per_m(vs, vsr[1.0])) * (100.0 * 100.0 / v.su) * E.TORTUOSITY
            else:
                ev = np.zeros((NB, NB))
            p = SimpleNamespace(key=k, v=v, P=P, P_relay=P_rel, pack_j=w.pack_j_of(j), charge=w.charge_rate_of(j),
                                pool=af.name, haz=ev * E.P_CRASH,
                                qab=ev * (1.0 - E.P_CRASH) if self.price_aborts else np.zeros_like(ev), ret={},
                                af=af, vsafe=vsr, tether=teth, fw=fw, cams=tuple(w.cams_of(j)))
        self._profs[k] = p
        return p

    def _bscore(self, mass, dist, band, band_now, pr=None):
        """the rule's block score for a drone of profile pr (GreedyRate.block_score with its class view)."""
        if pr is None or pr.key is None:
            return self.block_score(mass, dist, band, band_now)
        if self._bs_v:
            return self.block_score(mass, dist, band, band_now, v=pr.v)
        save = (self.vu, self.va, self.pod, self.t_search, self.su, self.sa)
        v = pr.v
        self.vu, self.va, self.pod, self.t_search, self.su, self.sa = v.vu, v.va, v.pod, v.t_search, v.su, v.sa
        try:
            return self.block_score(mass, dist, band, band_now)
        finally:
            self.vu, self.va, self.pod, self.t_search, self.su, self.sa = save

    def _D_now(self, w):
        """delivery-delay tables: base only (LinkTables), or with the relay-role drones' hover points when roles are on."""
        if not self.roles_on:
            return self.LT.D_under, self.LT.D_above
        kn = w.know[w.N]
        return self._D_relays(w, [tuple(kn.last_pos[j]) if kn.last_contact[j] >= 0 else (0.0, 60.0)
                                  for j in range(w.N) if self.role.get(j) == "relay" and not self.gone(w, w.N, j)])

    def _D_relays(self, w, pts):
        """D tables with relays hovering at the RelayTables candidates nearest to pts."""
        if not pts:
            return self.LT.D_under, self.LT.D_above
        if not hasattr(self, "RT"):
            self.RT = RelayTables(w, self.LT)
        if len(self.RT.q) == 0:
            return self.LT.D_under, self.LT.D_above
        idx = [int(np.argmin(np.hypot(self.RT.q[:, 0] - x, self.RT.q[:, 1] - y))) for x, y in pts]
        key = tuple(sorted(idx))
        if key not in self._dcache:
            self._dcache[key] = self.RT.delays(self.LT, list(key))
        return self._dcache[key]

    def _horizon(self, w):
        """simulated horizon: self.H, or the rest of the mission if shorter (objective censored at t_max)."""
        return min(self.H, max(w.t_max - w.t, 1.0)) if self.censor else self.H

    def _terminal(self, w, H, p_miss, m0):
        """cost per unit of unfound mass at the horizon. censor=True (default): the engine's objective, time censored at
        t_max plus v_miss (w.v_miss_s) per unit of probability still unfound at t_max. If the horizon reaches t_max the
        cost is H + v_miss; otherwise the rest of the mission (R = t_max - t - H) is extrapolated with a constant hazard
        equal to the simulated segment's (the team keeps finding mass at the rate the base policy just achieved):
        H + (1 - exp(-lam R)) / lam + exp(-lam R) v_miss. censor=False: the legacy constant cost-to-go H + V_REM
        (not the engine's objective; kept for the archived configuration)."""
        if not self.censor:
            return H + V_REM
        vm = self._v_miss(w)
        R = max(w.t_max - w.t - H, 0.0)
        if R <= 0.0:
            return H + vm
        lam = -math.log(max(p_miss, 1e-12) / max(m0, 1e-12)) / H if p_miss < m0 else 0.0
        if lam * R < 1e-9:
            return H + R + vm
        q = math.exp(-lam * R)
        return H + (1.0 - q) / lam + q * vm

    def _v_miss(self, w):
        """cost (s) per unit of probability unfound at t_max: the world's v_miss_s (engine.V_MISS_S)."""
        if self.v_miss is not None:
            return self.v_miss
        return float(getattr(w, "v_miss_s", getattr(E, "V_MISS_S", 86400.0)))

    def _prep_agent(self, w, a, drift_sd=0.0):
        """attach the executed rule's return need at the agent's position (R, tR) and the drift term dR (3 drift sd of
        extra return distance, position-independent in plan/common.return_energy)."""
        a = dict(a)
        if "pr" not in a:
            a["pr"] = self._prof(w, None)                 # default class (agents built without a drone)
        if "R" in a:
            return a
        if a["band"] in ("under", "above"):
            e1, t1 = self.ret_need(w, a["x"], a["y"], a["band"], drift_sd, pr=a["pr"])
            e0, _ = self.ret_need(w, a["x"], a["y"], a["band"], 0.0, pr=a["pr"])
            a["R"], a["tR"], a["dR"] = e1, t1, e1 - e0
        else:
            a["R"], a["tR"], a["dR"] = 0.0, 0.0, 0.0
        return a

    def _return_now(self, w, a):
        """in-model copy of GreedyRate.decide's guard: an airborne searcher with energy below rtb_e returns."""
        return a["band"] != "ground" and a["e"] < a["R"]

    def _rtb_swap(self, w, a, packs, slots, lg):
        """return (climb-out + flight home), land, swap: the landed pack goes on the earliest free charger slot, the
        drone takes the earliest-ready pack (engine World._swap_pack)."""
        pr = a.get("pr") or self._prof(w, None)
        pool = packs.setdefault(pr.pool, [])                       # packs are airframe-specific
        t_land = a["t"] + a["tR"]
        q = min(range(len(slots)), key=slots.__getitem__) if slots else None
        e_land = max(a["e"] - a["R"] / self.rtb_margin, 0.0) + a.pop("e_ab", 0.0)    # abort energy comes back (abort_e_back)
        if q is not None:
            st_c = max(t_land, slots[q])
            slots[q] = st_c + max(pr.pack_j - e_land, 0.0) / pr.charge
            pool.append(slots[q])
        t_pack = pool.pop(min(range(len(pool)), key=pool.__getitem__)) if pool else t_land
        a["t"] = max(t_land, t_pack) + lg.swap_s
        a["x"] = a["y"] = 0.0; a["band"] = "ground"; a["e"] = pr.pack_j
        a["R"] = a["tR"] = a["dR"] = 0.0

    # ---- decision --------------------------------------------------------------------------------------------------
    def _base_mass(self, w, i, mass0):
        """block mass as the base policy sees it: blocks teammates are searching keep claim_disc of their mass
        (GreedyRate._search, same knob)."""
        mass0 = mass0.copy()
        node = w.N if i < 0 else i                                 # -1: the base's view (role decisions)
        for j, c in self.claims_seen(w, node).items():             # claims as node knows them (W23 F4b, ClaimBook)
            if c[0] == "blk" and not self.gone(w, node, j):
                mass0[c[1]] *= self.claim_disc
        return mass0

    def _agents(self, w, i, searchers=None):
        """planning-model agents from node i's knowledge: i itself (exact energy, drift) and the teammates it believes
        alive and searching (at their claimed block, half a pack: energy telemetry is not in the knowledge)."""
        d = w.drones[i]
        kn = w.know[i]
        if searchers is None:
            searchers = [j for j in range(w.N) if self.role.get(j, w.team[j].role) == "searcher"]
        agents, me = [], None
        for j in searchers:
            if j == i:
                me = len(agents)
                bx, by = d.believed
                agents.append(self._prep_agent(w, dict(x=bx, y=by, band=d.band, t=0.0, e=d.energy, pr=self._prof(w, i)),
                                               d.drift_sd))
            elif kn.last_contact[j] >= 0 and not self.gone(w, i, j):
                agents.append(self._teammate(w, kn, j, i))
        return agents, me

    def _note_tele(self, w):
        """telemetry snapshots (W23 F4a): for every node and each teammate it was in contact with at the last link
        exchange, j's band, pad / swap state, plan progress and energy as of now. Planning reads these, never j's live
        state: out of contact, the snapshot ages (energy drawn at holding power since)."""
        t_ex = w.t - E.DT_LINK
        for n in range(w.N + 1):
            lc = w.know[n].last_contact
            for j in range(w.N):
                if j != n and lc[j] >= t_ex:
                    dj = w.drones[j]
                    p = dj.plan
                    self._tele[(n, j)] = dict(t=float(w.t), band=dj.band, swap_until=float(dj.swap_until),
                                              energy=float(dj.energy), drift_sd=dj.drift_sd,
                                              tag=p.tag if p is not None else None, pband=p.band if p is not None else None,
                                              prog=dj.wp_i / max(len(p.wps), 1) if p is not None else 0.0)

    TELE_S = 30.0         # s: telemetry (energy, band, pad state) of a teammate heard within this is used

    def _teammate(self, w, kn, j, i=None):
        """planning-model agent for teammate j. Recently heard (TELE_S): its reported energy and band, on the pad until
        its swap ends, else at its claimed block (finishing it first: free after the block's remaining search time).
        Otherwise the original assumption: at its claimed block, free in 60 s, half a pack."""
        if i is None:
            i = next(n for n in range(w.N + 1) if w.know[n] is kn)
        px, py = kn.last_pos[j]
        pr = self._prof(w, j)
        c = self.claims_seen(w, i).get(j)
        blk = c[1] if c and c[0] == "blk" else None
        if blk is not None:
            px, py = self.BX[blk], self.BY[blk]
        tm = self._tele.get((i, j))
        if w.t - kn.last_contact[j] <= self.TELE_S and tm is not None:
            age = w.t - tm["t"]                                     # 0 when in contact at the last exchange
            if tm["band"] == "ground":
                return self._prep_agent(w, dict(x=0.0, y=0.0, band="ground", t=float(max(tm["swap_until"] - w.t, 0.0)),
                                                e=pr.pack_j, pr=pr))
            band = tm["band"] if tm["band"] in ("under", "above") else "above"
            t_left = 60.0
            if blk is not None and tm["tag"] is not None and tm["tag"].startswith("blk"):
                band = tm["pband"]
                t_left = max(float(pr.v.t_search[band][blk]) * max(1.0 - tm["prog"], 0.0) - age, 0.0)
            e = tm["energy"] - (age + t_left) * pr.P
            return self._prep_agent(w, dict(x=float(px), y=float(py), band=band, t=t_left, e=e, pr=pr), tm["drift_sd"])
        return dict(x=float(px), y=float(py), band="above", t=60.0, e=pr.pack_j * 0.5, pr=pr)

    def _candidates(self, w, d, mass0, a_me):
        """the base policy's top-M blocks per band (the base action is the first); with cand='ext' also far high-mass
        blocks and blocks finishable on the current pack; with rtb_cand the 'return and swap now' action."""
        bx, by = d.believed
        dist = np.hypot(self.BX - bx, self.BY - by)
        cands, seen = [], set()
        pr = a_me.get("pr") or self._prof(w, None)

        def add(band, k):
            rc = np.unravel_index(int(k), (NB, NB))
            key = (band, (int(rc[0]), int(rc[1])))
            if key not in seen:
                seen.add(key); cands.append(key)
        base = self._next_block(mass0, bx, by, d.band, None, pr)
        add(base[0], np.ravel_multi_index(base[1], (NB, NB)))
        for band in pr.v.bands:
            sc, t_tr, t = self._bscore(mass0, dist, band, d.band, pr)
            sc = sc.ravel()
            for k in np.argsort(-sc)[:self.M]:
                add(band, k)
            if self.cand == "ext":
                for k in np.argsort(-(mass0 * pr.v.pod[band]).ravel())[:self.m_far]:
                    add(band, k)
                if a_me["band"] != "ground":
                    e_need = (t_tr + pr.v.t_search[band]) * pr.P
                    R = self._ret_tab(w, band, pr) + a_me.get("dR", 0.0)
                    fit = (a_me["e"] - e_need >= R).ravel()
                    if fit.any():
                        for k in np.argsort(-np.where(fit, sc, -1.0))[:self.m_far]:
                            if fit[k]:
                                add(band, k)
        if self.rtb_cand and a_me["band"] != "ground":
            cands.append(("rtb", (0, 0)))
        return cands

    def _ret_tab(self, w, band, pr=None):
        """per-block return-energy table (drift 0) for the current conditions (block centres; executed rule)."""
        key = ("tab", band)
        cache = self._ret if pr is None or pr.key is None else pr.ret
        if key not in cache:
            cache[key] = np.array([[self._ret_blk(w, r, c, band, pr)[0] for c in range(NB)] for r in range(NB)])
        return cache[key]

    def _search(self, w, i):
        if self._pending(w, i):
            return
        self._q_node = i                                   # review backlog as node i knows it (queue model)
        d = w.drones[i]
        b, _ = self.belief.posterior(w.know[i], w.t)
        mass0 = self._base_mass(w, i, G.block_sum(b))
        searchers = [j for j in range(w.N) if self.role.get(j, w.team[j].role) == "searcher"
                     and (j == i or not self.gone(w, i, j))]
        agents, me = self._agents(w, i, searchers)
        agents += self._relay_agents(w, i)
        cands = self._candidates(w, d, mass0, agents[me])
        best, arg = np.inf, None
        Js = []
        if self.dev_margin >= 1e17 and not self.log_on:     # ro_roles: the base block is always kept; skip its J
            arg = cands[0]
        elif self.block_K <= 1:
            for cand in cands:
                J = self._simulate(w, agents, {me: cand}, mass0)
                Js.append(J)
                if J < best:
                    best, arg = J, cand
        else:                                              # paired perturbations: same offsets for every candidate
            K = self.block_K
            pert = [agents] + [[dict(a, t=a["t"] + self.ROLE_JIT * ((n * 3 + k * 5) % 4)) if n != me else a
                                for n, a in enumerate(agents)] for k in range(1, K)]
            JK = np.array([[self._simulate(w, ag, {me: cand}, mass0) for ag in pert] for cand in cands])
            Js = list(JK.mean(1))
            k_best = int(np.argmin(Js))
            dJ = JK[k_best] - JK[0]
            se = float(dJ.std(ddof=1) / math.sqrt(K))
            ok = k_best == 0 or (float(dJ.mean()) < -2.0 * se)
            arg = cands[k_best if ok else 0]
            best = Js[cands.index(arg)]
        if self.dev_margin > 0.0 and arg != cands[0] and Js and Js[0] - best < self.dev_margin:
            arg, best = cands[0], Js[0]
        if self.log_on:
            self._log(w, i, d, mass0, agents, me, cands, Js, arg)
        band, (r, c) = arg
        if band == "rtb":
            self.mode[i] = "rtb"
            self.claim.pop(i, None)
            w.set_plan(i, E.Plan([(0.0, 0.0)], band="above", speed=8.0, sense=False, on_arrival="land", tag="rtb"))
            return
        self._issue(w, i, band, int(r), int(c))

    def _relay_agents(self, w, i):
        """drones in the relay role, as planning-model agents that only draw packs (hover until rtb_e, swap)."""
        if not self.roles_on:
            return []
        out = []
        kn = w.know[i]
        for j in range(w.N):
            if self.role.get(j) == "relay" and not w.team[j].perch and (j == i or not self.gone(w, i, j)):
                x, y = kn.last_pos[j] if j != i else w.drones[j].believed
                pr = self._prof(w, j)
                e = w.drones[j].energy if j == i else pr.pack_j * 0.5
                out.append(self._prep_agent(w, dict(x=float(x), y=float(y), band="above", t=0.0, e=e, relay=True,
                                                    hx=float(x), hy=float(y), pr=pr)))
        return out

    # ---- role allocation (relay <-> searcher) as a rollout decision ----------------------------------------------------
    def decide(self, w):
        self._note_tele(w)
        if self.roles_on and role_epoch(self, w):
            self._sense(w)
            self._roles(w)
        if not self.roles_on or all(self.role[j] == sp.role for j, sp in enumerate(w.team)):
            return super().decide(w)
        from dataclasses import replace
        saved = w.team                       # the rule's branches read the role from the team list: present the
        w.team = [replace(sp, role=self.role[j]) for j, sp in enumerate(saved)]   # planner's roles for this call only
        try:
            super().decide(w)
        finally:
            w.team = saved

    def _relay_point(self, w, kn, searchers):
        """where the rule's relay would hover: the searchers' centroid clamped to relay_r (GreedyRate._relay)."""
        pos = [kn.last_pos[j] for j in searchers if kn.last_contact[j] >= 0]
        cx, cy = np.mean(pos, axis=0) if pos else (0.0, 60.0)
        r = math.hypot(cx, cy)
        if r > self.relay_r:
            cx, cy = cx * self.relay_r / r, cy * self.relay_r / r
        return float(cx), float(cy)

    ROLE_K = 4            # paired perturbations of the role evaluation (teammates' free times jittered)
    ROLE_JIT = 30.0       # s: jitter step
    ROLE_EPS = 0.002      # relative J improvement a role switch must also clear

    def role_J(self, w, roles, mass0=None, jit=0):
        """expected cost J of the team under role assignment `roles` (base's knowledge; searchers on the base policy
        from their claimed blocks or last positions; relay-role drones hover at the rule's relay point and draw packs;
        delivery delays D_j with those relays). jit > 0 delays each agent's first decision by a deterministic multiple
        of ROLE_JIT (same offsets for every assignment: paired perturbations)."""
        kn = w.know[w.N]
        if mass0 is None:
            b, _ = self.belief.posterior(kn, w.t)
            mass0 = self._base_mass(w, -1, G.block_sum(b))
        alive = [j for j in range(w.N) if kn.last_contact[j] >= 0 and not self.gone(w, w.N, j)]   # status, not truth
        srch = [j for j in alive if roles[j] == "searcher"]
        rel = [j for j in alive if roles[j] == "relay" and not w.team[j].perch]
        agents = []
        for j in srch:
            if roles[j] != self.role.get(j):          # a relay becoming a searcher: from its hover point, its energy
                x, y = kn.last_pos[j]
                pr = self._prof(w, j)
                tm = self._tele.get((w.N, j)) if w.t - kn.last_contact[j] <= self.TELE_S else None   # telemetry
                e = tm["energy"] - (w.t - tm["t"]) * pr.P if tm is not None else pr.pack_j * 0.5
                band = "ground" if tm is not None and tm["band"] == "ground" else "above"
                agents.append(self._prep_agent(w, dict(x=float(x), y=float(y), band=band, t=0.0, e=e, pr=pr)))
            else:
                agents.append(self._teammate(w, kn, j, w.N))
            agents[-1]["t"] += self.ROLE_JIT * ((j * 3 + jit * 5) % 4) if jit else 0.0
        q = self._relay_point(w, kn, srch)
        for j in rel:
            pr = self._prof(w, j)
            hx, hy = (0.0, 0.0) if pr.tether else q                # a tethered relay stays at the base
            agents.append(dict(x=hx, y=hy, band="above", t=0.0, e=pr.pack_j * 0.5, relay=True, hx=hx, hy=hy, pr=pr))
        D = self._D_relays(w, [q] * len(rel)) if rel else (self.LT.D_under, self.LT.D_above)
        if not srch:
            return float("inf")
        return self._simulate(w, agents, {}, mass0, D=D)

    def _roles(self, w):
        """one switch at most per call: keep the current roles (the base action) or flip one non-perch drone between
        relay and searcher. Each assignment is scored on ROLE_K paired perturbations; a flip is issued only if its mean
        J is below the current assignment's by more than 2 paired standard errors and ROLE_EPS x J (the greedy base
        policy's J responds chaotically to small changes, so single-sample differences of ~1 % are noise). The current
        assignment is always a candidate: the issued assignment's mean J never exceeds it under the model."""
        kn = w.know[w.N]
        self._q_node = w.N
        b, _ = self.belief.posterior(kn, w.t)
        mass0 = self._base_mass(w, -1, G.block_sum(b))
        cur = dict(self.role)
        K = self.ROLE_K
        J0 = np.array([self.role_J(w, cur, mass0, jit=k) for k in range(K)])
        best, arg = float(J0.mean()), None
        self.role_log.append(dict(t=w.t, keep=float(J0.mean()), alt={}))
        for j in range(w.N):
            sp = w.team[j]
            if sp.perch or not role_reachable(kn, j, w.t) or self.gone(w, w.N, j) or cur[j] not in ("searcher", "relay"):
                continue
            alt = dict(cur); alt[j] = "searcher" if cur[j] == "relay" else "relay"
            if hasattr(w, "af_of") and alt[j] not in w.af_of(j).roles:      # role illegal for this airframe
                continue
            Ja = np.array([self.role_J(w, alt, mass0, jit=k) for k in range(K)])
            if not np.all(np.isfinite(Ja)):
                continue
            dJ = Ja - J0
            m, se = float(dJ.mean()), float(dJ.std(ddof=1) / math.sqrt(K)) if K > 1 else 0.0
            self.role_log[-1]["alt"][j] = float(Ja.mean())
            if m < -2 * se and m < -self.ROLE_EPS * float(J0.mean()) and Ja.mean() < best:
                best, arg = float(Ja.mean()), j
        if arg is not None:
            self.role[arg] = "searcher" if cur[arg] == "relay" else "relay"
            if hasattr(w, "set_role"):                 # engine: store-and-forward reads the planner-assigned role
                w.set_role(arg, self.role[arg])
            self.claim.pop(arg, None)
            self.pend.pop(arg, None)
            self._xpend.pop(arg, None)
            if self.role[arg] == "searcher":
                self.mode[arg] = None
        self.role_log[-1]["chosen"] = arg

ROLE_AT_LAUNCH = True    # lead 12-07: the first role decision is at launch (t = 0), not at the first 300 s epoch; at core3 the
                         # role rollout flipped relay->searcher at t=300 in 39/48 missions and lost ~300 s to a 4+0 team (W26)
                         # (paper-world-v1: first decision at t = role_every; compat flag)
ROLE_ON_CONTACT = True   # W25 item 10: a role command reaches drone j only over a live link, so only drones the base hears
                         # now (last contact within E.DT_LINK) are flip candidates; others wait for a later role epoch
                         # (paper-world-v1: any drone ever heard from; compat flag)


def role_epoch(pl, w):
    """role decision now? Every role_every s from t > 0; with ROLE_AT_LAUNCH also once at the first decision after the base
    has heard every drone (a few s after launch: at t = 0 no link exchange has happened yet, so ROLE_ON_CONTACT would
    block every flip)."""
    if w.t > 0 and w.t % pl.role_every == 0:
        pl._role0 = True
        return True
    if ROLE_AT_LAUNCH and not getattr(pl, "_role0", False):
        kn = w.know[w.N]
        if all(kn.last_contact[j] >= 0 for j in range(w.N)):
            pl._role0 = True
            return True
    return False


def role_reachable(kn, j, t):
    if kn.last_contact[j] < 0:
        return False
    return (not ROLE_ON_CONTACT) or kn.last_contact[j] >= t - E.DT_LINK


FEATS = ["mass", "mass_nbr", "pod", "t_travel", "t_search", "D", "band_under", "band_switch", "dist_base",
         "energy_frac", "teammate_min_dist", "p_found_mass", "t_mission", "haz", "pack_wait", "night", "wind_above"]


def candidate_features(pl, w, d, mass0, agents, me, cand):
    band, (r, c) = cand
    bx, by = d.believed
    dist = math.hypot(pl.BX[r, c] - bx, pl.BY[r, c] - by)
    v_tr = pl.va if band == "above" or d.band != "under" else pl.vu
    nbr = mass0[max(r - 2, 0):r + 3, max(c - 2, 0):c + 3].sum()
    others = [a for k, a in enumerate(agents) if k != me]
    tmd = min([math.hypot(pl.BX[r, c] - a["x"], pl.BY[r, c] - a["y"]) for a in others], default=5000.0)
    D = (pl.LT.D_under if band == "under" else pl.LT.D_above)[r, c]
    return [mass0[r, c], nbr, pl.pod[band][r, c], dist / v_tr, pl.t_search[band][r, c], D, float(band == "under"),
            float(band != d.band), math.hypot(pl.BX[r, c], pl.BY[r, c]), d.energy / w.pack_j, tmd,
            1.0 - float(mass0.sum()), w.t, pl.haz_under[r, c] if band == "under" else 0.0,
            min(max(w.pack_eta() - w.t, 0.0), 7200.0), float(w.night), w.cond.wind_band("above")]


def _log(self, w, i, d, mass0, agents, me, cands, Js, arg):
    X = np.array([candidate_features(self, w, d, mass0, agents, me, c) for c in cands], np.float32)
    self.dlog.append(dict(t=w.t, i=i, X=X, J=np.array(Js, np.float32), choice=cands.index(arg)))


RolloutPlanner._log = _log


class RelayTables:
    """Candidate relay hover points (300 m lattice within R_MAX of the base whose above-canopy link to the base is
    predicted up) and, per candidate, the blocks from which a searcher reaches it under / above the canopy.
    Cached on disk per site."""

    R_MAX, STEP, REACH = 1500.0, 300.0, 1200.0
    _cache = {}

    def __init__(self, w, lt, radio=None):
        import os, zlib
        radio = radio or getattr(lt, "radio", None) or C.team_radio_name(w)
        key = links_key(w, radio)
        if key in self._cache:
            self.__dict__.update(self._cache[key].__dict__); return
        fh = f"{zlib.crc32(key[3].encode()):08x}"                      # foliage parameters in the on-disk key
        f = f"{S.CACHE}/{w.site.id}/relay_tables_{radio}" + (f"_{R.MODEL_VERSION}" if hasattr(R, "MODEL_VERSION") else "") + f"_{fh}.npz"   # radio model in the key
        if os.path.exists(f):
            z = np.load(f)
            self.q, self.cov_u, self.cov_a = z["q"], z["cov_u"], z["cov_a"]
        else:
            rad = R.RADIOS[radio]
            g = np.arange(-self.R_MAX, self.R_MAX + 1, self.STEP)
            Q = np.array([(x, y) for x in g for y in g if 0 < math.hypot(x, y) <= self.R_MAX])
            rr, cc = S.Site.xy_cell(Q[:, 0], Q[:, 1])
            hq = w.canopy_top[rr, cc] + E.ABOVE_CLEAR
            ok = rad.p_up(w.links.path_loss(Q, hq, [[0.0, 0.0]], E.BASE_MAST)) >= P_TX
            Q, hq = Q[ok], hq[ok]
            bx = (np.arange(NB) - NB / 2 + 0.5) * 100.0 - S.RES / 2
            BX, BY = np.meshgrid(bx, -bx)
            cov_u = np.zeros((len(Q), NB, NB), np.float32); cov_a = np.zeros((len(Q), NB, NB), np.float32)
            for n, (qx, qy) in enumerate(Q):
                m = np.hypot(BX - qx, BY - qy) <= self.REACH
                pts = np.c_[BX[m], BY[m]]
                r2, c2 = S.Site.xy_cell(pts[:, 0], pts[:, 1])
                cov_u[n][m] = rad.p_up(w.links.path_loss(pts, E.UNDER_AGL, [[qx, qy]], hq[n]))
                cov_a[n][m] = rad.p_up(w.links.path_loss(pts, w.canopy_top[r2, c2] + E.ABOVE_CLEAR, [[qx, qy]], hq[n]))
            self.q, self.cov_u, self.cov_a = Q, cov_u, cov_a
            os.makedirs(os.path.dirname(f), exist_ok=True)
            tmp = f + f".{os.getpid()}.tmp.npz"            # atomic: parallel workers never read a half-written file
            np.savez_compressed(tmp, q=Q, cov_u=cov_u, cov_a=cov_a)
            os.replace(tmp, f)
        self._cache[key] = self

    def delays(self, lt, active):
        """D_under, D_above per block given base + relays at candidate indices `active`."""
        pu_u = lt.pu_under.copy(); pu_a = lt.pu_above.copy()
        for n in active:
            pu_u = np.maximum(pu_u, self.cov_u[n]); pu_a = np.maximum(pu_a, self.cov_a[n])
        tx = pu_a >= P_TX
        dist_tx = distance_transform_edt(~tx) * 100.0 if tx.any() else np.full((NB, NB), 5000.0)
        t_climb = (E.UNDER_AGL + 20.0) / E.V_CLIMB + 15.0
        return (np.where(pu_u >= P_TX, 0.0, t_climb + dist_tx / 8.0), np.where(pu_a >= P_TX, 0.0, dist_tx / 8.0))


class RolloutRelay(RolloutPlanner):
    """RolloutPlanner + relay placement by rollout: every `relay_every` s each relay picks the candidate hover point
    minimising the team's expected cost J (searchers on the base policy from their claimed blocks), one relay at a
    time with earlier relays fixed. Relays keep their cameras on."""

    def __init__(self, relay_every=120.0, **kw):
        super().__init__(**kw)
        self.relay_every = relay_every

    def reset(self, w):
        super().reset(w)
        self.RT = RelayTables(w, self.LT)
        self.relay_pos = {}
        self.D = (self.LT.D_under, self.LT.D_above)
        self.last_relay_t = -1e9

    def _simulate(self, w, agents, first, mass0, D=None):
        save = (self.LT.D_under, self.LT.D_above)
        self.LT.D_under, self.LT.D_above = D or self.D
        try:
            return super()._simulate(w, agents, first, mass0)
        finally:
            self.LT.D_under, self.LT.D_above = save

    def _team_agents(self, w, i):
        kn = w.know[i]
        ag = []
        for j, sp in enumerate(w.team):
            if sp.role != "searcher" or kn.last_contact[j] < 0 or (j != i and self.gone(w, i, j)):
                continue
            px, py = kn.last_pos[j]
            c = self.claim.get(i) if j == i else self.claims_seen(w, i).get(j)
            if c and c[0] == "blk":
                px, py = self.BX[c[1]], self.BY[c[1]]
            ag.append(dict(x=px, y=py, band="under", t=0.0, e=w.pack_j * 0.6))
        return ag

    def _relay(self, w, i, searchers):
        d = w.drones[i]
        if d.band != "ground" and d.energy < self.rtb_e(w, i):
            if d.plan is None or d.plan.on_arrival != "land":
                w.set_plan(i, E.Plan([(0.0, 0.0)], band="above", speed=8.0, sense=False, on_arrival="land", tag="rtb"))
                self.relay_pos.pop(i, None)
            return
        if d.plan is not None and d.plan.on_arrival == "land":
            return
        if d.plan is not None and w.t - self.last_relay_t < self.relay_every and i in self.relay_pos:
            return
        self.last_relay_t = w.t
        if len(self.RT.q) == 0:
            return super()._relay(w, i, searchers)
        b, _ = self.belief.posterior(w.know[i], w.t)
        mass0 = G.block_sum(b)
        agents = self._team_agents(w, i)
        if not agents:
            return super()._relay(w, i, searchers)
        others = [n for j, n in self.relay_pos.items() if j != i and not self.gone(w, i, j)]
        best, arg = np.inf, None
        for n in range(len(self.RT.q)):
            D = self.RT.delays(self.LT, others + [n])
            J = self._simulate(w, agents, {}, mass0, D=D)
            if J < best:
                best, arg = J, n
        self.relay_pos[i] = arg
        self.D = self.RT.delays(self.LT, [n for j, n in self.relay_pos.items() if j == i or not self.gone(w, i, j)])
        qx, qy = self.RT.q[arg]
        w.set_plan(i, E.Plan([(float(qx), float(qy))], band="above", speed=8.0, sense=True,
                             on_arrival="perch" if w.team[i].perch else "hover", tag=f"relay{arg}"))


class RoleOver:
    """Rollout over roles around any GreedyRate-family base policy (the rule, or a comms baseline: Connected,
    Rendezvous, ReturnRule). Every role_every s the role rollout (RolloutPlanner._roles: keep the current roles or flip
    one non-perch drone relay <-> searcher, ROLE_K paired perturbations, 2 se + ROLE_EPS) decides the roles; the base
    executes everything else, seeing the planner-assigned roles through the team list (as RolloutPlanner.decide does).
    The role model is RolloutPlanner's: searchers on the rule's block policy with the relays' delivery tables and the
    shared pack pool. It does not model a comms baseline's own constraint (Connected's connectivity mask, Rendezvous
    deadlines, ReturnRule returns): for those bases the role decision is computed under the rule's search model, an
    approximation of the base it wraps."""

    def __init__(self, base, **ro_kw):
        self.base = base
        self.ro = RolloutPlanner(**{**VARIANTS["ro_roles"], **ro_kw})

    def __getattr__(self, k):                             # diagnostics (stats, claim, R, ...) come from the base
        if k in ("base", "ro"):
            raise AttributeError(k)
        return getattr(self.base, k)

    def reset(self, w):
        self.base.reset(w)
        score = w.review.score
        self.ro.reset(w)
        w.review.score = score                            # the base's review queue ordering stays the base's
        self.ro.claim = self.base.claim                   # teammates' claims as the base made them (ClaimBook)

    def decide(self, w):
        ro, base = self.ro, self.base
        ro._note_tele(w)
        for i in range(w.N):
            ro.TS.note_contact(i)
        if role_epoch(ro, w):
            ro._sense(w)
            before = dict(ro.role)
            ro._roles(w)
            for j, r in ro.role.items():
                if r != before.get(j):                    # a flip: the base drops the drone's task state
                    base.mode.pop(j, None)
                    base.claim.pop(j, None)
                    getattr(base, "_xpend", {}).pop(j, None)
        if all(ro.role[j] == sp.role for j, sp in enumerate(w.team)):
            return base.decide(w)
        from dataclasses import replace
        saved = w.team
        w.team = [replace(sp, role=ro.role[j]) for j, sp in enumerate(saved)]
        try:
            return base.decide(w)
        finally:
            w.team = saved


def role_over(base_pol, prm):
    """RoleOver(base) with the base built by tune_rule.make(base_pol, prm) and the role model on prm's shared knobs."""
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "results", "scripts"))
    import tune_rule as T
    base = T.make(base_pol, prm)
    shared = {k: v for k, v in prm.items() if k in T.SHARED and k != "thr"}
    return RoleOver(base, **shared)
