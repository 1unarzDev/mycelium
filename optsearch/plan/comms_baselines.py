"""Communication-aware multi-robot search baselines (docs/scouting/SCOUT_2026-12-06.md §1, B1-B3).

All three run on the GreedyRate machinery (plan/greedy.py): the same 100 m block x band scoring
mass x POD / (travel + search time), the same boustrophedon block paths, confirm rule, claim discount, and the same
energy guard (plan/common.return_energy). Only the communication strategy differs:

  Connected   (B1)  connectivity-maintaining search. Searchers may only search blocks whose predicted link to the mesh
                    (base + relays on station) has P(up) >= 1 - eps (chance constraint, hard mask = the lambda -> inf
                    limit of the Lagrangian form). Relays form a chain base -> relay_1 -> ... (each relay must link to
                    the base or an earlier relay with P >= 1 - eps), re-placed every `replace_s` to maximise the
                    connected posterior rate, with extra weight on the blocks searchers are working.
                    Varadharajan et al. RA-L 2020 (Swarm Relays); Yanmaz 2023; Ziavras et al. 2026.
  Rendezvous  (B2)  periodic connectivity: every searcher must be in mesh contact at t in {T, 2T, ...} (window W);
                    blocks are chosen only if the drone can finish them and reach the mesh before the next deadline
                    (or the block is itself predicted connected). Optional recurrent / event-triggered rule (p_r):
                    after a detection with conf >= p_r, reconnect before the next search action.
                    Hollinger & Singh, T-RO 28(4) 2012; Banfi et al., Auton. Robots 2018.
  ReturnRule  (B3)  PRoID-Safe rate-of-delivery return (Kim et al. arXiv 2604.10433, Eqs. 4-9), U in belief mass:
                    return when Gamma_now * S_now > alpha * Gamma_pred * S_pred, Gamma_now = U / tau_now,
                    Gamma_pred = (U + dU_next) / (T_next + tau_back(next)); U = mass searched since the last mesh
                    contact (base-unknown negative information) + w_det * sum(conf of held detections). Hand-off: a
                    contact with a teammate predicted closer to the mesh hands off the look-log part of U.

Relays: B1 relays are the chain (dynamic). B2/B3 papers have no relay drones; the relay acts as a static extension of
the base, placed at launch by the same connected-mass rule (no searcher-tracking term) and kept until it swaps.

Knowledge discipline: decisions for drone i read only world.know[i], drone i's own believed position / energy / plan /
held packets, world.team, static site layers and world.links (as a prediction tool, via a cached table). Nothing reads
the subject, true drone states of other drones, world.adj or the RNG. Mesh contact is inferred from
know[i].last_contact (+ the link-model prediction when only searchers are in the component; see `_in_mesh`).
"""
import math
import os

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.special import ndtr

from optsearch.plan import common as C
from optsearch.plan.greedy import GreedyRate, block_sum, block_mean, NB, BLK
from optsearch.sim import engine as E
from optsearch.world import flight as F, radio as R, site as S

R_BASE = 1500.0           # blocks whose link to the base is tabulated (m); beyond: no link (measured E1a: above->base
                          # P(up) ~ 0.04 at 1.5 km, under->base 0 beyond 1 km)
R_CAND = 1500.0           # relay candidate stations: block centres within this of the base
R_RELAY = 700.0           # relay <-> block links tabulated within this (relay->under P(up) ~0.3 at 400-800 m)
R_RR = 1200.0             # relay <-> relay links (lazy, only for teams with >= 2 relays)
V_ABOVE = 8.0             # above-canopy transit speed used by every policy here and in GreedyRate
FADE_SD = 2.0             # per-update fading sd in the engine's link draw (dB), added to shadowing in quadrature
TABLE_VERSION = 2

_TABLES = {}


def p_link(pl_db, radio=R.HALOW, margin_db=3.0):
    """P(link up) predicted from path loss: the engine's link event in expectation (world/radio.Radio.p_up: margin,
    shadowing, per-update fade and the stationary burst share), so the planner and truth agree (claim tests)."""
    return radio.p_up(np.asarray(pl_db, float))


def _block_xy():
    bx = (np.arange(NB) - NB / 2 + 0.5) * 100.0 - S.RES / 2           # same convention as GreedyRate.BX / BY
    BX, BY = np.meshgrid(bx, -bx)
    return BX.ravel(), BY.ravel()


def _above_agl(site, x, y):
    r, c = S.Site.xy_cell(x, y)
    return np.asarray(site.cells["h_p90"])[r, c] + E.ABOVE_CLEAR


def _pl_pairs(L, axy, aagl, bxy, bagl, chunk=1500):
    out = np.empty(len(axy))
    for k in range(0, len(axy), chunk):
        sl = slice(k, k + chunk)
        out[sl] = L.path_loss(axy[sl], aagl[sl], bxy[sl], bagl[sl])
    return out


class LinkTables:
    """Predicted path loss (dB) on the 100 m block grid, from world.links (the static path-loss model only):
    base <-> block (searcher under / above), relay station (above, at a candidate block centre) <-> block. CSR layout
    for relay -> block. Cached per site on disk."""

    def __init__(self, site, links):
        self.site, self.links = site, links
        f = f"{S.CACHE}/{site.id}/comms_links_v{TABLE_VERSION}_{R.MODEL_VERSION}.npz"
        if os.path.exists(f):
            z = np.load(f)
            for k in z.files:
                setattr(self, k, z[k])
        else:
            self._build()
            os.makedirs(os.path.dirname(f), exist_ok=True)
            tmp = f + f".{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, **{k: getattr(self, k) for k in
                                        ("base_u", "base_a", "cand", "off", "nb", "pl_u", "pl_a")})
            os.replace(tmp, f)
        self._rr = None

    def _build(self):
        L, s = self.links, self.site
        bx, by = _block_xy()
        xy = np.c_[bx, by]
        agl_a = _above_agl(s, bx, by)
        db = np.hypot(bx, by)
        self.base_u = np.full(NB * NB, np.inf); self.base_a = np.full(NB * NB, np.inf)
        ib = np.nonzero(db <= R_BASE)[0]
        z = np.zeros((len(ib), 2)); hb = np.full(len(ib), E.BASE_MAST)
        self.base_u[ib] = _pl_pairs(L, xy[ib], np.full(len(ib), E.UNDER_AGL), z, hb)
        self.base_a[ib] = _pl_pairs(L, xy[ib], agl_a[ib], z, hb)
        self.cand = np.nonzero(db <= R_CAND)[0]
        nbs = [np.nonzero(np.hypot(bx - bx[c], by - by[c]) <= R_RELAY)[0] for c in self.cand]
        self.off = np.r_[0, np.cumsum([len(n) for n in nbs])]
        self.nb = np.concatenate(nbs)
        rc = np.repeat(self.cand, [len(n) for n in nbs])
        self.pl_u = _pl_pairs(L, xy[self.nb], np.full(len(self.nb), E.UNDER_AGL), xy[rc], agl_a[rc])
        self.pl_a = _pl_pairs(L, xy[self.nb], agl_a[self.nb], xy[rc], agl_a[rc])

    def rr(self):
        """relay station <-> relay station PL (dense over candidates; inf beyond R_RR). Lazy (teams with >= 2 relays)."""
        if self._rr is None:
            bx, by = _block_xy()
            c = self.cand
            n = len(c)
            ii, jj = np.triu_indices(n, 1)
            ok = np.hypot(bx[c[ii]] - bx[c[jj]], by[c[ii]] - by[c[jj]]) <= R_RR
            ii, jj = ii[ok], jj[ok]
            agl = _above_agl(self.site, bx, by)
            pl = _pl_pairs(self.links, np.c_[bx[c[ii]], by[c[ii]]], agl[c[ii]], np.c_[bx[c[jj]], by[c[jj]]],
                           agl[c[jj]])
            M = np.full((n, n), np.inf)
            M[ii, jj] = pl; M[jj, ii] = pl
            self._rr = M
        return self._rr


def tables(world):
    k = world.site.id
    if k not in _TABLES:
        _TABLES[k] = LinkTables(world.site, world.links)
    return _TABLES[k]


# ======================================================================================================================
class _CommsGreedy(GreedyRate):
    """GreedyRate with hooks for a communication strategy. Subclasses implement `_comms` (runs every decision before the
    confirm/search logic; returns True if it handled the drone) and `_idle` (choose the next action when the drone has
    finished its plan)."""

    relay_mode = "static"            # "static" (placed at launch) | "chain" (re-placed every replace_s)

    def __init__(self, q_conn=0.8, replace_s=None, w_claim=0.0, confirm_once=True, **kw):
        # responder=True gives GreedyRate's base-side review priority (queue ordered by the base's P(true)) and its
        # P(true) filter on teammates' leads. The Responder's per-glimpse choice (_respond) is never called here: the
        # comms rule of each baseline decides what to do with a held detection.
        kw.setdefault("responder", True)
        super().__init__(**kw)
        self.q = q_conn
        self.replace_s = replace_s
        self.w_claim = w_claim
        self.confirm_once = confirm_once

    # ---------------------------------------------------------------------------------------------------------------
    def reset(self, w):
        super().reset(w)
        self.L = tables(w)
        self.cand_pos = {int(c): k for k, c in enumerate(self.L.cand)}
        bx, by = _block_xy()
        self.bxf, self.byf = bx, by
        # time to climb out of the canopy from a block (horizontal leg to a gap at v_safe, then vertical), as in
        # World.transit_cost
        v_h = np.maximum(w.vsafe[0.0], 0.3) / E.TORTUOSITY
        dh = w.canopy_top + E.ABOVE_CLEAR - E.UNDER_AGL
        self.climb_s = block_mean(w.dist_gap / v_h + dh / E.V_CLIMB)
        vs = np.minimum(w.vsafe[1.0], self.vu)
        self.haz_blk = block_mean(F.hazard_per_m(np.minimum(self.vu, vs), np.maximum(w.vsafe[1.0], 0.3)))
        self.len_blk = {"under": 100.0 * 100.0 / self.su * E.TORTUOSITY, "above": 100.0 * 100.0 / self.sa}
        self.mode, self.t_mode = {}, {}             # self.claim: GreedyRate.reset's ClaimBook (per-node claim views)
        self.rad = C.team_radio(w)                 # the team's radio for every link prediction (W23 F2)
        self.relay_c, self.relay_t = {}, {}
        self.confirmed = {i: set() for i in range(w.N)}
        self._conn_cache = {}
        self.stats = dict(reconnects=0, reconnect_timeouts=0, late=0, rule_fires=0, handoffs=0, relay_moves=0,
                          ticks=0, mesh_ticks=0)

    # ---------------------------------------------------------------------------------------------------------------
    # link prediction on the block grid
    def _p_link(self, pl_db):
        """P(link up) with the team's radio (W23 F2: was the module default, HaLow, for every team)."""
        return p_link(pl_db, getattr(self, "rad", R.HALOW))

    def _relay_nodes(self, w, i, exclude=None):
        """relay stations drone i believes are on station (from the relays' last known plans), chained to the base."""
        kn = w.know[i]
        st = []
        for r, sp in enumerate(w.team):
            if sp.role not in ("relay", "anchor") or r == exclude:
                continue
            p = w.drones[i].plan if r == i else kn.last_plan[r]
            if p is not None and p.tag.startswith("relay:"):
                st.append(int(p.tag.split(":")[1]))
        return self._chain(sorted(set(st)))

    def _chain(self, st):
        L = self.L
        on, todo, grew = [], list(st), True
        while todo and grew:
            grew = False
            for c in list(todo):
                ok = self._p_link(L.base_a[c]) >= self.q
                if not ok and on:
                    M = L.rr(); k = self.cand_pos[c]
                    ok = any(self._p_link(M[k, self.cand_pos[o]]) >= self.q for o in on)
                if ok:
                    on.append(c); todo.remove(c); grew = True
        return tuple(on)

    def _conn(self, nodes):
        """per-band P(link to the mesh) maps (NB, NB), masks at q, distance to the nearest above-connected block and the
        time-to-mesh tau_back per band."""
        key = nodes
        if key in self._conn_cache:
            return self._conn_cache[key]
        L = self.L
        pu, pa = self._p_link(L.base_u), self._p_link(L.base_a)
        for c in nodes:
            k = self.cand_pos[c]
            sl = slice(L.off[k], L.off[k + 1])
            idx = L.nb[sl]
            pu[idx] = np.maximum(pu[idx], self._p_link(L.pl_u[sl]))
            pa[idx] = np.maximum(pa[idx], self._p_link(L.pl_a[sl]))
        pu, pa = pu.reshape(NB, NB), pa.reshape(NB, NB)
        mu, ma = pu >= self.q, pa >= self.q
        D = distance_transform_edt(~ma) * 100.0 if ma.any() else np.full((NB, NB), 1e4)
        tau = {"under": np.where(mu, 0.0, self.climb_s + D / V_ABOVE), "above": np.where(ma, 0.0, D / V_ABOVE)}
        out = dict(p={"under": pu, "above": pa}, m={"under": mu, "above": ma}, D=D, tau=tau)
        if len(self._conn_cache) > 64:
            self._conn_cache.clear()
        self._conn_cache[key] = out
        return out

    def _blk_of(self, x, y):
        h = NB * 50.0 + S.RES / 2                           # block (r, c) spans cells 4r..4r+3 x 4c..4c+3
        c = int(np.clip(np.floor((x + h) / 100.0), 0, NB - 1))
        r = int(np.clip(np.floor((h - y) / 100.0), 0, NB - 1))
        return r, c

    def _in_mesh(self, w, i):
        """drone i was in a component with the base or a relay at the last link update (inferred from its knowledge).
        A component of size > 1 that contains no other drone must contain the base. If the only other members are
        searchers, the base's presence is predicted with the link model (P >= 0.5 for any member)."""
        d = w.drones[i]
        if d.band == "ground":
            return True                                     # at the base clearing (cable / near field)
        kn = w.know[i]
        t0 = w.t - E.DT_LINK
        if kn.last_contact[i] < t0:
            return False
        others = [j for j in range(w.N) if j != i and kn.last_contact[j] >= t0]
        if not others:
            return True
        if any(w.team[j].role in ("relay", "anchor") for j in others):
            return True
        for j in [i] + others:
            x, y = d.believed if j == i else kn.last_pos[j]
            p = d.plan if j == i else kn.last_plan[j]
            band = p.band if p is not None else "above"
            r, c = self._blk_of(x, y)
            pl = (self.L.base_u if band == "under" else self.L.base_a).reshape(NB, NB)[r, c]
            if self._p_link(pl) >= 0.5:
                return True
        return False

    def _tau_now(self, w, i, cm):
        """time for drone i to reach the mesh: climb out (World.transit_cost) + above-canopy flight to the nearest
        block predicted connected above the canopy. 0 if already in contact."""
        d = w.drones[i]
        if self._in_mesh(w, i):
            return 0.0
        bx, by = d.believed
        r, c = self._blk_of(bx, by)
        t = float(cm["D"][r, c]) / V_ABOVE
        if d.band == "under":
            t += C.transit_cost(w, d, "above")[0]
        return max(t, 10.0)

    # ---------------------------------------------------------------------------------------------------------------
    def decide(self, w):
        self._sense(w)                                       # weather cycle: POD tables for the current conditions
        for i in range(w.N):
            self.TS.note_contact(i)                          # GreedyRate's teammate-status filter (claims, relays)
        for i, d in enumerate(w.drones):
            if not d.alive or w.t < d.swap_until:
                continue
            if self.use_resp and d.held and self.R.sched:
                self.R.order_queue(i)                        # report scheduling (a): value-ordered chip queue
            if w.team[i].role != "searcher":
                self._relay(w, i)
                continue
            if d.band != "ground":                           # diagnostics: share of airborne ticks in mesh contact
                self.stats["ticks"] += 1
                self.stats["mesh_ticks"] += int(self._in_mesh(w, i))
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
            if self._comms(w, i):
                continue
            if self.report and self._report(w, i):
                continue
            if self.confirm and (d.plan is None or not d.plan.tag.startswith("confirm")) and not \
                    (self._in_xfer(d) and d.plan.tag.startswith("xferconfirm")):
                lead = self._lead_for(w, i)
                if lead is not None and self.confirm_once and lead["id"] in self.confirmed[i]:
                    lead = None
                if lead is not None and self._lead_ok(w, i, lead):
                    ex, ey = lead["est"]; r = min(max(lead["sd"], 10.0), 60.0)
                    if getattr(w, "is_fixed_wing", None) is not None and w.is_fixed_wing(i):
                        plan = self._fw_reoverfly(w, i, ex, ey, f"confirm{lead['id']}")    # racetrack re-overflight
                    elif "under" not in (w.bands_of(i) if hasattr(w, "bands_of") else ("under",)):
                        plan = self._confirm_plan(w, i, ex, ey, f"confirm{lead['id']}")    # above-only: orbit above
                    else:
                        wps = [(ex + r * math.cos(a) * f, ey + r * math.sin(a) * f)
                               for f in (0.3, 0.7, 1.0) for a in np.linspace(0, 2 * np.pi, 7)[:-1]]
                        plan = E.Plan(wps, band="under", speed=1.0, tag=f"confirm{lead['id']}")
                    if self._ax:
                        self._go(w, i, plan, ("lead", lead["id"]))
                    else:
                        w.set_plan(i, plan)
                        self._claim_set(w, i, ("lead", lead["id"]), plan)
                    self.confirmed[i].add(lead["id"])
                    continue
            if d.plan is None or (d.wp_i >= len(d.plan.wps) and d.transit_s <= 0):
                self._idle(w, i)

    def _must_drain(self, d):
        """does the drone still hold evidence its comms mechanic waits to deliver? Default: any held chip (drain-all).
        Report scheduling (respond.REPORT_SCHED, W30): only chips at or above the report trigger conf_report (the
        same gate that starts Connected's report hover); the rest go opportunistically at the next contact, in the
        value-ordered queue."""
        if self.use_resp and self.R.sched:
            return any(p["conf"] >= self.conf_report for p in d.held)
        return bool(d.held)

    def _report(self, w, i):
        """GreedyRate's report rule (hover above the canopy where it is until the held detection is delivered)."""
        d, kn = w.drones[i], w.know[i]
        if d.held and max(p["conf"] for p in d.held) >= self.conf_report:
            if kn.last_contact[i] < w.t - 4 and self.mode.get(i) != "report":
                bx, by = d.believed
                self.mode[i] = "report"
                w.set_plan(i, E.Plan([(bx, by)], band="above", speed=4.0, sense=False, tag="report"))
                return True
        if self.mode.get(i) == "report":
            if self._must_drain(d):
                return True
            self.mode[i] = None
            self._idle(w, i)
            return True
        return False

    def _lead_ok(self, w, i, lead):
        return True

    def _idle(self, w, i):
        b = self._best_block(w, i)
        if b is not None:
            self._issue(w, i, b)

    # ---------------------------------------------------------------------------------------------------------------
    def _best_block(self, w, i, feas=None):
        """GreedyRate._search scoring (kept in step with plan/greedy.py), optionally restricted by feas(band, t_travel, t_search) -> bool (NB, NB).
        Returns dict(band, rc, score, t_next, dU) or None."""
        d = w.drones[i]
        b, _ = self.belief.posterior(w.know[i], w.t)
        self._b_last = b
        mass = block_sum(b)
        for j, c in self.claims_seen(w, i).items():
            if c[0] == "blk" and not self.gone(w, i, j):
                mass[c[1]] *= self.claim_disc
        bx, by = d.believed
        dist = np.hypot(self.BX - bx, self.BY - by)
        best = None
        v = self.view(w, i)
        for band in v.bands:
            score, t_tr, t = self.block_score(mass, dist, band, d.band, v)
            if feas is not None:
                score = np.where(feas(band, t_tr, v.t_search[band]), score, -1.0)
            k = np.unravel_index(np.argmax(score), score.shape)
            if score[k] >= 0 and (best is None or score[k] > best["score"]):
                best = dict(band=band, rc=(int(k[0]), int(k[1])), score=float(score[k]), t_next=float(t[k]),
                            dU=float(mass[k] * v.pod[band][k]))
        return best

    def _issue(self, w, i, blk):
        band, (r, c) = blk["band"], blk["rc"]
        x0, y0 = self.BX[r, c] - 50, self.BY[r, c] - 50
        v = self.view(w, i)
        sp = v.su if band == "under" else v.sa
        wps = C.boustrophedon(x0, y0, x0 + 100, y0 + 100, sp, vertical=bool((r + c) % 2))
        plan = E.Plan(wps, band=band, speed=v.vu if band == "under" else v.va, tag=f"blk{r},{c}{band[0]}")
        if self._ax:
            self._go(w, i, plan, ("blk", (r, c)))
        else:
            w.set_plan(i, plan)
            self._claim_set(w, i, ("blk", (r, c)), plan)
        self.mode[i] = None

    # ---------------------------------------------------------------------------------------------------------------
    def _reconnect(self, w, i, cm, why):
        """climb out and fly above the canopy to the nearest block predicted connected to the mesh; hover there."""
        d = w.drones[i]
        bx, by = d.believed
        ma = cm["m"]["above"]
        if ma.any():
            rr, cc = np.nonzero(ma)
            k = int(np.argmin(np.hypot(self.BX[rr, cc] - bx, self.BY[rr, cc] - by)))
            tgt = (float(self.BX[rr[k], cc[k]]), float(self.BY[rr[k], cc[k]]))
        else:
            tgt = (0.0, 0.0)
        w.set_plan(i, E.Plan([tgt], band="above", speed=V_ABOVE, sense=True, tag=f"reconnect-{why}"))
        self.mode[i] = "reconnect"
        self.t_mode[i] = w.t
        self.stats["reconnects"] += 1

    def _reconnect_step(self, w, i, done):
        """while reconnecting: True = keep the drone in reconnect mode this tick. `done` = goal reached."""
        d = w.drones[i]
        if done:
            self.mode[i] = None
            return False
        arrived = d.plan is not None and d.wp_i >= len(d.plan.wps) and d.transit_s <= 0
        if arrived and w.t - self.t_mode[i] > 60 and d.plan.tag != "reconnect-base":
            # predicted link did not close (shadowing / fade): fall back to flying over the base
            w.set_plan(i, E.Plan([(0.0, 0.0)], band="above", speed=V_ABOVE, sense=True, tag="reconnect-base"))
            self.t_mode[i] = w.t
            self.stats["reconnect_timeouts"] += 1
        return True

    # ---------------------------------------------------------------------------------------------------------------
    def _relay(self, w, i):
        d = w.drones[i]
        if d.band != "ground" and d.energy < self.rtb_e(w, i):
            if d.plan is None or d.plan.on_arrival != "land":
                w.set_plan(i, E.Plan([(0.0, 0.0)], band="above", speed=8.0, sense=False, on_arrival="land", tag="rtb"))
            self.relay_c.pop(i, None)
            return
        if d.plan is not None and d.plan.on_arrival == "land":
            return
        if getattr(w, "is_tether", None) is not None and w.is_tether(i):    # tethered relay: static at the base
            if d.plan is None:
                w.set_plan(i, E.Plan([(0.0, 0.0)], band="above", speed=1.0, sense=False, on_arrival="hover",
                                     tag="relay"))
            return
        due = d.plan is None or (self.relay_mode == "chain" and self.replace_s is not None
                                 and w.t - self.relay_t.get(i, -1e9) >= self.replace_s)
        if not due:
            return
        self.relay_t[i] = w.t
        c = self._place_relay(w, i)
        if c is None or (c == self.relay_c.get(i) and d.plan is not None):
            return
        self.relay_c[i] = c
        self.stats["relay_moves"] += 1
        w.set_plan(i, E.Plan([(float(self.bxf[c]), float(self.byf[c]))], band="above", speed=8.0, sense=True,
                             on_arrival="perch" if w.team[i].perch else "hover", tag=f"relay:{c}"))

    def _place_relay(self, w, i):
        """station maximising the newly connected posterior rate sum_b max_band mass_b POD_b / t_b * [P_band(b) >= q],
        subject to the station linking to the base or a relay already on station (chain). In chain mode the blocks
        teammates are known to be searching get weight (1 + w_claim): the chain follows the searchers."""
        L, kn = self.L, w.know[i]
        b, _ = self.belief.posterior(kn, w.t)
        mass = block_sum(b)
        if self.w_claim > 0:
            for j, sp in enumerate(w.team):
                p = kn.last_plan[j]
                if sp.role == "searcher" and p is not None and p.tag.startswith("blk") and kn.last_contact[j] >= 0 \
                        and not self.gone(w, i, j):
                    r, c = map(int, p.tag[3:-1].split(","))
                    mass[r, c] *= 1.0 + self.w_claim
        ru = (mass * self.pod["under"] / self.t_search["under"]).ravel() if "under" in self.bands else np.zeros(NB * NB)
        ra = (mass * self.pod["above"] / self.t_search["above"]).ravel() if "above" in self.bands else np.zeros(NB * NB)
        nodes = self._relay_nodes(w, i, exclude=i)
        cm = self._conn(nodes)
        cu, ca = cm["m"]["under"].ravel(), cm["m"]["above"].ravel()
        okc = self._p_link(L.base_a[L.cand]) >= self.q
        if nodes:
            M = L.rr()
            for o in nodes:
                okc |= self._p_link(M[:, self.cand_pos[o]]) >= self.q
        if not okc.any():
            return None
        nu = (self._p_link(L.pl_u) >= self.q) | cu[L.nb]
        na = (self._p_link(L.pl_a) >= self.q) | ca[L.nb]
        before = np.maximum(ru[L.nb] * cu[L.nb], ra[L.nb] * ca[L.nb])
        after = np.maximum(ru[L.nb] * nu, ra[L.nb] * na)
        gain = np.add.reduceat(after - before, L.off[:-1])
        gain = np.where(okc, gain, -1.0)
        k = int(np.argmax(gain))
        cur = self.relay_c.get(i)
        if cur is not None and cur in self.cand_pos and okc[self.cand_pos[cur]] \
                and gain[self.cand_pos[cur]] >= 0.9 * gain[k]:
            return cur                                       # hysteresis: keep the station unless 10 % better
        return int(L.cand[k])


# ======================================================================================================================
class Connected(_CommsGreedy):
    """B1: connectivity-maintaining search with a relay chain (chance constraint P(link) >= 1 - eps on every searched
    block; the SNR_min knob is absorbed: a margin m dB is the same threshold as a smaller eps)."""

    relay_mode = "chain"

    def __init__(self, eps=0.1, replace_s=300.0, w_claim=2.0, **kw):
        kw.setdefault("report", True)
        super().__init__(q_conn=1.0 - eps, replace_s=replace_s, w_claim=w_claim, **kw)
        self.eps = eps

    def _comms(self, w, i):
        return False

    def _mask(self, w, i):
        return self._conn(self._relay_nodes(w, i))["m"]

    def _lead_ok(self, w, i, lead):
        r, c = self._blk_of(*lead["est"])
        return bool(self._mask(w, i)["under"][r, c])

    def _idle(self, w, i):
        m = self._mask(w, i)
        b = self._best_block(w, i, feas=lambda band, t_tr, t_s: m[band])
        if b is None:                                        # nothing connected: hold over the base
            w.set_plan(i, E.Plan([(0.0, 0.0)], band="above", speed=V_ABOVE, sense=True, tag="hold"))
            return
        self._issue(w, i, b)


class Rendezvous(_CommsGreedy):
    """B2: periodic connectivity (period T, deadlines at k T on the mission clock, contact window W before each),
    plus the optional recurrent rule p_r (reconnect after a detection with conf >= p_r, before the next action)."""

    def __init__(self, T=600.0, p_r=None, window=60.0, q_conn=0.8, **kw):
        kw.setdefault("report", False)
        super().__init__(q_conn=q_conn, **kw)
        self.T, self.p_r, self.W = T, p_r, window

    def reset(self, w):
        super().reset(w)
        self.dl = {i: self.T for i in range(w.N)}

    def _trig(self, w, i):
        d = w.drones[i]
        return self.p_r is not None and any(p["conf"] >= self.p_r for p in d.held)

    def _comms(self, w, i):
        d = w.drones[i]
        cm = self._conn(self._relay_nodes(w, i))
        mesh = self._in_mesh(w, i)
        if mesh and w.t >= self.dl[i] - self.W:
            nxt = max(self.dl[i] + self.T, (math.floor(w.t / self.T) + 1) * self.T)
            if nxt - w.t < self.W:                           # a late contact inside the next window serves it too
                nxt += self.T
            self.dl[i] = nxt
        if self.mode.get(i) == "reconnect":
            done = mesh and not self._must_drain(d) and w.t < self.dl[i] - self.W
            if self._reconnect_step(w, i, done):
                return True
            self._idle(w, i)
            return True
        if mesh:
            return False
        bx, by = d.believed
        r, c = self._blk_of(bx, by)
        here = bool(cm["m"][d.band][r, c]) if d.band in ("under", "above") else True
        tau = self._tau_now(w, i, cm)
        if (not here and w.t + tau + 10.0 >= self.dl[i]) or w.t > self.dl[i] + 30.0:
            if w.t > self.dl[i]:
                self.stats["late"] += 1
            self._reconnect(w, i, cm, "period")
            return True
        return False

    def _idle(self, w, i):
        cm = self._conn(self._relay_nodes(w, i))
        if self._trig(w, i) and not self._in_mesh(w, i):
            self._reconnect(w, i, cm, "event")
            return
        left = self.dl[i] - w.t

        def feas(band, t_tr, t_s):
            return ((t_tr + t_s + cm["tau"][band] <= left) | (cm["m"][band] & (t_tr <= left)))
        b = self._best_block(w, i, feas=feas)
        if b is None:
            self._reconnect(w, i, cm, "nofeas")
            return
        self._issue(w, i, b)


class ReturnRule(_CommsGreedy):
    """B3: PRoID-Safe return rule on belief mass (see module docstring)."""

    def __init__(self, alpha=2.0, w_det=1.0, handoff=True, q_conn=0.8, **kw):
        kw.setdefault("report", False)
        super().__init__(q_conn=q_conn, **kw)
        self.alpha, self.w_det, self.handoff = alpha, w_det, handoff

    def reset(self, w):
        super().reset(w)
        self.snap = {i: np.zeros((S.N, S.N)) for i in range(w.N)}
        self.seen = {i: set() for i in range(w.N)}
        self.logp = np.log(np.maximum(self.belief.prior, 1e-300))

    def _U(self, w, i):
        """belief mass drone i knows has been searched since its last mesh contact (expected detection probability of
        those looks under the belief at that contact) + w_det * sum(conf of held detections)."""
        M = w.know[i].miss()
        M0 = self.snap[i]
        lb = self.logp + M0
        b0 = np.exp(lb - lb.max()); b0 /= b0.sum()
        u = float(np.sum(b0 * -np.expm1(M - M0)))
        return u + self.w_det * sum(p["conf"] for p in w.drones[i].held)

    def _S(self, band, rc, frac=1.0):
        if band != "under":
            return 1.0
        return math.exp(-float(self.haz_blk[rc]) * self.len_blk["under"] * frac)

    def _fire(self, w, i, cm, t_next, dU, band, rc, frac=1.0):
        U = self._U(w, i)
        if U <= 0:
            return False
        tau_now = self._tau_now(w, i, cm)
        if tau_now <= 0:
            return False
        tau_back = float(cm["tau"][band][rc])
        g_now = U / tau_now                                  # S_now = 1: climb-out / above flight carry no hazard
        g_pred = (U + dU) / max(t_next + tau_back, 1.0) * self._S(band, rc, frac)
        if g_now > self.alpha * g_pred:
            self.stats["rule_fires"] += 1
            return True
        return False

    def _comms(self, w, i):
        d, kn = w.drones[i], w.know[i]
        cm = self._conn(self._relay_nodes(w, i))
        mesh = self._in_mesh(w, i)
        if mesh:
            self.snap[i] = kn.miss().copy()
        elif self.handoff:
            mates = [j for j in range(w.N) if j != i and w.team[j].role == "searcher"
                     and kn.last_contact[j] >= w.t - E.DT_LINK]
            if mates:
                bx, by = d.believed
                r, c = self._blk_of(bx, by)
                mine = float(cm["tau"][d.band if d.band in cm["tau"] else "above"][r, c])
                for j in mates:
                    pj = kn.last_plan[j]
                    rj, cj = self._blk_of(*kn.last_pos[j])
                    bj = pj.band if pj is not None and pj.band in cm["tau"] else "above"
                    if float(cm["tau"][bj][rj, cj]) < mine:
                        self.snap[i] = kn.miss().copy()      # look-log part of U handed to j (packets cannot be)
                        self.stats["handoffs"] += 1
                        break
        if self.mode.get(i) == "reconnect":
            if self._reconnect_step(w, i, mesh and not self._must_drain(d)):
                return True
            self._idle(w, i)
            return True
        new = [p for p in d.held if p["id"] not in self.seen[i]]
        if new:
            self.seen[i].update(p["id"] for p in new)
            p = d.plan
            if not mesh and p is not None and p.tag.startswith("blk") and d.wp_i < len(p.wps):
                r, c = map(int, p.tag[3:-1].split(","))
                band = p.band
                frac = 1.0 - d.wp_i / len(p.wps)
                v = self.view(w, i)
                dU = float(block_sum(self.belief.posterior(kn, w.t)[0])[r, c] * v.pod[band][r, c]) * frac
                if self._fire(w, i, cm, v.t_search[band][r, c] * frac, dU, band, (r, c), frac):
                    self._reconnect(w, i, cm, "rule")
                    return True
        return False

    def _idle(self, w, i):
        cm = self._conn(self._relay_nodes(w, i))
        b = self._best_block(w, i)
        if b is None:
            return
        if not self._in_mesh(w, i) and self._fire(w, i, cm, b["t_next"], b["dU"], b["band"], b["rc"]):
            self._reconnect(w, i, cm, "rule")
            return
        self._issue(w, i, b)
