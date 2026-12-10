"""Scenario families (BENCHMARKS.md). #20 glimpse / lost link (owner, 11-10): "two drones taking different routes
into a forest. One gets a weak glimpse of a person through foliage and then loses contact ... slow down for a better
view, continue ..., move toward a place where it can transmit, or save the evidence"."""
import math

import numpy as np

from optsearch.sim import engine as E
from optsearch.world import site as S


def glimpse_lostlink(site, seed, start_m=(300.0, 700.0), under_len=(450.0, 650.0), lateral_m=(8.0, 25.0),
                     conceal=(0.3, 0.6), relay=False, cache=None, link_margin_db=5.0):
    """Two searchers transit above the canopy to the starts of two under-canopy routes `sep` apart, search them under
    the canopy, then climb and return. The subject is stationary in dense cover beside route A at a point with NO link
    to the base (path loss > HaLow MAPL + margin), partly concealed. Returns (world, plan) with plan[i] =
    (start_xy, under_wps)."""
    from optsearch.world import radio as R
    rng = np.random.default_rng(seed)
    cov = site.cells["cover"]
    L = R.LinkModel(site)
    for attempt in range(200):
        hd = rng.uniform(0, 2 * np.pi)
        r0 = rng.uniform(*start_m); ln = rng.uniform(*under_len)
        rs = np.linspace(r0, r0 + ln, 12)
        xy = np.c_[rs * np.cos(hd), rs * np.sin(hd)]
        rr, cc = S.Site.xy_cell(xy[:, 0], xy[:, 1])
        if cov[rr, cc].mean() < 0.8:
            continue
        pl = L.path_loss(xy, E.UNDER_AGL, [[0.0, 0.0]], E.BASE_MAST)
        dead = np.nonzero(pl > R.HALOW.mapl + link_margin_db)[0]
        dead = dead[(dead >= 3) & (dead <= 9)]
        if len(dead):
            break
    k = int(rng.choice(dead))
    sep = math.radians(rng.uniform(35, 70)) * rng.choice([-1, 1])
    plan = []
    for h in (hd, hd + sep):
        wps = [(float(r * math.cos(h)), float(r * math.sin(h))) for r in rs]
        plan.append((wps[0], wps))
    team = [E.DroneSpec(), E.DroneSpec()] + ([E.DroneSpec(role="relay")] if relay else [])
    w = E.World(site, team, seed=seed, t_max=2 * 3600, radio_cache=cache)
    lat = rng.uniform(*lateral_m) * rng.choice([-1, 1])
    w.subject.x = float(xy[k, 0] - lat * math.sin(hd)); w.subject.y = float(xy[k, 1] + lat * math.cos(hd))
    w.subject.mobile = False; w.subject.lying = True
    w.conceal = float(rng.uniform(*conceal))
    w.prior = corridor_prior(site, [p[1] for p in plan], share=0.5)
    w.scn = dict(seed=seed, attempts=attempt, heading=float(hd), r0=float(r0), subj_r=float(rs[k]),
                 pl_subj=float(pl[k]))
    return w, plan


def corridor_prior(site, routes, share=0.5, half_width=60.0):
    """the team's prior when it has been assigned routes: `share` of the mass uniform within half_width of the routes
    (they were assigned because the probability is there), the rest the site's ISRID prior."""
    X, Y = S.Site.cell_xy(*np.meshgrid(np.arange(S.N), np.arange(S.N), indexing="ij"))
    near = np.zeros((S.N, S.N), bool)
    for wps in routes:
        P = np.array(wps)
        for a, b in zip(P[:-1], P[1:]):
            ab = b - a; L2 = float(ab @ ab)
            t = np.clip(((X - a[0]) * ab[0] + (Y - a[1]) * ab[1]) / L2, 0, 1)
            near |= np.hypot(X - a[0] - t * ab[0], Y - a[1] - t * ab[1]) <= half_width
    base = np.asarray(site.wp["prior"], float); base = base / base.sum()
    cor = near / near.sum()
    return (1 - share) * base + share * cor


class Respond20:
    """Transit above to the route start, search the route under the canopy (out), climb and return to land. On a
    searcher's first unconfirmed detection it does one of:
    continue   keep flying; evidence held and delivered whenever a link appears (== 'save the evidence')
    confirm    slow 1 m/s orbits over the reported position for `confirm_s`, then continue
    climb      climb through the canopy where it is and hover until delivered (or energy forces return), then continue
    return     fly back toward the base above the canopy until delivered, then continue
    An energy guard sends any drone home when its energy nears the return cost (as in every policy)."""

    def __init__(self, response="continue", confirm_s=90.0, speed=2.5):
        self.resp, self.confirm_s, self.speed = response, confirm_s, speed

    def reset(self, w):
        from optsearch.plan import common as C
        self.C = C
        self.plan = w.routes
        self.state = {i: "out" for i in range(w.N)}
        self.t_mark = {}

    def _home(self, w, i):
        w.set_plan(i, E.Plan([(0.0, 0.0)], band="above", speed=8.0, sense=False, on_arrival="land", tag="home"))
        self.state[i] = "home"

    def decide(self, w):
        for i, d in enumerate(w.drones):
            if not d.alive or self.state.get(i) in ("home", "done"):
                if d.alive and self.state.get(i) == "home" and d.plan is None:
                    self.state[i] = "done"
                continue
            if w.team[i].role == "relay":
                if d.plan is None:
                    hx, hy = self.plan[0][1][len(self.plan[0][1]) // 2]
                    w.set_plan(i, E.Plan([(hx * 0.6, hy * 0.6)], band="above", speed=8.0, sense=False, tag="relay"))
                if d.band != "ground" and d.energy < self.C.return_energy(w, i):
                    self._home(w, i)
                continue
            if d.band != "ground" and d.energy < self.C.return_energy(w, i):
                self._home(w, i); continue
            st = self.state[i]
            start, wps = self.plan[i]
            if st == "out":
                if d.plan is None:
                    w.set_plan(i, E.Plan([start], band="above", speed=8.0, sense=False, tag="transit"))
                elif d.wp_i >= len(d.plan.wps) and d.transit_s <= 0:
                    w.set_plan(i, E.Plan(wps, band="under", speed=self.speed, tag="route")); self.state[i] = "route"
                continue
            if st == "route" and d.held:
                if self.resp == "confirm":
                    ex, ey = d.held[0]["est"]
                    orb = [(ex + 12 * math.cos(a), ey + 12 * math.sin(a)) for a in np.linspace(0, 4 * np.pi, 13)]
                    w.set_plan(i, E.Plan(orb, band="under", speed=1.0, tag="confirm")); self.state[i] = "confirm"
                    self.t_mark[i] = w.t; continue
                if self.resp == "climb":
                    bx, by = d.believed
                    w.set_plan(i, E.Plan([(bx, by)], band="above", speed=4.0, sense=False, tag="climb"))
                    self.state[i] = "tx"; continue
                if self.resp == "return":
                    w.set_plan(i, E.Plan([(0.0, 0.0)], band="above", speed=8.0, sense=False, tag="return"))
                    self.state[i] = "tx"; continue
            if st == "confirm" and w.t - self.t_mark[i] > self.confirm_s:
                self.state[i] = "resume"
            if st == "tx" and not d.held:
                self.state[i] = "resume"
            if self.state[i] == "resume":
                bx, by = d.believed
                k = int(np.argmin([math.hypot(px - bx, py - by) for px, py in wps]))
                w.set_plan(i, E.Plan(wps[k:], band="under", speed=self.speed, tag="route")); self.state[i] = "route2"
                continue
            if st in ("route", "route2") and d.plan is not None and d.wp_i >= len(d.plan.wps) and d.transit_s <= 0:
                self._home(w, i)


class Planner20(Respond20):
    """Respond20 with the response chosen per glimpse by plan/respond.Responder (the planner's #20 component)."""

    def __init__(self, speed=2.5):
        super().__init__("continue", speed=speed)
        self.log = []

    def reset(self, w):
        super().reset(w)
        from optsearch.plan.respond import Responder
        self.R = Responder(w)
        self.decided = set()

    def decide(self, w):
        for i, d in enumerate(w.drones):
            if not d.alive or w.team[i].role != "searcher" or self.state.get(i) not in ("route", "route2"):
                continue
            new = [p for p in d.held if p["id"] not in self.decided]
            if not new:
                continue
            pkt = max(new, key=lambda p: p["conf"])
            for p in new:
                self.decided.add(p["id"])
            choice, info = self.R.choose(i, pkt, sum(1 for s in w.team if s.role == "searcher"))
            self.log.append((w.t, i, choice, round(info["p_true"], 3), pkt["true"]))
            if choice.startswith("confirm"):
                ex, ey = pkt["est"]
                orb = [(ex + 12 * math.cos(a), ey + 12 * math.sin(a)) for a in np.linspace(0, 4 * np.pi, 13)]
                w.set_plan(i, E.Plan(orb, band="under", speed=1.0, tag="confirm"))
                self.state[i] = "confirm"; self.t_mark[i] = w.t
                self.after = getattr(self, "after", {}); self.after[i] = choice.split("+")[1]
                self.xy_tx = getattr(self, "xy_tx", {}); self.xy_tx[i] = info["xy_tx"]
            elif choice == "transmit":
                w.set_plan(i, E.Plan([info["xy_tx"]], band="above", speed=8.0, sense=False, tag="tx"))
                self.state[i] = "tx"
        # after a confirm, transmit if that was the plan
        for i, d in enumerate(w.drones):
            if self.state.get(i) == "confirm" and w.t - self.t_mark[i] > self.confirm_s and \
                    getattr(self, "after", {}).get(i) == "transmit":
                w.set_plan(i, E.Plan([self.xy_tx[i]], band="above", speed=8.0, sense=False, tag="tx"))
                self.state[i] = "tx"
        super().decide(w)
