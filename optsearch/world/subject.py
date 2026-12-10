"""Lost-person model (SYSTEM.md §2 "Subject"). Position at search start from the worldpack ISRID prior (rings x linear
features x water weight, built on the real tile). Motion during the search, per Hashimoto et al. 2022 / Doherty et al.
2014 (docs/SOURCES.md): a share is already stationary; mobile subjects stop with a hazard (median mobile time 3 h)
and move at net displacement speed u (0.064 m/s, swept 0.03-0.15) with a strategy: RT follows trails/linear features,
DT keeps a heading, RW random walk. Responsive subjects (ASSUMED share, swept) move to the nearest opening when a
drone passes within earshot."""
from dataclasses import dataclass

import numpy as np

from . import site as S

MIX = dict(RW=0.055, RT=0.377, DT=0.559, SP=0.003, VE=0.006)


@dataclass
class SubjectParams:
    p_stationary0: float = 0.25     # stopped at search start (Doherty 2014: 25 % stop at once)
    median_mobile_h: float = 3.0
    u_net: float = 0.064            # m/s
    p_responsive: float = 0.0       # P(acts on hearing a drone): ISRID responsive ~0.88 x p_act; p_act has no data
                                    # (W6 §5) -> base 0, swept 0-0.44
    hear_m: float = 95.0            # audible range under canopy: L_WA 89 dB(A) (EU 2019/945 C2, 2 kg), -20 lg r - 11,
                                    # foliage 0.05 dB/m (ISO 9613-2 A.1), ambient 35 dB(A) (none; swept 30-45 -> 60-130 m)
    v_respond: float = 0.5          # m/s to the opening: Tobler off-path 0.83 x 0.6 (lost, fatigued; ASSUMED, swept)
    behavior: bool = True           # world/behavior.py state machine (W9: ISRID category, darkness, shelter, fatigue,
                                    # hypothermia); False = the pre-12-06 Hashimoto/Doherty stop hazard (regressions)
    r_open_m: float = 50.0          # furthest opening it walks to (W6 §5 ~50 m, ASSUMED, swept 25-150)


class Subject:
    def __init__(self, site, rng, prm=SubjectParams(), prior=None, category=None, pre_hours=None):
        """category / pre_hours (list of behavior.Hour from the last known point to search start): behaviour model."""
        self.s, self.rng, self.p = site, rng, prm
        prior = np.asarray(site.wp["prior"] if prior is None else prior, float)
        prior = prior / prior.sum()
        k = rng.choice(prior.size, p=prior.ravel())
        r, c = divmod(k, S.N)
        x, y = S.Site.cell_xy(r, c)
        self.x = float(x + rng.uniform(-S.RES / 2, S.RES / 2))
        self.y = float(y + rng.uniform(-S.RES / 2, S.RES / 2))
        strat = rng.choice(list(MIX), p=np.array(list(MIX.values())) / sum(MIX.values()))
        self.strategy = str(strat)
        self.mobile = (rng.random() > prm.p_stationary0) and self.strategy != "SP"
        self.heading = rng.uniform(0, 2 * np.pi)
        self.stop_rate = np.log(2) / (prm.median_mobile_h * 3600.0)
        self.responsive = rng.random() < prm.p_responsive
        self.target = None                # responsive: opening it walks to after hearing a drone
        self.signalling = False           # in an opening, waving / moving: concealment drops to 1
        self.lying = not self.mobile
        self.bp = self.bs = None
        if prm.behavior:
            from . import behavior as BH
            self.bp = BH.CATS[category or BH.draw_category(rng)]
            self.bs = BH.draw_subject(rng, self.bp.name)
            for h in (pre_hours or []):                                   # spin-up from the LKP
                for _ in range(12):
                    BH.step(self.bp, h, self.bs, 5.0, rng)
            self.mobile, self.lying = self.bs.moving, not self.bs.moving
            self.responsive_trait = self.responsive                     # p_act draw: acts on hearing a drone
            self._spd = 1.0

    @property
    def category(self):
        return self.bp.name if self.bp is not None else "hiker"

    def behave(self, hour, dt_min=1.0):
        """advance the behaviour state by dt_min under the current weather (behavior.Hour)."""
        if self.bs is None:
            return
        from . import behavior as BH
        BH.step(self.bp, hour, self.bs, dt_min, self.rng)
        self.bs.signalling = self.signalling
        if self.target is None:
            self.mobile = self.bs.moving
        self.lying = not self.bs.moving
        self.responsive = self.responsive_trait and BH.can_respond(self.bs)
        self._spd = BH.speed_multiplier(self.bp, hour, self.bs)

    def vis_factor(self):
        if self.bs is None:
            return 1.0
        from . import behavior as BH
        return BH.visibility_factor(self.bs)

    def thermal_offset(self):
        """thermal logit offset of the person: hypothermic skin/clothing is cooler, a body cools to ambient (ASSUMED,
        swept: -2 when immobile from cold, -4 when dead)."""
        if self.bs is None:
            return 0.0
        return -4.0 if self.bs.dead else (-2.0 if self.bs.immobile and self.bs.cold_dose > 0 else 0.0)

    def respond(self, target_xy):
        if self.responsive and self.target is None and not self.signalling:
            self.target = target_xy

    def step(self, dt=1.0):
        if self.target is not None and not self.signalling:
            tx, ty = self.target
            dx, dy = tx - self.x, ty - self.y
            dd = float(np.hypot(dx, dy))
            u = self.p.v_respond * dt
            if dd <= u:
                self.x, self.y, self.signalling, self.mobile = tx, ty, True, False
            else:
                self.x += u * dx / dd; self.y += u * dy / dd
            return
        if not self.mobile:
            return
        if self.bs is None and self.rng.random() < self.stop_rate * dt:
            self.mobile = False
            self.lying = True
            return
        u = self.p.u_net * dt * (self._spd if self.bs is not None else 1.0)
        if self.strategy == "RW":
            self.heading = self.rng.uniform(0, 2 * np.pi)
        elif self.strategy == "RT":
            # follow decreasing distance-to-trail gradient, then along the trail (heading persistence)
            r, c = S.Site.xy_cell(self.x, self.y)
            d = self.s.wp["dist_trail"]
            if d[r, c] > S.RES:
                gr = d[min(r + 1, S.N - 1), c] - d[max(r - 1, 0), c]
                gc = d[r, min(c + 1, S.N - 1)] - d[r, max(c - 1, 0)]
                self.heading = float(np.arctan2(gr, -gc))      # -grad in (x east, y north)
            else:
                self.heading += self.rng.normal(0, 0.05)
        else:  # DT / VE: persistent heading with small noise
            self.heading += self.rng.normal(0, 0.02)
        nx, ny = self.x + u * np.cos(self.heading), self.y + u * np.sin(self.heading)
        lim = (S.C0 - 1) * S.RES
        if abs(nx) < lim and abs(ny) < lim:
            self.x, self.y = nx, ny
        else:
            self.heading += np.pi
