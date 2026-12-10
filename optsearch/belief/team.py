"""Teammate status filter (SYSTEM.md §4; owner 11-26: "how much we trust whether a drone has continued flying or is
broken"). For a silent teammate j, as seen by node i:
  prior P(failed by now) = 1 - exp(-(hazard along its last known plan over the silence + baseline rate x silence)),
                          -> 1 once the silence exceeds its remaining endurance (it would have had to land at base,
                          where it would be heard);
  likelihood of the silence if alive = prod over the plan points it should have passed during the silence of
                          (1 - predicted P(link up) to the base or to node i's cluster);
  P(failed | silent) = prior / (prior + (1 - prior) * P(silent | alive)).
Uses node knowledge only (last contact time, last position and plan, energy at last contact)."""
import math

import numpy as np

from optsearch.sim import engine as E
from optsearch.world import flight as F, radio as R

TELEMETRY_PER_NODE = True   # W23 F4c fix (note_contact); False: the old global table filled only when last_contact == t
                            # at a decision (never: equivalence with the tag refs)
BASE_FAIL_PER_S = 1.0 / (20 * 3600)     # non-collision failures, 1 per 20 flight-hours (ASSUMED, swept)


class TeamStatus:
    def __init__(self, w, radio=None):
        """radio: the team's radio key (None: the team's, plan/common.team_radio_name; W23 F2)."""
        if radio is None:
            from optsearch.plan.common import team_radio_name
            radio = team_radio_name(w)
        self.w, self.rad = w, R.RADIOS[radio]
        self.e_contact = {}             # node i -> {teammate j: (t, energy)}: per node (W23 F4c; was one global table)

    def note_contact(self, i):
        """record the energies of teammates node i has heard from (telemetry travels with the contact). Called at a
        decision, after the last link exchange (at most DT_LINK s ago; the old test last_contact == t never held at a
        decision, so the table stayed empty and every silent teammate was assumed to have had a full pack):
        - j in contact at the last exchange (last_contact >= t - DT_LINK): j's energy now (<= DT_LINK s after it);
        - j heard through others (store-and-forward, an older last_contact): the freshest record any node holds from at
          or before that contact time (node i is entitled to j's telemetry as of last_contact[j]; never fresher)."""
        w = self.w
        if not TELEMETRY_PER_NODE:
            g = self.e_contact.setdefault("global", {})
            for j in range(w.N):
                if w.know[i].last_contact[j] == w.t:
                    g[j] = (w.t, w.drones[j].energy)
            return
        lc = w.know[i].last_contact
        ei = self.e_contact.setdefault(i, {})
        t_ex = w.t - E.DT_LINK
        for j in range(w.N):
            if j == i or lc[j] < 0:
                continue
            cur = ei.get(j)
            if cur is not None and cur[0] >= lc[j]:
                continue
            if lc[j] >= t_ex:
                ei[j] = (float(lc[j]), float(w.drones[j].energy))
                continue
            best = None
            for k, ek in self.e_contact.items():
                r = ek.get(j)
                if r is not None and r[0] <= lc[j] and (best is None or r[0] > best[0]):
                    best = r
            if best is not None and (cur is None or best[0] > cur[0]):
                ei[j] = best

    def p_failed(self, i, j):
        w = self.w
        kn = w.know[i]
        if kn.last_contact[j] < 0:
            return 0.0
        silence = w.t - kn.last_contact[j]
        if silence <= 4:
            return 0.0
        pk = getattr(w, "pack_j_of", None)
        af = w.af_of(j) if hasattr(w, "af_of") else w.af
        t0, e0 = self.e_contact.get(i if TELEMETRY_PER_NODE else "global", {}).get(
            j, (kn.last_contact[j], pk(j) if pk is not None else w.pack_j))
        if not TELEMETRY_PER_NODE:
            t0 = w.t - silence                                    # old: endurance from the last contact
        # endurance at holding power (hover; fixed wing loiter; a tether draws nothing and never runs out), from the
        # energy record's time
        if af.tether is None and (w.t - t0) * (F.hover_w(af, 0.0) if af.fw is not None else float(F.power_w(0.0, af))) > e0:
            return 0.99                                           # should have landed at base and been heard
        plan = kn.last_plan[j]
        x0, y0 = kn.last_pos[j]
        haz = BASE_FAIL_PER_S * silence
        p_sil_alive = 1.0
        if plan is not None and plan.wps:
            pts = np.array([(x0, y0)] + list(plan.wps), float)
            seg = np.hypot(*np.diff(pts, axis=0).T)
            v = plan.speed / (E.TORTUOSITY if plan.band == "under" else 1.0)
            cum = np.r_[0.0, np.cumsum(seg)]
            dist = min(v * silence, cum[-1])
            # sample the path it should have flown during the silence every ~50 m
            s = np.linspace(0, dist, max(2, int(dist / 50) + 1))
            px = np.interp(s, cum, pts[:, 0]); py = np.interp(s, cum, pts[:, 1])
            if plan.band == "under":
                r_, c_ = __import__("optsearch.world.site", fromlist=["x"]).Site.xy_cell(px, py)
                vs = (w.vsafe_of(j, 1.0) if hasattr(w, "vsafe_of") else w.vsafe[1.0])[r_, c_]
                haz += float(np.mean(F.hazard_per_m(min(plan.speed, float(np.mean(vs))), vs))) * dist * E.P_CRASH
                agl = E.UNDER_AGL
            else:
                agl = 40.0
            pu = self.rad.p_up(w.links.path_loss(np.c_[px, py], agl, [[0.0, 0.0]], E.BASE_MAST))
            # contact opportunities are every few seconds while in coverage: treat each 50 m sample as one chance
            p_sil_alive = float(np.prod(1 - 0.8 * pu))
        prior = 1 - math.exp(-haz)
        return prior / (prior + (1 - prior) * p_sil_alive + 1e-12)
