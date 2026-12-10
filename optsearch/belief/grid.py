"""Person posterior on the 25 m grid (SYSTEM.md §4), from what one node knows.

Two-hypothesis mixture:
  stationary: b_s ∝ prior · exp(M)            M = all known looks, sum log(1 - pd)   (exact for a static subject)
  mobile:     b_m ∝ prior · exp(M_recent)      only looks within the last tau_m s count (the subject may have walked
                                              in since; tau_m = RES / u_net-scale mixing time, ASSUMED 20 min)
  weights:    w_s ∝ p_s Z_s, w_m ∝ (1 - p_s) Z_m, Z = sum prior · exp(.) (marginal likelihood of all the misses)
Detections are not folded into the grid: each unresolved detection is a *lead* (est position, drift sd, confidence)
that the planner can confirm, and the base review resolves.
"""
import numpy as np

TAU_M = 1200.0
# Re-check rejected leads (W15 12-07; default off = paper-world-v1). The base review drops a rejected chip from the
# leads, but reviewer recall is 0.69: P(person | the spot's rejections) (respond.Responder.rejected_leads, W16's
# reviewer-memory model) stays a lead mass there, discounted by the node's looks at the spot made after the chips
# (pass merge window T_PASS later); the rule's lead path (GreedyRate._lead_for: rule, comms baselines, rollout base)
# may then send a fresh confirm pass, filtered like any lead (P >= p_confirm_lead, within lead_r, nearest first).
RECHECK_REJECTED = False
P_STAT = 0.8        # prior share of stationary subjects over the search: behaviour model (W9) draws, 160 diag seeds:
                    # moving 0.25 at search start, 0.17 after 3 h (night stops, shelter, fatigue) -> ~0.8 still. Swept 0.5-0.9


class Belief:
    def __init__(self, prior):
        p = np.asarray(prior, np.float64)
        self.prior = p / p.sum()

    def posterior(self, know, t, p_stat=P_STAT, tau_m=TAU_M):
        M = know.miss()
        Mr = know.miss_since(t - tau_m) if t > tau_m else M
        bs = self.prior * np.exp(M)
        bm = self.prior * np.exp(Mr)
        zs, zm = bs.sum(), bm.sum()
        ws = p_stat * zs / (p_stat * zs + (1 - p_stat) * zm)
        b = ws * bs / zs + (1 - ws) * bm / zm
        return b, dict(p_found_mass=1 - zs, w_stat=ws)

    @staticmethod
    def leads(know):
        """unresolved detections this node knows of (not yet reviewed, as far as it knows)."""
        return [p for p in know.dets.values() if p["id"] not in know.reviewed]
