"""B5 toy (X2-bound-002): two-valley graph, staging base with no link, persistent OBSERVED link latent, exact optimum.

The smallest model with every feature that defeats B2 at F0's binding cells:
  * staging base with no link: only a drone hovering over the base node B reaches the base (canopy base; F0 'near_base');
  * persistent links that the policy SEES: one drone-drone latent lambda_t in {0..K-1} (K equiprobable bins of a
    Gaussian-copula AR(1) with lag-1 correlation r, exactly F0's link model discretised); the link between drones at
    y, y' is up iff lambda_t < kappa(y, y') (marginal P(up) = kappa / K). The policy observes lambda_t itself at the
    end of every step (more than F0's up/down bits, so every bound valid here is valid for the weaker information);
  * imagery-gated dispatch: only a mesh delivery to the base dispatches (no side channel);
  * mode 'fresh' (mobile subject, a_max = 0 as in F0 fast cells, where max_age G(age >= 1) = 0.65 < 1 - alpha): a
    dispatch at step s needs a fix made AT step s by a drone over the subject (the detection itself, or a refix with
    probability q_fix per step) AND, in the same step, a live link from that drone to a drone hovering over B;
    mode 'static': store-and-forward (holders spread over live links; dispatch when a holder is over B);
  * false alarms: a looking drone that does not detect raises a false alarm w.p. f and must spend the next step
    dismissing it (stays, does not look). False alarms never dispatch (A1');
  * pd <= 1, static subject cell j (prior p, mass eps outside the area, never found).
Clock: positions zeta_t for step t are chosen at the end of step t-1 (seeing lambda_{t-1}); at step t lambda_t is
drawn, drones look, links are evaluated, dispatch happens at step t => tau = t. Value = E[min(tau, H)] (RMST_H).
N = 2 drones start over B at step 0; lambda_0 ~ stationary (uniform).
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.stats import multivariate_normal, norm

NAMES = ["B", "R", "a1", "a2", "a3", "c1", "c2", "c3"]
EDGES = [("B", "a1"), ("a1", "a2"), ("a2", "a3"), ("B", "c1"), ("c1", "c2"), ("c2", "c3"), ("B", "R"), ("R", "a2"),
         ("R", "c2")]
SEARCH = ["a1", "a2", "a3", "c1", "c2", "c3"]
PRIORS = {"deep": [1, 2, 4, 1, 2, 4], "mouth": [4, 2, 1, 4, 2, 1], "flat": [1] * 6, "onevalley": [7 / 3] * 3 + [1] * 3}


def latent_chain(K: int, r: float):
    """(pi, Kmat): K equiprobable bins of N(0,1), bin transition of a lag-1 correlation r Gaussian AR(1)."""
    pi = np.full(K, 1.0 / K)
    if K == 1:
        return pi, np.ones((1, 1))
    e = norm.ppf(np.linspace(0, 1, K + 1))
    e = np.clip(e, -9, 9)
    if abs(r) < 1e-12:
        return pi, np.tile(pi, (K, 1))
    mv = multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]])
    F = np.array([[mv.cdf([a, b]) for b in e] for a in e])
    J = F[1:, 1:] - F[:-1, 1:] - F[1:, :-1] + F[:-1, :-1]
    J = np.maximum(J, 0)
    Kmat = J / J.sum(1, keepdims=True)
    return pi, Kmat


def kappa_table(K=4):
    """kappa(y, y') in quarters (K = 4): marginal P(up) = kappa / K. B = hovering over the base (mast position)."""
    n = len(NAMES)
    ix = {s: i for i, s in enumerate(NAMES)}
    k = np.zeros((n, n), int)
    np.fill_diagonal(k, K)
    q = lambda a, b, v: (k.__setitem__((ix[a], ix[b]), v), k.__setitem__((ix[b], ix[a]), v))
    for v in "ac":
        q("B", f"{v}1", 4), q("B", f"{v}2", 2), q("B", f"{v}3", 1)
        q("R", f"{v}1", 3), q("R", f"{v}2", 3), q("R", f"{v}3", 2)
        q(f"{v}1", f"{v}2", 4), q(f"{v}2", f"{v}3", 4), q(f"{v}1", f"{v}3", 2)
    q("B", "R", 4)
    q("a1", "c1", 1)
    return (k * K) // 4


def canon(pos, forced):
    """drones are exchangeable (one symmetric pair latent): sort (position, forced) pairs."""
    z = sorted(zip(pos, forced))
    return tuple(a for a, _ in z), tuple(b for _, b in z)


def canon_hold(pos, hold):
    z = sorted((pos[i], (hold >> i) & 1) for i in range(len(pos)))
    return tuple(a for a, _ in z), sum(b << i for i, (_, b) in enumerate(z))


class Toy:
    def __init__(self, prior="deep", pd=1.0, f=0.0, mode="fresh", q_fix=1.0, r=0.6, K=4, H=12, eps=0.1, N=2):
        assert N == 2
        self.N, self.H, self.K, self.pd, self.f, self.mode, self.q_fix, self.r = N, H, K, pd, f, mode, q_fix, r
        self.n = len(NAMES)
        self.ix = {s: i for i, s in enumerate(NAMES)}
        self.B = self.ix["B"]
        self.nb = [[i] for i in range(self.n)]
        for a, b in EDGES:
            self.nb[self.ix[a]].append(self.ix[b])
            self.nb[self.ix[b]].append(self.ix[a])
        self.cells = [self.ix[s] for s in SEARCH]
        self.cell_of = {x: c for c, x in enumerate(self.cells)}
        p = np.asarray(PRIORS[prior], float)
        self.p = p / p.sum() * (1 - eps)
        self.eps = eps
        self.pi, self.Kmat = latent_chain(K, r)
        self.kap = kappa_table(K)
        self.nmax_counts = 1 if pd >= 1 else H          # exact beliefs: pd = 1 -> cleared bits, pd < 1 -> counts
        self._pre, self._post = {}, {}

    # ---------------- helpers ----------------
    def up(self, pos, lam):
        return lam < self.kap[pos[0], pos[1]]

    def joint_moves(self, pos, forced=(0, 0)):
        opts = [[pos[i]] if forced[i] else self.nb[pos[i]] for i in range(self.N)]
        return list(itertools.product(*opts))

    def dispatch_prob(self, pos, lam, j, fresh_fix):
        """P(dispatch at this step | positions, lambda, subject cell node j); fresh_fix = drones over j already hold
        a fix made this step (the detection step)."""
        B = self.B
        if not self.up(pos, lam):
            return 0.0
        # with N = 2 the only route is: one drone over j holds a fresh fix, the other hovers over B, link up
        if not ((pos[0] == j and pos[1] == B) or (pos[1] == j and pos[0] == B)):
            return 0.0
        return 1.0 if fresh_fix else self.q_fix

    # ---------------- post-detection exact value ----------------
    def post(self, t, pos, lam, j, hold):
        """remaining E[min(tau,H) - t] after step t (not dispatched), subject at node j, holders mask (static)."""
        if t >= self.H:
            return 0.0
        key = (t, pos, lam, j, hold)
        v = self._post.get(key)
        if v is not None:
            return v
        best = math.inf
        for p2 in self.joint_moves(pos):
            acc = 1.0
            for l2 in range(self.K):
                pl = self.Kmat[lam, l2]
                if pl == 0:
                    continue
                if self.mode == "fresh":
                    q = 0.0
                    nj = sum(1 for x in p2 if x == j)
                    pfix = 1 - (1 - self.q_fix) ** nj
                    if nj and self.up(p2, l2) and self.B in p2 and nj == 1:
                        q = pfix
                    acc += pl * (1 - q) * self.post(t + 1, tuple(sorted(p2)), l2, j, 0) if q < 1 else 0.0
                else:
                    h2 = self.spread(p2, l2, hold)
                    if any((h2 >> i) & 1 and p2[i] == self.B for i in range(self.N)):
                        continue
                    cp, ch = canon_hold(p2, h2)
                    acc += pl * self.post(t + 1, cp, l2, j, ch)
            best = min(best, acc)
        self._post[key] = best
        return best

    def spread(self, pos, lam, hold):
        if hold and self.up(pos, lam):
            return (1 << self.N) - 1
        return hold

    def det_outcome(self, t, pos, lam, j):
        """(dispatched_prob, continuation value) at a detection step t with positions pos, subject j, lambda_t:
        returns E[min(tau,H) - t | detection at t] (0 if dispatched at t)."""
        if self.mode == "fresh":
            q = self.dispatch_prob(pos, lam, j, True) if sum(1 for x in pos if x == j) == 1 else 0.0
            return (1 - q) * self.post(t, tuple(sorted(pos)), lam, j, 0) if q < 1 else 0.0
        hold = sum(1 << i for i in range(self.N) if pos[i] == j)
        h2 = self.spread(pos, lam, hold)
        if any((h2 >> i) & 1 and pos[i] == self.B for i in range(self.N)):
            return 0.0
        cp, ch = canon_hold(pos, h2)
        return self.post(t, cp, lam, j, ch)

    def W(self, t, pos, j, lam):
        """kernel for the LP: E[min(tau,H) | detection at step t, positions pos, subject node j, lambda_t] (exact)."""
        return t + self.det_outcome(t, tuple(pos), lam, j)

    # ---------------- pre-detection exact value ----------------
    def pre(self, t, pos, lam, forced, bel):
        """remaining E[min(tau,H) - t] after step t, nothing detected yet; bel = per-cell look counts (capped)."""
        if t >= self.H:
            return 0.0
        key = (t, pos, lam, forced, bel)
        v = self._pre.get(key)
        if v is not None:
            return v
        w = np.array([self.p[c] * (1 - self.pd) ** bel[c] if self.pd < 1 else (0.0 if bel[c] else self.p[c])
                      for c in range(len(self.cells))])
        Wt = w.sum() + self.eps
        best = math.inf
        for p2 in self.joint_moves(pos, forced):
            look = [i for i in range(self.N) if not forced[i] and p2[i] in self.cell_of]
            m = {}
            for i in look:
                c = self.cell_of[p2[i]]
                m[c] = m.get(c, 0) + 1
            pdet = {c: w[c] / Wt * (1 - (1 - self.pd) ** k) for c, k in m.items()}
            pnone = 1 - sum(pdet.values())
            nb = list(bel)
            for c, k in m.items():
                if self.p[c] > 0:                       # zero-prior cells never change the belief
                    nb[c] = min(nb[c] + k, self.nmax_counts)
            nb = tuple(nb)
            acc = 1.0
            for l2 in range(self.K):
                pl = self.Kmat[lam, l2]
                if pl == 0:
                    continue
                v = 0.0
                for c, pc in pdet.items():
                    v += pc * self.det_outcome(t + 1, p2, l2, self.cells[c])
                if pnone > 1e-15:
                    # false alarms on the looking drones (none detected)
                    nl = len(look)
                    for fa in itertools.product((0, 1), repeat=nl):
                        pf = 1.0
                        for b_ in fa:
                            pf *= self.f if b_ else 1 - self.f
                        if pf == 0:
                            continue
                        fr = [0] * self.N
                        for i, b_ in zip(look, fa):
                            fr[i] = b_
                        cp, cf = canon(p2, fr)
                        v += pnone * pf * self.pre(t + 1, cp, l2, cf, nb)
                acc += pl * v
            best = min(best, acc)
        self._pre[key] = best
        return best

    def optimum(self):
        B = self.B
        b0 = tuple([0] * len(self.cells))
        return float(sum(self.pi[l] * self.pre(0, (B, B), l, (0, 0), b0) for l in range(self.K)))
