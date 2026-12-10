"""Scalable form of Theorem B2: Lagrangian decomposition with occupancy prices mu (any mu >= 0 gives a valid bound).

  L(mu) = sum_x DP_x(mu^x) - N * LongestPath(M) + eps * H,   M_{T,y} = sum_x mu^x_{T,y}

DP_x: per-region problem over (T, n = looks so far, capped) choosing an option o each step. Option o has
  looks l_o at x (a drone at x looks at x), relay positions A_o (occupancy charged at mu^x_{T,y}), kernel value
  Wexp[x, T, o] = E[T + W] given a first detection at T with that option. Cost per step:
      sum_y mu^x_{T,y} occ_o(y) + p_x (1-pd)^n (1-(1-pd)^{l_o}) Wexp[x, T, o]        (+ p_x (1-pd)^n H at T = H)
LongestPath: one drone on the time-expanded move graph from the base, node weights M; all N drones take it (the
  flow polytope has no capacities, so the linear max is N times the best single path). Cost is independent of N.

Weak duality: for every mu >= 0, L(mu) <= LP value <= OPT (theory_bound_draft.md, Theorem B2 / Prop. B3).
Projected subgradient: g^x_{T,y} = u^x_{T,y}(mu) - rho_T(y)(mu).

Positions are 0..P-1 (0 = base). Region x is position pos_of[x]. Options are given per region as a dense table:
  opt_l[x, o] looks, opt_pos[x, o, k] relay positions (-1 = unused), Wexp[x, T, o].
Multipliers live only on the positions an option of x can use: S_x = {pos_of[x]} U relay positions of x.
"""
from __future__ import annotations

import numpy as np


class Decomp:
    def __init__(self, p, pos_of, nbrs, base, H, N, pd, opt_l, opt_pos, Wexp, eps=0.0, n_max=None):
        self.p = np.asarray(p, float)
        self.R = len(self.p)
        self.pos_of = np.asarray(pos_of)
        self.nbrs = nbrs                       # list of arrays: positions reachable in one step (incl. self)
        self.P = len(nbrs)
        self.base, self.H, self.N, self.pd, self.eps = base, H, N, pd, eps
        self.n_max = n_max if n_max is not None else (1 if pd >= 1 else int(np.ceil(np.log(1e-7) / np.log(1 - pd))))
        self.opt_l = np.asarray(opt_l)         # R x O
        self.opt_pos = np.asarray(opt_pos)     # R x O x k
        self.Wexp = Wexp                       # R x (H+1) x O
        R, O = self.opt_l.shape
        k = self.opt_pos.shape[2]
        # slot table: slot 0 = own position, slots 1..k = relay positions (per region, per option -> slot ids)
        S = np.full((R, 1 + k * O), -1)
        S[:, 0] = self.pos_of
        self.slot_of = np.zeros((R, O, k), int) - 1
        self.slots = []
        for x in range(R):
            uniq = [self.pos_of[x]]
            for o in range(O):
                for j in range(k):
                    y = self.opt_pos[x, o, j]
                    if y < 0:
                        continue
                    if y not in uniq:
                        uniq.append(y)
                    self.slot_of[x, o, j] = uniq.index(y)
            self.slots.append(np.array(uniq))
        self.nslot = max(len(s) for s in self.slots)
        self.slot_pos = np.full((R, self.nslot), -1)
        for x in range(R):
            self.slot_pos[x, :len(self.slots[x])] = self.slots[x]
        # occupancy of option o in slot s: occ[x, o, s]
        self.occ = np.zeros((R, O, self.nslot))
        for x in range(R):
            self.occ[x, :, 0] += self.opt_l[x]
            for o in range(O):
                for j in range(k):
                    s_ = self.slot_of[x, o, j]
                    if s_ >= 0:
                        self.occ[x, o, s_] += 1
        self.mu = np.zeros((R, H + 1, self.nslot))

    def per_region(self, mu):
        """Returns total DP value and the occupancy u[x, T, slot] of the argmin path."""
        R, H, nN = self.R, self.H, self.n_max + 1
        O = self.opt_l.shape[1]
        pd = self.pd
        surv = (1 - pd) ** np.arange(nN)
        surv[-1] = 0.0
        l = self.opt_l                                            # R x O
        pdet = 1 - (1 - pd) ** l                                   # R x O
        nxt = np.minimum(np.arange(nN)[None, :, None] + l[:, None, :], self.n_max)   # R x nN x O
        V = np.zeros((R, nN))
        V[:] = 0.0
        choice = np.zeros((H + 1, R, nN), np.int32)
        ridx = np.arange(R)[:, None, None]
        for T in range(H, 0, -1):
            price = np.einsum("ros,rs->ro", self.occ, mu[:, T, :])                  # R x O
            if T == self.H:
                det = (self.p[:, None] * H)[:, None, :] * np.ones((1, nN, O))
                det = det * surv[None, :, None]
            else:
                det = (self.p[:, None] * pdet * self.Wexp[:, T, :])[:, None, :] * surv[None, :, None]
                det = np.where(l[:, None, :] > 0, det, 0.0)
            tot = price[:, None, :] + det + V[ridx, nxt]                             # R x nN x O
            c = tot.argmin(2)
            choice[T] = c
            V = np.take_along_axis(tot, c[:, :, None], 2)[:, :, 0]
        val = V[:, 0].sum()
        # forward: argmin occupancy path from n = 0 at T = 1
        u = np.zeros((R, H + 1, self.nslot))
        n = np.zeros(R, int)
        for T in range(1, H + 1):
            o = choice[T, np.arange(R), n]
            u[:, T, :] = self.occ[np.arange(R), o, :]
            n = nxt[np.arange(R), n, o]
        return val, u

    def longest_path(self, Mpos):
        """Mpos: (H+1) x P node weights. Best single-drone path from the base at T = 0. Returns value and path."""
        H, P = self.H, self.P
        V = np.zeros(P)
        arg = np.zeros((H + 1, P), int)
        for T in range(H, 0, -1):
            # V_T(y) = Mpos[T, y] + max_{y' in nbrs(y)} V_{T+1}(y')
            best = np.array([V[nb].max() for nb in self.nbrs]) if T < H else np.zeros(P)
            arg[T] = [nb[V[nb].argmax()] for nb in self.nbrs] if T < H else np.arange(P)
            V = Mpos[T] + best
        # T = 0 at base
        y0 = self.nbrs[self.base][V[self.nbrs[self.base]].argmax()]
        val = V[y0]
        path = np.zeros(H + 1, int)
        path[0] = self.base
        path[1] = y0
        for T in range(1, H):
            path[T + 1] = arg[T, path[T]]
        return val, path

    def dual(self, mu):
        R, H = self.R, self.H
        Mpos = np.zeros((H + 1, self.P))
        sp = self.slot_pos
        for s in range(self.nslot):
            ok = sp[:, s] >= 0
            np.add.at(Mpos, (slice(None), sp[ok, s]), mu[ok, :, s].T)
        dval, u = self.per_region(mu)
        lval, path = self.longest_path(Mpos)
        L = dval - self.N * lval + self.eps * H
        rho = np.zeros((H + 1, self.P))
        rho[np.arange(H + 1), path] = self.N
        g = u - np.where(sp[:, None, :] >= 0, rho[:, np.maximum(sp, 0)].transpose(1, 0, 2), 0.0)
        return L, g, rho

    def solve(self, iters=300, target=None, verbose=False, mu0=None, step0=None):
        """Projected subgradient. With `target` (any value >= OPT, e.g. the simulated value of the planner being
        certified) uses Polyak steps (target - L)/|g|^2; otherwise diminishing normalised steps. Every iterate is a
        valid bound; returns the best one and the history."""
        mu = self.mu if mu0 is None else mu0.copy()
        best, hist = -np.inf, []
        s0 = step0 if step0 is not None else float(self.p.max() * self.H / 10)
        for it in range(iters):
            L, g, _ = self.dual(mu)
            if L > best:
                best, self.mu_best = L, mu.copy()
            hist.append(L)
            g2 = (g ** 2).sum() + 1e-12
            if target is not None:
                step = max(target - L, 1e-3 * abs(target)) / g2
                mu = np.maximum(mu + step * g, 0.0)
            else:
                mu = np.maximum(mu + s0 / np.sqrt(it + 1) * g / np.sqrt(g2), 0.0)
            if verbose and it % 25 == 0:
                print(it, L, best, flush=True)
        self.mu = mu
        return best, hist


    # ---------------- smoothed dual (still a valid bound) ----------------
    def _nbr_pad(self):
        if not hasattr(self, "_nb"):
            deg = max(len(n) for n in self.nbrs)
            nb = np.zeros((self.P, deg), int)
            ok = np.zeros((self.P, deg), bool)
            for y, n in enumerate(self.nbrs):
                nb[y, :len(n)] = n
                ok[y, :len(n)] = True
            self._nb, self._nbok = nb, ok
        return self._nb, self._nbok

    def smooth_dual(self, mu, tau):
        """L_tau(mu) = sum_x softmin_tau DP_x - N softmax_tau paths + eps H  <=  L(mu)  <=  OPT.
        (softmin <= min and softmax >= max, stage by stage.) Returns value and gradient d L_tau / d mu."""
        from scipy.special import logsumexp
        R, H, nN = self.R, self.H, self.n_max + 1
        pd = self.pd
        surv = (1 - pd) ** np.arange(nN)
        surv[-1] = 0.0
        l = self.opt_l
        pdet = 1 - (1 - pd) ** l
        nxt = np.minimum(np.arange(nN)[None, :, None] + l[:, None, :], self.n_max)
        ridx = np.arange(R)[:, None, None]

        def Qof(T, Vnext):
            price = np.einsum("ros,rs->ro", self.occ, mu[:, T, :])
            if T == H:
                det = (self.p * H)[:, None, None] * surv[None, :, None] * np.ones((1, 1, l.shape[1]))
            else:
                det = np.where(l[:, None, :] > 0,
                               (self.p[:, None] * pdet * self.Wexp[:, T, :])[:, None, :] * surv[None, :, None], 0.0)
            return price[:, None, :] + det + Vnext[ridx, nxt]

        Vs = np.zeros((H + 2, R, nN))                       # memory O(H R n); policies are recomputed forward
        for T in range(H, 0, -1):
            Vs[T] = -tau * logsumexp(-Qof(T, Vs[T + 1]) / tau, axis=2)
        dval = Vs[1][:, 0].sum()
        u = np.zeros((R, H + 1, self.nslot))
        d = np.zeros((R, nN))
        d[:, 0] = 1.0
        rep = np.repeat(np.arange(R), nN * l.shape[1])
        for T in range(1, H + 1):
            pi = np.exp(-(Qof(T, Vs[T + 1]) - Vs[T][:, :, None]) / tau)
            w = d[:, :, None] * pi                                          # R x nN x O
            u[:, T, :] = np.einsum("rno,ros->rs", w, self.occ)
            d2 = np.zeros(R * nN)
            np.add.at(d2, rep * nN + nxt.reshape(-1), w.reshape(-1))
            d = d2.reshape(R, nN)
        # soft longest path
        nb, ok = self._nbr_pad()
        Mpos = np.zeros((H + 1, self.P))
        sp = self.slot_pos
        for s_ in range(self.nslot):
            m_ = sp[:, s_] >= 0
            np.add.at(Mpos, (slice(None), sp[m_, s_]), mu[m_, :, s_].T)
        W = np.zeros((H + 2, self.P))
        for T in range(H, 0, -1):
            nxtv = np.where(ok, W[T + 1][nb], -np.inf) if T < H else np.where(ok, 0.0, -np.inf)
            W[T] = Mpos[T] + (tau * logsumexp(nxtv / tau, axis=1) if T < H else 0.0)
        b = self.nbrs[self.base]
        lval = tau * logsumexp(W[1][b] / tau)
        vis = np.zeros((H + 1, self.P))
        vis[1, b] = np.exp((W[1][b] - lval) / tau)
        for T in range(1, H):
            pr = np.where(ok, np.exp((np.where(ok, W[T + 1][nb], -np.inf) - (W[T] - Mpos[T])[:, None]) / tau), 0.0)
            np.add.at(vis[T + 1], nb[ok], (vis[T][:, None] * pr)[ok])
        L = dval - self.N * lval + self.eps * H
        rho = self.N * vis
        g = u - np.where(sp[:, None, :] >= 0, rho[:, np.maximum(sp, 0)].transpose(1, 0, 2), 0.0)
        return L, g

    def solve_smooth(self, taus=(0.05, 0.01, 0.002, 0.0005, 0.0001), maxiter=1000):
        """Maximise the smoothed dual by L-BFGS-B over mu >= 0 for a decreasing tau schedule; report the exact
        (hard) Lagrangian L(mu) at the end, which is >= L_tau(mu) and is the certified bound."""
        from scipy.optimize import minimize
        shape = self.mu.shape
        x = self.mu.ravel().copy()
        scale = float(self.p.sum() * self.H)
        for tau in taus:
            t = tau * scale / max(self.R, 1)
            f = lambda z: tuple(v for v in ((lambda L, g: (-L, -g.ravel()))(*self.smooth_dual(z.reshape(shape), t))))
            res = minimize(f, x, jac=True, method="L-BFGS-B", bounds=[(0, None)] * x.size,
                           options=dict(maxiter=maxiter))
            x = res.x
        self.mu = x.reshape(shape)
        L, _, _ = self.dual(self.mu)
        return L


def from_t10(model, kind="envelope", V2=None):
    """Build the decomposition for a T10 model with the same option set as t10_lp (all team configurations)."""
    from optsearch.bound.t10_lp import configs, kernel_table
    K, P, H = model.K, model.P, model.H
    Z, occ = configs(K)
    W = kernel_table(model, kind, V2)
    O = len(Z)
    opt_l = np.zeros((K, O), int)
    opt_pos = np.full((K, O, 2), -1)
    Wexp = np.zeros((K, H + 1, O))
    for x in range(1, K + 1):
        for o, (a, b) in enumerate(Z):
            others = [c for c in (a, b) if c != x]
            opt_l[x - 1, o] = 2 - len(others)
            for j, c in enumerate(others):
                opt_pos[x - 1, o, j] = c
            Wexp[x - 1, :, o] = np.nan_to_num(W[x - 1, :, o], nan=0.0)
    nbrs = [np.unique(np.clip([y - 1, y, y + 1], 0, K)) for y in range(P)]
    return Decomp(model.p, np.arange(1, K + 1), nbrs, 0, H, 2, model.pd, opt_l, opt_pos, Wexp, eps=model.eps)
