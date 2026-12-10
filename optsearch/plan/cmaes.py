"""Minimal (mu/mu_w, lambda)-CMA-ES on the unit box (Hansen 2016, "The CMA Evolution Strategy: A Tutorial", default
strategy parameters). Box handling: candidates are evaluated at clip(x, 0, 1) and the update uses the unclipped x with
a quadratic penalty on the clip distance, so the search distribution is pulled back inside. Noisy objectives: callers
evaluate every candidate of a generation on the same seed block (common random numbers) and draw a new block per
generation."""
import math

import numpy as np


class CMAES:
    def __init__(self, x0, sigma0=0.2, popsize=None, seed=0, penalty=1e3):
        self.n = n = len(x0)
        self.m = np.asarray(x0, float).copy()
        self.sigma = float(sigma0)
        self.lam = popsize or 4 + int(3 * math.log(n))
        self.mu = self.lam // 2
        w = math.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / float((self.w ** 2).sum())
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0.0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.pc = np.zeros(n); self.ps = np.zeros(n)
        self.C = np.eye(n); self.B = np.eye(n); self.D = np.ones(n)
        self.chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.rng = np.random.default_rng(seed)
        self.gen = 0
        self.penalty = penalty
        self._x = None

    def ask(self):
        z = self.rng.standard_normal((self.lam, self.n))
        self._y = z * self.D @ self.B.T
        self._x = self.m + self.sigma * self._y
        return np.clip(self._x, 0.0, 1.0)

    def tell(self, f):
        f = np.asarray(f, float) + self.penalty * ((self._x - np.clip(self._x, 0, 1)) ** 2).sum(1)
        idx = np.argsort(f)[:self.mu]
        y = self._y[idx]
        yw = self.w @ y
        self.m = self.m + self.sigma * yw
        n = self.n
        Cinvsqrt = self.B @ np.diag(1 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * Cinvsqrt @ yw
        self.gen += 1
        hs = np.linalg.norm(self.ps) / math.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / self.chin < 1.4 + 2 / (n + 1)
        self.pc = (1 - self.cc) * self.pc + hs * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc)
                  + (1 - hs) * self.cc * (2 - self.cc) * self.C) + self.cmu * (y.T * self.w) @ y)
        self.sigma *= math.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chin - 1))
        self.C = np.triu(self.C) + np.triu(self.C, 1).T
        d2, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(d2, 1e-20))

    @property
    def mean(self):
        return np.clip(self.m, 0.0, 1.0)

    def state(self):
        return dict(gen=self.gen, sigma=self.sigma, m=self.m.tolist(), D=self.D.tolist())
