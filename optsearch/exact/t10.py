"""T10: exact centralised optimum for 2 drones + base on a line, stochastic links, relay option (LIT_B §2, new).

Model (theory.md §1 specialised):
- cells 1..K on a line, base at 0; drones move -1/0/+1 per step and look at their cell (cell 0 = base, no look).
- static target in cell c w.p. p[c-1], outside the area w.p. eps (never found).
- detection prob pd per look; belief tracked by look counts per cell, capped at m (exact if pd == 1 and m >= 1;
  with pd < 1 the cap is an approximation, error <= (1-pd)^m of a cell's mass).
- report delivery: at the start of each step after a detection the holder transmits. Link drone(cell c)->base is up
  w.p. rho_b[c] (rho_b[0] = 1), drone-drone link w.p. rho_d[|a-b|]; independent per step (AS2).
- cost: 1 per step until delivery, truncated at H  =>  V(0, start) = RMST_H of tau* in steps (theory.md §2).
Centralised information (MMDP): the value is an upper bound on decentralised teams (stated in results).

Policies evaluated exactly in the same backward pass (policy evaluation with a fixed action rule).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

MOVES = np.array([-1, 0, 1])
JOINT = np.array(list(itertools.product(range(3), range(3))))  # 9 joint actions (ia, ib)


@dataclass
class T10:
    K: int = 6
    H: int = 30
    pd: float = 1.0
    m: int = 1
    eps: float = 0.0
    p: np.ndarray = None            # prior over cells 1..K (sums to 1 - eps after scaling)
    rho_b: np.ndarray = None        # length K+1, rho_b[0] = 1
    rho_d: np.ndarray = None        # length K+1 indexed by |a-b|
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        K, m = self.K, self.m
        self.p = np.asarray(self.p, float) / np.sum(self.p) * (1 - self.eps)
        self.rho_b = np.asarray(self.rho_b, float)
        self.rho_d = np.asarray(self.rho_d, float)
        assert self.rho_b.shape == (K + 1,) and self.rho_d.shape == (K + 1,) and abs(self.rho_b[0] - 1) < 1e-12
        C = (m + 1) ** K
        self.C = C
        digits = np.array(list(itertools.product(range(m + 1), repeat=K)))  # C x K, cell j -> digit j
        self.digits = digits
        w = self.p[None, :] * (1 - self.pd) ** digits                    # unnormalised posterior mass per cell
        self.post = w / (w.sum(1, keepdims=True) + self.eps)              # C x K (I1: rows + out-mass = 1)
        self.post_out = self.eps / (w.sum(1) + self.eps)
        pw = (m + 1) ** np.arange(K)[::-1]                                # place value of cell j
        inc = np.tile(np.arange(C)[:, None], (1, K + 1))                  # inc[n, cell] (cell 0: no change)
        for j in range(K):
            inc[:, j + 1] = np.where(digits[:, j] < m, np.arange(C) + pw[j], np.arange(C))
        self.inc = inc
        P = K + 1
        self.P = P
        a = np.repeat(np.arange(P), P)
        b = np.tile(np.arange(P), P)
        self.pa, self.pb = a, b                                          # position pairs, index = a*P + b
        # next positions per (pair, joint action)
        na = np.clip(a[:, None] + MOVES[JOINT[:, 0]][None, :], 0, K)
        nb = np.clip(b[:, None] + MOVES[JOINT[:, 1]][None, :], 0, K)
        self.na, self.nb = na, nb                                         # (P*P) x 9
        # delivery probability per (a, b, holder) holder in {0: A, 1: B, 2: both}
        rb, rd = self.rho_b, self.rho_d
        d = np.abs(a - b)
        self.pdel = np.stack([
            1 - (1 - rb[a]) * (1 - rd[d] * rb[b]),
            1 - (1 - rb[b]) * (1 - rd[d] * rb[a]),
            1 - (1 - rb[a]) * (1 - rb[b]),
        ], 1)                                                              # (P*P) x 3

    # ---------- phase 2: deliver ----------
    def solve_deliver(self, policy=None):
        """V2[t, pair, holder]; policy(t, pair, holder) -> joint action index, or None = optimal."""
        P2, H = self.P * self.P, self.H
        V2 = np.zeros((H + 1, P2, 3))
        A2 = np.zeros((H, P2, 3), int)
        nxt = self.na * self.P + self.nb                                   # (P*P) x 9 next pair index
        for t in range(H - 1, -1, -1):
            cont = 1 + V2[t + 1][nxt]                                      # (P*P) x 9 x 3
            if policy is None:
                A2[t] = cont.argmin(1)
            else:
                A2[t] = policy(t)
            best = np.take_along_axis(cont, A2[t][:, None, :], 1)[:, 0, :]
            V2[t] = (1 - self.pdel) * best                                 # delivered now: cost 0
        return V2, A2

    # ---------- phase 1: search ----------
    def solve(self, allowed=None, search_policy=None, V2=None):
        """Backward induction. allowed: bool mask (P*P) x 9 of permitted joint actions (constraint baselines).
        search_policy: int array (H, P*P*C) of fixed joint actions (policy evaluation). Returns V1, A1, V2."""
        K, P, C, H = self.K, self.P, self.C, self.H
        if V2 is None:
            V2, _ = self.solve_deliver()
        P2 = P * P
        S = P2 * C
        V1 = np.zeros((H + 1, S))
        A1 = np.zeros((H, S), int)
        # outcome probabilities per (pair, n, action): det by A only, by B only, by both
        na, nb = self.na, self.nb                                         # P2 x 9
        post = np.concatenate([np.zeros((C, 1)), self.post], 1)            # C x (K+1); cell 0 has no mass
        lookA = (na >= 1)
        lookB = (nb >= 1)
        same = (na == nb) & lookA
        pa_ = post[:, na] * lookA[None]                                    # C x P2 x 9 mass at A's cell
        pb_ = post[:, nb] * lookB[None]
        pd = self.pd
        p_both = np.where(same[None], pa_ * (pd * pd), 0.0)
        p_A = np.where(same[None], pa_ * pd * (1 - pd), pa_ * pd)
        p_B = np.where(same[None], pb_ * pd * (1 - pd), pb_ * pd)
        p_none = 1 - p_A - p_B - p_both
        # next count index
        n_idx = np.arange(C)[:, None, None]
        n2 = self.inc[self.inc[n_idx, na[None]], nb[None]]                  # C x P2 x 9
        pair2 = (na * P + nb)[None]                                        # 1 x P2 x 9
        s2 = pair2 * C + n2                                                # C x P2 x 9 next state index
        mask = np.ones((P2, 9), bool) if allowed is None else allowed
        for t in range(H - 1, -1, -1):
            v2 = V2[t + 1]                                                 # P2 x 3
            cont = 1 + p_none * V1[t + 1][s2] + p_A * v2[pair2, 0] + p_B * v2[pair2, 1] + p_both * v2[pair2, 2]
            cont = cont.transpose(1, 0, 2).reshape(S, 9)                   # state order: pair-major, then n
            if search_policy is None:
                c2 = np.where(np.repeat(mask, C, 0), cont, np.inf)
                A1[t] = c2.argmin(1)
            else:
                A1[t] = search_policy[t]
            V1[t] = np.take_along_axis(cont, A1[t][:, None], 1)[:, 0]
        return V1, A1, V2

    def start_state(self):
        return 0  # both at base (pair 0), counts 0 (n index 0)

    def rmst(self, V1):
        return float(V1[0, self.start_state()])


# ---------------- baselines ----------------
def comm_agnostic(model: T10):
    """Search plan optimal under perfect comms (classical search), executed under the true links; optimal delivery
    after detection (this gives the baseline the best possible post-detection behaviour)."""
    perfect = T10(K=model.K, H=model.H, pd=model.pd, m=model.m, eps=model.eps, p=model.p,
                  rho_b=np.ones(model.K + 1), rho_d=np.ones(model.K + 1))
    _, A1p, _ = perfect.solve()
    V1, _, _ = model.solve(search_policy=A1p)
    return model.rmst(V1)


def comm_agnostic_return(model: T10):
    """Classical search plan; after detection the holder flies home while the other holds position."""
    perfect = T10(K=model.K, H=model.H, pd=model.pd, m=model.m, eps=model.eps, p=model.p,
                  rho_b=np.ones(model.K + 1), rho_d=np.ones(model.K + 1))
    _, A1p, _ = perfect.solve()
    P = model.P
    a, b = model.pa, model.pb
    act = np.zeros((P * P, 3), int)
    act[:, 0] = 0 * 3 + 1      # A moves -1, B stays
    act[:, 1] = 1 * 3 + 0      # A stays, B moves -1
    act[:, 2] = 0 * 3 + 0      # both move home
    V2, _ = model.solve_deliver(policy=lambda t: act)
    V1, _, _ = model.solve(search_policy=A1p, V2=V2)
    return model.rmst(V1)


def always_connected(model: T10, theta=0.9):
    """Only joint positions whose best delivery path (direct or one relay) has up-prob >= theta, for either drone."""
    P = model.P
    ok_pair = np.minimum(model.pdel[:, 0], model.pdel[:, 1]) >= theta
    nxt = model.na * P + model.nb
    allowed = ok_pair[nxt]
    allowed[~allowed.any(1)] = True  # never trap a state with no legal action
    V1, _, _ = model.solve(allowed=allowed)
    return model.rmst(V1)


def dedicated_relay(model: T10):
    """'A relay is worth half the team': drone B parks at the best fixed cell (searched over), A searches optimally."""
    P = model.P
    best = np.inf
    for r in range(model.K + 1):
        # B moves toward r then stays: allowed joint actions are those where B's move is the step toward r
        b = model.pb
        want = np.sign(r - b) + 1                                          # index into MOVES
        allowed = JOINT[None, :, 1] == want[:, None]
        V1, _, _ = model.solve(allowed=allowed)
        best = min(best, model.rmst(V1))
    return best


def evaluate_all(model: T10, theta=0.9):
    V1, A1, V2 = model.solve()
    out = dict(optimal=model.rmst(V1), comm_agnostic=comm_agnostic(model),
               comm_agnostic_return=comm_agnostic_return(model),
               always_connected=always_connected(model, theta), dedicated_relay=dedicated_relay(model))
    base = {k: v for k, v in out.items() if k != "optimal"}
    out["best_baseline"] = min(base, key=base.get)
    out["gap_pct"] = 100 * (base[out["best_baseline"]] - out["optimal"]) / base[out["best_baseline"]]
    return out
