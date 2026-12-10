"""T11: exact centralised optimum for 2 drones + base on a line with delivered-information mechanisms (MVE-B2).

Extends T10 (t10.py, unchanged) with switchable mechanisms (Docs/Research/optsearch/experiments/freeze/MVE-B2.md):
  M1 mobile subject: at confirmation the subject is mobile w.p. phi_mob (observed); a mobile subject leaves the
     responder ball around a fix w.p. mu per step, so a fix of age a is correct w.p. (1-mu)^a. A drone in the
     subject's cell re-fixes w.p. pd per step (tracking). Cell-scale motion is not modelled.
  M2 cues with false alarms (f) + perfect confirmation look; base may dispatch on a delivered cue if its posterior
     >= 1-alpha (false dispatch per D0018: responders blocked delta_fa steps, cell cleared).
  M3 negative evidence counts at the base only when delivered (elim=True makes a cell-level posterior actionable).
  M4 side channel available w.p. s[cell]: carries cues and fixes (base confidence beta_s x staleness), not negatives.
Accounting (D0018): real clock, cost 1 per step until the first correct dispatch, truncation H; V(start) = RMST_H.
Centralised information (MMDP): values are an upper bound on what decentralised teams can achieve.

Structure: every random transition is (enumerated outcome) -> deterministic `apply`, so the Monte Carlo test drives
`apply` with outcomes drawn from the *true* world (target, exits, links) and checks the Bayesian bookkeeping.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

MOVES = (-1, 0, 1)
JOINT = list(itertools.product(range(3), range(3)))  # 9 joint actions (ia, ib)
NA = len(JOINT)
DONE = "DONE"
# cell tuple fields
N, NB, HA, HB, CUE, CA, CB, CD, X = range(9)


@dataclass
class T11:
    K: int = 5
    H: int = 16
    p: np.ndarray = None
    eps: float = 0.1
    rho_b: np.ndarray = None
    rho_d: np.ndarray = None
    pd: float = 1.0
    f: float = 0.0           # M2 false-alarm prob per look (0 => a detection is a confirmed fix)
    m: int = 2               # cap on negative looks per cell (exact iff never reached)
    alpha: float = 0.1
    delta_fa: int = 4
    phi_mob: float = 0.0     # M1
    mu: float = 0.0
    neg_delivery: bool = False  # M3: negatives need delivery
    elim: bool = False          # M3: cell-level posterior is actionable
    s: np.ndarray = None     # M4 side-channel availability per cell (None = no side channel)
    beta_s: float = 0.8
    share: bool = True       # D2D data sharing / muling (False reproduces t10's fixed holder)
    cap_mode: str = "opt"    # 'opt': looks beyond m keep detecting with the capped belief (NOT a valid model at pd<1,
                             # optimistic); 'pess': the sensor yields nothing on a cell already looked m times (a valid
                             # POMDP = restricted sensing, so its values are achievable upper bounds on cost)
    _memo: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        K = self.K
        self.p = np.asarray(self.p, float)
        self.p = self.p / self.p.sum() * (1 - self.eps)
        self.rho_b = np.asarray(self.rho_b, float)
        self.rho_d = np.asarray(self.rho_d, float)
        assert self.rho_b.shape == (K + 1,) and self.rho_d.shape == (K + 1,)
        self.sbd = self.s is not None
        if self.sbd:
            self.s = np.asarray(self.s, float)
        self.r = (1 - self.pd) / (1 - self.f) if self.f < 1 else 0.0
        self.lr = self.pd / self.f if self.f > 0 else math.inf
        self.thr = 1 - self.alpha - 1e-12
        # staleness: conf(a) = (1-mu)^a for mobile; Amax = largest actionable mesh age
        if self.mu > 0:
            self.amax = int(math.floor(math.log(1 - self.alpha) / math.log(1 - self.mu) + 1e-9))
        else:
            self.amax = 0
        self.c0 = ((0,) * 9,) * K
        self.start = (1, 0, 0, self.c0, 0)
        self._comm_cache = {}
        self._trans_cache = {}
        self._intern = {}

    def cells_of(self, cells):
        """Canonical (interned) cells tuple: saves memory on large layers."""
        I = self._intern
        t = tuple(I.setdefault(tuple(c), tuple(c)) for c in cells)
        return I.setdefault(t, t)

    # ---------------- beliefs ----------------
    def weights(self, cells, base=False):
        w = np.empty(self.K)
        for j, c in enumerate(cells):
            if c[X]:
                w[j] = 0.0
                continue
            n = c[NB] if base else c[N]
            cue = c[CD] if base else c[CUE]
            w[j] = self.p[j] * (self.r ** n) * (self.lr if cue else 1.0)
        return w

    def post(self, cells, base=False):
        w = self.weights(cells, base)
        if np.isinf(w).any():  # f == 0 cue can't exist; guard
            raise ValueError
        return w / (w.sum() + self.eps)

    def stal(self, mob, age):
        return (1 - self.mu) ** age if mob else 1.0

    def fix_conf(self, mob, g):
        age, ch = g
        return self.stal(mob, age) * (self.beta_s if ch == "sbd" else 1.0)

    # ---------------- link outcome distribution ----------------
    def link_dist(self, a, b, need):
        """need: whether any link matters. Returns list of (prob, (rbA, rbB, rd, sA, sB))."""
        if not need:
            return [(1.0, (0, 0, 0, 0, 0))]
        ps = [self.rho_b[a], self.rho_b[b], self.rho_d[abs(a - b)],
              self.s[a] if self.sbd else 0.0, self.s[b] if self.sbd else 0.0]
        # base cell 0: rho_b[0] should be 1; side channel at base irrelevant (mesh is up)
        out = []
        for bits in itertools.product((0, 1), repeat=5):
            pr = 1.0
            for bit, q in zip(bits, ps):
                pr *= q if bit else (1 - q)
                if pr == 0.0:
                    break
            if pr > 0:
                out.append((pr, bits))
        return out

    # ---------------- comm phase (share, deliver, dispatch) ----------------
    def comm_apply(self, st, bits):
        """Deterministic share + delivery. Returns state with base knowledge updated (no dispatch yet)."""
        rbA, rbB, rd, sA, sB = bits
        meshA = rbA or (rd and rbB)
        meshB = rbB or (rd and rbA)
        if st[0] == 1:
            _, a, b, cells, bt = st
            new = []
            for c in cells:
                c = list(c)
                if rd and self.share:
                    c[CA] = c[CB] = c[CA] | c[CB]
                    c[HA] = c[HB] = c[HA] | c[HB]
                if c[CUE] and not c[CD] and ((c[CA] and (meshA or sA)) or (c[CB] and (meshB or sB))):
                    c[CD] = 1
                if (c[HA] and meshA) or (c[HB] and meshB):
                    c[NB] = c[N]
                    c[HA] = c[HB] = 0
                new.append(tuple(c))
            return (1, a, b, self.cells_of(new), bt)
        _, a, b, j, mob, gA, gB_, gBase, bt = st
        if rd and self.share:
            best = min([g for g in (gA, gB_) if g >= 0], default=-1)
            gA = gB_ = best
        cands = [gBase] if gBase is not None else []
        if gA >= 0 and meshA:
            cands.append((gA, "mesh"))
        if gB_ >= 0 and meshB:
            cands.append((gB_, "mesh"))
        if gA >= 0 and sA and not meshA:
            cands.append((gA, "sbd"))
        if gB_ >= 0 and sB and not meshB:
            cands.append((gB_, "sbd"))
        gBase = max(cands, key=lambda g: (self.fix_conf(mob, g), g[1] == "mesh")) if cands else None
        if gBase is not None and self.fix_conf(mob, gBase) < self.thr:
            gBase = None
        return (2, a, b, j, mob, gA, gB_, gBase, bt)

    def dispatch(self, st):
        """Returns None (no dispatch) or (p_correct, false_state, info). info identifies what was dispatched."""
        if st[0] == 1:
            _, a, b, cells, bt = st
            if bt > 0:
                return None
            pb = self.post(cells, base=True)
            best, bj = -1.0, -1
            for j, c in enumerate(cells):
                if c[X]:
                    continue
                if c[CD] or self.elim:
                    if pb[j] > best:
                        best, bj = pb[j], j
            if bj < 0 or best < self.thr:
                return None
            pc = self.post(cells)[bj]
            new = list(cells)
            new[bj] = (cells[bj][N], cells[bj][N], 0, 0, 0, 0, 0, 0, 1)
            return pc, (1, a, b, self.cells_of(new), self.delta_fa), ("cell", bj)
        _, a, b, j, mob, gA, gB_, gBase, bt = st
        if bt > 0 or gBase is None:
            return None
        pc = self.stal(mob, gBase[0])
        return pc, (2, a, b, j, mob, -1, -1, None, self.delta_fa), ("fix", gBase[0])

    def comm_needs_links(self, st):
        if st[0] == 1:
            return any(c[CA] or c[CB] or c[HA] or c[HB] for c in st[3])
        return st[5] >= 0 or st[6] >= 0

    def comm(self, st):
        """Distribution over decision states (or DONE) after the comm phase of pre-comm state st."""
        if st in self._comm_cache:
            return self._comm_cache[st]
        out = {}
        for pr, bits in self.link_dist(st[1], st[2], self.comm_needs_links(st)):
            s2 = self.comm_apply(st, bits)
            d = self.dispatch(s2)
            if d is None:
                out[s2] = out.get(s2, 0.0) + pr
            else:
                pc, sf, _ = d
                if pc > 0:
                    out[DONE] = out.get(DONE, 0.0) + pr * pc
                if pc < 1:
                    out[sf] = out.get(sf, 0.0) + pr * (1 - pc)
        res = list(out.items())
        self._comm_cache[st] = res
        return res

    # ---------------- move + sense ----------------
    def moved(self, st, act):
        ia, ib = JOINT[act]
        a = min(max(st[1] + MOVES[ia], 0), self.K)
        b = min(max(st[2] + MOVES[ib], 0), self.K)
        return a, b

    def look_dist(self, st, a, b):
        """Phase 1: list of (prob, oA, oB) with o in {None,'neg','cue','pos','cneg'} ('pos' = confirmed present)."""
        cells = st[3]
        def lookable(c):
            if c < 1 or cells[c - 1][X]:
                return False
            cc = cells[c - 1]
            return not (self.cap_mode == "pess" and not cc[CUE] and cc[N] >= self.m)
        LA = a if lookable(a) else None
        LB = b if lookable(b) else None
        if LA is None and LB is None:
            return [(1.0, None, None)]
        post = self.post(cells)

        def outs(L, here):
            c = cells[L - 1]
            if c[CUE]:
                return [(1.0, "pos" if here else "cneg")]
            if here:
                o = [(self.pd, "pos" if self.f == 0 else "cue"), (1 - self.pd, "neg")]
            else:
                o = [(self.f, "cue"), (1 - self.f, "neg")]
            return [x for x in o if x[0] > 0]

        hyps = []
        looked = [L for L in {LA, LB} if L is not None]
        rest = 1.0
        for L in looked:
            hyps.append((post[L - 1], L))
            rest -= post[L - 1]
        hyps.append((max(rest, 0.0), None))
        res = {}
        for ph, loc in hyps:
            if ph <= 0:
                continue
            if LA is not None and LA == LB:
                for po, o in outs(LA, loc == LA):
                    res[(o, o)] = res.get((o, o), 0.0) + ph * po
                continue
            oa = outs(LA, loc == LA) if LA is not None else [(1.0, None)]
            ob = outs(LB, loc == LB) if LB is not None else [(1.0, None)]
            for pa_, x in oa:
                for pb_, y in ob:
                    res[(x, y)] = res.get((x, y), 0.0) + ph * pa_ * pb_
        return [(pr, x, y) for (x, y), pr in res.items()]

    def apply_look(self, st, a, b, oA, oB, mob):
        """Deterministic phase-1 update after moving to (a, b) with look outcomes; mob used if confirmed."""
        bt = max(st[4] - 1, 0)
        if oA == "pos" or oB == "pos":
            j = a if oA == "pos" else b
            gA = 0 if oA == "pos" else -1
            gB_ = 0 if oB == "pos" else -1
            return (2, a, b, j, mob, gA, gB_, None, bt)
        cells = list(st[3])
        for who, L, o in ((0, a, oA), (1, b, oB)):
            if o is None:
                continue
            c = list(cells[L - 1])
            if who == 1 and a == b:     # one shared look: only record B as co-holder
                if o == "cue":
                    c[CB] = 1
                elif o == "neg" and c[HA]:
                    c[HB] = 1
                cells[L - 1] = tuple(c)
                continue
            if o == "neg":
                if c[N] < self.m:
                    c[N] += 1
                if self.neg_delivery:
                    if c[NB] < c[N]:
                        c[HA + who] = 1
                else:
                    c[NB] = c[N]
            elif o == "cue":
                c[CUE] = 1
                c[CA + who] = 1
            elif o == "cneg":
                c = [c[N], c[N], 0, 0, 0, 0, 0, 0, 1]
            cells[L - 1] = tuple(c)
        return (1, a, b, self.cells_of(cells), bt)

    def step2(self, st, a, b, tA, tB):
        """Phase 2 deterministic move update; tA/tB: tracking success flags for drones in cell j."""
        _, _, _, j, mob, gA, gB_, gBase, bt = st
        bt = max(bt - 1, 0)

        def age(g):
            if g < 0:
                return -1
            if not mob:
                return 0
            g += 1
            return g if g <= self.amax else -1
        gA, gB_ = age(gA), age(gB_)
        if gBase is not None and mob:
            gBase = (gBase[0] + 1, gBase[1])
            if self.fix_conf(mob, gBase) < self.thr:
                gBase = None
        if a == j and tA:
            gA = 0
        if b == j and tB:
            gB_ = 0
        return (2, a, b, j, mob, gA, gB_, gBase, bt)

    def pre_dist(self, st, act):
        """Distribution over pre-comm states after action act."""
        a, b = self.moved(st, act)
        out = {}
        if st[0] == 1:
            for pr, oA, oB in self.look_dist(st, a, b):
                if oA == "pos" or oB == "pos":
                    for mob, pm in ((1, self.phi_mob), (0, 1 - self.phi_mob)):
                        if pm > 0:
                            s2 = self.apply_look(st, a, b, oA, oB, mob)
                            out[s2] = out.get(s2, 0.0) + pr * pm
                else:
                    s2 = self.apply_look(st, a, b, oA, oB, 0)
                    out[s2] = out.get(s2, 0.0) + pr
        else:
            j = st[3]
            pa = [(self.pd, 1), (1 - self.pd, 0)] if a == j else [(1.0, 0)]
            pb = [(self.pd, 1), (1 - self.pd, 0)] if b == j else [(1.0, 0)]
            for x, tA in pa:
                for y, tB in pb:
                    if x * y > 0:
                        s2 = self.step2(st, a, b, tA, tB)
                        out[s2] = out.get(s2, 0.0) + x * y
        return out

    def trans(self, st, act):
        key = (st, act)
        if key in self._trans_cache:
            return self._trans_cache[key]
        out = {}
        for s2, pr in self.pre_dist(st, act).items():
            for s3, p3 in self.comm(s2):
                out[s3] = out.get(s3, 0.0) + pr * p3
        res = list(out.items())
        self._trans_cache[key] = res
        return res

    # ---------------- forward enumeration + backward DP ----------------
    def build(self, keep_index=True):
        """Enumerate reachable decision states per layer; store sparse transitions."""
        layers = [{self.start: 0}]
        T = []
        for t in range(self.H):
            cur = layers[-1]
            nxt = {}
            src, dst, prob = [], [], []
            states = list(cur.keys())
            for si, st in enumerate(states):
                for a in range(NA):
                    for s2, pr in self.trans(st, a):
                        if s2 == DONE:
                            d = -1
                        else:
                            d = nxt.get(s2)
                            if d is None:
                                d = nxt[s2] = len(nxt)
                        src.append(si * NA + a)
                        dst.append(d)
                        prob.append(pr)
            T.append((np.array(src, np.int32), np.array(dst, np.int32), np.array(prob)))
            layers.append(nxt)
        self.layers = [list(L.keys()) for L in layers]
        self.index = layers if keep_index else None
        self.T = T
        self._trans_cache.clear()   # memory: transitions now live in T
        self._comm_cache.clear()
        return self

    def q_layer(self, t, Vn):
        src, dst, prob = self.T[t]
        n = len(self.layers[t])
        vals = np.where(dst >= 0, Vn[np.maximum(dst, 0)], 0.0) if len(Vn) else np.zeros_like(prob)
        Q = np.bincount(src, weights=prob * vals, minlength=n * NA).reshape(n, NA) + 1.0
        return Q

    def solve(self, mask=None):
        """mask: callable(t) -> bool array (n_t, 9) of allowed actions, or None. Returns V (list), A (list)."""
        V = [None] * (self.H + 1)
        A = [None] * self.H
        V[self.H] = np.zeros(len(self.layers[self.H]))
        for t in range(self.H - 1, -1, -1):
            Q = self.q_layer(t, V[t + 1])
            if mask is not None:
                M = mask(t)
                Q = np.where(M, Q, np.inf)
            A[t] = Q.argmin(1)
            V[t] = Q[np.arange(len(Q)), A[t]]
        return V, A

    def value(self, V):
        return float(V[0][0])

    def occupancy(self, A):
        """Reach probability of each decision state under policy A."""
        occ = [np.zeros(len(L)) for L in self.layers]
        occ[0][0] = 1.0
        for t in range(self.H):
            src, dst, prob = self.T[t]
            s_idx, a_idx = src // NA, src % NA
            sel = (a_idx == A[t][s_idx]) & (dst >= 0)
            np.add.at(occ[t + 1], dst[sel], occ[t][s_idx[sel]] * prob[sel])
        return occ

    # ---------------- lazy top-down solver (used for the decoupled planner's perfect-comm plan) ----------------
    def lazy_q(self, t, st):
        key = (t, st)
        if key in self._memo:
            return self._memo[key]
        if t >= self.H:
            q = np.zeros(NA)
        else:
            q = np.ones(NA)
            for a in range(NA):
                for s2, pr in self.trans(st, a):
                    if s2 != DONE:
                        q[a] += pr * self.lazy_q(t + 1, s2).min()
        self._memo[key] = q
        return q


# ---------------- helpers for comparators ----------------
def pdel_mesh(m: T11, x, y):
    """Prob a drone at x can deliver over the mesh with teammate at y (direct or one relay)."""
    return 1 - (1 - m.rho_b[x]) * (1 - m.rho_d[abs(x - y)] * m.rho_b[y])


def detection_mode(st):
    if st[0] == 2:
        return True
    return any(c[CUE] for c in st[3])


def project_perfect(st):
    """Map a non-detection phase-1 state onto the perfect-comm model (all negatives delivered)."""
    _, a, b, cells, bt = st
    return (1, a, b, tuple((c[N], c[N], 0, 0, 0, 0, 0, 0, c[X]) for c in cells), bt)


def step_toward(x, target):
    return int(np.sign(target - x)) + 1  # index into MOVES


def best_relay(m: T11, x):
    c = m.__dict__.setdefault("_br", {})
    if x not in c:
        c[x] = _best_relay(m, x)
    return c[x]


def _best_relay(m: T11, x):
    qs = [pdel_mesh(m, x, r) for r in range(m.K + 1)]
    r = int(np.argmax(qs))
    return r, qs[r]
