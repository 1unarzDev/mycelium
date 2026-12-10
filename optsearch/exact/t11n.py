"""T11N: the T11 model (t11.py) for N drones (MVE-B3.2). Same mechanisms M1-M4 and D0018 accounting.

Differences from t11.py (which stays the N = 2 reference):
- positions are a tuple of N cells; holders are bitmasks; joint actions are 3^N (drone i's move = base-3 digit i,
  most significant first, so N = 2 matches t11.JOINT).
- delivery is multi-hop: drones connected by up D2D links form a component; the component shares data (muling)
  and delivers over the mesh if any member's base link is up (relay chains). For N = 2 this equals t11.py.
Centralised (MMDP): values are an upper bound on decentralised teams.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

MOVES = (-1, 0, 1)
DONE = "DONE"
# cell fields
N_, NB, HM, CUE, CM, CD, X = range(7)


def popbits(mask, n):
    return [i for i in range(n) if mask >> i & 1]


class T11N:
    def __init__(self, N=2, K=5, H=16, p=None, eps=0.1, rho_b=None, rho_d=None, pd=1.0, f=0.0, m=2, alpha=0.1,
                 delta_fa=4, phi_mob=0.0, mu=0.0, neg_delivery=False, elim=False, s=None, beta_s=0.8):
        self.N, self.K, self.H = N, K, H
        p = np.asarray(p, float)
        self.p = p / p.sum() * (1 - eps)
        self.eps, self.pd, self.f, self.m, self.alpha, self.delta_fa = eps, pd, f, m, alpha, delta_fa
        self.phi_mob, self.mu, self.neg_delivery, self.elim, self.beta_s = phi_mob, mu, neg_delivery, elim, beta_s
        self.rho_b = np.asarray(rho_b, float)
        self.rho_d = np.asarray(rho_d, float)
        self.sbd = s is not None
        self.s = None if s is None else np.asarray(s, float)
        self.r = (1 - pd) / (1 - f) if f < 1 else 0.0
        self.lr = pd / f if f > 0 else math.inf
        self.thr = 1 - alpha - 1e-12
        self.amax = int(math.floor(math.log(1 - alpha) / math.log(1 - mu) + 1e-9)) if mu > 0 else 0
        self.NA = 3 ** N
        self.acts = [tuple((a // 3 ** (N - 1 - i)) % 3 for i in range(N)) for a in range(self.NA)]
        self.pairs = list(itertools.combinations(range(N), 2))
        self.c0 = ((0,) * 7,) * K
        self.start = (1, (0,) * N, self.c0, 0)
        self._intern, self._comm_cache, self._trans_cache, self._ld = {}, {}, {}, {}
        self._memo = {}

    # ---------------- beliefs ----------------
    def cells_of(self, cells):
        I = self._intern
        t = tuple(I.setdefault(tuple(c), tuple(c)) for c in cells)
        return I.setdefault(t, t)

    def post(self, cells, base=False):
        w = np.empty(self.K)
        for j, c in enumerate(cells):
            if c[X]:
                w[j] = 0.0
                continue
            n = c[NB] if base else c[N_]
            cue = c[CD] if base else c[CUE]
            w[j] = self.p[j] * (self.r ** n) * (self.lr if cue else 1.0)
        return w / (w.sum() + self.eps)

    def stal(self, mob, age):
        return (1 - self.mu) ** age if mob else 1.0

    def fix_conf(self, mob, g):
        return self.stal(mob, g[0]) * (self.beta_s if g[1] == "sbd" else 1.0)

    # ---------------- links ----------------
    def link_dist(self, pos):
        """List of (prob, comp_of_drone tuple, deliver_mask, sbd_mask). Cached per position tuple."""
        if pos in self._ld:
            return self._ld[pos]
        N = self.N
        ps = [self.rho_b[x] for x in pos] + [self.rho_d[abs(pos[i] - pos[j])] for i, j in self.pairs]
        if self.sbd:
            ps += [self.s[x] for x in pos]
        res = {}
        for bits in itertools.product((0, 1), repeat=len(ps)):
            pr = 1.0
            for bit, q in zip(bits, ps):
                pr *= q if bit else (1 - q)
                if pr == 0.0:
                    break
            if pr == 0:
                continue
            comp = list(range(N))

            def find(i):
                while comp[i] != i:
                    i = comp[i]
                return i
            for k, (i, j) in enumerate(self.pairs):
                if bits[N + k]:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        comp[max(ri, rj)] = min(ri, rj)
            root = tuple(find(i) for i in range(N))
            cmask = [0] * N
            for i in range(N):
                cmask[root[i]] |= 1 << i
            compm = tuple(cmask[root[i]] for i in range(N))      # component mask of each drone
            deliv = 0
            for i in range(N):
                if bits[i]:
                    deliv |= compm[i]
            sb = 0
            if self.sbd:
                for i in range(N):
                    if bits[N + len(self.pairs) + i]:
                        sb |= 1 << i
            key = (compm, deliv, sb)
            res[key] = res.get(key, 0.0) + pr
        out = [(pr, *k) for k, pr in res.items()]
        self._ld[pos] = out
        return out

    # ---------------- comm phase ----------------
    def comm_apply(self, st, compm, deliv, sb):
        N = self.N

        def spread(mask):
            out = mask
            for i in range(N):
                if mask >> i & 1:
                    out |= compm[i]
            return out
        if st[0] == 1:
            _, pos, cells, bt = st
            new = []
            for c in cells:
                c = list(c)
                c[CM] = spread(c[CM])
                c[HM] = spread(c[HM])
                if c[CUE] and not c[CD] and (c[CM] & (deliv | sb)):
                    c[CD] = 1
                if c[HM] & deliv:
                    c[NB] = c[N_]
                    c[HM] = 0
                new.append(c)
            return (1, pos, self.cells_of(new), bt)
        _, pos, j, mob, ages, gBase, bt = st
        ages = list(ages)
        for i in range(N):
            grp = [ages[k] for k in range(N) if compm[i] >> k & 1 and ages[k] >= 0]
            ages[i] = min(grp) if grp else -1
        cands = [gBase] if gBase is not None else []
        for i in range(N):
            if ages[i] < 0:
                continue
            if deliv >> i & 1:
                cands.append((ages[i], "mesh"))
            elif sb >> i & 1:
                cands.append((ages[i], "sbd"))
        gBase = max(cands, key=lambda g: (self.fix_conf(mob, g), g[1] == "mesh")) if cands else None
        if gBase is not None and self.fix_conf(mob, gBase) < self.thr:
            gBase = None
        return (2, pos, j, mob, tuple(ages), gBase, bt)

    def dispatch(self, st):
        if st[0] == 1:
            _, pos, cells, bt = st
            if bt > 0:
                return None
            pb = self.post(cells, base=True)
            best, bj = -1.0, -1
            for j, c in enumerate(cells):
                if c[X]:
                    continue
                if (c[CD] or self.elim) and pb[j] > best:
                    best, bj = pb[j], j
            if bj < 0 or best < self.thr:
                return None
            pc = self.post(cells)[bj]
            new = list(cells)
            new[bj] = (cells[bj][N_], cells[bj][N_], 0, 0, 0, 0, 1)
            return pc, (1, pos, self.cells_of(new), self.delta_fa), ("cell", bj)
        _, pos, j, mob, ages, gBase, bt = st
        if bt > 0 or gBase is None:
            return None
        return self.stal(mob, gBase[0]), (2, pos, j, mob, (-1,) * self.N, None, self.delta_fa), ("fix", gBase[0])

    def needs_links(self, st):
        if st[0] == 1:
            return any(c[CM] or c[HM] for c in st[2])
        return any(g >= 0 for g in st[4])

    def comm(self, st):
        if st in self._comm_cache:
            return self._comm_cache[st]
        out = {}
        ld = self.link_dist(st[1]) if self.needs_links(st) else [(1.0, tuple(1 << i for i in range(self.N)), 0, 0)]
        for pr, compm, deliv, sb in ld:
            s2 = self.comm_apply(st, compm, deliv, sb)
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
        return tuple(min(max(x + MOVES[d], 0), self.K) for x, d in zip(st[1], self.acts[act]))

    def looked(self, cells, pos):
        """dict cell -> drone mask for drones looking at a non-cleared cell."""
        L = {}
        for i, x in enumerate(pos):
            if x >= 1 and not cells[x - 1][X]:
                L[x] = L.get(x, 0) | (1 << i)
        return L

    def cell_outs(self, cells, L, here):
        c = cells[L - 1]
        if c[CUE]:
            return [(1.0, "pos" if here else "cneg")]
        if here:
            o = [(self.pd, "pos" if self.f == 0 else "cue"), (1 - self.pd, "neg")]
        else:
            o = [(self.f, "cue"), (1 - self.f, "neg")]
        return [x for x in o if x[0] > 0]

    def look_dist(self, cells, L):
        """List of (prob, outcomes dict cell -> outcome)."""
        if not L:
            return [(1.0, {})]
        post = self.post(cells)
        cs = sorted(L)
        hyps = [(post[c - 1], c) for c in cs]
        hyps.append((max(1.0 - sum(h[0] for h in hyps), 0.0), None))
        res = {}
        for ph, loc in hyps:
            if ph <= 0:
                continue
            for combo in itertools.product(*[self.cell_outs(cells, c, loc == c) for c in cs]):
                pr = ph
                for q, _ in combo:
                    pr *= q
                key = tuple(o for _, o in combo)
                res[key] = res.get(key, 0.0) + pr
        return [(pr, dict(zip(cs, k))) for k, pr in res.items()]

    def apply_look(self, st, pos, L, outs, mob):
        bt = max(st[3] - 1, 0)
        posc = [c for c, o in outs.items() if o == "pos"]
        if posc:
            j = posc[0]
            ages = tuple(0 if L[j] >> i & 1 else -1 for i in range(self.N))
            return (2, pos, j, mob, ages, None, bt)
        cells = [list(c) for c in st[2]]
        for cc, o in outs.items():
            c = cells[cc - 1]
            M = L[cc]
            if o == "neg":
                c[N_] = min(c[N_] + 1, self.m)
                if self.neg_delivery:
                    if c[NB] < c[N_]:
                        c[HM] |= M
                else:
                    c[NB] = c[N_]
            elif o == "cue":
                c[CUE] = 1
                c[CM] |= M
            elif o == "cneg":
                cells[cc - 1] = [c[N_], c[N_], 0, 0, 0, 0, 1]
        return (1, pos, self.cells_of(cells), bt)

    def step2(self, st, pos, track):
        _, _, j, mob, ages, gBase, bt = st
        bt = max(bt - 1, 0)
        new = []
        for i, g in enumerate(ages):
            if g >= 0:
                g = 0 if not mob else (g + 1 if g + 1 <= self.amax else -1)
            if pos[i] == j and track >> i & 1:
                g = 0
            new.append(g)
        if gBase is not None and mob:
            gBase = (gBase[0] + 1, gBase[1])
            if self.fix_conf(mob, gBase) < self.thr:
                gBase = None
        return (2, pos, j, mob, tuple(new), gBase, bt)

    def pre_dist(self, st, act):
        pos = self.moved(st, act)
        out = {}
        if st[0] == 1:
            L = self.looked(st[2], pos)
            for pr, outs in self.look_dist(st[2], L):
                if "pos" in outs.values():
                    for mob, pm in ((1, self.phi_mob), (0, 1 - self.phi_mob)):
                        if pm > 0:
                            s2 = self.apply_look(st, pos, L, outs, mob)
                            out[s2] = out.get(s2, 0.0) + pr * pm
                else:
                    s2 = self.apply_look(st, pos, L, outs, 0)
                    out[s2] = out.get(s2, 0.0) + pr
        else:
            j = st[2]
            at = [i for i, x in enumerate(pos) if x == j]
            for bits in itertools.product((0, 1), repeat=len(at)):
                pr = 1.0
                tr = 0
                for i, b in zip(at, bits):
                    pr *= self.pd if b else 1 - self.pd
                    tr |= b << i
                if pr > 0:
                    s2 = self.step2(st, pos, tr)
                    out[s2] = out.get(s2, 0.0) + pr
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

    # ---------------- enumeration + DP ----------------
    def build(self, keep_index=True):
        layers = [{self.start: 0}]
        T = []
        NA = self.NA
        for t in range(self.H):
            cur, nxt = layers[-1], {}
            src, dst, prob = [], [], []
            for si, st in enumerate(cur):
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
        self._trans_cache.clear()
        self._comm_cache.clear()
        return self

    def q_layer(self, t, Vn):
        src, dst, prob = self.T[t]
        n = len(self.layers[t])
        vals = np.where(dst >= 0, Vn[np.maximum(dst, 0)], 0.0) if len(Vn) else np.zeros_like(prob)
        return np.bincount(src, weights=prob * vals, minlength=n * self.NA).reshape(n, self.NA) + 1.0

    def solve(self, mask=None, return_q=False):
        V = [None] * (self.H + 1)
        A = [None] * self.H
        Qs = [None] * self.H if return_q else None
        V[self.H] = np.zeros(len(self.layers[self.H]))
        for t in range(self.H - 1, -1, -1):
            Q = self.q_layer(t, V[t + 1])
            if mask is not None:
                Q = np.where(mask(t), Q, np.inf)
            A[t] = Q.argmin(1)
            V[t] = Q[np.arange(len(Q)), A[t]]
            if return_q:
                Qs[t] = Q
        return (V, A, Qs) if return_q else (V, A)

    def value(self, V):
        return float(V[0][0])

    def occupancy(self, A):
        occ = [np.zeros(len(L)) for L in self.layers]
        occ[0][0] = 1.0
        for t in range(self.H):
            src, dst, prob = self.T[t]
            s_idx, a_idx = src // self.NA, src % self.NA
            sel = (a_idx == A[t][s_idx]) & (dst >= 0)
            np.add.at(occ[t + 1], dst[sel], occ[t][s_idx[sel]] * prob[sel])
        return occ

    def lazy_q(self, t, st, allowed=None):
        key = (t, st, allowed)
        if key in self._memo:
            return self._memo[key]
        q = np.full(self.NA, np.inf)
        if t >= self.H:
            q[:] = 0.0
        else:
            for a in range(self.NA):
                if allowed is not None and not allowed(st, a):
                    continue
                v = 1.0
                for s2, pr in self.trans(st, a):
                    if s2 != DONE:
                        v += pr * self.lazy_q(t + 1, s2, allowed).min()
                q[a] = v
        self._memo[key] = q
        return q


def detection_mode(st):
    return st[0] == 2 or any(c[CUE] for c in st[2])


def project_perfect(st):
    _, pos, cells, bt = st
    return (1, pos, tuple((c[N_], c[N_], 0, 0, 0, 0, c[X]) for c in cells), bt)
