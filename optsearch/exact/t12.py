"""T12: exact centralised model on a GRAPH with persistent (Gilbert-Elliott) drone shadowing, N drones (MVE-B3.4).

Decisive toy requested by the null audit: two valleys separated by a ridge, N = 3, persistent links, long round
trip. Mechanisms: M0 (static target) and M1 (mobile subject, fix staleness at r_a), pd = 1, no false alarms.
- Each drone has a shadow state (good/bad). P(good') = theta*good + (1-theta)*g(node'). A link is up w.p. its
  geometric probability if both endpoints are good, else bad_factor x that (the base is always good).
- Shadow states are observed only after detection (when the team holds undelivered evidence); before detection
  they are marginalised at the stationary g of the current node (approximation of the unobserved chain).
- Delivery: D2D-connected components share data and deliver if any member's base link is up (multi-hop).
- D0018 accounting (real clock, false dispatch blocks delta_fa and invalidates fixes), value = RMST_H.
Centralised (MMDP) => upper bound on decentralised teams.
"""
from __future__ import annotations

import itertools
import math
from collections import deque

import numpy as np

DONE = "DONE"


class Graph:
    def __init__(self, names, edges, base, search):
        self.names = names
        self.n = len(names)
        self.idx = {nm: i for i, nm in enumerate(names)}
        self.nb = [[] for _ in names]
        for a, b in edges:
            ia, ib = self.idx[a], self.idx[b]
            self.nb[ia].append(ib)
            self.nb[ib].append(ia)
        self.opts = [[i] + sorted(self.nb[i]) for i in range(self.n)]   # option 0 = stay
        self.base = self.idx[base]
        self.search = [self.idx[s] for s in search]                     # search nodes, cell order
        self.cell_of = {node: c for c, node in enumerate(self.search)}
        D = np.full((self.n, self.n), 99, int)
        for s in range(self.n):
            D[s, s] = 0
            q = deque([s])
            while q:
                u = q.popleft()
                for v in self.nb[u]:
                    if D[s, v] > D[s, u] + 1:
                        D[s, v] = D[s, u] + 1
                        q.append(v)
        self.D = D
        # option index of the first step from x toward r (shortest path; ties -> lowest node id)
        self.hop = np.zeros((self.n, self.n), int)
        for x in range(self.n):
            for r in range(self.n):
                if x == r:
                    continue
                best = min((D[v, r], v) for v in self.nb[x])[1]
                self.hop[x, r] = self.opts[x].index(best)


def two_valley():
    names = ["B", "R", "a1", "a2", "a3", "c1", "c2", "c3"]
    edges = [("B", "a1"), ("a1", "a2"), ("a2", "a3"), ("B", "c1"), ("c1", "c2"), ("c2", "c3"), ("B", "R"),
             ("R", "a2"), ("R", "c2")]
    return Graph(names, edges, "B", ["a1", "a2", "a3", "c1", "c2", "c3"])


class T12:
    def __init__(self, G: Graph, N=3, H=16, p=None, eps=0.1, rho_b=None, rho_d=None, g=None, theta=0.0,
                 bad_factor=0.2, alpha=0.1, delta_fa=4, phi_mob=0.0, mu=0.0, pd=1.0):
        assert pd == 1.0
        self.G, self.N, self.H = G, N, H
        p = np.asarray(p, float)
        self.p = p / p.sum() * (1 - eps)
        self.eps, self.alpha, self.delta_fa, self.phi_mob, self.mu = eps, alpha, delta_fa, phi_mob, mu
        self.rho_b = np.asarray(rho_b, float)          # per node
        self.rho_d = np.asarray(rho_d, float)          # node x node
        self.g = np.asarray(g, float)                  # stationary P(good) per node
        self.theta, self.bad = theta, bad_factor
        self.thr = 1 - alpha - 1e-12
        self.amax = int(math.floor(math.log(1 - alpha) / math.log(1 - mu) + 1e-9)) if mu > 0 else 0
        self.K = len(G.search)
        self.NO = max(len(o) for o in G.opts)
        self.NA = self.NO ** N
        self.acts = [tuple((a // self.NO ** (N - 1 - i)) % self.NO for i in range(N)) for a in range(self.NA)]
        self.pairs = list(itertools.combinations(range(N), 2))
        b = G.base
        self.start = (1, (b,) * N, 0)
        self._ld, self._comm_cache, self._trans_cache, self._memo = {}, {}, {}, {}

    # ---------------- helpers ----------------
    def post(self, cleared):
        w = np.array([0.0 if cleared >> c & 1 else self.p[c] for c in range(self.K)])
        return w / (w.sum() + self.eps)

    def stal(self, mob, age):
        return (1 - self.mu) ** age if mob else 1.0

    def moved(self, pos, act):
        return tuple(self.G.opts[x][d] if d < len(self.G.opts[x]) else x for x, d in zip(pos, self.acts[act]))

    def link_probs(self, pos, shadow):
        """base-link and D2D up probabilities given shadow bits (None = marginal over stationary shadow)."""
        N, b = self.N, self.bad
        if shadow is None:
            gb = [self.g[x] for x in pos]
            pb = [self.rho_b[x] * (gb[i] + (1 - gb[i]) * b) for i, x in enumerate(pos)]
            # D2D: both good w.p. gi*gj (shadow independent across drones)
            pdd = [self.rho_d[pos[i], pos[j]] * (gb[i] * gb[j] + (1 - gb[i] * gb[j]) * b) for i, j in self.pairs]
        else:
            good = [shadow >> i & 1 for i in range(N)]
            pb = [self.rho_b[x] * (1 if good[i] else b) for i, x in enumerate(pos)]
            pdd = [self.rho_d[pos[i], pos[j]] * (1 if good[i] and good[j] else b) for i, j in self.pairs]
        return pb + pdd

    def link_dist(self, pos, shadow):
        key = (pos, shadow)
        if key in self._ld:
            return self._ld[key]
        N = self.N
        ps = self.link_probs(pos, shadow)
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
            root = [find(i) for i in range(N)]
            cm = [0] * N
            for i in range(N):
                cm[root[i]] |= 1 << i
            compm = tuple(cm[root[i]] for i in range(N))
            deliv = 0
            for i in range(N):
                if bits[i]:
                    deliv |= compm[i]
            k2 = (compm, deliv)
            res[k2] = res.get(k2, 0.0) + pr
        out = [(pr, *k) for k, pr in res.items()]
        self._ld[key] = out
        return out

    def shadow_dist(self, pos, prev):
        """distribution of next shadow bits given previous bits (None = stationary draw)."""
        N = self.N
        pg = []
        for i, x in enumerate(pos):
            gx = self.g[x]
            pg.append(gx if prev is None else self.theta * (prev >> i & 1) + (1 - self.theta) * gx)
        out = []
        for bits in itertools.product((0, 1), repeat=N):
            pr = 1.0
            for bt_, q in zip(bits, pg):
                pr *= q if bt_ else 1 - q
            if pr > 0:
                out.append((pr, sum(b << i for i, b in enumerate(bits))))
        return out

    # ---------------- comm phase (phase 2 only) ----------------
    def comm(self, st):
        if st in self._comm_cache:
            return self._comm_cache[st]
        _, pos, j, mob, ages, gBase, bt, sh = st
        out = {}
        hold = any(a >= 0 for a in ages)
        ld = self.link_dist(pos, sh) if hold else [(1.0, tuple(1 << i for i in range(self.N)), 0)]
        for pr, compm, deliv in ld:
            ag = list(ages)
            for i in range(self.N):
                grp = [ages[k] for k in range(self.N) if compm[i] >> k & 1 and ages[k] >= 0]
                ag[i] = min(grp) if grp else -1
            cands = [gBase] if gBase is not None else []
            cands += [ag[i] for i in range(self.N) if ag[i] >= 0 and deliv >> i & 1]
            gb = min(cands) if cands else None
            if gb is not None and self.stal(mob, gb) < self.thr:
                gb = None
            s2 = (2, pos, j, mob, tuple(ag), gb, bt, sh)
            if bt > 0 or gb is None:
                out[s2] = out.get(s2, 0.0) + pr
                continue
            pc = self.stal(mob, gb)
            if pc > 0:
                out[DONE] = out.get(DONE, 0.0) + pr * pc
            if pc < 1:
                sf = (2, pos, j, mob, (-1,) * self.N, None, self.delta_fa, sh)
                out[sf] = out.get(sf, 0.0) + pr * (1 - pc)
        res = list(out.items())
        self._comm_cache[st] = res
        return res

    # ---------------- transitions ----------------
    def trans(self, st, act):
        key = (st, act)
        if key in self._trans_cache:
            return self._trans_cache[key]
        pos = self.moved(st[1], act)
        out = {}
        if st[0] == 1:
            cleared = st[2]
            looked = {}
            for i, x in enumerate(pos):
                c = self.G.cell_of.get(x)
                if c is not None and not cleared >> c & 1:
                    looked[c] = looked.get(c, 0) | (1 << i)
            post = self.post(cleared)
            rest = 1.0
            for c, M in looked.items():
                pc = post[c]
                rest -= pc
                if pc <= 0:
                    continue
                ages = tuple(0 if M >> i & 1 else -1 for i in range(self.N))
                for mob, pm in ((1, self.phi_mob), (0, 1 - self.phi_mob)):
                    if pm <= 0:
                        continue
                    for ps, sh in self.shadow_dist(pos, None):
                        s2 = (2, pos, self.G.search[c], mob, ages, None, 0, sh)
                        for s3, p3 in self.comm(s2):
                            out[s3] = out.get(s3, 0.0) + pc * pm * ps * p3
            if rest > 1e-15:
                nc = cleared
                for c in looked:
                    nc |= 1 << c
                s2 = (1, pos, nc)
                out[s2] = out.get(s2, 0.0) + rest
        else:
            _, _, j, mob, ages, gBase, bt, sh = st
            bt2 = max(bt - 1, 0)
            ag = []
            for i, a in enumerate(ages):
                if a >= 0:
                    a = 0 if not mob else (a + 1 if a + 1 <= self.amax else -1)
                if pos[i] == j:
                    a = 0                       # pd = 1 tracking
                ag.append(a)
            gb = gBase
            if gb is not None and mob:
                gb = gb + 1
                if self.stal(mob, gb) < self.thr:
                    gb = None
            for ps, sh2 in self.shadow_dist(pos, sh):
                s2 = (2, pos, j, mob, tuple(ag), gb, bt2, sh2)
                for s3, p3 in self.comm(s2):
                    out[s3] = out.get(s3, 0.0) + ps * p3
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
                seen = {}
                for a in range(NA):
                    pos = self.moved(st[1], a)
                    if pos in seen:                     # duplicate action (padded option) -> same transitions
                        res = seen[pos]
                    else:
                        res = seen[pos] = self.trans(st, a)
                    for s2, pr in res:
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
            self._trans_cache.clear()
        self.layers = [list(L.keys()) for L in layers]
        self.index = layers if keep_index else None
        self.T = T
        self._comm_cache.clear()
        return self

    def q_layer(self, t, Vn):
        src, dst, prob = self.T[t]
        n = len(self.layers[t])
        vals = np.where(dst >= 0, Vn[np.maximum(dst, 0)], 0.0) if len(Vn) else np.zeros_like(prob)
        return np.bincount(src, weights=prob * vals, minlength=n * self.NA).reshape(n, self.NA) + 1.0

    def solve(self, mask=None):
        V = [None] * (self.H + 1)
        A = [None] * self.H
        V[self.H] = np.zeros(len(self.layers[self.H]))
        for t in range(self.H - 1, -1, -1):
            Q = self.q_layer(t, V[t + 1])
            if mask is not None:
                Q = np.where(mask(t), Q, np.inf)
            A[t] = Q.argmin(1)
            V[t] = Q[np.arange(len(Q)), A[t]]
        return V, A

    def value(self, V):
        return float(V[0][0])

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


# ======================= comparators =======================
def clone(m: T12, **kw):
    d = dict(G=m.G, N=m.N, H=m.H, p=m.p.copy(), eps=m.eps, rho_b=m.rho_b.copy(), rho_d=m.rho_d.copy(), g=m.g.copy(),
             theta=m.theta, bad_factor=m.bad, alpha=m.alpha, delta_fa=m.delta_fa, phi_mob=m.phi_mob, mu=m.mu)
    d.update(kw)
    return T12(**d)


def perfect(m, **kw):
    n = m.G.n
    return clone(m, rho_b=np.ones(n), rho_d=np.ones((n, n)), g=np.ones(n), **kw)


def feats(m):
    if getattr(m, "_F", None) is None:
        m._F = []
        for t, L in enumerate(m.layers[:-1]):
            pos = np.array([st[1] for st in L]).reshape(len(L), m.N)
            det = np.array([st[0] == 2 for st in L], bool)
            m._F.append(dict(pos=pos, det=det))
        m._dig = np.array(m.acts)
        m._rules = {}
    return m._F


def pin_rows(m, pos, pins):
    D = m._dig
    M = np.ones((len(pos), m.NA), bool)
    for i, r in pins.items():
        want = m.G.hop[pos[:, i], r]
        ok = D[None, :, i] == want[:, None]
        # padded options at nodes with fewer neighbours behave as 'stay': allow them when staying is wanted
        nopt = np.array([len(m.G.opts[x]) for x in pos[:, i]])
        ok |= (want[:, None] == 0) & (D[None, :, i] >= nopt[:, None])
        M &= ok
    return M


def mask_pins(m, pins):
    feats(m)
    return lambda t: pin_rows(m, m._F[t]["pos"], pins)


def pin_sets(m):
    nodes = range(m.G.n)
    out = [{m.N - 1: r} for r in nodes]
    if m.N >= 3:
        out += [{m.N - 2: r1, m.N - 1: r2} for r1 in nodes for r2 in nodes if r1 <= r2]
    return out


def deliver_table(m):
    tab = {}
    for pos in itertools.product(range(m.G.n), repeat=m.N):
        pdv = np.zeros(m.N)
        for pr, compm, deliv in m.link_dist(pos, None):
            for i in range(m.N):
                if deliv >> i & 1:
                    pdv[i] += pr
        tab[pos] = pdv
    return tab


def mask_always_connected(m, theta, tab):
    feats(m)

    def f(t):
        out = np.zeros((len(m.layers[t]), m.NA), bool)
        for i, st in enumerate(m.layers[t]):
            row = np.array([tab[m.moved(st[1], a)].min() >= theta for a in range(m.NA)])
            out[i] = row if row.any() else True
        return out
    return f


def best_relay(m, x):
    qs = [1 - (1 - m.rho_b[x]) * (1 - m.rho_d[x, r] * m.rho_b[r]) for r in range(m.G.n)]
    r = int(np.argmax(qs))
    return r, qs[r]


class BuiltPlan:
    def __init__(self, pm, pins):
        self.pm, self.pins, self.cache = pm, pins, {}
        feats(pm)
        V = np.zeros(len(pm.layers[pm.H]))
        self.allowed = [None] * pm.H
        for t in range(pm.H - 1, -1, -1):
            Q = pm.q_layer(t, V)
            if pins:
                Q = np.where(pin_rows(pm, pm._F[t]["pos"], pins), Q, np.inf)
            mn = Q.min(1)
            self.allowed[t] = Q <= mn[:, None] + 1e-9
            V = mn

    def _ok(self, st, a):
        for i, r in self.pins.items():
            x = st[1][i]
            d = self.pm.acts[a][i]
            want = self.pm.G.hop[x, r]
            if not (d == want or (want == 0 and d >= len(self.pm.G.opts[x]))):
                return False
        return True

    def allowed_key(self, key):
        if key not in self.cache:
            t, st = key
            i = self.pm.index[t].get(st)
            if i is not None:
                self.cache[key] = self.allowed[t][i]
            else:
                q = self.pm.lazy_q(t, st, self._ok if self.pins else None)
                self.cache[key] = q <= q.min() + 1e-9
        return self.cache[key]


def rule_action(m, st, kind, theta_p):
    G = m.G
    pos = list(st[1])
    N = m.N
    mv = [0] * N
    near = lambda c, excl=(): min((i for i in range(N) if i not in excl), key=lambda i: (G.D[pos[i], c], i))
    j = st[2]
    hs = [i for i, a in enumerate(st[4]) if a >= 0]
    if kind == "str":
        if not hs:
            w = near(j)
            mv[w] = G.hop[pos[w], j]
        for i in hs:
            mv[i] = G.hop[pos[i], G.base]
    else:
        if not hs:
            w = near(j)
            mv[w] = G.hop[pos[w], j]
            r, _ = best_relay(m, j)
            o = near(r, (w,))
            mv[o] = G.hop[pos[o], r]
        else:
            h = hs[0]
            r, q = best_relay(m, pos[h])
            if q >= theta_p:
                o = near(r, (h,))
                mv[o] = G.hop[pos[o], r]
            else:
                mv[h] = G.hop[pos[h], G.base]
    a = 0
    for d in mv:
        a = a * m.NO + int(d)
    return a


def mask_plan(m, plan, post="opt", theta_p=0.0):
    F = feats(m)

    def f(t):
        L = m.layers[t]
        out = np.zeros((len(L), m.NA), bool)
        det = F[t]["det"]
        for i, st in enumerate(L):
            if det[i]:
                if post == "opt":
                    out[i] = True
                else:
                    out[i, rule_action(m, st, post, theta_p)] = True
            else:
                out[i] = plan.allowed_key((t, st))
        return out
    return f


def evaluate_all(m: T12, gammas=(0.0, 0.5, 1.0, 2.0), relay_gammas=(0.0, 1.0)):
    V, A = m.solve()
    res = {"optimal": m.value(V)}
    o = perfect(m).build()
    res["oracle"] = o.value(o.solve()[0])
    del o
    vals = {str(ps): m.value(m.solve(mask_pins(m, ps))[0]) for ps in pin_sets(m)}
    k = min(vals, key=vals.get)
    res["fixed_split"], res["fixed_split_arg"] = vals[k], k
    tab = deliver_table(m)
    vals = {th: m.value(m.solve(mask_always_connected(m, th, tab))[0]) for th in (0.5, 0.7, 0.9)}
    k = min(vals, key=vals.get)
    res["always_connected"], res["always_connected_theta"] = vals[k], k
    dec, rel = {}, {}
    sn = m.G.search
    for gm in gammas:
        for qk in ("direct", "relay"):
            if gm == 0 and qk == "relay":
                continue
            qb = np.array([m.rho_b[x] if qk == "direct" else best_relay(m, x)[1] for x in sn])
            pm = perfect(m, p=m.p * np.maximum(qb, 1e-6) ** gm).build()
            pl = BuiltPlan(pm, {})
            dec[(gm, qk)] = m.value(m.solve(mask_plan(m, pl, "opt"))[0])
            if gm == 0:
                res["search_then_return"] = m.value(m.solve(mask_plan(m, pl, "str"))[0])
                res["proid"] = min(m.value(m.solve(mask_plan(m, pl, "proid", tp))[0]) for tp in (0.0, 0.3, 0.6))
            if gm in relay_gammas:
                for ps in pin_sets(m):
                    rel[(gm, qk, str(ps))] = m.value(m.solve(mask_plan(m, BuiltPlan(pm, ps), "opt"))[0])
            del pm
    k = min(dec, key=dec.get)
    res["decoupled"], res["decoupled_arg"] = dec[k], list(k)
    k = min(rel, key=rel.get)
    res["decoupled_relay"], res["decoupled_relay_arg"] = rel[k], list(k)
    comps = ["fixed_split", "always_connected", "decoupled", "decoupled_relay", "search_then_return", "proid"]
    bc = min(comps, key=lambda c: res[c])
    opt = res["optimal"]
    gap = lambda v: 100 * (v - opt) / v if v > 0 else 0.0
    fam = min(res["decoupled"], res["decoupled_relay"])
    res.update(best_comparator=bc, gap_pct=gap(res[bc]), gap_steps=res[bc] - opt, gap_vs_decfamily_pct=gap(fam),
               gap_vs_decfamily_steps=fam - opt, gap_vs_decoupled_pct=gap(res["decoupled"]),
               gap_vs_naive_pct=gap(min(res["always_connected"], res["search_then_return"], res["proid"])),
               opt_vs_oracle_pct=100 * (opt - res["oracle"]) / opt, n_states=int(sum(len(L) for L in m.layers)))
    return res


# ======================= frozen toy configs (freeze/MVE-B3.md B3.4) =======================
def toy(prior="deep", deep=0.0, theta=0.8, mech="M0", N=3, H=16):
    G = two_valley()
    n, ix = G.n, G.idx
    rb = np.zeros(n)
    rb[ix["B"]] = 1.0
    rb[ix["R"]] = 0.95
    for v in "ac":
        rb[ix[v + "1"]], rb[ix[v + "2"]], rb[ix[v + "3"]] = 0.9, 0.3, deep
    rd = np.full((n, n), 0.05)
    np.fill_diagonal(rd, 1.0)
    rd[ix["B"], :] = rd[:, ix["B"]] = 0.0          # base links are rho_b; D2D to a drone parked at base:
    for v in "ac":
        for i in range(1, 4):
            for k in range(1, 4):
                d = abs(i - k)
                if d:
                    rd[ix[f"{v}{i}"], ix[f"{v}{k}"]] = 0.9 if d == 1 else 0.5
        for i, q in ((1, 0.8), (2, 0.9), (3, 0.7)):
            rd[ix["R"], ix[f"{v}{i}"]] = rd[ix[f"{v}{i}"], ix["R"]] = q
    rd[ix["B"], ix["B"]] = 1.0
    for x in range(n):                              # a drone at the base relays like the base itself
        rd[ix["B"], x] = rd[x, ix["B"]] = rb[x]
    g = np.full(n, 0.8)
    g[ix["a3"]] = g[ix["c3"]] = 0.5
    g[ix["B"]] = 1.0
    pri = {"deep": [1, 2, 4, 1, 2, 4], "mouth": [4, 2, 1, 4, 2, 1], "flat": [1] * 6, "onevalley": [7 / 3] * 3 + [1] * 3}[prior]
    kw = dict(phi_mob=0.0, mu=0.0) if mech == "M0" else dict(phi_mob={"M1a": 0.3, "M1b": 1.0}[mech], mu=0.3)
    return T12(G, N=N, H=H, p=np.array(pri, float), eps=0.1, rho_b=rb, rho_d=rd, g=g, theta=theta, **kw)
