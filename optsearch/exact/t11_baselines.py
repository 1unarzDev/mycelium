"""Comparators for T11 (MVE-B2 freeze): decoupled planner (R4/H10), fixed role split, naive rules, perfect-comm oracle.

Every comparator is an action mask on the same exact model, so its value is exact policy evaluation (single allowed
action) or a restricted optimum (several allowed actions = generous tie-breaking / optimal remainder).
"""
from __future__ import annotations

import numpy as np

from optsearch.exact.t11 import (T11, JOINT, NA, MOVES, CUE, CA, CB, HA, HB, N, NB, X,
                                 detection_mode, project_perfect, pdel_mesh, best_relay)

JA = np.array([j[0] for j in JOINT])
JB = np.array([j[1] for j in JOINT])


def act_index(ia, ib):
    return ia * 3 + ib


def tw(x, y):
    return int(np.sign(y - x)) + 1


def clone(m: T11, **kw):
    d = dict(K=m.K, H=m.H, p=m.p.copy(), eps=m.eps, rho_b=m.rho_b.copy(), rho_d=m.rho_d.copy(), pd=m.pd, f=m.f,
             m=m.m, alpha=m.alpha, delta_fa=m.delta_fa, phi_mob=m.phi_mob, mu=m.mu, neg_delivery=m.neg_delivery,
             elim=m.elim, s=None if m.s is None else m.s.copy(), beta_s=m.beta_s, share=m.share,
             cap_mode=m.cap_mode)
    d.update(kw)
    return T11(**d)


def oracle(m: T11):
    o = clone(m, rho_b=np.ones(m.K + 1), rho_d=np.ones(m.K + 1), s=None, neg_delivery=False).build()
    V, _ = o.solve()
    return o.value(V)


# ---------------- position masks (vectorised) ----------------
def _pos(m, t):
    F = features(m)
    return F[t]["pa"], F[t]["pb"]


def _next(m, pa, pb):
    mv = np.array(MOVES)
    na = np.clip(pa[:, None] + mv[JA][None, :], 0, m.K)
    nb = np.clip(pb[:, None] + mv[JB][None, :], 0, m.K)
    return na, nb


def mask_dedicated_relay(m, r):
    def f(t):
        pa, pb = _pos(m, t)
        want = np.sign(r - pb) + 1
        return JB[None, :] == want[:, None]
    return f


def mask_always_connected(m, theta):
    ok = np.array([[min(pdel_mesh(m, x, y), pdel_mesh(m, y, x)) >= theta for y in range(m.K + 1)]
                   for x in range(m.K + 1)])

    def f(t):
        pa, pb = _pos(m, t)
        na, nb = _next(m, pa, pb)
        M = ok[na, nb]
        M[~M.any(1)] = True
        return M
    return f


# ---------------- rule post-detection actions ----------------
def holders2(st):
    return [w for w, g in ((0, st[5]), (1, st[6])) if g >= 0]


def rule_action(m: T11, st, kind, theta_p=0.0, post_cache=None):
    """Single joint action for a detection-mode state. kind in {'str', 'proid'}."""
    a, b = st[1], st[2]
    pos = (a, b)
    if st[0] == 1:
        cells = st[3]
        post = m.post(cells)
        cues = [j for j, c in enumerate(cells) if c[CUE]]
        c = max(cues, key=lambda j: post[j]) + 1
        w = 0 if abs(a - c) <= abs(b - c) else 1
        mv = [1, 1]
        mv[w] = tw(pos[w], c)
        if kind == "proid":
            r, _ = best_relay(m, c)
            mv[1 - w] = tw(pos[1 - w], r)
        return act_index(*mv)
    j = st[3]
    hs = holders2(st)
    mv = [1, 1]
    if kind == "str":
        if not hs:
            w = 0 if abs(a - j) <= abs(b - j) else 1
            mv[w] = tw(pos[w], j)
        else:
            for w in hs:
                mv[w] = tw(pos[w], 0)
        return act_index(*mv)
    # proid
    if not hs:
        w = 0 if abs(a - j) <= abs(b - j) else 1
        mv[w] = tw(pos[w], j)
        r, _ = best_relay(m, j)
        mv[1 - w] = tw(pos[1 - w], r)
        return act_index(*mv)
    h = hs[0]
    r, q = best_relay(m, pos[h])
    if q >= theta_p or len(hs) == 2 and False:
        mv[h] = 1                      # hold / track
        mv[1 - h] = tw(pos[1 - h], r)
    else:
        mv[h] = tw(pos[h], 0)
    return act_index(*mv)


# ---------------- decoupled planner ----------------
def qbar(m: T11, kind):
    if kind == "direct":
        return m.rho_b[1:].copy()
    return np.array([best_relay(m, x)[1] for x in range(1, m.K + 1)])


class Plan:
    """Perfect-comm optimal search plan on a delivery-discounted prior p * qbar^gamma."""

    def __init__(self, m: T11, gamma, qkind):
        pt = m.p * np.maximum(qbar(m, qkind), 1e-6) ** gamma
        self.pm = clone(m, p=pt, rho_b=np.ones(m.K + 1), rho_d=np.ones(m.K + 1), s=None, neg_delivery=False)
        self.cache = {}

    def allowed_key(self, key):
        if key not in self.cache:
            q = self.pm.lazy_q(*key)
            self.cache[key] = q <= q.min() + 1e-9
        return self.cache[key]


def features(m: T11):
    """Per layer: positions, detection flags, perfect-comm projection ids (cached on the model)."""
    if getattr(m, "_feats", None) is None:
        F = []
        for t, L in enumerate(m.layers[:-1]):
            pa = np.array([st[1] for st in L])
            pb = np.array([st[2] for st in L])
            det = np.array([detection_mode(st) for st in L], bool)
            keys, pid = {}, np.full(len(L), -1)
            for i, st in enumerate(L):
                if not det[i]:
                    k = project_perfect(st)
                    pid[i] = keys.setdefault(k, len(keys))
            F.append(dict(pa=pa, pb=pb, det=det, pid=pid, keys=list(keys)))
        m._feats = F
        m._rules = {}
    return m._feats


def rule_actions(m, t, kind, theta_p):
    k = (t, kind, theta_p)
    if k not in m._rules:
        F = m._feats[t]
        L = m.layers[t]
        idx = np.nonzero(F["det"])[0]
        m._rules[k] = (idx, np.array([rule_action(m, L[i], kind, theta_p) for i in idx], int))
    return m._rules[k]


def mask_decoupled(m: T11, plan: Plan, post="opt", theta_p=0.0, theta_u=np.inf):
    F = features(m)

    def f(t):
        Ft = F[t]
        tk = (t, "tab")
        if tk not in plan.cache:
            tab = np.array([plan.allowed_key((t, k)) for k in Ft["keys"]]).reshape(-1, NA)
            plan.cache[tk] = tab
        tab = plan.cache[tk]
        n = len(m.layers[t])
        out = np.zeros((n, NA), bool)
        nd = ~Ft["det"]
        if nd.any():
            out[nd] = tab[Ft["pid"][nd]]
        if post == "opt":
            out[Ft["det"]] = True
        else:
            idx, ra = rule_actions(m, t, post, theta_p)
            out[idx, ra] = True
        if np.isfinite(theta_u):
            L = m.layers[t]
            for i in np.nonzero(nd)[0]:
                st = L[i]
                cells = st[3]
                u = sum(m.p[j] for j, c in enumerate(cells) if c[N] > c[NB])
                if u >= theta_u:
                    al = out[i].copy()
                    hold = [any(c[HA] for c in cells), any(c[HB] for c in cells)]
                    forced = np.ones(NA, bool)
                    for w, h in enumerate(hold):
                        if h:
                            forced &= (JA if w == 0 else JB) == tw(st[1 + w], 0)
                    out[i] = al & forced if (al & forced).any() else forced
        return out
    return f


# ---------------- evaluate everything ----------------
GAMMAS = (0.0, 0.5, 1.0, 2.0)
QKINDS = ("direct", "relay")
THETAS_AC = (0.5, 0.7, 0.9)
THETAS_P = (0.0, 0.3, 0.6)
THETAS_U = (0.3, 0.6)


def evaluate_all(m: T11, with_oracle=True):
    """m must be built. Returns dict of values (RMST_H in steps) and the tuned argmins."""
    V, A = m.solve()
    res = {"optimal": m.value(V)}
    if with_oracle:
        res["oracle"] = oracle(m)
    # fixed role split
    vals = {r: m.value(m.solve(mask_dedicated_relay(m, r))[0]) for r in range(m.K + 1)}
    r = min(vals, key=vals.get)
    res["dedicated_relay"], res["dedicated_relay_r"] = vals[r], r
    vals = {th: m.value(m.solve(mask_always_connected(m, th))[0]) for th in THETAS_AC}
    th = min(vals, key=vals.get)
    res["always_connected"], res["always_connected_theta"] = vals[th], th
    # decoupled family
    dec = {}
    plans = {}
    gammas = GAMMAS if m.f == 0 else (0.0, 1.0)   # amendment A2: reduced grid for false-alarm models (runtime)
    for g in gammas:
        for qk in QKINDS:
            if g == 0 and qk == "relay":
                continue
            pl = plans[(g, qk)] = Plan(m, g, qk)
            dec[(g, qk, "opt", None)] = m.value(m.solve(mask_decoupled(m, pl, "opt"))[0])
            if m.neg_delivery:
                for tu in THETAS_U:
                    dec[(g, qk, "opt", ("sync", tu))] = m.value(m.solve(mask_decoupled(m, pl, "opt", 0.0, tu))[0])
    gbest = min((k for k in dec), key=dec.get)[:2]
    for key, pl in plans.items():           # free memory of plans no longer needed
        if key not in ((0.0, "direct"), gbest):
            pl.pm._trans_cache.clear(); pl.pm._comm_cache.clear(); pl.pm._memo.clear(); pl.cache.clear()
    for key in {(0.0, "direct"), gbest}:
        pl = plans[key]
        dec[key + ("str", None)] = m.value(m.solve(mask_decoupled(m, pl, "str"))[0])
        for tp in (THETAS_P if m.f == 0 else (0.0, 0.6)):
            dec[key + ("proid", tp)] = m.value(m.solve(mask_decoupled(m, pl, "proid", tp))[0])

    def best(filt):
        ks = [k for k in dec if filt(k)]
        k = min(ks, key=dec.get)
        return dec[k], k
    res["decoupled"], res["decoupled_arg"] = best(lambda k: k[2] == "opt")
    res["decoupled_rulepost"], res["decoupled_rulepost_arg"] = best(lambda k: k[2] != "opt")
    res["search_then_return"], _ = best(lambda k: k[0] == 0 and k[2] == "str")
    res["proid"], res["proid_arg"] = best(lambda k: k[0] == 0 and k[2] == "proid")
    comps = ["dedicated_relay", "always_connected", "decoupled", "decoupled_rulepost", "search_then_return", "proid"]
    bc = min(comps, key=lambda k: res[k])
    res["best_comparator"] = bc
    opt = res["optimal"]

    def gap(v):
        return 100 * (v - opt) / v if v > 0 else 0.0
    res["gap_pct"] = gap(res[bc])
    res["gap_steps"] = res[bc] - opt
    res["gap_vs_decoupled_pct"] = gap(res["decoupled"])
    naive = min(res["always_connected"], res["search_then_return"], res["proid"])
    res["gap_vs_naive_pct"] = gap(naive)
    res["gap_vs_fixedsplit_pct"] = gap(res["dedicated_relay"])
    # R7 decomposition
    res["pre_coupling_steps"] = res["decoupled"] - opt
    res["post_coupling_steps"] = res["decoupled_rulepost"] - res["decoupled"]
    res["_policy"] = (V, A)
    res["_plan"] = plans[res["decoupled_arg"][:2]]
    res["_dec_mask"] = mask_decoupled(m, res["_plan"], "opt", 0.0,
                                      res["decoupled_arg"][3][1] if res["decoupled_arg"][3] else np.inf)
    return res


# ---------------- decoupled + separately placed relay (R4 as literally stated; post-hoc addition) ----------------
class PlanRelay(Plan):
    """Perfect-comm plan on p*qbar^gamma in which drone B is pinned to relay cell r (moves toward r, then holds);
    A's search is planned as if communication were perfect."""

    def __init__(self, m: T11, gamma, qkind, r):
        super().__init__(m, gamma, qkind)
        self.r = r
        self.memo = {}

    def q(self, t, st):
        key = (t, st)
        if key in self.memo:
            return self.memo[key]
        pm = self.pm
        q = np.full(NA, np.inf)
        if t >= pm.H:
            q[:] = 0.0
        else:
            want = tw(st[2], self.r)
            for a in range(NA):
                if JB[a] != want:
                    continue
                v = 1.0
                for s2, pr in pm.trans(st, a):
                    if s2 != "DONE":
                        v += pr * self.q(t + 1, s2).min()
                q[a] = v
        self.memo[key] = q
        return q

    def allowed_key(self, key):
        if key not in self.cache:
            q = self.q(*key)
            self.cache[key] = q <= q.min() + 1e-9
        return self.cache[key]


def decoupled_relay(m: T11, gammas=(0.0, 1.0), qkinds=("direct", "relay")):
    """Best over r, gamma, qbar of: B parks at r, A follows the perfect-comm plan, optimal behaviour after detection."""
    best = (np.inf, None)
    for r in range(m.K + 1):
        for g in gammas:
            for qk in qkinds:
                if g == 0 and qk == "relay":
                    continue
                pl = PlanRelay(m, g, qk, r)
                v = m.value(m.solve(mask_decoupled(m, pl, "opt"))[0])
                if v < best[0]:
                    best = (v, (r, g, qk))
    return best


class PlanRelayBuilt:
    """Same plan as PlanRelay, but solved by vectorised backward induction on the enumerated perfect-comm model
    (lazy recursion only for projected states the perfect model never reaches)."""

    def __init__(self, pm_built: T11, r, fallback: "PlanRelay"):
        self.pm, self.r, self.fb = pm_built, r, fallback
        self.cache = {}
        pm = pm_built
        self.allowed_layers = [None] * pm.H
        V = np.zeros(len(pm.layers[pm.H]))
        for t in range(pm.H - 1, -1, -1):
            Q = pm.q_layer(t, V)
            pb = np.array([st[2] for st in pm.layers[t]])
            M = JB[None, :] == (np.sign(r - pb) + 1)[:, None]
            Q = np.where(M, Q, np.inf)
            mn = Q.min(1)
            self.allowed_layers[t] = Q <= mn[:, None] + 1e-9
            V = mn

    def allowed_key(self, key):
        if key not in self.cache:
            t, st = key
            i = self.pm.index[t].get(st)
            self.cache[key] = self.allowed_layers[t][i] if i is not None else self.fb.allowed_key(key)
        return self.cache[key]


def decoupled_relay_fast(m: T11, gammas=(0.0, 1.0), qkinds=("direct", "relay")):
    best = (np.inf, None)
    for g in gammas:
        for qk in qkinds:
            if g == 0 and qk == "relay":
                continue
            base = Plan(m, g, qk)
            pm = base.pm.build(keep_index=True)
            for r in range(m.K + 1):
                fb = PlanRelay(m, g, qk, r)
                fb.pm = pm
                pl = PlanRelayBuilt(pm, r, fb)
                v = m.value(m.solve(mask_decoupled(m, pl, "opt"))[0])
                if v < best[0]:
                    best = (v, (r, g, qk))
            del pm, base
    return best
