"""Comparators for T11N (N drones), mirroring t11_baselines: oracle, fixed role split (1 or 2 parked relays),
always-connected(theta, multi-hop), decoupled (perfect-comm plan on p*qbar^gamma, optimal post), decoupled + parked
relay(s) (the R4 'separately placed relay' arm), search-then-return and PRoID-style rules."""
from __future__ import annotations

import itertools

import numpy as np

from optsearch.exact.t11n import T11N, CUE, detection_mode, project_perfect

GAMMAS = (0.0, 0.5, 1.0, 2.0)
QKINDS = ("direct", "relay")


def clone(m: T11N, **kw):
    d = dict(N=m.N, K=m.K, H=m.H, p=m.p.copy(), eps=m.eps, rho_b=m.rho_b.copy(), rho_d=m.rho_d.copy(), pd=m.pd,
             f=m.f, m=m.m, alpha=m.alpha, delta_fa=m.delta_fa, phi_mob=m.phi_mob, mu=m.mu,
             neg_delivery=m.neg_delivery, elim=m.elim, s=None if m.s is None else m.s.copy(), beta_s=m.beta_s)
    d.update(kw)
    return T11N(**d)


def perfect(m, **kw):
    return clone(m, rho_b=np.ones(m.K + 1), rho_d=np.ones(m.K + 1), s=None, neg_delivery=False, **kw)


def tw(x, y):
    return int(np.sign(y - x)) + 1


def enc(m, mv):
    a = 0
    for d in mv:
        a = a * 3 + d
    return a


def pdel_single(m, x):
    return max(1 - (1 - m.rho_b[x]) * (1 - m.rho_d[abs(x - r)] * m.rho_b[r]) for r in range(m.K + 1))


def best_relay(m, x):
    qs = [1 - (1 - m.rho_b[x]) * (1 - m.rho_d[abs(x - r)] * m.rho_b[r]) for r in range(m.K + 1)]
    r = int(np.argmax(qs))
    return r, qs[r]


def features(m):
    if getattr(m, "_feats", None) is None:
        F = []
        for t, L in enumerate(m.layers[:-1]):
            pos = np.array([st[1] for st in L]).reshape(len(L), m.N)
            det = np.array([detection_mode(st) for st in L], bool)
            keys, pid = {}, np.full(len(L), -1)
            for i, st in enumerate(L):
                if not det[i]:
                    pid[i] = keys.setdefault(project_perfect(st), len(keys))
            F.append(dict(pos=pos, det=det, pid=pid, keys=list(keys)))
        m._feats = F
        m._rules = {}
        m._digits = np.array(m.acts)                       # NA x N
    return m._feats


def pin_mask_rows(m, pos, pins):
    """pins: dict drone -> cell. Bool (n, NA): pinned drones move toward their cell."""
    D = m._digits
    M = np.ones((len(pos), m.NA), bool)
    for i, r in pins.items():
        want = np.sign(r - pos[:, i]) + 1
        M &= D[None, :, i] == want[:, None]
    return M


def mask_pins(m, pins):
    features(m)
    return lambda t: pin_mask_rows(m, m._feats[t]["pos"], pins)


def mesh_table(m):
    """pdel[i][pos tuple] for every position tuple (multi-hop, ignoring the side channel)."""
    tab = {}
    for pos in itertools.product(range(m.K + 1), repeat=m.N):
        pd = np.zeros(m.N)
        for pr, compm, deliv, sb in m.link_dist(pos):
            for i in range(m.N):
                if deliv >> i & 1:
                    pd[i] += pr
        tab[pos] = pd
    return tab


def mask_always_connected(m, theta, tab):
    features(m)
    mv = np.array([-1, 0, 1])

    def f(t):
        pos = m._feats[t]["pos"]
        out = np.zeros((len(pos), m.NA), bool)
        for i in range(len(pos)):
            nxt = np.clip(pos[i][None, :] + mv[m._digits], 0, m.K)
            row = np.array([tab[tuple(x)].min() >= theta for x in nxt])
            out[i] = row if row.any() else True
        return out
    return f


class BuiltPlan:
    """Perfect-comm plan (optionally with pinned drones) solved on the enumerated perfect model."""

    def __init__(self, pm: T11N, pins):
        self.pm, self.pins, self.cache = pm, pins, {}
        features(pm)
        V = np.zeros(len(pm.layers[pm.H]))
        self.allowed = [None] * pm.H
        for t in range(pm.H - 1, -1, -1):
            Q = pm.q_layer(t, V)
            if pins:
                Q = np.where(pin_mask_rows(pm, pm._feats[t]["pos"], pins), Q, np.inf)
            mn = Q.min(1)
            self.allowed[t] = Q <= mn[:, None] + 1e-9
            V = mn

    def _ok(self, st, a):
        return all(self.pm.acts[a][i] == tw(st[1][i], r) for i, r in self.pins.items())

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


def rule_action(m, st, kind, theta_p=0.0):
    pos = list(st[1])
    N = m.N
    mv = [1] * N
    near = lambda c, excl=(): min((i for i in range(N) if i not in excl), key=lambda i: (abs(pos[i] - c), i))
    if st[0] == 1:
        post = m.post(st[2])
        c = max((j for j, cc in enumerate(st[2]) if cc[CUE]), key=lambda j: post[j]) + 1
        w = near(c)
        mv[w] = tw(pos[w], c)
        if kind == "proid" and N > 1:
            r, _ = best_relay(m, c)
            o = near(r, (w,))
            mv[o] = tw(pos[o], r)
        return enc(m, mv)
    j = st[2]
    hs = [i for i, g in enumerate(st[4]) if g >= 0]
    if kind == "str":
        if not hs:
            w = near(j)
            mv[w] = tw(pos[w], j)
        for i in hs:
            mv[i] = tw(pos[i], 0)
        return enc(m, mv)
    if not hs:
        w = near(j)
        mv[w] = tw(pos[w], j)
        if N > 1:
            r, _ = best_relay(m, j)
            o = near(r, (w,))
            mv[o] = tw(pos[o], r)
        return enc(m, mv)
    h = hs[0]
    r, q = best_relay(m, pos[h])
    if q >= theta_p and N > 1:
        o = near(r, (h,))
        mv[o] = tw(pos[o], r)
    else:
        mv[h] = tw(pos[h], 0)
    return enc(m, mv)


def mask_plan(m, plan, post="opt", theta_p=0.0):
    F = features(m)

    def f(t):
        Ft = F[t]
        tk = (t, "tab")
        if tk not in plan.cache:
            plan.cache[tk] = np.array([plan.allowed_key((t, k)) for k in Ft["keys"]]).reshape(-1, m.NA)
        tab = plan.cache[tk]
        out = np.zeros((len(Ft["det"]), m.NA), bool)
        nd = ~Ft["det"]
        if nd.any():
            out[nd] = tab[Ft["pid"][nd]]
        if post == "opt":
            out[Ft["det"]] = True
        else:
            k = (t, post, theta_p)
            if k not in m._rules:
                idx = np.nonzero(Ft["det"])[0]
                m._rules[k] = (idx, np.array([rule_action(m, m.layers[t][i], post, theta_p) for i in idx], int))
            idx, ra = m._rules[k]
            out[idx, ra] = True
        return out
    return f


def pin_sets(m):
    out = [{m.N - 1: r} for r in range(m.K + 1)]
    if m.N >= 3:
        out += [{m.N - 2: r1, m.N - 1: r2} for r1 in range(m.K + 1) for r2 in range(r1, m.K + 1)]
    return out


def evaluate_all(m: T11N, gammas=GAMMAS, relay_gammas=(0.0, 1.0)):
    V, A = m.solve()
    res = {"optimal": m.value(V)}
    o = perfect(m).build()
    res["oracle"] = o.value(o.solve()[0])
    del o
    vals = {str(ps): m.value(m.solve(mask_pins(m, ps))[0]) for ps in pin_sets(m)}
    k = min(vals, key=vals.get)
    res["fixed_split"], res["fixed_split_arg"] = vals[k], k
    tab = mesh_table(m)
    vals = {th: m.value(m.solve(mask_always_connected(m, th, tab))[0]) for th in (0.5, 0.7, 0.9)}
    k = min(vals, key=vals.get)
    res["always_connected"], res["always_connected_theta"] = vals[k], k
    dec, rel, plans0 = {}, {}, {}
    for g in gammas:
        for qk in QKINDS:
            if g == 0 and qk == "relay":
                continue
            pt = m.p * np.maximum(np.array([m.rho_b[x] if qk == "direct" else pdel_single(m, x)
                                            for x in range(1, m.K + 1)]), 1e-6) ** g
            pm = perfect(m, p=pt).build()
            pl = BuiltPlan(pm, {})
            dec[(g, qk)] = m.value(m.solve(mask_plan(m, pl, "opt"))[0])
            if g == 0:
                plans0["plan"] = pl
                res["search_then_return"] = m.value(m.solve(mask_plan(m, pl, "str"))[0])
                res["proid"] = min(m.value(m.solve(mask_plan(m, pl, "proid", tp))[0]) for tp in (0.0, 0.3, 0.6))
            if g in relay_gammas:
                for ps in pin_sets(m):
                    rel[(g, qk, str(ps))] = m.value(m.solve(mask_plan(m, BuiltPlan(pm, ps), "opt"))[0])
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
