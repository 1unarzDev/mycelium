"""Distillation of the rollout planner (SYSTEM.md §5 "Learning (expert iteration)", round 0; W22 12-07).

Three pieces, all opt-in (nothing here is imported by the rule, the rollout or the engine):
- ExpertRollout: RolloutPlanner (any VARIANTS flags; the teacher is ro_xcraq) that logs, per search decision, the
  features of every candidate it scored, the rollout cost J of each, its choice, and mission context. The candidate
  set, the scoring and the executed action are exactly RolloutPlanner's (only RolloutPlanner._log is overridden).
- Scorer: a small per-candidate MLP (numpy, CPU) trained with a listwise imitation loss on the expert's choice plus a
  regression of the candidate's rollout advantage (J - mean J over the decision) / J_SCALE (learn_scorer below).
- Distilled: the deployable learned planner. Same machinery as the teacher (executor, responder, return guard, candidate
  generator = the rule's top blocks per band) but the block is the argmax of the learned score: no rollout at all.
  With roles=False (default) team roles are fixed as for the rule; roles=True keeps the teacher's role rollout.
- LearnedBaseRollout: RolloutPlanner whose in-model base policy is the learned scorer (expert iteration round 1): at each
  simulated decision the agent takes the learned argmax over the rule's top-M blocks per band (fast tables) instead of
  the rule's argmax.

Features are computed from quantities available both at a real decision and inside the planning model (block mass,
POD, travel / search time, delivery delay and link P(up), energy margin after the visit and return need, hazard,
review-queue load and predicted wait of a true chip from the block, teammate proximity, claims, mission clock, packs,
conditions), so the same scorer serves as the policy and as the rollout base.
"""
import math

import numpy as np

from optsearch.plan import greedy as G, rollout as RO
from optsearch.sim import engine as E

NB = G.NB

FEATS = [
    # candidate
    "m_rel", "m_abs_e3", "m_nbr_rel", "pod", "mpod_rel", "t_tr_k", "t_s_k", "log_sc_ratio", "sc_rank", "is_base",
    "D_k", "pu", "band_under", "band_switch", "dist_base_k", "dist_me_k", "e_margin", "R_blk", "frac_fin",
    "tm_min_dist_k", "tm_n_500", "claimed", "haz_e3", "qab_e3", "q_fchips_log", "q_wait_true_k", "m_max_ratio",
    # one-step lookahead: the rule's best next block after this visit (miss-updated mass, from this block)
    "nx_log_sc", "nx_t_k", "nx_under", "nx_e_margin", "rtb_after",
    # context (same for every candidate of a decision)
    "e_frac", "t_rem", "M_tot", "q_backlog_k", "n_srch", "n_relay", "night", "wind", "pack_wait_k", "now_under",
    "now_ground", "n_cand",
]
NF = len(FEATS)
NC = FEATS.index("e_frac")          # per-candidate columns
J_SCALE = 300.0         # s: scale of the advantage regression target (median per-decision J spread is O(100 s))


# ---- features ---------------------------------------------------------------------------------------------------------
def _score1(pl, mass, r, c, band, dist, band_now, pr):
    """the rule's block score for one block (GreedyRate.block_score arithmetic, as RolloutPlanner._next_block's fast
    path) and its travel / search times."""
    v = pr.v if pr is not None and pr.key is not None else pl
    t_tr = float(pl._t_travel(np.asarray(dist), band, band_now, pr))
    t_s = float(v.t_search[band][r, c])
    t = t_tr + t_s
    if pl.c_haz or pl.lam:
        idx = np.array([r * NB + c])
        t = t + float(np.asarray(pl._penalty_idx(idx, np.asarray([dist]), band, band_now, t,
                                                 v if v is not pl else None)).ravel()[0])
    sc = float(mass[r, c]) * float(v.pod[band][r, c]) / (t if pl.t_exp == 1.0 else t ** pl.t_exp)
    return (sc * pl.w_under if band == "under" else sc), t_tr, t_s


def _lookahead(pl, w, mass, r, c, band, pod, bx, by, e_after, pk, P, pr, dR):
    """the rule's next block after visiting (band, r, c): raw best score (ratio taken by the caller), its time (s/1e3),
    band, the energy margin after it (pack fractions) and whether the return guard would fire before it."""
    m2 = mass.copy()
    m2[r, c] *= (1.0 - pod)
    dist = np.hypot(pl.BX - bx, pl.BY - by)
    v = pr.v if pr is not None and pr.key is not None else pl
    best, arg = -1.0, None
    for b2 in v.bands:
        sc, _, t = pl._bscore(m2, dist, b2, band, pr)
        k = int(np.argmax(sc))
        if sc.flat[k] > best:
            best, arg = float(sc.flat[k]), (b2, k, float(t.flat[k]))
    b2, k, t2 = arg
    r2, c2 = divmod(k, NB)
    R2 = float(pl._ret_blk(w, r2, c2, b2, pr)[0]) + dR
    R1 = float(pl._ret_blk(w, r, c, band, pr)[0]) + dR
    return [best, t2 / 1e3, float(b2 == "under"), (e_after - t2 * P - R2) / pk, float(e_after < R1)]


def cand_features(pl, w, mass, st, cands, others, D, ctx, claimed=(), W0=None):
    """(K, NF) features. mass: block mass as the deciding agent sees it; st: the agent (x, y, band, e, R?, dR?, pr);
    cands: [(band, (r, c))] with the base action first; others: [(x, y)] of teammates; D: (D_under, D_above);
    ctx: dict of decision context (see context()); claimed: blocks teammates are flying; W0: review backlog per bin."""
    pr = st.get("pr")
    v = pr.v if pr is not None and pr.key is not None else pl
    x, y, bnow, e = st["x"], st["y"], st["band"], st["e"]
    M = float(mass.sum()) + 1e-12
    mmax = float(mass.max()) + 1e-12
    pk = float(pr.pack_j if pr is not None else w.pack_j)
    P = float(pr.P if pr is not None else pl.P_hover)
    rows, scs = [], []
    oth = np.asarray(others, float).reshape(-1, 2)
    qon = getattr(pl, "queue_on", False) and hasattr(pl, "q_fa")
    if qon:
        q_cams = pl._q_cams(w, pr.cams) if (pr is not None and pr.cams) else pl._q_cams(w)
        m_tr = float(mass.mean())
    for band, (r, c) in cands:
        if band not in ("under", "above"):                 # 'return and swap now' (rtb_cand): context only
            rows.append([0.0] * NC); scs.append(0.0)
            continue
        bx, by = float(pl.BX[r, c]), float(pl.BY[r, c])
        dist = math.hypot(bx - x, by - y)
        sc, t_tr, t_s = _score1(pl, mass, r, c, band, dist, bnow, pr)
        scs.append(sc)
        m = float(mass[r, c])
        nbr = float(mass[max(r - 2, 0):r + 3, max(c - 2, 0):c + 3].sum())
        pod = float(v.pod[band][r, c])
        Dj = float((D[0] if band == "under" else D[1])[r, c])
        pu = float((pl.LT.pu_under if band == "under" else pl.LT.pu_above)[r, c])
        R_blk = float(pl._ret_blk(w, r, c, band, pr)[0]) + st.get("dR", 0.0)
        e_after = e - (t_tr + t_s) * P if bnow != "ground" else pk - (t_tr + t_s) * P
        frac = 1.0 if e_after >= R_blk else max((e_after + t_s * P - R_blk) / max(t_s * P, 1e-9), 0.0)
        if len(oth):
            dd = np.hypot(oth[:, 0] - bx, oth[:, 1] - by)
            tmd, tmn = float(dd.min()), float((dd < 500.0).sum())
        else:
            tmd, tmn = 5000.0, 0.0
        haz = float(pr.haz[r, c]) if (pr is not None and band == "under") else 0.0
        qab = float(pr.qab[r, c]) if (pr is not None and band == "under") else 0.0
        nf, wt = 0.0, 0.0
        if qon:
            vv = v
            v_up = band == "above" or bnow != "under" or (
                pl._ax and band == "under" and dist > pl.XFER_MIN and 2 * pl.switch_s + dist / vv.va < dist / vv.vu)
            t_sense = dist / (vv.va if v_up else vv.vu)
            cnt, tb = pl._queue_visit(q_cams, r, c, band, t_s, t_sense, "above" if v_up else "under", m, m_tr)
            nf = float(cnt.sum())
            if W0 is not None:
                wt = float(np.mean(W0[np.minimum(tb, len(W0) - 1)]))
        rows.append([m / M, m * 1e3, nbr / M, pod, m * pod / M, t_tr / 1e3, t_s / 1e3, 0.0, 0.0, 0.0,
                     Dj / 1e3, pu, float(band == "under"), float(band != bnow), math.hypot(bx, by) / 1e3,
                     dist / 1e3, (e_after - R_blk) / pk, R_blk / pk, frac, tmd / 1e3, tmn,
                     float((r, c) in claimed), haz * 1e3, qab * 1e3, math.log1p(nf), wt / 1e3, m / mmax,
                     *_lookahead(pl, w, mass, r, c, band, pod, bx, by, e_after, pk, P, pr, st.get("dR", 0.0))])
    X = np.zeros((len(cands), NF), np.float32)
    k0 = len(rows[0]) if rows else 0
    X[:, :k0] = np.asarray(rows, np.float32)
    scs = np.asarray(scs)
    smax = float(scs.max()) if len(scs) else 1.0
    X[:, FEATS.index("nx_log_sc")] = np.log(np.maximum(X[:, FEATS.index("nx_log_sc")], 1e-30) / max(smax, 1e-30))
    X[:, FEATS.index("log_sc_ratio")] = np.log(np.maximum(scs, 1e-30) / max(smax, 1e-30))
    X[:, FEATS.index("sc_rank")] = np.argsort(np.argsort(-scs)) / max(len(scs), 1)
    X[0, FEATS.index("is_base")] = 1.0
    X[:, FEATS.index("e_frac"):] = np.asarray([
        e / pk if bnow != "ground" else 1.0, ctx["t_rem"], M, ctx["q_backlog"] / 1e3, ctx["n_srch"], ctx["n_relay"],
        ctx["night"], ctx["wind"], ctx["pack_wait"] / 1e3, float(bnow == "under"), float(bnow == "ground"),
        len(cands) / 10.0], np.float32)
    return X


def _believed_alive(pl, w, node, j):
    """node's belief that teammate j is alive (status filter GreedyRate.gone), never the truth flag."""
    return j == node or not pl.gone(w, node, j)


def context(pl, w, W0=None, node=None):
    """decision context as node (default: the base, w.N) knows it."""
    node = w.N if node is None else node
    roles = getattr(pl, "role", {})
    alive = [j for j in range(w.N) if _believed_alive(pl, w, node, j)]
    return dict(t_rem=float(max(w.t_max - w.t, 0.0) / w.t_max),
                q_backlog=float(W0[0]) if W0 is not None and len(W0) else 0.0,
                n_srch=float(sum(1 for j in alive if roles.get(j, w.team[j].role) == "searcher")),
                n_relay=float(sum(1 for j in alive if roles.get(j, w.team[j].role) == "relay")),
                night=float(bool(getattr(w, "night", False))), wind=float(w.cond.wind_band("above")),
                pack_wait=float(min(max(w.pack_eta() - w.t, 0.0), 7200.0)))


def _real_inputs(pl, w, i, agents, me):
    """state, teammates, delivery tables, backlog and claims at a real decision of drone i."""
    st = agents[me]
    others = [(a["x"], a["y"]) for k, a in enumerate(agents) if k != me and not a.get("relay")]
    D = pl._D_now(w)
    W0 = pl._queue_backlog(w, i) if getattr(pl, "queue_on", False) else None
    seen = pl.claims_seen(w, i) if hasattr(pl, "claims_seen") else {j: c for j, c in pl.claim.items() if j != i}
    claimed = {c[1] for j, c in seen.items() if j != i and c[0] == "blk"}   # claims as node i knows them (W23 F4b)
    return st, others, D, W0, claimed


# ---- role decisions (relay <-> searcher, RolloutPlanner._roles) -------------------------------------------------------------
RFEATS = ["is_keep", "to_searcher", "to_relay", "e_j", "dist_base_j_k", "ground_j", "n_srch_after", "n_relay_after",
          "Du_mass_k", "Da_mass_k", "dDu_mass_k", "t_rem", "M_tot", "q_backlog_k", "night", "wind", "pack_wait_k"]
NRF = len(RFEATS)


def role_alternatives(pl, w):
    """keep (row 0) and the legal single flips, as RolloutPlanner._roles enumerates them: [(None | j, roles)]."""
    kn = w.know[w.N]
    cur = dict(pl.role)
    out = [(None, cur)]
    for j in range(w.N):
        sp = w.team[j]
        if sp.perch or not _believed_alive(pl, w, w.N, j) or not RO.role_reachable(kn, j, w.t) or cur[j] not in ("searcher", "relay"):
            continue
        alt = dict(cur); alt[j] = "searcher" if cur[j] == "relay" else "relay"
        if hasattr(w, "af_of") and alt[j] not in w.af_of(j).roles:
            continue
        out.append((j, alt))
    return out


def role_features(pl, w, alts, mass0):
    """(len(alts), NRF): per alternative role assignment, the flipped drone's state and the mass-weighted delivery delay
    with that assignment's relays hovering at the rule's relay point (as role_J places them)."""
    kn = w.know[w.N]
    M = float(mass0.sum()) + 1e-12
    W0 = pl._queue_backlog(w, w.N) if getattr(pl, "queue_on", False) else None
    ctx = context(pl, w, W0)
    alive = [j for j in range(w.N) if _believed_alive(pl, w, w.N, j) and kn.last_contact[j] >= 0]

    def dmass(roles):
        srch = [j for j in alive if roles[j] == "searcher"]
        rel = [j for j in alive if roles[j] == "relay" and not w.team[j].perch]
        D = pl._D_relays(w, [pl._relay_point(w, kn, srch)] * len(rel)) if rel else (pl.LT.D_under, pl.LT.D_above)
        return float((D[0] * mass0).sum() / M), float((D[1] * mass0).sum() / M), len(srch), len(rel)
    du0, _, _, _ = dmass(alts[0][1])
    rows = []
    for j, roles in alts:
        du, da, ns, nr = dmass(roles)
        if j is None:
            ej, dbj, gj, ts, tr = 0.0, 0.0, 0.0, 0.0, 0.0
        else:
            pr = pl._prof(w, j)
            x, y = kn.last_pos[j]
            if w.t - kn.last_contact[j] <= pl.TELE_S:              # telemetry heard recently (as RolloutPlanner)
                d = w.drones[j]
                ej, gj = d.energy / pr.pack_j, float(d.band == "ground")
            else:                                                  # the base's last energy record, landed if at base
                rec = getattr(pl, "TS", None) and pl.TS.e_contact.get(w.N, {}).get(j)
                ej = rec[1] / pr.pack_j if rec else 0.5
                gj = float(math.hypot(x, y) < 30.0)
            dbj = math.hypot(x, y) / 1e3
            ts, tr = float(roles[j] == "searcher"), float(roles[j] == "relay")
        rows.append([float(j is None), ts, tr, ej, dbj, gj, ns, nr, du / 1e3, da / 1e3, (du - du0) / 1e3,
                     ctx["t_rem"], M, ctx["q_backlog"] / 1e3, ctx["night"], ctx["wind"], ctx["pack_wait"] / 1e3])
    return np.asarray(rows, np.float32)


# ---- expert logging ---------------------------------------------------------------------------------------------------
class ExpertRollout(RO.RolloutPlanner):
    """RolloutPlanner with per-decision logging of candidate features, J per candidate and the choice (self.dlog)."""

    JIT_S = 30.0          # s: teammate free-time jitter step of the denoised targets (as RolloutPlanner.ROLE_JIT)

    def __init__(self, jit_k=0, **kw):
        """jit_k > 0: also log, per candidate, J under jit_k paired perturbations of the teammates' free times (offsets
        JIT_S x ((j * 3 + k * 5) % 4), as the role rollout's), a denoised target: the deterministic base sequence makes J
        respond chaotically to small changes (RolloutPlanner._roles). Logging only: the executed choice is unchanged."""
        kw["log"] = True
        super().__init__(**kw)
        self.jit_k = jit_k

    def _roles(self, w):
        """the teacher's role decision (unchanged), logged: features of keep + each legal flip, mean J of each over the
        paired perturbations (role_log), the chosen alternative (0 = keep)."""
        alts = role_alternatives(self, w)
        b, _ = self.belief.posterior(w.know[w.N], w.t)
        mass0 = self._base_mass(w, -1, G.block_sum(b))
        X = role_features(self, w, alts, mass0)
        super()._roles(w)
        lg = self.role_log[-1]
        J = [lg["keep"]] + [lg["alt"].get(j, np.nan) for j, _ in alts[1:]]
        ch = 0 if lg.get("chosen") is None else 1 + [j for j, _ in alts[1:]].index(lg["chosen"])
        if not hasattr(self, "rlog"):
            self.rlog = []
        self.rlog.append(dict(t=float(w.t), X=X, J=np.asarray(J, np.float64), choice=int(ch)))

    def _log(self, w, i, d, mass0, agents, me, cands, Js, arg):
        st, others, D, W0, claimed = _real_inputs(self, w, i, agents, me)
        X = cand_features(self, w, mass0, st, cands, others, D, context(self, w, W0, i), claimed, W0)
        Jj = None
        if self.jit_k:
            Jj = np.zeros((len(cands), self.jit_k))
            for k in range(1, self.jit_k + 1):
                ag = [dict(a, t=a["t"] + (self.JIT_S * ((j * 3 + k * 5) % 4) if j != me else 0.0))
                      for j, a in enumerate(agents)]
                for n, cand in enumerate(cands):
                    Jj[n, k - 1] = self._simulate(w, ag, {me: cand}, mass0)
        self.dlog.append(dict(t=float(w.t), i=int(i), X=X, J=np.asarray(Js, np.float64), choice=int(cands.index(arg)), Jj=Jj,
                              pos_now=float(w.pos_curve[-1][1]) if w.pos_curve else 0.0,
                              cands=[(b, int(rc[0]), int(rc[1])) for b, rc in cands]))


# ---- learned scorer ---------------------------------------------------------------------------------------------------
class Scorer:
    """per-candidate MLP: x (standardised) -> h1 -> h2 -> score. Higher = better (score ~ -(J - mean J) / J_SCALE)."""

    def __init__(self, nf=NF, hid=(64, 32), seed=0):
        rng = np.random.default_rng(seed)
        dims = [nf, *hid, 1]
        self.W = [rng.normal(0, math.sqrt(2.0 / a), (a, b)) for a, b in zip(dims[:-1], dims[1:])]
        self.b = [np.zeros(b) for b in dims[1:]]
        self.mu, self.sd = np.zeros(nf), np.ones(nf)

    def fit_norm(self, X, mask):
        Z = X[mask]
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-6

    def forward(self, X, keep=False):
        h = (X - self.mu) / self.sd
        acts = [h]
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if k < len(self.W) - 1:
                h = np.maximum(h, 0.0)
            acts.append(h)
        s = h[..., 0]
        return (s, acts) if keep else s

    def __call__(self, X):
        return self.forward(np.asarray(X, np.float64))

    def save(self, path, meta=None, feats=None):
        d = {f"W{k}": W for k, W in enumerate(self.W)}
        d.update({f"b{k}": b for k, b in enumerate(self.b)})
        np.savez(path, mu=self.mu, sd=self.sd, n=len(self.W), feats=np.array(feats or FEATS), meta=str(meta or {}), **d)

    @classmethod
    def load(cls, path, feats=None):
        z = np.load(path, allow_pickle=False)
        s = cls.__new__(cls)
        n = int(z["n"])
        s.W = [z[f"W{k}"] for k in range(n)]
        s.b = [z[f"b{k}"] for k in range(n)]
        s.mu, s.sd = z["mu"], z["sd"]
        if list(z["feats"]) != list(feats or FEATS):
            raise ValueError(f"{path}: feature list differs from the expected one")
        return s


def _loss_grad(sc, X, mask, choice, A, lam, tau, wd_=None):
    """listwise loss over each decision's candidates: cross-entropy of softmax(score) against a soft expert target
    (tau = 0: the expert's one-hot choice; tau > 0: softmax(A / tau), A = -(J - mean J) / J_SCALE) + lam x MSE of
    (score - mean score) vs A. Returns loss, dL/dscore."""
    s, _ = sc.forward(X, keep=True)
    s = np.where(mask, s, -1e9)
    smax = s.max(1, keepdims=True)
    p = np.exp(s - smax) * mask
    p /= p.sum(1, keepdims=True)
    B = X.shape[0]
    if tau > 0:
        tl = np.where(mask, A / tau, -1e9)
        q = np.exp(tl - tl.max(1, keepdims=True)) * mask
        q /= q.sum(1, keepdims=True)
    else:
        q = np.zeros_like(p); q[np.arange(B), choice] = 1.0
    wb = np.ones(B) if wd_ is None else wd_
    wb = wb / wb.sum()
    ce = float((wb * -(q * np.log(np.maximum(p, 1e-12))).sum(1)).sum())
    g = (p - q) * wb[:, None]
    nk = mask.sum(1, keepdims=True)
    sm = np.where(mask, s, 0.0)
    sc_c = (sm - sm.sum(1, keepdims=True) / nk) * mask
    res = (sc_c - A) * mask
    mse = (res ** 2).sum() / mask.sum()
    # d mse / d s_k = 2/Ntot (res_k - mean_j res_j) over the decision's candidates
    gm = 2.0 / mask.sum() * (res - res.sum(1, keepdims=True) / nk) * mask
    return ce + lam * mse, g + lam * gm


def _backprop(sc, X, gs):
    _, acts = sc.forward(X, keep=True)
    gW, gb = [None] * len(sc.W), [None] * len(sc.W)
    d = gs[..., None]
    for k in range(len(sc.W) - 1, -1, -1):
        a = acts[k]
        gW[k] = np.einsum("bki,bkj->ij", a, d)
        gb[k] = d.sum((0, 1))
        if k > 0:
            d = (d @ sc.W[k].T) * (acts[k] > 0)
    return gW, gb


def advantage(J, mask):
    """A = -(J - mean J over the decision's candidates) / J_SCALE, clipped to [-10, 10]."""
    Jm = np.where(mask, J, 0.0)
    mean = Jm.sum(1, keepdims=True) / mask.sum(1, keepdims=True)
    return np.clip(np.where(mask, -(J - mean) / J_SCALE, 0.0), -10.0, 10.0)


def decision_weight(J, mask):
    """per-decision weight of the imitation term: the rollout's J spread over the candidates / J_SCALE, in [0.05, 5]
    (decisions where every candidate costs the same carry no information about the expert's preference)."""
    Jx = np.where(mask, J, -np.inf).max(1); Jn = np.where(mask, J, np.inf).min(1)
    return np.clip((Jx - Jn) / J_SCALE, 0.05, 5.0)


def learn_scorer(X, J, mask, choice, lam=1.0, tau=0.0, epochs=200, lr=3e-3, wd=1e-4, batch=256, seed=0, hid=(64, 32),
                 Xv=None, Jv=None, mv=None, cv=None, log=None, weight=False):
    """Adam on the listwise loss. X (B, K, NF), J (B, K), mask (B, K) bool, choice (B,). Returns the scorer (the epoch
    with the best validation J-regret when a validation set is given)."""
    X = X.astype(np.float64)
    sc = Scorer(X.shape[2], hid, seed)
    sc.fit_norm(X, mask)
    A = advantage(J, mask)
    WD = decision_weight(J, mask) if weight else None
    rng = np.random.default_rng(seed)
    params = sc.W + sc.b
    m1 = [np.zeros_like(p) for p in params]; m2 = [np.zeros_like(p) for p in params]
    b1, b2, step = 0.9, 0.999, 0
    best, keep = np.inf, None
    for ep in range(epochs):
        perm = rng.permutation(len(X))
        for k0 in range(0, len(X), batch):
            ix = perm[k0:k0 + batch]
            _, gs = _loss_grad(sc, X[ix], mask[ix], choice[ix], A[ix], lam, tau, None if WD is None else WD[ix])
            gW, gb = _backprop(sc, X[ix], gs)
            step += 1
            for n, (p, g) in enumerate(zip(params, gW + gb)):
                g = g + wd * p if p.ndim == 2 else g
                m1[n] = b1 * m1[n] + (1 - b1) * g; m2[n] = b2 * m2[n] + (1 - b2) * g * g
                p -= lr * (m1[n] / (1 - b1 ** step)) / (np.sqrt(m2[n] / (1 - b2 ** step)) + 1e-8)
        if Xv is not None and (ep % 5 == 4 or ep == epochs - 1):
            ev = evaluate(sc, Xv, Jv, mv, cv)
            if log is not None:
                log.append(dict(ep=ep, **ev))
            if ev["regret"] < best:
                best = ev["regret"]
                keep = ([W.copy() for W in sc.W], [b.copy() for b in sc.b])
    if keep is not None:
        sc.W, sc.b = keep
    return sc


def evaluate(sc, X, J, mask, choice):
    """offline metrics: top-1 agreement with the expert, and J regret (s) of the argmax vs the expert's choice; the
    same for the rule (candidate 0) for reference."""
    s = np.where(mask, sc(X), -np.inf)
    a = s.argmax(1)
    B = np.arange(len(X))
    Je = J[B, choice]
    return dict(agree=float((a == choice).mean()), regret=float((J[B, a] - Je).mean()),
                rule_agree=float((choice == 0).mean()), rule_regret=float((J[B, 0] - Je).mean()), n=int(len(X)))


# ---- the distilled policy ---------------------------------------------------------------------------------------------
class Distilled(RO.RolloutPlanner):
    """deployable learned planner: the teacher's machinery and candidate set, block = argmax of the learned score (no
    rollout). model: Scorer or path to a saved one. roles: keep the teacher's relay <-> searcher rollout (default off:
    the team's roles are fixed, as for the rule)."""

    def __init__(self, model=None, roles=False, delta=0.0, role_model=None, role_delta=0.0, **kw):
        """delta: deviate from the rule's block (candidate 0) only if the learned score beats it by more than delta.
        role_model (with roles=True): learned relay <-> searcher choice instead of the role rollout (no rollout at all)."""
        super().__init__(roles=roles, **kw)
        self.model = Scorer.load(model) if isinstance(model, str) else model
        self.role_model = (Scorer.load(role_model, RFEATS) if isinstance(role_model, str) else role_model)
        self.role_delta = role_delta
        self.role_flips = []
        self.delta = delta
        self.choice_log = []

    def _D_now(self, w):
        """delivery-delay tables with the relay-role drones' hover points, also when roles are fixed (roles=False): the
        teacher's features (D_k) always see the relays (RolloutPlanner._D_now with roles), so the scorer's inputs must
        too; without this the roles-off policy saw base-only delays (off the training distribution)."""
        if self.roles_on:
            return super()._D_now(w)
        kn = w.know[w.N]
        return self._D_relays(w, [tuple(kn.last_pos[j]) if kn.last_contact[j] >= 0 else (0.0, 60.0)
                                  for j in range(w.N) if self.role.get(j) == "relay"
                                  and _believed_alive(self, w, w.N, j)])

    def _roles(self, w):
        """with a role model (role_model=path): keep or flip one drone by the learned score (margin role_delta over keep)
        instead of the role rollout; else the teacher's role rollout."""
        if self.role_model is None:
            return super()._roles(w)
        alts = role_alternatives(self, w)
        if len(alts) < 2:
            return
        b, _ = self.belief.posterior(w.know[w.N], w.t)
        X = role_features(self, w, alts, self._base_mass(w, -1, G.block_sum(b)))
        sc = self.role_model(X)
        k = int(np.argmax(sc))
        if k == 0 or sc[k] - sc[0] <= self.role_delta:
            return
        j = alts[k][0]
        self.role[j] = alts[k][1][j]
        self.role_flips.append((float(w.t), int(j), self.role[j]))
        if hasattr(w, "set_role"):
            w.set_role(j, self.role[j])
        self.claim.pop(j, None); self.pend.pop(j, None); self._xpend.pop(j, None)
        if self.role[j] == "searcher":
            self.mode[j] = None

    def _pick(self, X):
        s = self.model(X)
        k = int(np.argmax(s))
        return k if s[k] - s[0] > self.delta else 0

    def _search(self, w, i):
        if self._pending(w, i):
            return
        self._q_node = i
        d = w.drones[i]
        b, _ = self.belief.posterior(w.know[i], w.t)
        mass0 = self._base_mass(w, i, G.block_sum(b))
        searchers = [j for j in range(w.N) if self.role.get(j, w.team[j].role) == "searcher"
                     and (j == i or not self.gone(w, i, j))]
        agents, me = self._agents(w, i, searchers)
        agents += self._relay_agents(w, i)
        cands = self._candidates(w, d, mass0, agents[me])
        if self.model is None or self.delta >= 1e17:      # rule blocks (rule_r / rule_rl): no scoring
            k = 0
        else:
            st, others, D, W0, claimed = _real_inputs(self, w, i, agents, me)
            X = cand_features(self, w, mass0, st, cands, others, D, context(self, w, W0, i), claimed, W0)
            k = self._pick(X)
        self.choice_log.append(k)
        band, (r, c) = cands[k]
        if band == "rtb":
            self.mode[i] = "rtb"
            self.claim.pop(i, None)
            w.set_plan(i, E.Plan([(0.0, 0.0)], band="above", speed=8.0, sense=False, on_arrival="land", tag="rtb"))
            return
        self._issue(w, i, band, int(r), int(c))


# ---- expert iteration round 1: learned scorer as the rollout's in-model base policy -------------------------------------
class LearnedBaseRollout(RO.RolloutPlanner):
    """RolloutPlanner whose in-model base policy picks, at each simulated decision, the learned argmax over the rule's
    top-m_base blocks per band (on the K_FAST bound tables; full grid when the fast tables are not set). The candidate
    set at the real decision is the teacher's (the rule's top blocks + the learned base's choice first)."""

    def __init__(self, model=None, m_base=3, **kw):
        super().__init__(**kw)
        self.model = Scorer.load(model) if isinstance(model, str) else model
        self.m_base = m_base
        self._sim_ctx = None

    def _simulate(self, w, agents, first, mass0, D=None):
        self._sim_D = D if D is not None else self._D_now(w)
        W0 = self._queue_backlog(w, self._q_node) if self.queue_on else None
        self._sim_ctx, self._w_sim, self._cur_st = (context(self, w, W0), W0), w, []
        try:
            return super()._simulate(w, agents, first, mass0, D)
        finally:
            self._sim_ctx, self._w_sim, self._cur_st = None, None, []

    def _prep_agent(self, w, a, drift_sd=0.0):
        """records the planning-model agents of the running simulation (their dicts are updated in place), so the
        learned base can read the deciding agent's energy and the teammates' positions."""
        a = super()._prep_agent(w, a, drift_sd)
        if self._sim_ctx is not None:
            self._cur_st.append(a)
        return a

    def _top_blocks(self, mass, x, y, band_now, pr):
        other = pr is not None and pr.key is not None
        v = pr.v if other else self
        out = []
        fp = getattr(self, "_fast", None)
        if fp is not None and other:
            fp = self._fastc.get(pr.key) or self._fastc.setdefault(pr.key, self._fast_tables(self._fast_m0, v))
        mr = mass.ravel()
        for band in v.bands:
            if fp is not None:
                idx, _, bxs, bys, pod, ts = fp[band]
                dk = np.hypot(bxs - x, bys - y)
                t = self._t_travel(dk, band, band_now, pr) + ts
                if self.c_haz or self.lam:
                    t = t + self._penalty_idx(idx, dk, band, band_now, t, v if other else None)
                sc = mr[idx] * pod / (t if self.t_exp == 1.0 else t ** self.t_exp)
                sc = sc * self.w_under if band == "under" else sc
                top = idx[np.argsort(-sc)[:self.m_base]]
                scs = np.sort(sc)[::-1][:self.m_base]
            else:
                sc, _, _ = self._bscore(mass, np.hypot(self.BX - x, self.BY - y), band, band_now, pr)
                top = np.argsort(-sc.ravel())[:self.m_base]
                scs = sc.ravel()[top]
            out += [(s, (band, (int(k) // NB, int(k) % NB))) for s, k in zip(scs, top)]
        out.sort(key=lambda z: -z[0])
        return [c for _, c in out]

    def _next_block(self, mass, x, y, band_now, fixed=None, pr=None):
        if fixed is not None or self._sim_ctx is None or self.model is None:
            return super()._next_block(mass, x, y, band_now, fixed, pr)
        cands = self._top_blocks(mass, x, y, band_now, pr)
        if len(cands) <= 1:
            return cands[0] if cands else super()._next_block(mass, x, y, band_now, fixed, pr)
        ctx, W0 = self._sim_ctx
        me = min(self._cur_st, key=lambda q: q["t"])          # the agent _simulate is deciding for (earliest free)
        st = dict(x=x, y=y, band=band_now, e=me["e"], dR=me.get("dR", 0.0), pr=pr)
        others = [(a["x"], a["y"]) for a in self._cur_st if a is not me and not a.get("relay")]
        X = cand_features(self, self._w_sim, mass, st, cands, others, self._sim_D, ctx, (), W0)
        return cands[int(np.argmax(self.model(X)))]


# ---- DAgger / expert iteration data: the learned policy acts, the teacher labels ------------------------------------------
class DaggerRollout(ExpertRollout):
    """the teacher's rollout scores and logs every candidate at each decision (ExpertRollout), but the executed block is
    the learned policy's (Distilled._pick with `delta`) with probability 1 - beta, the teacher's with beta: the expert's
    labels on the states the learned policy visits (DAgger; fixes behaviour cloning's covariate shift)."""

    def __init__(self, model=None, beta=0.0, delta=0.0, dseed=0, **kw):
        super().__init__(**kw)
        self.model = Scorer.load(model) if isinstance(model, str) else model
        self.beta, self.delta = beta, delta
        self._drng = np.random.default_rng(dseed)

    _pick = Distilled._pick

    def _search(self, w, i):
        if self._pending(w, i):
            return
        self._q_node = i
        d = w.drones[i]
        b, _ = self.belief.posterior(w.know[i], w.t)
        mass0 = self._base_mass(w, i, G.block_sum(b))
        searchers = [j for j in range(w.N) if self.role.get(j, w.team[j].role) == "searcher"
                     and (j == i or not self.gone(w, i, j))]
        agents, me = self._agents(w, i, searchers)
        agents += self._relay_agents(w, i)
        cands = self._candidates(w, d, mass0, agents[me])
        Js = [self._simulate(w, agents, {me: cand}, mass0) for cand in cands]
        arg = cands[int(np.argmin(Js))]
        self._log(w, i, d, mass0, agents, me, cands, Js, arg)
        k = cands.index(arg) if self._drng.random() < self.beta else self._pick(self.dlog[-1]["X"])
        self.dlog[-1]["acted"] = int(k)
        band, (r, c) = cands[k]
        if band == "rtb":
            self.mode[i] = "rtb"
            self.claim.pop(i, None)
            w.set_plan(i, E.Plan([(0.0, 0.0)], band="above", speed=8.0, sense=False, on_arrival="land", tag="rtb"))
            return
        self._issue(w, i, band, int(r), int(c))


# ---- policies for the finals harness (results/scripts/eval_final.py EXTRA_POLS / --extra-pols) -------------------------
# Model files: <FINAL_MODELS>/all.npz (block scorer) and <FINAL_MODELS>/role_all.npz (role scorer), trained on every dev
# forest (finals run on held-out forests, so the all-forest models carry no leakage). FINAL_MODELS defaults to the
# symlink /data/optsearch/learn/final_models (the shipped set) and can be redirected with OPTSEARCH_DISTILL_MODELS. Pipeline flags (respond.P_TRUE_MODEL,
# LEAD_VALUE, REV_MEMORY_M, grid.RECHECK_REJECTED) are module-level and read by the inherited rule / rollout code, so
# these policies follow whatever the harness sets; models must be trained under the same flags (the box round is).
import inspect as _inspect
import os as _os

FINAL_MODELS = _os.environ.get("OPTSEARCH_DISTILL_MODELS", "/data/optsearch/learn/final_models")   # symlink to the
                                                                 # shipped model set (W22 points it; see LOG)
_RULE_ARGS = set(_inspect.signature(G.GreedyRate.__init__).parameters) - {"self"}


def _rule_kw(prm):
    """the tuned rule's knobs that are GreedyRate constructor arguments (drops 'thr', set by the harness through
    detect.set_threshold, and any pipeline-stage keys)."""
    return {k: v for k, v in (prm or {}).items() if k in _RULE_ARGS}


def _BASE_VARIANT():
    """the method's rollout flags: VARIANTS['ro_roles'] (W16's stable name: ro_xcraq + rule blocks) without its
    dev_margin (block choice is Distilled's: rule blocks at delta = inf, else the learned scorer); ro_xcraq if absent."""
    v = dict(RO.VARIANTS.get("ro_roles", RO.VARIANTS["ro_xcraq"]))
    v.pop("dev_margin", None)
    return v


def _final(roles=True, delta=0.0, role_model=False):
    def make(prm, models=None):
        md = models or FINAL_MODELS
        return Distilled(model=_os.path.join(md, "all.npz") if delta < 1e17 else None, delta=delta,
                         role_model=_os.path.join(md, "role_all.npz") if role_model else None,
                         **{**_rule_kw(prm), **_BASE_VARIANT(), "roles": roles})
    return make


FINAL_POLS = {
    "rule_r": _final(roles=True, delta=1e18),                     # = RO.VARIANTS['ro_roles'] (rule blocks + role
                                                                  # rollout), without computing the unused block J
    "rule_rl": _final(roles=True, delta=1e18, role_model=True),   # rule blocks + learned roles: no rollout at all
    "distilled_r": _final(roles=True),                            # learned blocks + ro_xcraq's role rollout
    "distilled_rl": _final(roles=True, role_model=True),          # learned blocks + learned roles: no rollout at all
    "distilled": _final(roles=False),                             # learned blocks, roles fixed as the rule's
}


# ---- role decisions over another base family (RoleOver: the rule or a comms baseline executes, roles by rollout) -------
class ExpertRoleOver(RO.RoleOver):
    """W16's RoleOver(base) whose role rollout logs its decisions (ExpertRollout._roles -> self.ro.rlog). The base
    executes everything else; no block decisions are logged (the base, not a rollout, picks blocks)."""

    def __init__(self, base, **ro_kw):
        self.base = base
        self.ro = ExpertRollout(**{**RO.VARIANTS["ro_roles"], **ro_kw})
        self.dlog = []

    @property
    def rlog(self):
        return getattr(self.ro, "rlog", [])

    @property
    def role_log(self):
        return self.ro.role_log


class LearnedRoleOver(RO.RoleOver):
    """RoleOver(base) with the learned role scorer instead of the role rollout (no rollout at all): the role decision
    of Distilled._roles (keep or one flip, margin role_delta), the base executes everything else."""

    def __init__(self, base, role_model, role_delta=0.0, **ro_kw):
        self.base = base
        self.ro = Distilled(model=None, delta=1e18, role_model=role_model, role_delta=role_delta,
                            **{**_BASE_VARIANT(), **ro_kw, "roles": True})

    @property
    def role_flips(self):
        return self.ro.role_flips


def _shared_kw(prm):
    return {k: v for k, v in _rule_kw(prm).items()}


def make_base(fam, prm):
    """the tuned base policy of family fam (tune_rule.make: the rule or a comms baseline, above-canopy transit)."""
    import sys as _sys
    _sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "..", "results", "scripts"))
    import tune_rule as T
    return T.make(fam, prm)


def _rl_over(fam):
    def make(prm, models=None):
        md = models or FINAL_MODELS
        return LearnedRoleOver(make_base(fam, prm), _os.path.join(md, f"role_all_{fam}.npz"), **_shared_kw(prm))
    return make


for _fam in ("rule", "connected", "returnrule", "rendezvous"):
    FINAL_POLS[f"rl@{_fam}"] = _rl_over(_fam)         # learned roles over the tuned base family (prm = its knobs)


class DaggerRoleRollout(ExpertRollout):
    """role DAgger: the teacher's role rollout decides and is logged (ExpertRollout._roles), then with probability
    1 - beta its decision is undone and the learned role scorer's (Distilled._roles) is applied instead, so the logged
    teacher labels cover the states the learned role policy visits."""

    def __init__(self, role_model=None, beta=0.0, role_delta=0.0, dseed=0, **kw):
        super().__init__(**kw)
        self.role_model = Scorer.load(role_model, RFEATS) if isinstance(role_model, str) else role_model
        self.beta, self.role_delta = beta, role_delta
        self.role_flips = []
        self._drng = np.random.default_rng(dseed)

    def _roles(self, w):
        before = dict(self.role)
        super()._roles(w)                                       # teacher decides, applies, logs
        if self._drng.random() < self.beta:
            self.rlog[-1]["acted"] = "teacher"
            return
        for j, r in before.items():                             # undo the teacher's flip
            if self.role[j] != r:
                self.role[j] = r
                if hasattr(w, "set_role"):
                    w.set_role(j, r)
        Distilled._roles(self, w)                               # the learned choice (uses role_model, role_delta)
        self.rlog[-1]["acted"] = "learned"


class DaggerRoleOver(RO.RoleOver):
    """RoleOver(base) with DaggerRoleRollout as its role rollout."""

    def __init__(self, base, role_model, beta=0.0, dseed=0, **ro_kw):
        self.base = base
        self.ro = DaggerRoleRollout(role_model=role_model, beta=beta, dseed=dseed, **{**RO.VARIANTS["ro_roles"], **ro_kw})
        self.dlog = []

    @property
    def rlog(self):
        return getattr(self.ro, "rlog", [])

    @property
    def role_log(self):
        return self.ro.role_log
