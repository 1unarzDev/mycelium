"""F1 invariants (plan 5.1) and the local part of NC5. CPU, one at a time, <= 2 GB:
  JAX_PLATFORMS=cpu PYTHONPATH=. pytest -q optsearch/tests/test_f1_invariants.py
Needs F1 products for E6b_joshuatree and E2b_olympic at the 50 % area (optsearch/f1/products/build.py).
Every number produced here is a dev-site, exploratory check, not a result.
"""
import functools
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from optsearch.f0 import env as E0, rollout as RO0, policies as PO0
from optsearch.f0.world import build_world as build_world0
from optsearch.f1 import env as E, rollout as RO, policies as PO
from optsearch.f1.world import build_world

N = 4
H = 480
SITE_OPEN, SITE_FOREST = "E6b_joshuatree", "E2b_olympic"


@functools.lru_cache(None)
def W(site=SITE_OPEN, motion="static", base="clearing", rf=(False, False, False), f0limit=False, area=50):
    return build_world(site, area, motion, base=base, rf=rf, f0limit=f0limit)


def cfg(arm, w, n=N, i=0, spd=1):
    pp, fl = PO.make_config(arm, PO.arm_grid(arm, w.mobile)[i], w, n, w.mobile, spd=spd)
    return jax.tree.map(jnp.asarray, pp), jax.tree.map(jnp.asarray, fl)


def run_steps(S, pp, fl, key, T, n=N, keep=False):
    st = E.reset(key, S, n, fl)
    ps = PO.init_pstate(n)
    stepj, polj, obsj = jax.jit(E.step), jax.jit(PO.baseline_policy), jax.jit(lambda S_, st_: E.observe(S_, E.public_view(st_)))
    hist = []
    for _ in range(T):
        a, ps = polj(pp, S, obsj(S, st), ps)
        st, _ = stepj(S, st, E.Act(*a))
        if keep:
            hist.append(st)
    return st, hist


def batch(w, arm, B, seed=0, n=N, i=0, Hh=H, spd=1):
    S = E.to_static(w)
    pp, fl = PO.make_config(arm, PO.arm_grid(arm, w.mobile)[i], w, n, w.mobile, spd=spd)
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(seed), B))
    return RO.run_batch(S, n, keys, RO.stack([fl] * B), RO.stack([pp] * B), Hh)


def silent(S):
    return S._replace(p_rr=jnp.zeros_like(S.p_rr), p_rb=jnp.zeros_like(S.p_rb), in_p_rr=jnp.zeros_like(S.in_p_rr),
                      in_p_rb=jnp.zeros_like(S.in_p_rb), pl_dd=jnp.full_like(S.pl_dd, 400.0),
                      pl_db=jnp.full_like(S.pl_db, 400.0))


# ------------------------------------------------------------------------------------------ F0-limit (NC5 local)
def test_lim_tables_equal_f0():
    w1 = W(SITE_FOREST, "hashimoto", "canopy", (True, True, True), f0limit=True)
    w0 = build_world0(SITE_FOREST, 50, "hashimoto", base="canopy", rf=(True, True, True))
    for f in ("rate", "p_rr", "p_rb", "p_sky", "P_tab", "decay", "G", "reg_xy", "vis", "prior0_grid"):
        assert np.array_equal(getattr(w1, f), getattr(w0, f)), f
    assert w1.lim and w1.Bp == w0.Rp and w1.q.shape == (w0.Rp, 1, 4)


@pytest.mark.parametrize("cell", [("hashimoto", "clearing", (False, False, False), "rtr"),
                                  ("fast", "canopy", (True, True, True), "sbd")])
def test_NC5_local_paired_f0_limit(cell):
    """Same keys, same config: F1 in F0-limit mode reproduces F0 episode by episode (most exactly; the full TOST
    equivalence test at N {4, 16, 64} runs in SIM-F1-bench)."""
    motion, base, rf, arm = cell
    B = 24
    w0 = build_world0(SITE_FOREST, 50, motion, base=base, rf=rf)
    w1 = W(SITE_FOREST, motion, base, rf, f0limit=True)
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(31), B))
    pp0, fl0 = PO0.make_config(arm, PO0.arm_grid(arm, w0.mobile)[0], w0, N, w0.mobile)
    pp1, fl1 = PO.make_config(arm, PO.arm_grid(arm, w1.mobile)[0], w1, N, w1.mobile)
    o0 = RO0.run_batch(E0.to_static(w0), N, keys, RO0.stack([fl0] * B), RO0.stack([pp0] * B), H)
    o1 = RO.run_batch(E.to_static(w1), N, keys, RO.stack([fl1] * B), RO.stack([pp1] * B), H)
    same = np.all(o0["tau"] == o1["tau"], axis=1) & (o0["t_find"] == o1["t_find"])
    assert same.mean() >= 0.9, same.mean()


# ------------------------------------------------------------------------------------------ I1
@pytest.mark.parametrize("site,motion", [(SITE_OPEN, "static"), (SITE_FOREST, "hashimoto")])
def test_I1_conservation(site, motion):
    w = W(site, motion)
    S = E.to_static(w)
    pp, fl = cfg("rtr", w)
    st, _ = run_steps(S, pp, fl, jax.random.PRNGKey(3), 90)
    bb = np.asarray(E.beliefs_blk(S, st.E, st.t))              # (M, Bp+1)
    assert np.allclose(bb.sum(-1), 1.0, atol=1e-5) and (bb >= 0).all()
    ob = E.observe(S, E.public_view(st))
    assert np.allclose(np.asarray(ob.belief).sum(-1), 1.0, atol=1e-5)
    assert np.asarray(st.E).sum() > 0                          # sweeps were booked


def test_I1_bruteforce_two_blocks():
    """Belief of a 2-block toy (S = 2 latent samples, 1 class) equals brute-force enumeration of Bayes."""
    q = np.array([[0.6, 0.1], [0.3, 0.0]])
    qw = np.array([[0.5, 0.5], [0.2, 0.8]])
    prior = np.array([0.4, 0.5, 0.1])                         # 2 blocks + outside
    C = np.array([3.0, 1.0])
    pc, vis = 0.85, np.array([1.0, 0.7])
    lnq1 = jnp.log1p(-jnp.asarray(q * pc * vis[:, None]))[..., None]
    S = E.Static(*([None] * len(E.Static._fields)))._replace(
        lqw=jnp.log(qw), lnq=jnp.concatenate([lnq1] * 4, -1), ppub=jnp.asarray(prior)[None])
    Cfull = jnp.stack([jnp.asarray(C), jnp.zeros(2)], -1)[None]        # (Nsrc=1, Bp=2, 2 classes)
    b = np.asarray(E.beliefs_blk(S, Cfull, 0, 1))
    lik = np.array([(qw[i] * (1 - q[i] * pc * vis[i]) ** C[i]).sum() for i in range(2)] + [1.0])
    ref = prior * lik / (prior * lik).sum()
    assert np.allclose(b, ref, atol=1e-6)


# ------------------------------------------------------------------------------------------ I17
def test_I17_negative_evidence_matches_truth_mc():
    """The likelihood every holder uses equals the truth model's P(no confirmed detection | n sweeps) for a static
    subject with persistent latent visibility (MC of the truth process, forest site, real q tables)."""
    w = W(SITE_FOREST, "static")
    S = E.to_static(w)
    rng = np.random.default_rng(0)
    qa, qwa, vis = np.asarray(w.q, np.float64), np.asarray(w.qw, np.float64), np.asarray(w.visb, np.float64)
    blocks = rng.choice(np.nonzero(w.blk_valid)[0], 6, replace=False)
    for b in blocks:
        for k, n in ((0, 3), (3, 5)):
            M = 200000
            s = rng.choice(qwa.shape[1], M, p=qwa[b] / qwa[b].sum())
            det = np.zeros(M, bool)
            for _ in range(n):
                hit = rng.random(M) < qa[b, s, k]
                conf = rng.random(M) < 0.85 * vis[b]
                det |= hit & conf
            p_mc = 1 - det.mean()
            Ct = np.zeros((1, w.Bp, 2))
            Ct[0, b, k // 2] = n                                 # count class = altitude band; q column k = 2 alt + spd
            L = float(np.exp(np.asarray(E._logL(S, jnp.asarray(Ct), k % 2))[0, b]))
            se = np.sqrt(p_mc * (1 - p_mc) / M)
            assert abs(L - p_mc) < 4 * se + 1e-4, (b, k, n, L, p_mc)


def test_I17_persistent_occlusion_saturates():
    """Persistent latent visibility (forest site): after many sweeps the undetected mass of heterogeneous blocks stays
    far above what independent per-pass draws at the same mean q would leave (Jensen; review item D)."""
    w = W(SITE_FOREST, "static")
    S = E.to_static(w)
    q = np.asarray(w.q, np.float64)[:, :, 1] * 0.85 * np.asarray(w.visb)[:, None]
    qw = np.asarray(w.qw, np.float64)
    het = np.nonzero(w.blk_valid & (q.std(1) > 0.1))[0]
    assert len(het) > 10
    n = 60
    Ct = np.zeros((1, w.Bp, 2))
    Ct[0, het, 0] = n                                            # low band at cruise (q column 1)
    L = np.exp(np.asarray(E._logL(S, jnp.asarray(Ct), 1))[0, het])
    L_indep = (1 - (qw[het] * q[het]).sum(1)) ** n
    assert np.all(L >= L_indep - 1e-6)
    assert np.median(L / np.maximum(L_indep, 1e-300)) > 100


# ------------------------------------------------------------------------------------------ I2 / I3 / I12
def test_I2_type_separation_and_shuffle():
    PRIV = ("subj_xy", "subj_hd", "subj_st", "subj_in", "obj_xy", "up", "zl", "subj_s", "subj_blk", "subj_strat", "e_field")
    assert not set(E.Public._fields) & set(PRIV + ("c", "cp", "E", "sbd", "tau"))
    w = W(SITE_FOREST, "hashimoto")
    S = E.to_static(w)
    pp, fl = cfg("proid", w)
    st, _ = run_steps(S, pp, fl, jax.random.PRNGKey(7), 40)
    st2 = st._replace(subj_xy=st.subj_xy + 3.0, subj_st=1 - st.subj_st, obj_xy=-st.obj_xy, subj_s=st.subj_s + 1,
                      subj_blk=st.subj_blk + 1, e_field=-st.e_field, c=st.c._replace(true=~st.c.true, human=~st.c.human),
                      cp=st.cp._replace(true=~st.cp.true, human=~st.cp.human), up=~st.up, zl=-st.zl)
    o1, o2 = E.observe(S, E.public_view(st)), E.observe(S, E.public_view(st2))
    for a, b in zip(o1, o2):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    ps = PO.init_pstate(N)
    a1, _ = PO.baseline_policy(pp, S, o1, ps)
    a2, _ = PO.baseline_policy(pp, S, o2, ps)
    assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a1, a2))
    leak = lambda st_: np.asarray(jnp.argmin(jnp.linalg.norm(S.reg_xy - st_.subj_xy, axis=1)))
    assert leak(st) != leak(st2)


def test_I3_base_changes_only_on_delivery():
    w = W(SITE_FOREST, "static")
    S = silent(E.to_static(w))
    pp, fl = cfg("rtr", w)
    st, hist = run_steps(S, pp, fl, jax.random.PRNGKey(11), 120, keep=True)
    prev, n_change = None, 0
    for s in hist:
        if prev is not None:
            moved = not np.array_equal(np.asarray(prev.E[N]), np.asarray(s.E[N]))
            kap_changed = not np.array_equal(np.asarray(prev.kap[N]), np.asarray(s.kap[N]))
            assert moved <= kap_changed
            if kap_changed:
                n_change += 1
                assert np.asarray(s.landed).any()             # F1: only a landed drone links to the base when silent
        prev = s
    assert n_change > 0
    s = hist[20]
    s2 = s._replace(E=s.E.at[:N].add(0.7))
    assert np.array_equal(np.asarray(E.beliefs_blk(S, s.E[N], s.t)), np.asarray(E.beliefs_blk(S, s2.E[N], s2.t)))
    assert s.E.dtype == jnp.float16                              # F1 counts are fp16 (F0-limit keeps fp32)


def test_I12_dispatch_isolation():
    w = W(SITE_FOREST, "static")
    S = silent(E.to_static(w))
    pp, fl = cfg("rtr", w)
    st, _ = run_steps(S, pp, fl, jax.random.PRNGKey(2), 30)
    act = E.Act(jnp.full(N, E.IDLE), jnp.zeros(N, jnp.int32), jnp.zeros(N, jnp.int32))
    st = st._replace(landed=jnp.zeros(N, bool), xy=jnp.full((N, 2), 2.0))
    planted = st.c._replace(id=st.c.id.at[0].set(999), active=st.c.active.at[0].set(True), llr=st.c.llr.at[0].set(20.0),
                            sig=st.c.sig.at[0].set(1), fix_t=st.c.fix_t.at[0].set(st.t), xy=st.c.xy.at[0].set(st.subj_xy))
    a, _ = E.step(S, st, act)
    b, _ = E.step(S, st._replace(c=planted, E=st.E.at[:N].add(2.0)), act)
    assert np.array_equal(np.asarray(a.tau), np.asarray(b.tau))


# ------------------------------------------------------------------------------------------ I4 / I8 / I9
@pytest.mark.parametrize("site,motion,spd", [(SITE_OPEN, "static", 1), (SITE_FOREST, "hashimoto", 0)])
def test_I4_reward_identity(site, motion, spd):
    out = batch(W(site, motion), "rtr", 16, spd=spd)
    assert np.array_equal(-out["ret"], RO.tau_censored(out, H))


def test_I8_physical_sanity():
    w = W(SITE_FOREST, "hashimoto")
    S = E.to_static(w)
    pp, fl = cfg("chain", w)
    st, hist = run_steps(S, pp, fl, jax.random.PRNGKey(5), 150, keep=True)
    xy = np.stack([np.asarray(s.xy) for s in hist])
    en = np.stack([np.asarray(s.energy) for s in hist])
    ld = np.stack([np.asarray(s.landed) for s in hist])
    assert (np.linalg.norm(np.diff(xy, axis=0), axis=2) <= 0.9 + 1e-4).all()           # no teleports (15 m/s)
    dE = np.diff(en, axis=0)
    assert (dE[~ld[1:]] <= 1e-6).all()                                                    # monotone while flying
    assert (en >= -1.0).all()                                                             # forced returns work
    alts = np.stack([np.asarray(s.alt) for s in hist])
    assert set(np.unique(alts)) <= {0, 1}


def test_I9_detection_rate_matches_q():
    """Binomial check: true detections per sweep over the subject's block (with no active candidate) vs the mean q of
    those sweeps (open site, static subject)."""
    out = batch(W(SITE_OPEN, "static"), "rtr", 64, seed=4)
    n, k, sq = out["n_sweep_hit"].sum(), out["n_true_hit"].sum(), out["sum_q_hit"].sum()
    assert n > 30
    se = np.sqrt(max(sq * (1 - sq / n), 1.0))
    assert abs(k - sq) < 4 * se, (n, k, sq)


def test_slow_search_speed_runs_and_costs_more_time_per_block():
    w = W(SITE_FOREST, "static")
    assert w.tsweep[0, 0] > w.tsweep[0, 1] and w.e_rel[0] != 1.0
