"""SIM-4-largeN invariants (D0059): I14 seed-block balance, I15 monotone-N positive control, keep-cue Bayes."""
import math
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from optsearch.f0 import env as E
from optsearch.f0 import policies as PO
from optsearch.f0.checks import in_area_share, i14_ok
from optsearch.f0.params import F0Params
from optsearch.f0.rollout import run_batch, stack
from optsearch.f0.world import build_world
from optsearch.scripts.mve_a2 import block_keys

P = F0Params()


# ------------------------------------------------------------------ I14
def test_I14_seed_block_balance():
    w = build_world("E1a_smokies", 50, "static")
    S = E.to_static(w)
    # the X4 N=256 block is the documented failure: 0.31 vs prior 0.51 at n=64
    sh = in_area_share(S, block_keys(4102, 64))
    assert not i14_ok(sh, w.area_mass, 64)[0]
    # nested large blocks and the MVE-A/A2 blocks pass
    for root, n, nested in ((4102, 2048, True), (12, 384, False), (21, 2048, False), (2, 384, False)):
        sh = in_area_share(S, block_keys(root, n, nested))
        assert i14_ok(sh, w.area_mass, n)[0], (root, n, sh, w.area_mass)


def test_nested_keys_are_prefixes():
    a, b = block_keys(31, 64, True), block_keys(31, 1024, True)
    assert np.array_equal(a, b[:64])
    # jax threefry split is counter-based: the legacy split(root, n) is already a prefix of split(root, m > n)
    assert np.array_equal(block_keys(31, 64), block_keys(31, 128)[:64])


def test_balanced_keys_pass_I14():
    from optsearch.f0.checks import balanced_keys
    w = build_world("E1a_smokies", 50, "static")
    S = E.to_static(w)
    k = balanced_keys(S, w.area_mass, 4102, 64)
    assert len(k) == 64 and abs(in_area_share(S, k) - round(w.area_mass * 64) / 64) < 1e-9


# ------------------------------------------------------------------ I15
def test_I15_found_given_in_area_monotone_in_N():
    w = build_world("E1a_smokies", 50, "static")
    S = E.to_static(w)
    keys = block_keys(31, 48, nested=True)
    pf = []
    for N in (4, 16, 64):
        pp, _ = PO.make_config("rtr", PO.arm_grid("rtr", False)[0], w, N, False)
        fl = E.Flags(perfect=np.asarray(True), sbd=np.asarray(False))
        o = run_batch(S, N, keys, stack([fl] * len(keys)), stack([pp] * len(keys)), P.H, chunk=48)
        ia = o["in_area0"]
        pf.append(float((o["tau"][ia, 1] >= 0).mean()))
    n_in = int(ia.sum())
    tol = 1.96 * math.sqrt(0.25 / max(n_in, 1))
    assert all(b >= a - tol for a, b in zip(pf, pf[1:])), pf
    assert pf[-1] > pf[0], pf


# ------------------------------------------------------------------ keep-cue
def test_keep_cue_posterior_matches_bayes():
    """Monte Carlo brute force: objects are real with prior pi; a real/false object passes a confirm w.p. p_c/q_c.
    Among cues that FAIL one confirm, the empirical P(real) must equal sigmoid(logit(pi) + log((1-p_c)/(1-q_c))),
    which is exactly the llr the env keeps under keep_cue."""
    rng = np.random.default_rng(0)
    for pi in (0.05, 0.3, 0.7):
        n = 400000
        real = rng.random(n) < pi
        passed = np.where(real, rng.random(n) < P.p_conf, rng.random(n) < P.q_conf)
        emp = real[~passed].mean()
        llr = math.log(pi / (1 - pi)) + math.log((1 - P.p_conf) / (1 - P.q_conf))
        assert abs(emp - 1 / (1 + math.exp(-llr))) < 0.004, (pi, emp)


def _planted(keep, fail=True):
    w = build_world("E6b_joshuatree", 75, "static", rf=(False, False, False, keep))
    S = E.to_static(w)
    N = 2
    fl = E.Flags(jnp.asarray(False), jnp.asarray(False))
    st = E.reset(jax.random.PRNGKey(0), S, N, fl)
    xy = jnp.array([1.0, 1.0])
    obj = jnp.array([1.0, 1.0]) if not fail else jnp.array([3.0, 3.0])     # object far from the fix -> confirm fails
    c = st.c._replace(id=st.c.id.at[0].set(5), active=st.c.active.at[0].set(True), llr=st.c.llr.at[0].set(-1.0),
                      xy=st.c.xy.at[0].set(xy), true=st.c.true.at[0].set(False))
    st = st._replace(c=c, obj_xy=st.obj_xy.at[0].set(obj), xy=st.xy.at[0].set(xy), landed=st.landed.at[0].set(False),
                     conf_prog=st.conf_prog.at[0].set(P.t_conf - 1), energy=jnp.full(N, 30.0))
    act = E.Act(jnp.array([E.CONFIRM, E.IDLE]), jnp.zeros(N, jnp.int32), jnp.zeros(N, jnp.int32))
    st2, _ = E.step(S, st, act)
    return st2


def test_keep_cue_keeps_and_downweights():
    Lcf = math.log((1 - P.p_conf) / (1 - P.q_conf))
    s_keep = _planted(True)
    s_drop = _planted(False)
    assert bool(s_keep.c.active[0]) and not bool(s_drop.c.active[0])
    assert abs(float(s_keep.c.llr[0]) - (-1.0 + Lcf)) < 1e-5
    assert abs(float(s_drop.c.llr[0]) - (-1.0 + Lcf)) < 1e-5


def test_keep_cue_drops_when_negligible():
    w = build_world("E6b_joshuatree", 75, "static", rf=(False, False, False, True))
    assert E.KEEP_CUE_DROP_LLR < math.log(0.01)


# ------------------------------------------------------------------ D0058 robustness flags
def test_mast_parks_drone0_over_base():
    w = build_world("E2a_ncascades", 75, "hashimoto", base="canopy", rf=(True, True, True, False, False, True))
    S = E.to_static(w)
    N = 4
    pp, fl = PO.make_config("rtr", PO.arm_grid("rtr", True)[0], w, N, True)
    pp, fl = jax.tree.map(jnp.asarray, pp), jax.tree.map(jnp.asarray, fl)
    st = E.reset(jax.random.PRNGKey(1), S, N, fl)
    ps = PO.init_pstate(N)
    for t in range(90):
        obs = E.observe(S, E.public_view(st))
        a, ps = PO.baseline_policy(pp, S, obs, ps)
        st, _ = E.step(S, st, E.Act(*a))
        if t > 3:
            assert np.allclose(np.asarray(st.xy[0]), np.asarray(S.base_xy)) and int(st.alt[0]) == 1
            assert not bool(st.landed[0]) and float(st.energy[0]) == P.endurance
    assert float(st.E[0, 0].sum()) == 0.0                       # the mast never searched


def _gate_world(gate):
    w = build_world("E6b_joshuatree", 75, "static", rf=(False, True, False, False, gate, False))
    S = E.to_static(w)
    N = 2
    S = S._replace(p_rr=jnp.zeros_like(S.p_rr), p_rb=jnp.zeros_like(S.p_rb))     # radio silence: only SBD
    fl = E.Flags(jnp.asarray(False), jnp.asarray(True))
    st = E.reset(jax.random.PRNGKey(0), S, N, fl)
    subj = jnp.array([1.0, 1.0])
    c = st.c._replace(id=st.c.id.at[0].set(7), active=st.c.active.at[0].set(True), llr=st.c.llr.at[0].set(4.0),
                      sig=st.c.sig.at[0].set(1), xy=st.c.xy.at[0].set(subj), fix_t=st.c.fix_t.at[0].set(0),
                      true=st.c.true.at[0].set(True))
    st = st._replace(c=c, subj_xy=subj, subj_in=jnp.asarray(True), subj_st=jnp.asarray(2), xy=st.xy.at[0].set(subj),
                     landed=jnp.zeros(N, bool), energy=jnp.full(N, 30.0), ver_id=st.ver_id.at[0].set(7),
                     ver_pass=st.ver_pass.at[0].set(True))
    S = S._replace(p_sky=jnp.ones_like(S.p_sky))
    act = E.Act(jnp.array([E.TRACK, E.IDLE]), jnp.zeros(N, jnp.int32), jnp.zeros(N, jnp.int32))
    for _ in range(3):
        st, _ = E.step(S, st, act)
    return st


def test_verified_id_gate():
    assert int(_gate_world(True).tau[1]) > 0          # verified candidate + side-channel coordinate -> dispatch
    assert int(_gate_world(False).tau[1]) < 0         # imagery gate alone blocks it


def test_branch_identical_until_first_detection():
    w = build_world("E5b_columbia", 75, "hashimoto", base="canopy", rf=(True, True, True, False, False, False))
    S = E.to_static(w)
    N = 8
    pp, fl = PO.make_config("rtr", PO.arm_grid("rtr", True)[0], w, N, True)
    pp = jax.tree.map(jnp.asarray, pp)
    runs = []
    for br in (False, True):
        f = E.Flags(jnp.asarray(False), jnp.asarray(False), jnp.asarray(br))
        st = E.reset(jax.random.PRNGKey(3), S, N, f)
        ps = PO.init_pstate(N)
        hist = []
        for t in range(200):
            obs = E.observe(S, E.public_view(st))
            a, ps = PO.baseline_policy(pp, S, obs, ps)
            st, _ = E.step(S, st, E.Act(*a))
            hist.append((int(st.t_find), np.asarray(st.xy).copy(), np.asarray(st.up).copy()))
        runs.append(hist)
    tf = next((i for i, h in enumerate(runs[0]) if h[0] >= 0), None)
    end = tf if tf is not None else len(runs[0])
    for i in range(end):
        assert np.array_equal(runs[0][i][1], runs[1][i][1]) and np.array_equal(runs[0][i][2], runs[1][i][2])


# ------------------------------------------------------------------ MVE-A2 A3.1 gate-isolation fault
def test_rf_flags_names_map_to_env_indices():
    assert E.rf_flags(gate=1) == (False, True, False, False, False, False)
    assert E.rf_flags(refix=1, sublink=1) == (True, False, True, False, False, False)      # the old 'gate_alone' arm
    assert E.rf_flags(gate=1, refix=1, sublink=1)[:3] == (True, True, True)


def _run_gate(arm, gate, keys):
    w = build_world("E5b_columbia", 75, "fast", base="canopy", rf=E.rf_flags(gate=gate, refix=1, sublink=1))
    S = E.to_static(w)
    pp, fl = PO.make_config(arm, PO.arm_grid(arm, True)[0], w, 16, True)
    return run_batch(S, 16, keys, stack([fl] * len(keys)), stack([pp] * len(keys)), P.H, chunk=len(keys))


def test_gate_is_inert_without_side_channel_and_acts_with_it():
    """Why the mislabelled arm equalled the bundle in 6/14 G3 cells: the imagery gate only touches side-channel
    reports, so a non-SBD rule gives bitwise-identical outcomes with the gate on or off; an SBD rule does not."""
    keys = block_keys(5, 64)
    a, b = _run_gate("rtr", 1, keys), _run_gate("rtr", 0, keys)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    c, d = _run_gate("sbd", 1, keys), _run_gate("sbd", 0, keys)
    assert not np.array_equal(c["tau"], d["tau"])
