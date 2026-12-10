"""C3 golden tests: route toggles at their defaults reproduce the plain F1 path bitwise; the fa toggle at the env value is
bitwise identical and restores P; the L-del wrapper in 'rule' mode (and greedy at init) reproduces f1.rollout bitwise."""
import numpy as np
import jax
try:                                   # boxes have no pytest: learn/c3_test.py calls these functions directly
    import pytest
except ImportError:
    pytest = None

SITE = "E5b_columbia"
N, B = 4, 4


def _plain(S, w, keys, name="sbd:0:s1"):
    from optsearch.f1.rollout import run_batch, stack
    from optsearch.learn.ldel import rule_config
    prm, fl = rule_config(w, N, name)
    pp = jax.tree.map(np.asarray, prm)
    ff = jax.tree.map(np.asarray, fl)
    return run_batch(S, N, keys, stack([ff] * len(keys)), stack([pp] * len(keys)), 480)


def _keys():
    return np.asarray(jax.random.split(jax.random.PRNGKey(5), B))


if pytest is not None:
    keys = pytest.fixture(scope="module")(_keys)


def test_default_routecfg_bitwise(keys):
    from optsearch.learn import c3_routes as CR
    from optsearch.f1.world import build_world
    from optsearch.f1 import env as E
    w0 = build_world(SITE, 75)
    S0 = E.to_static(w0)
    w1, S1 = CR.build(SITE, CR.RouteCfg())
    for a, b in zip(jax.tree.leaves(S0), jax.tree.leaves(S1)):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    o0, o1 = _plain(S0, w0, keys), _plain(S1, w1, keys)
    for k in ("tau", "t_conf", "t_find"):
        assert np.array_equal(o0[k], o1[k]), k


def test_fa_scope_identity_and_restore(keys):
    from optsearch.learn import c3_routes as CR
    from optsearch.f1 import env as E1
    from optsearch.f0.params import F0Params
    p_before = E1.P
    w, S = CR.build(SITE, CR.RouteCfg())
    o0 = _plain(S, w, keys)
    with CR.fa_scope(CR.RouteCfg(fa_rate=F0Params().fa_rate)):
        o1 = _plain(S, w, keys)
    assert np.array_equal(o0["tau"], o1["tau"]) and np.array_equal(o0["n_cand"], o1["n_cand"])
    with CR.fa_scope(CR.RouteCfg(fa_rate=0.0)):
        assert E1.P.fa_rate == 0.0
        o2 = _plain(S, w, keys)
    assert E1.P is p_before
    assert o2["n_cand"].sum() <= o0["n_cand"].sum()
    o3 = _plain(S, w, keys)
    assert np.array_equal(o0["tau"], o3["tau"])


def test_ldel_rule_and_init_greedy_bitwise(keys):
    import jax.numpy as jnp
    from optsearch.learn import c3_routes as CR, ldel as L
    w, S = CR.build(SITE, CR.cell_cfg("ii"))
    o0 = _plain(S, w, keys)
    prm, fl = L.rule_config(w, N)
    th = L.init_actor(jax.random.PRNGKey(0))
    sk = np.asarray(jax.random.split(jax.random.PRNGKey(1), B))
    ctx = (jnp.float32(0), jnp.float32(1))
    orl = L.run(S, N, keys, fl, prm, th, sk, ctx, "rule")
    og = L.run(S, N, keys, fl, prm, th, sk, ctx, "greedy")
    assert np.array_equal(o0["tau"], orl["tau"])
    assert np.array_equal(o0["tau"], og["tau"])


def test_named_cells():
    from optsearch.learn import c3_routes as CR
    assert CR.CONTROL.routes_on() == dict(i=False, ii=False, iii=False, v=False)
    for r, k in (("i", "i"), ("ii", "ii"), ("iii", "iii"), ("v", "v")):
        on = CR.cell_cfg(r).routes_on()
        assert on[k] and sum(on.values()) == 1, (r, on)
    assert all(CR.cell_cfg("all").routes_on().values())
