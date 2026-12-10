"""S4 tests: F0 policies run unchanged on F1; determinism (I7); I14 / I15 on F1; g3 --tier f1 resolves F1.
CPU, < 2 GB. Needs 50 % products for E6b_joshuatree and E2b_olympic."""
import numpy as np
import jax
import pytest

from optsearch.f1 import env as E, rollout as RO, policies as PO, checks as CH
from optsearch.f1.world import build_world

SITE = "E2b_olympic"


@pytest.mark.parametrize("arm", ["rtr", "sbd", "chain", "proid", "decoupled", "oracle"])
def test_f0_arms_run_unchanged(arm):
    w = build_world(SITE, 50, "hashimoto", base="canopy", rf=(True, True, True))
    S = E.to_static(w)
    pp, fl = PO.make_config(arm, PO.arm_grid(arm, w.mobile)[0], w, 4, w.mobile)
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(0), 4))
    o = RO.run_batch(S, 4, keys, RO.stack([fl] * 4), RO.stack([pp] * 4), 120)
    assert np.all(np.isfinite(o["ret"])) and o["n_sweep"].sum() > 0


def test_I7_determinism():
    w = build_world(SITE, 50, "fast", base="clearing")
    S = E.to_static(w)
    pp, fl = PO.make_config("proid", PO.arm_grid("proid", True)[0], w, 4, True)
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(9), 6))
    a = RO.run_batch(S, 4, keys, RO.stack([fl] * 6), RO.stack([pp] * 6), 240)
    a2 = RO.run_batch(S, 4, keys, RO.stack([fl] * 6), RO.stack([pp] * 6), 240)
    b = RO.run_batch(S, 4, keys, RO.stack([fl] * 6), RO.stack([pp] * 6), 240, chunk=3)
    for k in a:
        assert np.array_equal(a[k], a2[k]), k                      # same call: bitwise
        if a[k].dtype.kind in "iub":
            assert np.array_equal(a[k], b[k]), k                   # outcomes: bitwise across chunkings
        else:
            assert np.allclose(a[k], b[k], rtol=1e-5, atol=1e-6), k  # float diagnostics: reduction order only


def test_I14_balanced_keys_on_f1():
    w = build_world(SITE, 50, "static")
    S = E.to_static(w)
    k = CH.balanced_keys(S, w.area_mass, 61, 256)
    sh = CH.in_area_share(S, k)
    assert CH.i14_ok(sh, w.area_mass, 256)[0]


def test_I15_found_given_in_area_nondecreasing_in_N():
    w = build_world("E6b_joshuatree", 50, "static", base="clearing")
    S = E.to_static(w)
    keys = CH.balanced_keys(S, w.area_mass, 62, 64)
    res = []
    for N in (2, 4, 8):
        pp, fl = PO.make_config("oracle", PO.arm_grid("oracle", False)[0], w, N, False)
        o = RO.run_batch(S, N, keys, RO.stack([fl] * 64), RO.stack([pp] * 64), 480)
        ia = o["in_area0"].astype(bool)
        res.append((o["tau"][ia, 1] >= 0).mean())
    assert res[1] >= res[0] - 0.1 and res[2] >= res[1] - 0.1, res


def test_g3_tier_f1_resolves_and_runs(monkeypatch):
    from optsearch.campaign import g3 as G3
    import optsearch.f1.env, optsearch.f1.world
    monkeypatch.setattr(G3, "TIER", "f1")
    assert G3.tier_mod("env") is optsearch.f1.env and G3.tier_mod("world") is optsearch.f1.world
    from optsearch.scripts import mve_a2 as A2
    saved = (A2.E, A2.build_world, A2.stack, A2.make_config, A2.arm_grid, A2.baseline_policy, A2.run_batch)
    try:
        G3.setup(log_bins=False)
        assert A2.E is optsearch.f1.env and A2.build_world is optsearch.f1.world.build_world
        w = optsearch.f1.world.build_world(SITE, 50, "static", base="clearing", rf=(True, True, True))
        kt = np.asarray(jax.random.split(jax.random.PRNGKey(4), 2))
        tune, ev = G3.rule_only_cell(w, 4, kt, kt)
        assert len(tune["sel"]) == 4 and all(np.isfinite(np.asarray(v["tau"])).all() for v in ev.values())
    finally:
        (A2.E, A2.build_world, A2.stack, A2.make_config, A2.arm_grid, A2.baseline_policy, A2.run_batch) = saved
        import optsearch.f0.rollout as RO0
        RO0.LOG_BINS = False
