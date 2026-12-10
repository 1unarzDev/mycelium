"""--tier flag in campaign/g3.py (D0088): the default tier "f0" must leave F0 behaviour unchanged.

The reference is the pre-flag g3.py, read from the snapshot refs by its git blob sha (refs/optsearch/snap-9).
Run on CPU, one at a time:  JAX_PLATFORMS=cpu PYTHONPATH=. pytest -q optsearch/tests/test_g3_tier.py
"""
import importlib.util, os, subprocess, sys, tempfile
import numpy as np
import jax
import pytest

from optsearch.campaign import g3 as G3

PRE_TIER_BLOB = "dcd34bd3cede45c970a49fc01c2296d29b11089c"
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


def _load_reference():
    try:
        src = subprocess.run(["git", "-C", REPO, "cat-file", "-p", PRE_TIER_BLOB], capture_output=True, check=True).stdout
    except Exception:
        pytest.skip("pre-flag g3.py blob not available")
    d = tempfile.mkdtemp()
    p = os.path.join(d, "g3_pre_tier.py")
    open(p, "wb").write(src)
    spec = importlib.util.spec_from_file_location("g3_pre_tier", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_default_tier_resolves_f0_modules():
    import optsearch.f0.env, optsearch.f0.world, optsearch.f0.rollout, optsearch.f0.checks, optsearch.f0.policies
    assert G3.TIER == "f0"
    assert G3.tier_mod("env") is optsearch.f0.env
    assert G3.tier_mod("world") is optsearch.f0.world
    assert G3.tier_mod("rollout") is optsearch.f0.rollout
    assert G3.tier_mod("checks") is optsearch.f0.checks
    assert G3.tier_mod("policies") is optsearch.f0.policies


def test_setup_f0_keeps_mve_a2_bindings():
    from optsearch.scripts import mve_a2 as A2
    import optsearch.f0.env, optsearch.f0.world, optsearch.f0.rollout
    G3.setup(log_bins=False)
    assert A2.E is optsearch.f0.env
    assert A2.build_world is optsearch.f0.world.build_world
    assert A2.stack is optsearch.f0.rollout.stack
    assert A2.run_batch is optsearch.f0.rollout.run_batch


def test_f0_only_commands_refuse_other_tiers(monkeypatch):
    monkeypatch.setattr(G3, "TIER", "f1")
    with pytest.raises(SystemExit):
        G3.hg33_cells("/nonexistent", [])
    with pytest.raises(SystemExit):
        G3.hg34_cells("/nonexistent", [])
    with pytest.raises(SystemExit):
        G3.fwdcache([])


def test_cli_has_tier_flag_default_f0():
    src = open(G3.__file__).read()
    assert 'ap.add_argument("--tier", default="f0"' in src


def test_rule_only_cell_and_block_bitwise_vs_pre_flag():
    """Same keys, same world: the flagged runner (default tier) equals the pre-flag runner bitwise."""
    ref = _load_reference()
    from optsearch.f0.world import build_world
    site = "E6b_joshuatree"
    G3.KEYFILE = ref.KEYFILE = None
    Sm = G3.site_static(site)
    Sm_ref = ref.site_static(site)
    assert np.array_equal(np.asarray(Sm[0].prior_logit), np.asarray(Sm_ref[0].prior_logit)) and Sm[1] == Sm_ref[1]
    kt = G3.block(site, G3.ROOT_TUNE, 32, Sm)[:4]
    assert np.array_equal(kt, ref.block(site, ref.ROOT_TUNE, 32, Sm_ref)[:4])
    ke = kt
    w = build_world(site, 75, "static", base="clearing", rf=(True, True, True))
    a_tune, a_ev = G3.rule_only_cell(w, 4, kt, ke)
    b_tune, b_ev = ref.rule_only_cell(w, 4, kt, ke)
    assert a_tune == b_tune
    assert a_ev.keys() == b_ev.keys()
    for k in a_ev:
        for f in a_ev[k]:
            assert np.array_equal(np.asarray(a_ev[k][f]), np.asarray(b_ev[k][f])), (k, f)
