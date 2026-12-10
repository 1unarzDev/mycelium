"""Canary for the finals harness guards (results/scripts/eval_final.py guard_run / guard_job; W28).

Runs on dev only: no mission is flown and no site file is opened. Held-out sites appear only as ids (worldpack.sites
lists), and optsearch.world.site.load / numpy.load are patched to fail if anything tries to read a pack, so a guard that
let a wrong job through to make_world would fail this test instead of reading held-out data.
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "results", "scripts"))
import eval_final as EF                                              # noqa: E402


@pytest.fixture(autouse=True)
def no_site_reads(monkeypatch):
    from optsearch.world import site as S

    def boom(*a, **k):
        raise AssertionError(f"guard test opened site data: {a}")
    monkeypatch.setattr(S, "load", boom)
    monkeypatch.setattr(np, "load", boom)
    EF._SITES.clear()


def cfg(name, sites):
    return dict(EF.REG_DEFAULTS, name=name, sites=list(sites))


DEV = cfg("dev", EF.DEV_FOREST)


def heldout_one():
    return sorted(EF.heldout_ids())[0]


def test_dev_block_ok():
    assert EF.guard_run("dev_eval", range(650000, 650010), [DEV])["kind"] == "dev"
    assert EF.guard_run(None, range(650000, 650010), [DEV]) is None          # undeclared dev run on dev sites


def test_a_seed_outside_declared_block_raises():
    with pytest.raises(EF.GuardError, match="seeds outside"):
        EF.guard_run("dev_eval", [650000, 700001], [DEV])
    ho = cfg("fin", [heldout_one()])
    with pytest.raises(EF.GuardError, match="seeds outside"):
        EF.guard_run("finals_v1", [999999], [ho])
    with pytest.raises(EF.GuardError, match="unknown block"):
        EF.guard_run("nope", [650000], [DEV])


def test_b_fresh_block_refuses_dev_sites():
    with pytest.raises(EF.GuardError, match="dev sites"):
        EF.guard_run("finals_v1", [1000000, 1000001], [DEV])
    with pytest.raises(EF.GuardError, match="dev-sites"):                   # finals regime on dev forests (dry run)
        EF.guard_run("finals_v1", [1000000], [cfg("fin_N3R1", [heldout_one()])], dev_sites=True)


def test_b_finals_regime_with_dev_sites_resolves_dev_and_is_refused_under_finals():
    old = EF.DEV_SITES
    try:
        EF.DEV_SITES = True
        c = EF.regime_cfg("fin_N3R1", EF.REGIMES)                          # --dev-sites: the 6 dev forests
        assert c["sites"] == EF.DEV_FOREST
        with pytest.raises(EF.GuardError):
            EF.guard_run("finals_v1", [1000000], [c], dev_sites=True)
        assert EF.guard_run("dev_eval", [650001], [c], dev_sites=True)     # the dry run is a dev run
    finally:
        EF.DEV_SITES = old


def test_c_dev_block_refuses_heldout_site():
    with pytest.raises(EF.GuardError, match="held-out sites"):
        EF.guard_run("dev_eval", [650000], [cfg("mixed", EF.DEV_FOREST + [heldout_one()])])


def test_d_undeclared_run_refuses_heldout_and_fresh_seeds():
    with pytest.raises(EF.GuardError, match="no --block"):
        EF.guard_run(None, [650000], [cfg("x", [heldout_one()])])
    with pytest.raises(EF.GuardError, match="need --block finals_v1"):   # dev run cannot burn fresh seeds
        EF.guard_run(None, [1000005], [DEV])
    with pytest.raises(EF.GuardError, match="need --block finals_v1"):
        EF.guard_run("dev_eval", [1000005], [DEV])


def test_job_guard_in_worker_raises_before_world():
    """job_fn calls guard_job outside its try: a wrong job raises (stops the shard), never becomes an error row, and
    never reaches make_world (site.load is patched to fail)."""
    ho = heldout_one()
    bad = [dict(kind="blank", cfg=cfg("x", [ho]), seed=650000, pol="rule", prm={}, src="default"),           # (d)
           dict(kind="blank", cfg=cfg("x", [ho]), seed=650000, pol="rule", prm={}, src="d", block="dev_eval"),  # (c)
           dict(kind="real", cfg=DEV, seed=1000000, pol="rule", prm={}, src="d", block="finals_v1"),       # (b)
           dict(kind="real", cfg=cfg("x", [ho]), seed=650000, pol="rule", prm={}, src="d", block="finals_v1"),  # (a)
           dict(kind="bound", cfg=DEV, seed=1000003, thr=0.25)]                                            # fresh seed
    for j in bad:
        with pytest.raises(EF.GuardError):
            EF.job_fn(j)


def test_blocks_disjoint_and_fresh_reserved():
    bs = sorted((b["lo"], b["hi"], k) for k, b in EF.SEED_BLOCKS.items())
    for (lo1, hi1, k1), (lo2, hi2, k2) in zip(bs, bs[1:]):
        assert hi1 < lo2, f"blocks {k1} and {k2} overlap"
    assert EF.SEED_BLOCKS["finals_v1"]["kind"] == "fresh" and EF.SEED_BLOCKS["finals_v1"]["lo"] == 1000000
    assert EF.SEED_BLOCKS["fleet_fresh"]["kind"] == "fresh" and EF.SEED_BLOCKS["fleet_fresh"]["lo"] == 1010000


def test_arms_resolve():
    """rule_r is the ro_roles constructor; ladder / default / trivial arms take default knobs (no data opened)."""
    from optsearch.plan import rollout as RO, greedy as G, baselines as B
    prm, _ = EF.tuned_knobs("rule", use_tuned=False)
    p = EF.make_policy("rule_r", prm, extra="optsearch.plan.distill:FINAL_POLS")   # alias wins over the registry
    assert type(p) is RO.RolloutPlanner and p.dev_margin >= 1e17 and p.roles_on
    for pol in ("greedy_fleet", "greedy_ret", "rule_def"):
        k, src = EF.tuned_knobs(pol)
        assert src == "default"
        g = EF.make_policy(pol, k)
        assert type(g) is G.GreedyRate and g.claim_disc == 0.1 and g._ax
        assert (g.report, g.confirm, g.use_resp) == {"greedy_fleet": (False, False, False),
                                                      "greedy_ret": (True, False, False),
                                                      "rule_def": (True, True, True)}[pol]
    for pol in ("mow_under_def", "mow_above_def", "connected_def", "rendezvous_def", "returnrule_def"):
        k, src = EF.tuned_knobs(pol)
        assert src == "default"
        EF.make_policy(pol, k, pipe=EF.PIPE_FINAL)
    assert isinstance(EF.make_policy("mow_under_def", EF.tuned_knobs("mow_under_def")[0]), B.Lawnmower)
    assert isinstance(EF.make_policy("hover", {}), EF.Hover)
