"""G3 section 8 regression tests (W3). Run on CPU, one at a time:
  JAX_PLATFORMS=cpu PYTHONPATH=. pytest -q optsearch/tests/test_g3.py -k <name>
Dev cells only; nothing here reads held-out packs (except item 8, which runs fwdcache through world.py)."""
import glob, json, os, tempfile
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from optsearch.f0 import env as E, rollout as RO
from optsearch.f0.checks import balanced_keys, stratified_prefix, in_area_share, i14_ok, key_hash
from optsearch.f0.policies import make_config, arm_grid
from optsearch.f0.world import build_world
from optsearch.campaign import g3 as G3

A1_DIR = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/os-mvea2-add1")


def _cell16(N=16, B=48, log=False):
    w = build_world("E5b_columbia", 75, "hashimoto", base="canopy", rf=(True, True, True))
    S = E.to_static(w)
    pp, fl = make_config("rtr", arm_grid("rtr", True)[0], w, N, True)
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(5), B))
    RO.LOG_BINS = log
    fn = RO.make_runner.__wrapped__(N, 480)
    o = jax.tree.map(np.asarray, fn(S, keys, RO.stack([fl] * B), RO.stack([pp] * B)))
    RO.LOG_BINS = False
    return o


# ---------------------------------------------------------------- 8.1 counters + contact bins
def test_81_bins_bitwise_and_sums():
    off, on = _cell16(log=False), _cell16(log=True)
    for k in off:
        assert np.array_equal(off[k], on[k]), k
    assert np.array_equal(on["conn_bins"].sum(1), on["conn_steps"])
    assert np.array_equal(on["fly_bins"].sum(1), on["fly_steps"])
    assert on["conn_bins"].dtype == np.int32


def test_81_no_overflow_N256_and_writers():
    w = build_world("E6b_joshuatree", 50, "static", rf=(True, True, True))
    S = E.to_static(w)
    N, B = 256, 2
    pp, _ = make_config("rtr", arm_grid("rtr", False)[0], w, N, False)
    fl = E.Flags(perfect=np.asarray(True), sbd=np.asarray(False))
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(1), B))
    fn = RO.make_runner.__wrapped__(N, 480)
    o = jax.tree.map(np.asarray, fn(S, keys, RO.stack([fl] * B), RO.stack([pp] * B)))
    assert o["fly_steps"].dtype == np.int32 and o["fly_steps"].max() > 32767        # would wrap in int16
    from optsearch.campaign import x4_regime as X4
    e = {k: o[k] for k in ("tau", "t_conf", "conn_steps", "fly_steps", "nfd", "in_area0")}
    tune = {"sel": {a: ["x"] * 4 for a in X4.RULES + ("oracle",)}}
    comp = X4.compact(tune, {"x": e})
    assert comp["rtr|fly_steps"].dtype == np.int32 and np.array_equal(comp["rtr|fly_steps"], o["fly_steps"])
    with tempfile.TemporaryDirectory() as d:
        G3.save_npz(os.path.join(d, "c.npz"), {"x": e})
        z = np.load(os.path.join(d, "c.npz"))
        assert z["x|fly_steps"].dtype == np.int32 and np.array_equal(z["x|fly_steps"], o["fly_steps"])


# ---------------------------------------------------------------- 8.2 cell runner reproduces an A1 cell
def test_82_runner_reproduces_A1_cell():
    """A1 cell E5b_columbia fast N=4 canopy rf on, original keys split(PRNGKey(11), 64) / split(PRNGKey(21), 2048)."""
    from optsearch.scripts import mve_a2 as A2
    kt = np.asarray(jax.random.split(jax.random.PRNGKey(11), 64))
    ke = np.asarray(jax.random.split(jax.random.PRNGKey(21), 2048))
    with tempfile.TemporaryDirectory() as d:
        G3.setup(log_bins=False)
        G3.hg31_site(d, "E5b_columbia", Ns=(4,), bases=("canopy",), motions=("fast",), gates=(1,), keys_override=(kt, ke))
        rec = json.loads(open(os.path.join(d, "hg31_rows.jsonl")).readline())
        z = np.load(os.path.join(d, "cells", "E5b_columbia_canopy_0_4_fast_1.npz"))
        w = build_world("E5b_columbia", 75, "fast", base="canopy", rf=(True, True, True))
        tune, best, ev, _ = A2.run_cell(w, 4, 64, 2048, tune_key=11, eval_key=21)
        assert rec["rule_sel"][1] == tune["sel"][best[1]][1] and rec["oracle_sel"][1] == tune["sel"]["oracle"][1]
        for k in (rec["rule_sel"][1], rec["oracle_sel"][1]):
            assert np.array_equal(z[f"{k}|tau"], ev[k]["tau"]) and np.array_equal(z[f"{k}|t_conf"], ev[k]["t_conf"])
        # against the stored A1 (Vast GPU) record: same selection and point estimate if CPU == GPU numerics
        a1 = [json.loads(l) for f in glob.glob(os.path.join(A1_DIR, "*", "cells.jsonl")) for l in open(f)]
        a1 = [r for r in a1 if r["site"] == "E5b_columbia" and r["motion"] == "fast" and r["N"] == 4 and r["base"] == "canopy"]
        if a1:
            r50 = [r for r in rec["rows"] if r["r_a"] == 50][0]
            json.dump(dict(a1_sel=a1[0]["tune_sel"]["oracle"][1], g3_sel=rec["oracle_sel"][1],
                           a1_dlat=a1[0]["rows"][1]["dlat"], g3_dlat=r50["dlat"]),
                      open("/tmp/g3_test_82_vs_A1_gpu.json", "w"), indent=1)


# ---------------------------------------------------------------- 8.3 nested key blocks
def test_83_nested_blocks_and_I14():
    S, m = G3.site_static("E2a_ncascades")
    big = G3.block("E2a_ncascades", 62, 2048, (S, m))
    rows = {tuple(k) for k in np.asarray(big)}
    for n in (1024, 512, 256, 64, 32):
        p = G3.block("E2a_ncascades", 62, n, (S, m))
        assert {tuple(k) for k in np.asarray(p)} <= rows                                 # nested
        assert np.array_equal(p, balanced_keys(S, m, 62, n, pool=G3.POOL))               # = balanced block of size n
        assert G3.i14_record(S, m, p)["ok"]
    assert len(key_hash(big)) == 64 and key_hash(big) == key_hash(np.array(big))


# ---------------------------------------------------------------- 8.4 arms off => defaults unchanged
def test_84_branch_and_gate_alone_off_is_default():
    w = build_world("E5b_columbia", 75, "hashimoto", base="canopy", rf=(True, True, True))
    S = E.to_static(w)
    N, B = 16, 32
    pp, fl = make_config("rtr", arm_grid("rtr", True)[0], w, N, True)
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(7), B))
    fn = RO.make_runner.__wrapped__(N, 480)
    a = jax.tree.map(np.asarray, fn(S, keys, RO.stack([fl] * B), RO.stack([pp] * B)))
    fl2 = E.Flags(perfect=np.asarray(fl.perfect), sbd=np.asarray(fl.sbd), branch=np.asarray(False))
    b = jax.tree.map(np.asarray, fn(S, keys, RO.stack([fl2] * B), RO.stack([pp] * B)))
    for k in a:
        assert np.array_equal(a[k], b[k]), k
    w3 = build_world("E5b_columbia", 75, "hashimoto", base="canopy", rf=(True, True, True, False, False, False))
    assert np.array_equal(np.asarray(E.to_static(w3).rf), np.asarray(S.rf))


# ---------------------------------------------------------------- 8.5 V1 and H-G3-2 runners
def test_85_v1_and_hg32():
    with tempfile.TemporaryDirectory() as d:
        G3.setup(log_bins=True)
        rec = G3.v1_site(d, "E6b_joshuatree", Ns=(4, 16), n=64)
        assert set(rec) >= {"V1", "I15", "byN"} and rec["byN"][16]["P8h_in"] >= rec["byN"][4]["P8h_in"] - 0.2
        G3.BUDGET32[4] = (8, 64)
        G3.BUDGET32[8] = (8, 64)
        G3.hg32_site(d, "E6b_joshuatree", Ns=(4, 8), motions=("hashimoto",), v1_ok=True)
        rows = [json.loads(l) for l in open(os.path.join(d, "hg32_rows.jsonl"))]
        assert len(rows) == 2 and all(0 <= r["c"] <= 1 and len(r["c_bins_30min"]) == 16 for r in rows)
        G3.setup(log_bins=False)


# ---------------------------------------------------------------- 8.6 H-G3-4 driver
def test_86_hg34_schema():
    with tempfile.TemporaryDirectory() as d:
        rows = G3.hg34_cells(d, [("E5b_columbia", "hashimoto", "canopy", "sbd", "binding", "16")], n_t=8, n_e=64)
        assert set(rows[0]) >= {"site", "role", "gap_bk", "dDa", "dDa_lo", "dDa_hi"}
        assert rows[0]["dDa_lo"] <= rows[0]["dDa"] <= rows[0]["dDa_hi"]


# ---------------------------------------------------------------- 8.7 H-G3-3
def test_87_hg33_schema_not_void():
    with tempfile.TemporaryDirectory() as d:
        G3.BUDGET31[16] = (8, 128)
        rows = G3.hg33_cells(d, ["E6b_joshuatree:clearing:16"], iters=40)
        G3.BUDGET31[16] = (64, 2048)
        r = rows[0]
        assert set(r) >= {"site", "N", "base", "gap_pct", "gap_lo", "gap_hi", "J_rule", "J_rule_se", "J_oracle", "J_oracle_se", "B2"}
        assert r["J_rule"] >= r["B2"] - 2 * r["J_rule_se"] - 1e-6        # not VOID


# ---------------------------------------------------------------- 8.8 forward-base cache through world.py
def test_88_fwdcache_matches_dev_cache():
    from optsearch.f0 import world as W
    dev = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/f0_bases/E6b_joshuatree_forward.npz")
    with tempfile.TemporaryDirectory() as d:
        old = W.staged_base_links.__defaults__
        try:
            G3.setup(bases_dir=d, log_bins=False)
            W.build_world.__defaults__[-1].clear() if isinstance(W.build_world.__defaults__[-1], dict) else None
            G3.fwdcache(["E6b_joshuatree"])
            a, b = np.load(os.path.join(d, "E6b_joshuatree_forward.npz")), np.load(dev)
            assert all(np.allclose(a[k], b[k]) for k in b.files)
        finally:
            W.staged_base_links.__defaults__ = old


# ---------------------------------------------------------------- 8.9 exporter
def test_89_export_schema(tmp_path):
    raw = tmp_path / "raw"
    (raw / "s").mkdir(parents=True)
    row = dict(site="E2a_ncascades", base="canopy", mast=0, N=16, motion="fast", gate=1, r_a=50, dlat=1, dlat_lo=0, dlat_hi=2,
               Hc=1, Hc_lo=0, Hc_hi=2)
    (raw / "s" / "hg31_rows.jsonl").write_text(json.dumps(dict(cell_id="x", rows=[row])) + "\n")
    (raw / "s" / "hg32_rows.jsonl").write_text(json.dumps(dict(site="E2a_ncascades", motion="static", N=4, c=0.9)) + "\n")
    (raw / "s" / "v1.jsonl").write_text(json.dumps(dict(site="E2a_ncascades", V1=True)) + "\n")
    inp = G3.export(str(tmp_path / "inputs.json"), str(raw), sites=["E2a_ncascades", "E6b_joshuatree"])
    assert set(inp) == {"hg31", "hg32", "hg33", "hg34", "v1", "near_sites", "rugged_sites"}
    assert inp["near_sites"] == ["E2c_rainier", "E5d_redriver"] and inp["rugged_sites"] == ["E2a_ncascades"]
    assert inp["hg31"][0]["dlat"] == 1 and inp["v1"] == {"E2a_ncascades": True}
