"""Seed chaining (MVE-D): a learner run split into segments (checkpoint exported as <90 MB parts, restored by the
next segment from a different machine/checkpoint dir) is bitwise identical to the uninterrupted run."""
import glob, json, os
import numpy as np
import pytest
from optsearch.f0 import policies as PO
from optsearch.f0.world import build_world
from optsearch.learn import mve_d as D


def ns(out, **kw):
    a = dict(cell="E5b_75h_N16", arm="dec", seed=3, bc_steps=64, steps=4 * 4 * 8, envs=4, T=8, hidden=16, chunk=1,
             eval_key=99, n_eval=4)
    a.update(kw)
    return D.default_args("learn", out, **a)


@pytest.fixture
def tiny(monkeypatch):
    w = build_world("E1b_shenandoah", 75, "static")
    monkeypatch.setattr(D, "world", lambda cell: (w, 4))
    cfg = PO.arm_grid("rtr", False)[0]
    monkeypatch.setattr(D, "select_teacher", lambda S, w_, N, cell=None: ((dict(arm="rtr", **cfg), *PO.make_config("rtr", cfg, w_, N, False)), 0.0, 0))
    return w


def test_chain_resume_is_bitwise_equivalent(tiny, tmp_path, monkeypatch):
    full, chain = str(tmp_path / "full"), str(tmp_path / "chain")
    monkeypatch.setenv("CRANE_CHECKPOINT_DIR", str(tmp_path / "ck_full"))
    D.cmd_learn(ns(full))
    monkeypatch.setenv("CRANE_CHECKPOINT_DIR", str(tmp_path / "ck_seg1"))
    D.cmd_learn(ns(chain, max_updates_job=2))
    m1 = json.load(open(os.path.join(chain, "E5b_75h_N16", "chain_dec_s3.metrics.json")))
    assert m1["chain_done"] == 0 and m1["ppo_done"] == 2
    parts = glob.glob(os.path.join(chain, "E5b_75h_N16", "chain", "*.part*"))
    assert parts
    monkeypatch.setenv("CRANE_CHECKPOINT_DIR", str(tmp_path / "ck_seg2"))          # a different box
    D.cmd_learn(ns(chain, resume_from=os.path.join(chain, "E5b_75h_N16", "chain")))
    m2 = json.load(open(os.path.join(chain, "E5b_75h_N16", "chain_dec_s3.metrics.json")))
    assert m2["chain_done"] == 1 and m2["segment"] == 2
    a = np.load(os.path.join(full, "E5b_75h_N16", "learn_dec_s3.npz"))
    b = np.load(os.path.join(chain, "E5b_75h_N16", "learn_dec_s3.npz"))
    for k in a.files:
        assert np.array_equal(a[k], b[k], equal_nan=True), k
    import pickle
    pa = pickle.load(open(glob.glob(str(tmp_path / "ck_full" / "*.pkl"))[0], "rb"))["params"]
    pb = pickle.load(open(glob.glob(str(tmp_path / "ck_seg2" / "*.pkl"))[0], "rb"))["params"]
    import jax
    for x, y in zip(jax.tree_util.tree_leaves(pa), jax.tree_util.tree_leaves(pb)):
        assert np.array_equal(x, y)
