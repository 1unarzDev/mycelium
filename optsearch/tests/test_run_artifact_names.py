"""campaign/run.py sanitize_artifacts: every renamed artifact passes the coordinator's ART_NAME rule, the mapping is
bijective, and fetch-side restoration gives back the original names (os-f1-claims-2 incidents 256/257)."""
import json, os
from optsearch.campaign import run as RUN


def test_sanitize_and_restore(tmp_path):
    names = ["rows_E2b_olympic_dose.jsonl", "cells/E2d_trinity_clearing_0_16_fast_1_dose+0_A.npz",
             "cells/E2b_olympic_d200_0_4_fast_1_obs+11_low_A.npz", "cells/E2b_olympic_d200_0_4_fast_1_obs-17_W_A.npz",
             "oracles/E2b_olympic__d200_16_dose.npz", "cells/weird name#x.npz", "cells/" + "a" * 250 + "+.npz"]
    for n in names:
        p = tmp_path / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(n)
    m = RUN.sanitize_artifacts(str(tmp_path))
    for root, _, fs in os.walk(tmp_path):
        for f in fs:
            rel = os.path.relpath(os.path.join(root, f), tmp_path)
            assert RUN.ART_OK.match("artifacts/" + rel), rel
    assert set(m.values()) == {n for n in names if not RUN.ART_OK.match("artifacts/" + n)}
    assert len(set(m)) == len(m)                                     # injective
    for new, orig in m.items():                                      # restoration (fetch.py) gives the originals back
        assert (tmp_path / new).read_text() == orig
    assert json.load(open(tmp_path / "renamed.json")) == m
    assert m.get("cells/E2d_trinity_clearing_0_16_fast_1_dose_PLUS_0_A.npz") == "cells/E2d_trinity_clearing_0_16_fast_1_dose+0_A.npz"


def test_progress_patch_counts_chunks(capsys):
    """campaign/run.py heartbeat: the patched run_batch calls the original per chunk (same chunk size, so outputs are
    unchanged) and prints a growing RC-PROGRESS "done" per chunk; F1's rollout module is patched too."""
    import types
    import numpy as np
    calls = []
    mod = types.SimpleNamespace(run_batch=lambda S, N, k, f, p, H, chunk=None: (calls.append(len(k)), {"tau": np.asarray(k)})[1])
    cnt = [0]
    RUN._patch_rollout(mod, cnt)
    out = mod.run_batch(None, 4, np.arange(10), np.zeros(10), np.zeros(10), 5, chunk=4)
    assert calls == [4, 4, 2] and np.array_equal(out["tau"], np.arange(10))
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("RC-PROGRESS")]
    assert [json.loads(l.split(" ", 1)[1])["done"] for l in lines] == [1, 2, 3]


def test_patch_progress_covers_f1():
    from optsearch.f1 import rollout as RO1
    before = RO1.run_batch
    try:
        RUN.patch_progress()
        assert RO1.run_batch is not before
    finally:
        RO1.run_batch = before


def test_f1_heartbeat_patch_is_bitwise_identical():
    """The patched f1.rollout.run_batch (campaign/run.py heartbeat) gives bitwise the same outputs as the unpatched
    one: same chunking, same per-episode keys. Tiny F1 batch on CPU (E6b 50 % products, N = 4, 6 episodes, chunk 4)."""
    import jax
    import numpy as np
    from optsearch.f1 import env as E, rollout as RO1, policies as PO
    from optsearch.f1.world import build_world
    w = build_world("E6b_joshuatree", 50, "static", base="clearing", rf=(True, True, True))
    S = E.to_static(w)
    pp, fl = PO.make_config("rtr", PO.arm_grid("rtr", False)[0], w, 4, False)
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(7), 6))
    args = (S, 4, keys, RO1.stack([fl] * 6), RO1.stack([pp] * 6), 480)
    orig = RO1.run_batch
    a = orig(*args, chunk=4)
    try:
        RUN._patch_rollout(RO1, [0])
        b = RO1.run_batch(*args, chunk=4)
    finally:
        RO1.run_batch = orig
    assert set(a) == set(b)
    for k in a:
        assert np.array_equal(a[k], b[k]), k
