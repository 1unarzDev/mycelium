"""E-ML2 code gaps G1/G2/G3/G6, light numpy-only checks (no rollouts; the bitwise rollout A/A and det compile are the
cluster test job's, learn/e_ml2.py `test`)."""
import ast, math, os
from typing import NamedTuple

import numpy as np

from optsearch.f1 import sensor as SE

ENV = os.path.join(os.path.dirname(__file__), "..", "f1", "env.py")


def _static_fields():
    tree = ast.parse(open(ENV).read())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Static")
    out = []
    for n in cls.body:
        if isinstance(n, ast.AnnAssign):
            dflt = None if n.value is None else ast.literal_eval(n.value)
            out.append((n.target.id, n.value is not None, dflt))
    return out


def _fake(rng, Bp=12, S=3):
    q = rng.uniform(0.0, 0.9, (Bp, S, 4))
    visb = rng.uniform(0.05, 1.0, Bp)
    visb[0] = 1.0                                              # one fully visible block: the clip binds there
    w = type("W", (), dict(q=q, visb=visb, lim=False))()
    fields = [f for f, _, _ in _static_fields()]
    St = NamedTuple("St", [(f, object) for f in fields])
    base = {f: np.zeros(1, np.float32) for f in fields}
    base.update({f: None for f, has, _ in _static_fields() if has})          # optional fields: None (default)
    base.update(lnq=SE.lnq_table(q, visb, SE_P()).astype(np.float32), q=q.astype(np.float32))
    return w, St(**base)


def SE_P():
    from optsearch.f0.params import F0Params
    return F0Params().p_conf


def _diff(a, b):
    out = []
    for f in a._fields:
        x, y = getattr(a, f), getattr(b, f)
        if (x is None) != (y is None) or (x is not None and not (np.asarray(x).dtype == np.asarray(y).dtype and
                                                                 np.array_equal(x, y))):
            out.append(f)
    return out


def test_static_has_sens_default_none():
    f = {n: (has, d) for n, has, d in _static_fields()}
    assert f["sens"] == (True, None) and f["cperf"] == (True, None)


def test_lnq_table_default_is_old_expression():
    rng = np.random.default_rng(0)
    q, visb = rng.uniform(0, 1, (40, 5, 4)), rng.uniform(0, 1, 40)
    old = np.log1p(-np.clip(q * 0.85 * np.asarray(visb, np.float64)[:, None, None], 0, 1 - 1e-7))
    assert np.array_equal(SE.lnq_table(q, visb, 0.85), old)
    assert np.array_equal(SE.lnq_table(q, visb, 0.85, clip=0.99), old)          # clip not binding -> same path


def test_only_intended_fields_change():
    w, S = _fake(np.random.default_rng(1))
    nom = SE.sensor_static(S, w, 0.85, 0.05, 0.85, 0.05)
    assert _diff(S, nom) == ["sens"]                                   # nominal lnq is bitwise the default lnq
    r2 = SE.sensor_static(S, w, 0.95, 0.03, 0.95, 0.03)
    assert set(_diff(S, r2)) <= set(SE.CHANGED_FIELDS) and "lnq" in _diff(S, r2)
    r2c = SE.sensor_static(S, w, 0.95, 0.03, 0.95, 0.03, lnq_pconf=0.85)
    assert _diff(S, r2c) == ["sens"]                                   # split arm: lnq held nominal
    assert np.array_equal(r2.sens, np.float32([0.95, 0.03, 0.95, 0.03, np.inf]))


def test_mp_clip_per_vfix():
    w, S = _fake(np.random.default_rng(2))
    p = 0.85 * 1.3
    mp = SE.sensor_static(S, w, p, 0.05, p, 0.05, clip=0.99)
    pce = np.minimum(p * w.visb, 0.99)
    want = np.log1p(-np.clip(w.q * pce[:, None, None], 0, 1 - 1e-7)).astype(np.float32)
    assert np.array_equal(mp.lnq, want)
    assert SE.clip_bind_share(w.visb, p, 0.99) == np.mean(p * w.visb > 0.99) > 0
    mpc = SE.sensor_static(S, w, p, 0.05, p, 0.05, clip=0.99, lnq_pconf=0.85)
    assert np.array_equal(mpc.lnq, S.lnq)


def test_bayes_table_default_and_belief():
    from optsearch.learn import g0_confirm as G
    t0 = G.bayes_table(1.0, 50.0)[0]
    assert np.array_equal(t0, G.bayes_table(1.0, 50.0, pconf=0.85, qconf=0.05)[0])
    assert not np.array_equal(t0, G.bayes_table(1.0, 50.0, pconf=0.95, qconf=0.03)[0])
    tc = G.bayes_table(1.0, 50.0, pconf=1.105, qconf=0.05, clip=0.99)[0]
    assert tc.shape == t0.shape and not np.array_equal(tc, t0)


def test_e_ml2_design_constants():
    from optsearch.learn import e_ml2 as M
    assert len(M.ARMS) == 19 and len(set(M.ARMS)) == 19
    for N in M.NS:
        assert sorted(a for g in M.GROUPS[N] for a in g) == sorted(M.ARMS)
    assert not {r for rr in M.ROOTS.values() for r in rr} & {r for rr in M.G0_ROOTS for r in rr}
    assert len(M.SITES) == 8 and set(M.G0_SITES) <= set(M.SITES)
    mp = M.spec("Mp")
    assert np.allclose(mp["tune"][:4], (1.105, 0.05, 1.105, 0.05)) and mp["eval"][:2] == (0.85, 0.05) and mp["eval"][4] == 0.99
    assert M.spec("Mpc")["eval"][5] == 0.85 and M.spec("Qm")["eval"][3] == 0.05 * 0.7
    mm = M.spec("Mm")
    assert mm["tune"] == (0.85 * 0.7, 0.05, 0.85 * 0.7, 0.05, math.inf, None)
    assert mm["eval"] == (0.85, 0.05, 0.85 * 0.7, 0.05, math.inf, None)
    qp = M.spec("Qp")
    assert qp["tune"] == (0.85, 0.05 * 1.3, 0.85, 0.05 * 1.3, math.inf, None)
    assert qp["eval"] == (0.85, 0.05, 0.85, 0.05 * 1.3, math.inf, None)
    mmc = M.spec("Mmc")
    assert mmc["tune"] == (0.85 * 0.7, 0.05, 0.85 * 0.7, 0.05, math.inf, 0.85)
    assert mmc["eval"] == (0.85, 0.05, 0.85 * 0.7, 0.05, math.inf, 0.85)
    assert {M.spec(a)["pd"] for a in ("Mp", "Mm", "Qp", "Qm", "Mpc", "Mmc", "R2c")} == {"P0"}
    assert M.spec("R2c")["tune"] == (0.95, 0.03, 0.95, 0.03, math.inf, 0.85)
    assert M.spec("RP.P1") == dict(kind="perf", pd="P1", tune=None, eval=None)
    assert M.det_line('a XLA_FLAGS="--xla_cpu_multi_thread_eigen=false --xla_gpu_force_compilation_parallelism=1" b') \
        .count("--xla_gpu_deterministic_ops=true") == 1
