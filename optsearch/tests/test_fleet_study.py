"""Fleet study launcher and analysis (results/scripts/fleet_study.py, fleet_analyse.py; SYSTEM §13).

Claims tested:
1. every cell's team parses, builds DroneSpecs whose cameras the airframe can carry, and aliased cells are not run;
2. eval_final job keys do not depend on a regime's policy list (stage B can run a subset and resume checkpoints);
3. the paired analysis recovers known differences and differences of differences, with a t-based 95 % CI;
4. remote base placement follows (seed // n_sites) % 2.
"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "results", "scripts"))

import fleet_study as FS  # noqa: E402
import fleet_analyse as FA  # noqa: E402


def test_cells_build_and_aliases(tmp_path):
    from optsearch.eval import fleet as FL
    from optsearch.world import detect as D, flight as F
    cs = FS.cells()
    assert not set(FS.ALIAS) & set(cs) and all(v in cs for v in FS.ALIAS.values())
    assert all(v in cs for v in FS.BLANK_FROM.values()) and all(cs[k]["modes"] == ["real"] for k in FS.BLANK_FROM)
    for name, c in cs.items():
        for sp in FL.make_team(c["team"]):
            af = F.CLASSES[sp.airframe]
            assert sp.role in af.roles, (name, sp)
            for cam in sp.cams:
                assert cam in D.CAMS and (af.cams_ok is None or af.tether is not None or cam in af.cams_ok), (name, cam)
    regs = FS.regimes_json(["rule", "ro_xcra"], str(tmp_path / "r.json"), only=("H1",), ro_hyps=("H3",))
    assert all(r["pols"][0] == "rule" and "ro_xcra" not in r["pols"] for r in regs.values())


def test_job_keys_independent_of_policy_list():
    import eval_final as EF
    from _pool import _key
    base = dict(team="4C", tmax=600, base="alt")
    j1 = EF.build_jobs({"c": dict(base, pols=["rule"])}, ["c"], ["x"], [760000], False, ["blank"])
    j2 = EF.build_jobs({"c": dict(base, pols=["rule", "ro_xcra"], modes=["blank"])}, ["c"], ["x"], [760000], False,
                       ["blank", "real"])
    k1 = {_key(j) for j in j1 if j.get("pol") == "rule"}
    k2 = {_key(j) for j in j2 if j.get("pol") == "rule"}
    assert k1 == k2 and len(k1) == 1
    assert not any(j["kind"] == "real" for j in j2)
    # remote base: (seed // n_sites) % 2, never seed % 2
    cfg = EF.regime_cfg("c", {"c": dict(base, tmax=60)})
    n = len(cfg["sites"])
    s0 = 760000 - 760000 % (2 * n)                                 # a block start: (s0 // n) even
    offs = {s: EF.make_world(cfg, s, blank=True)[2] for s in (s0, s0 + 1, s0 + n, s0 + n + 1)}
    assert offs[s0] is None and offs[s0 + 1] is None
    assert offs[s0 + n] == (1500.0, 0.0) and offs[s0 + n + 1] == (1500.0, 0.0)


def test_paired_contrasts():
    rng = np.random.default_rng(0)
    M, B = {}, {}
    for s in range(40):
        w = rng.normal(0.2, 0.05)                                   # shared world effect
        for g, eff in (("a_real", 0.03), ("a_none", 0.0), ("c_real", 0.08), ("c_none", 0.01)):
            M[("blank", g, "rule", s)] = dict(kind="blank", regime=g, pol="rule", seed=s, thr=0.25, site="x",
                                              pos_T=w + eff + rng.normal(0, 0.002))
    m, ci, n = FA.paired(M, B, ("c_real", "rule"), ("a_real", "rule"), "pos_T")
    assert n == 40 and abs(m - 0.05) < 0.003 and 0 < ci < 0.003
    m, ci, n = FA.paired(M, B, [(("c_real", "rule"), 1.0), (("c_none", "rule"), -1.0), (("a_real", "rule"), -1.0),
                                (("a_none", "rule"), 1.0)], None, "pos_T")
    assert abs(m - 0.04) < 0.003                                    # coordination value C - A = 0.07 - 0.03
