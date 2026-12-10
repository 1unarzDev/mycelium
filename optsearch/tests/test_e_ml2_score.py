"""E-ML2 scorer on synthetic records (snap-121 review item 1): PASS, CLOSED, NOT SHOWN, INVALID, VOID (a)-(e) and
INCOMPLETE across both N. Small bootstrap and eval size (module constants) keep it light; numpy only."""
import json, os

import numpy as np
import pytest

from optsearch.learn import e_ml2 as M
from optsearch.learn import e_ml2_score as SC

CAMP, CODE, NE = "syn", "abc", 32
BASE = {"R0": 312.3318, "R1": 312.3318, "R2": 312.3318, "RP": 285.1243}
DET = "XLA_FLAGS --xla_gpu_deterministic_ops=true"


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(SC, "B_BOOT", 60)
    monkeypatch.setattr(SC, "N_EVAL", NE)


def base_j(arm):
    if arm[:2] in BASE:
        return BASE[arm[:2]]
    return BASE["R0"]                                         # R2c, M*, Q*: nominal unless a scenario moves them


def write(d, eff=None, roots=M.ROOTS["main"], drop=(), mutate=None, dup=None, noise=0.3, seed=0):
    """eff: {(N or None, arm): minutes added to J}; mutate(rec) edits one record dict in place."""
    rng = np.random.default_rng(seed)
    eff = eff or {}
    for N in M.NS:
        for arm in M.ARMS:
            for s in M.SITES:
                if (N, arm, s) in drop:
                    continue
                j = base_j(arm) + eff.get((N, arm), eff.get((None, arm), 0.0))
                tau = np.zeros((NE, 4))
                tau[:, 1] = j + rng.normal(0, noise, NE)
                rec = dict(study="E-ML2", campaign=CAMP, code_ref=CODE, N=N, arm=arm, site=s, roots=list(roots),
                           scale=1.0, keys_sha="k" + s, xla_flags=DET)
                if arm == "R0.P0":
                    rec["aa"] = dict(bitwise=True)
                if mutate:
                    mutate(rec)
                tag = f"eml2_{s}_N{N}_{arm}"
                with open(os.path.join(d, tag + ".json"), "w") as f:
                    json.dump(rec, f)
                np.savez(os.path.join(d, tag + ".npz"), tau=tau)
                if dup == (N, arm, s):
                    os.makedirs(os.path.join(d, "dup"), exist_ok=True)
                    with open(os.path.join(d, "dup", tag + ".json"), "w") as f:
                        json.dump(rec, f)
                    np.savez(os.path.join(d, "dup", tag + ".npz"), tau=tau + 1.0)


def score(d):
    return SC.main(str(d), str(d / "out.json"), CAMP, CODE)


def test_pass(tmp_path):
    write(tmp_path, {(None, "R2.P0"): -8.0, (None, "Mp"): 6.0})
    r = score(tmp_path)
    assert r["verdict"] == "gate1 PASS; gate2 PASS" and not r["void"]


def test_closed(tmp_path):
    write(tmp_path)
    r = score(tmp_path)
    assert r["verdict"] == "gate1 CLOSED; gate2 CLOSED"


def test_not_shown_needs_both_n(tmp_path):
    write(tmp_path, {(16, "R2.P0"): -8.0, (16, "Qm"): 6.0})      # N16 passes, N64 null -> neither PASS nor CLOSED
    r = score(tmp_path)
    assert r["gate1"] == "NOT SHOWN >= 5 min" and r["gate2"] == "NOT SHOWN >= 3 min"


def test_invalid(tmp_path):
    write(tmp_path, {(None, "R1.P0"): -40.0})                     # R1 beats the perfect sensor
    r = score(tmp_path)
    assert r["gate1"] == "INVALID" and r["per_N"][16]["invalid_roc"]


def test_void_a_aa(tmp_path):
    write(tmp_path, mutate=lambda r: r.update(aa=dict(bitwise=False)) if r["site"] == "E2b_olympic" and
          r["arm"] == "R0.P0" else None)
    r = score(tmp_path)
    assert r["verdict"] == "VOID" and any(v.startswith("(a)") for v in r["void"])


def test_void_b_c_reproduction(tmp_path):
    write(tmp_path, {(16, "RP.P0"): 20.0, (16, "R0.P0"): -20.0})
    r = score(tmp_path)
    assert {v[:3] for v in r["void"]} >= {"(b)", "(c)"}


def test_void_d_keys_and_roots(tmp_path):
    write(tmp_path, mutate=lambda r: r.update(keys_sha="other") if r["arm"] == "Mp" and r["site"] == "E1a_smokies"
          else None)
    assert any(v.startswith("(d) keys_sha") for v in score(tmp_path)["void"])
    d2 = tmp_path / "roots"
    d2.mkdir()
    write(d2)
    os.makedirs(d2 / "g0", exist_ok=True)
    rec = dict(study="E-ML2", campaign=CAMP, code_ref=CODE, N=16, arm="R0.P0", site="E1a_smokies", roots=[171, 172],
               scale=1.0, keys_sha="x", xla_flags=DET)
    with open(d2 / "g0" / "eml2_E1a_smokies_N16_R0.P0.json", "w") as f:
        json.dump(rec, f)
    np.savez(d2 / "g0" / "eml2_E1a_smokies_N16_R0.P0.npz", tau=np.zeros((NE, 4)))
    r = score(d2)
    assert r["verdict"] == "VOID" and any("G0" in v for v in r["void"])


def test_canary_roots_skipped_not_void(tmp_path):
    write(tmp_path)
    c = tmp_path / "canary"
    c.mkdir()
    write(c, roots=M.ROOTS["canary"], noise=5.0, seed=3)
    assert score(tmp_path)["verdict"] == "gate1 CLOSED; gate2 CLOSED"


def test_void_e_det(tmp_path):
    write(tmp_path, mutate=lambda r: r.update(xla_flags="") if r["N"] == 64 and r["arm"] == "Qp" else None)
    assert any(v.startswith("(e)") for v in score(tmp_path)["void"])


def test_incomplete_missing_and_differing_duplicate(tmp_path):
    write(tmp_path, drop={(64, "Mmc", "E6b_joshuatree")})
    r = score(tmp_path)
    assert r["verdict"] == "INCOMPLETE" and r["complete"] == {16: True, 64: False}
    assert r["incomplete_cells"] == [[64, "Mmc", "E6b_joshuatree"]]
    d2 = tmp_path / "dupcase"
    d2.mkdir()
    write(d2, dup=(16, "R2c", "E5a_newriver"))
    r = score(d2)
    assert r["verdict"] == "INCOMPLETE" and r["incomplete_cells"] == [[16, "R2c", "E5a_newriver"]]
