"""Tests for the SIM-F1-claims machinery: bound helpers, config/twin naming, analysis rules on synthetic rows.
CPU, < 1 GB, no products needed except where marked."""
import json
import numpy as np
import pytest

from optsearch.f1 import bound as BD, claims as CL, claims_analyze as CA
from optsearch.f1.snapshot import s1, stone_weights


def test_concave_majorant():
    x = np.linspace(0, 10, 101)
    y = np.minimum(x, 5.0) + 0.3 * np.sin(3 * x)                 # non-concave wiggles
    m = BD.concave_majorant(x, y)
    assert np.all(m >= y - 1e-12)
    assert np.all(np.diff(m, 2) <= 1e-9)                         # concave
    yc = np.sqrt(x)
    assert np.allclose(BD.concave_majorant(x, yc), yc, atol=1e-9)   # identity on concave input


def test_curve_bound_monotone_and_bounded():
    class W:                                                      # minimal stub: 2 regions
        pass
    F = np.array([[0.0, 0.1, 0.18, 0.24, 0.28, 0.30], [0.0, 0.2, 0.3, 0.35, 0.37, 0.38]])
    U = BD.curve_bound(None, 1, H=5, F=F, p=np.array([0.3, 0.4]))
    assert np.all(np.diff(U) >= -1e-12) and U[0] == 0 and U.max() <= 1.0


def test_s1_and_stone():
    assert abs(s1(4) - (1 - np.exp(-0.8844 * 2))) < 1e-12
    w = stone_weights(np.array([0.5, 0.3, 0.2]), np.array([0.1, 0.1, 0.1]), 10.0)
    assert np.isclose(w.sum(), 1.0) and w[0] >= w[1] >= w[2]


def test_twin_names_exist_in_config_grid():
    names = []
    from optsearch.scripts.mve_a2 import RULES
    from optsearch.f0.policies import arm_grid
    for arm in RULES:
        for gi, _ in enumerate(arm_grid(arm, True)):
            for spd in (0, 1):
                names += [f"{arm}:{gi}:s{spd}", f"oracle:{arm}{gi}:s{spd}"]
    rules = [n for n in names if not n.startswith("oracle")]
    for r in rules:
        a, g, sp = r.split(":")
        assert f"oracle:{a}{g}:{sp}" in names
    assert CL.FIXED_CFG in names and len(names) == 80


def _row(cid, **m):
    base = dict(r_a=50, Hc=[0, -1, 1, -0.5, 0.5], Hc_twin=[0, -1, 1, -0.5, 0.5], contact_rule=0.95, dlat=[0, -1, 1, -0.5, 0.5],
                J_rule=[100, 0, 0, 0, 0], J_rule_in=[80, 0, 0, 0, 0])
    base.update(m)
    return cid, dict(cell_id=cid, rows=[base, dict(base, r_a=200)])


def test_analysis_rules_on_synthetic_rows():
    sites = ["S1", "S2", "S3"]
    fr = dict(sites=sites, in_scope=["S1", "S2", "S3"], tipping=["S1"], edge_opt=-18.0, edge_pess=5.0,
              los_half={"S1": "los", "S2": "obstructed", "S3": "obstructed"})
    rows = {}
    for s in sites:
        for N, c in ((4, 0.80), (16, 0.95), (64, 0.99)):
            for suf in ("", "|obs+5"):
                k, v = _row(f"{s}|clearing|0|{N}|hashimoto|1{suf}#A", Hc=[1.0, 0.5, 1.5, 0.6, 1.4], contact_rule=c)
                rows[k] = v
        for m_ in ("hashimoto", "fast"):
            for blk in ("A", "B"):
                k, v = _row(f"{s}|d200|0|4|{m_}|1#{blk}", dlat=[30.0, 20, 40, 22, 38])
                rows[k] = v
            k, v = _row(f"{s}|d200|0|16|{m_}|1#A", dlat=[5.0, 2, 8, 2.5, 7.5]); rows[k] = v
        k, v = _row(f"{s}|d200|1|4|fast|1#A", dlat=[2.0, 0, 4, 0.5, 3.5], Hc=[12.0, 8, 16, 9, 15]); rows[k] = v
    v = CA.claim_i(rows, fr, {})
    assert v["nominal"]["i_a_pass"] and v["pessimistic_edge"]["i_a_pass"]
    assert v["nominal"]["i_b"]["pass_"]
    w3 = CA.claim_iii(rows, fr, None)
    assert w3["pass_"] and w3["share"] == 1.0
    assert w3["shrinks_with_N"]["pass_"] and w3["mast"]["ratio"] > 0.9 and w3["mast"]["cost_pass"]
    # a binding penalty below the 10 min materiality bar fails even with CI > 0
    for s in sites:
        for m_ in ("hashimoto", "fast"):
            for blk in ("A", "B"):
                rows[f"{s}|d200|0|4|{m_}|1#{blk}"]["rows"][0]["dlat"] = [4.0, 2, 6, 2.5, 5.5]
    assert not CA.claim_iii(rows, fr, None)["pass_"]


def test_hum_delay_arm_and_dose_response_on_synthetic_rows():
    """D0113: the hum_delay arm reports (iii) at both settings and flags a verdict change (Q-hum); the dose-response
    curve reads Hc_twin / dlat per (base, N, Delta) and the canopy - clearing contrast."""
    sites = ["S1", "S2", "S3"]
    fr = dict(sites=sites, in_scope=sites, tipping=["S1"], edge_opt=-18.0, edge_pess=5.0,
              los_half={"S1": "los", "S2": "obstructed", "S3": "obstructed"})
    rows = {}
    for s in sites:
        for m_ in ("hashimoto", "fast"):
            for blk in ("A", "B"):
                k, v = _row(f"{s}|d200|0|4|{m_}|1#{blk}", dlat=[30.0, 20, 40, 22, 38]); rows[k] = v
                k, v = _row(f"{s}|d200|0|4|{m_}|1{CA.HUM_SUF}#{blk}", dlat=[6.0, 1, 11, 2, 10]); rows[k] = v
        for N in (4, 16):
            for base, dl in (("d200", 20.0), ("clearing", 2.0)):
                for d in CA.DOSE:
                    suf = f"|dose{d:+g}"
                    k, v = _row(f"{s}|{base}|0|{N}|fast|1{suf}#A", dlat=[dl + d, 1, 99, 1.5, 98],
                                Hc_twin=[d / 2, 0, 0, 0, 0])
                    rows[k] = v
    h = CA.hum_delay_arm(rows, fr, {}, CA.claim_iii(rows, fr, None)["pass_"])
    assert h["iii"]["n_cells"] == 12 and not h["iii"]["pass_"] and h["iii"]["verdict_differs"] is True
    assert "Q-hum" in CA.qualifiers(dict(i=CA.claim_i(rows, fr, {}), iii={}, hum_delay=h))
    dr = CA.dose_response(rows, fr)
    assert np.isclose(dr["d200|N4|obs+30"]["link_gap"], 15.0) and np.isclose(dr["clearing|N16|obs+0"]["dlat"], 2.0)
    assert np.isclose(dr["canopy_minus_clearing_dlat|N4|obs+10"]["mean"], 18.0)
    assert dr["d200|N16|obs+20"]["n_sites"] == 3
