"""Cell-id cross-check between f1/claims.py (what the jobs write) and f1/claims_analyze.py (what the frozen analysis
reads): every id the analysis reads is produced, and every verdict-deciding (gating) id produced is read. Pure python
(no rollouts): the block functions are walked with a stubbed run_cell."""
import json, os
import numpy as np
import pytest

from optsearch.f1 import claims as CL, claims_analyze as CA

FREEZE = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "Docs", "Research", "optsearch", "experiments",
                      "SIM-F1-claims", "freeze_numbers", "freeze.json")


class Rec(dict):
    """dict that records every key looked up."""
    def __init__(self, *a):
        super().__init__(*a); self.seen = set()
    def get(self, k, d=None):
        self.seen.add(k); return super().get(k, d)
    def __contains__(self, k):
        self.seen.add(k); return super().__contains__(k)
    def __getitem__(self, k):
        self.seen.add(k); return super().__getitem__(k)


def walk():
    produced, gat = set(), set()

    class Fake(CL.Cell):
        def __init__(self, site, block):
            self.site, self.block, self.dry, self.done, self.oracle_store = site, block, False, set(), {}
        def get_oracle(self, key):
            return self.oracle_store.get(key)
        def run_cell(self, cid, N, motion, base, rf, oracle_key=None, reuse_oracle=None, extra=None, gating=False,
                     blocks=("A",), p1=None, need_oracle=False, check_oracle=False, **wkw):
            if need_oracle and reuse_oracle is None:
                return None
            for b in blocks:
                produced.add(f"{cid}#{b}")
                if gating and b != "canary":
                    gat.add(f"{cid}#{b}")
            if oracle_key is not None:
                self.oracle_store[oracle_key] = ("x", {})

    old = CL.nofa, CL.restore
    CL.nofa, CL.restore = (lambda: None), (lambda p0: None)
    try:
        for blk, site in CL.job_manifest():
            if blk == "f0":
                for N, m, base, rf in CL.F0_CELLS:
                    produced.add(CL.f0_cell_id(site, base, N, m)); gat.add(CL.f0_cell_id(site, base, N, m))
                continue
            CL.BLOCKS[blk](Fake(site, blk))
    finally:
        CL.nofa, CL.restore = old
    return produced, gat


def synth(cellid):
    m = dict(r_a=50, Hc=[1.0, 0, 2, 0.2, 1.8], Hc_twin=[1.0, 0, 2, 0.2, 1.8], dlat=[12.0, 5, 19, 6, 18], contact_rule=0.9,
             J_rule=[200.0, 0, 0, 0, 0], J_rule_in=[150.0, 0, 0, 0, 0])
    return dict(cell_id=cellid, rows=[m, dict(m, r_a=200)])


@pytest.mark.skipif(not os.path.exists(FREEZE), reason="freeze numbers not computed")
def test_ids_produced_and_read_match():
    produced, gating = walk()
    fr = json.load(open(FREEZE))
    CA.check_freeze(fr)
    rows = Rec({c: synth(c) for c in produced})
    bounds = {c.split("#")[0]: dict(B2=150.0, B2_in=120.0, U_curve=[1.0] * 481) for c in produced if "|nofa" in c}
    v = dict(edge_pess=fr["edge_pess"], edge_opt=fr["edge_opt"], i=CA.claim_i(rows, fr, {}), ii=CA.claim_ii(rows, fr, bounds),
             ii_link=CA.claim_ii_link(rows, fr, bounds), iii=CA.claim_iii(rows, fr, None), agreement=CA.agreement(rows, fr))
    v["hum_delay"] = CA.hum_delay_arm(rows, fr, bounds, v["iii"]["pass_"])
    v["pod"] = CA.pod_arm(rows, fr, bounds)
    v["dose_response"] = CA.dose_response(rows, fr)
    v["gate_base_did"] = CA.gate_base_did(rows, fr)
    v["ablation"] = CA.ablation(rows, fr, bounds)
    v["subsets"] = CA.subsets(rows, fr, bounds, v)
    table = CA.verdicts(v)
    read = {k for k in rows.seen if isinstance(k, str)}
    # the analysis tries a few ids that legitimately do not exist (e.g. clearing gate-off at forward); only ids it USES
    # must exist -> every rule here must be TESTED on the complete synthetic set
    assert v["i"]["nominal"]["i_a_pass"] is not None and v["i"]["pessimistic_edge"]["i_a_pass"] is not None
    assert v["ii"]["band"] is not None and v["ii_link"]["robust"] is not None
    assert v["iii"]["pass_"] is not None and v["iii"]["adverse_pass"] is not None and v["iii"]["hw915"]["pass_"] is not None
    assert v["hum_delay"]["iii"]["complete"] and all(x["flips"] is not None for x in v["pod"].values())
    assert v["agreement"]["i"]["q_los"] is not None and v["agreement"]["iii"]["q_los"] is not None
    assert all("status" not in r for r in v["ablation"].values())          # every ablation triple present
    assert all(d["n_sites"] == 15 for k, d in v["dose_response"].items() if k.startswith(("d200|", "clearing|")))
    # mast cells all run at the verdict-deciding budget so they pair with the no-mast oracle episode by episode; only
    # fast N = 4 decides (mast sub-rules), the others are reported
    paired_only = {c for c in gating if c.split("|")[2] == "1"
                   and not (c.split("|")[0] in CL.IN_SCOPE and c.split("|")[3:5] == ["4", "fast"])}
    unread = sorted(gating - read - paired_only)
    assert not unread, unread[:10]
    assert len(table) == 5
