"""X2-bound-002: summarise the toy sweep and the F0 floor into results.json (verdict/provenance written by hand).

usage: python -m optsearch.bound.b3_analyze EXPDIR
"""
import json
import os
import sys

import numpy as np

VAR = ("B5", "B5_cfg", "B5_noteam", "B2_min", "B2_prob", "search_only")
VALID_CLAIMED = ("B5", "B5_cfg", "B5_noteam", "B2_min", "search_only")
# A2 robustness rollouts (os-mvea2-rob1, r_a = 50 m, 2048 balanced episodes, J8h +- se), canopy base, fast motion
F0_ARMS = {
    ("E5b_columbia", 16): dict(rule=(377.5, 3.9, "sbd:0"), mast=(367.6, 4.0, "chain:0"), oracle=(367.5, 4.0, "chain:0"),
                               rule_dlatP=78.5),
    ("E2b_olympic", 4): dict(rule=(461.6, 1.8, "sbd:1"), mast=(439.7, 2.6, "chain:0"), oracle=(439.7, 2.6, "chain:0"),
                             rule_dlatP=108.8),
}


def q(a):
    a = np.asarray(a, float)
    return dict(median=float(np.median(a)), p90=float(np.quantile(a, 0.9)), max=float(a.max()), min=float(a.min()))


def main(d):
    rows = json.load(open(os.path.join(d, "toy_sweep.json")))
    res = dict(toy=dict(n_rows=len(rows)), f0={})
    res["toy"]["valid_all"] = {v: all(r["valid"][v] for r in rows) for v in VAR}
    res["toy"]["violations"] = {v: [dict(prior=r["prior"], pd=r["pd"], r=r["r"], mode=r["mode"], f=r["f"],
                                         optimal=r["optimal"], bound=r["bounds"][v])
                                    for r in rows if not r["valid"][v]] for v in VAR}
    groups = {"pd1": [r for r in rows if r["pd"] == 1 and r["prior"] != "a3only"],
              "pd0.6": [r for r in rows if r["pd"] < 1],
              "single_cell": [r for r in rows if r["prior"] == "a3only"]}
    for gname, g in groups.items():
        if not g:
            continue
        res["toy"][gname] = {v: dict(gap_pct=q([r["gap_pct"][v] for r in g])) for v in VAR}
        for mode in ("fresh", "static"):
            gm = [r for r in g if r["mode"] == mode]
            if gm:
                res["toy"][gname][f"B5_gap_{mode}"] = q([r["gap_pct"]["B5"] for r in gm])
                res["toy"][gname][f"B5cfg_gap_{mode}"] = q([r["gap_pct"]["B5_cfg"] for r in gm])
    # share of the search-only gap that B5 closes
    g = groups["pd1"] + groups["pd0.6"]
    closed = [(r["bounds"]["B5"] - r["bounds"]["search_only"]) / (r["optimal"] - r["bounds"]["search_only"]) for r in g]
    closed_min = [(r["bounds"]["B2_min"] - r["bounds"]["search_only"]) / (r["optimal"] - r["bounds"]["search_only"])
                  for r in g]
    res["toy"]["share_of_searchonly_gap_closed"] = dict(B5=q(closed), B2_min=q(closed_min))
    res["toy"]["fa_effect"] = q([r["optimal"] for r in rows if r["f"] > 0])
    res["toy"]["rows"] = rows
    for (site, N), arms in F0_ARMS.items():
        f = os.path.join(d, f"f0_floor_{site}_N{N}.json")
        if not os.path.exists(f):
            continue
        fl = json.load(open(f))
        lcb = fl["lcb95"]
        out = dict(floor=fl, arms=arms, floor_lcb95=lcb, floor_mean=fl["lb_mean"])
        for a in ("rule", "mast", "oracle"):
            J = arms[a][0]
            out[f"cert_gap_{a}_pct"] = 100 * (J - lcb) / J
        res["f0"][f"{site}_N{N}"] = out
    json.dump(res, open(os.path.join(d, "results.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res["toy"].items() if k != "rows"}, indent=1, default=float)[:6000])
    for k, v in res["f0"].items():
        print(k, {kk: vv for kk, vv in v.items() if kk != "floor"})


if __name__ == "__main__":
    main(sys.argv[1])
