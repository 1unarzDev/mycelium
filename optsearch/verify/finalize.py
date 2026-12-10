"""Write provenance.json and verdict.json for X3-verify-001 from results.json (freeze outcome rules).

usage: python -m optsearch.verify.finalize RAW OSDIR
"""
import datetime as dt, hashlib, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
F0 = os.path.join(os.path.dirname(HERE), "f0")


def sha16(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def main(raw, osdir):
    res = json.load(open(os.path.join(osdir, "results.json")))
    P = res["pooled"]
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    wp = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/worldpacks/manifest.json")
    cells = [json.loads(l) for r in raw.split(":") for l in open(os.path.join(r, "cells.jsonl"))]
    prov = {
        "experiment": "X3-verify-001", "git_sha": sha + "+uncommitted",
        "git_state": "uncommitted (optsearch/verify, tests/test_verify.py untracked; optsearch/f0 untracked, W3 editing)",
        "sim_release": "F0-0.2", "realism_flags": [False, False, False], "base": "clearing",
        "f0_code_sha256_16": {f: sha16(os.path.join(F0, f)) for f in sorted(os.listdir(F0)) if f.endswith(".py")},
        "verify_code_sha256_16": {f: sha16(os.path.join(HERE, f)) for f in sorted(os.listdir(HERE)) if f.endswith(".py")},
        "worldpack_manifest_hash": hashlib.sha256(open(wp, "rb").read()).hexdigest(),
        "seed_block": {"tuning": "jax PRNGKey(31) split n_t", "eval": "jax PRNGKey(32) split n_e",
                       "diagnostics_seen_before_freeze": "PRNGKey(99)", "tests": "PRNGKey(5), (7), (9)"},
        "tier": "F0", "freeze_ref": "Docs/Research/optsearch/experiments/freeze/X3-verify-001.md", "cost_usd": 0,
        "hardware": "local RTX 4070 Ti SUPER (shared), XLA mem fraction 0.2, nice 15",
        "started": open(os.path.join(raw.split(":")[0], "started")).read().strip(),
        "finished": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "episodes": int(sum(c["episodes"] for c in cells)), "n_cells": len(cells),
        "raw": raw,
    }
    json.dump(prov, open(os.path.join(osdir, "provenance.json"), "w"), indent=1)

    def sig(x):
        return x[1][1] < 0
    o = P.get("oracle|lam19", {}).get("D")
    comm = {k: P[k]["D"] for k in P if k.endswith("|lam19") and not k.startswith("oracle")}
    # best comm rule = lowest mean tuned-B RMST over the (site, N) cells that every comm arm has (strongest baseline)
    c19 = [c for c in res["cells"] if c["lam"] == 19.0 and c["comm"] != "oracle"]
    keys = {k.split("|")[0]: {(c["site"], c["N"]) for c in c19 if c["comm"] == k.split("|")[0]} for k in comm}
    common = set.intersection(*keys.values()) if keys else set()
    BJ = {k: float(np.mean([c["arms"]["B"]["J8h"] for c in c19 if c["comm"] == k.split("|")[0]
                             and (c["site"], c["N"]) in common])) for k in comm}
    best = min(BJ, key=BJ.get) if comm else None
    h1 = [sig(o["J8h"]) if o else False, sig(comm[best]["J8h"]) if best else False]
    h1_out = "supports" if all(h1) else ("mixed" if any(h1) else "does not support")
    ratio = comm[best]["J8h"][0] / o["J8h"][0] if (o and best and o["J8h"][0] != 0) else None
    t16 = None
    tk = best.replace("|", "|") if best else None
    if best and "T" in P[best] and "J8h_N16" in P[best]["T"]:
        t16 = P[best]["T"]["J8h_N16"][0] - P[best]["D"]["J8h_N16"][0]
    h2 = (ratio is not None and 0.5 <= ratio <= 1.5) and (t16 is None or t16 >= -2.0)
    verdict = {
        "experiment": "X3-verify-001", "hypotheses": ["H1", "H2"], "valid": True, "label": "exploratory",
        "outcome": {"H1": h1_out, "H2": "supports" if h2 else "does not support"},
        "estimate": {"oracle_dRMST8h_min": o["J8h"][0] if o else None,
                     f"{best}_dRMST8h_min": comm[best]["J8h"][0] if best else None,
                     "oracle_per_found_min": o["per_found_min"][0] if o else None,
                     f"{best}_per_found_min": comm[best]["per_found_min"][0] if best else None,
                     "comm_over_oracle_gain_ratio": ratio, "T_minus_D_N16_min": t16},
        "ci": {"oracle_dRMST8h": o["J8h"][1] if o else None,
               f"{best}_dRMST8h": comm[best]["J8h"][1] if best else None,
               "oracle_per_found": o["per_found_min"][1] if o else None,
               f"{best}_per_found": comm[best]["per_found_min"][1] if best else None},
        "n": {"cells_per_arm": len(P.get("oracle|lam19", {}).get("cells", [])),
              "eval_worlds_per_cell": {"N16": 1024, "N64": 512}},
        "best_comm_rule_by_baseline_rmst": best, "baseline_rmst_sum_by_comm": BJ,
        "other_comm_arms": {k: {"dRMST8h": v["J8h"], "per_found": v["per_found_min"]} for k, v in comm.items()},
        "notes": "",
    }
    json.dump(verdict, open(os.path.join(osdir, "verdict.json"), "w"), indent=1)
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
