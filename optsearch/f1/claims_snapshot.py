"""SIM-F1-claims (i-c) snapshot driver: writes the SNAP input of f1/claims_analyze.py, {site: {"4"|"16"|"64": c_mc}}.

NOT FROZEN (added 2026-12-05, push6h W1; needs orchestrator approval before its output gates (i-c)). The prereg
(section 2 (i-c), section 7) names the input "snapshot.json: {site: {N: c_mc}} (f1/snapshot.py on nominal worlds)" but
froze no driver. This file only builds the world and calls the frozen f1/snapshot.c_mc with its defaults
(64 snapshots, seed 0, sigma 6 dB); it computes nothing itself.

World = the (i) primary cell's nominal world, as f1/claims.py builds it: area 75 %, motion hashimoto (the (i) cells'
motion; ppub depends on it), base clearing, realism bundle rf = claims.RF_ON, mesh arm, offset 0, nominal foliage
(P1.foliage_nominal = "W"), no hum_delay. c_mc reads only the planner-computable tables of that world (pl_dd, pl_db,
ppub, rate, mapl), never a truth draw.

  python -m optsearch.f1.claims_snapshot OUT_JSON SITE [SITE ...]     (held-out sites need OPTSEARCH_EVAL_TOKEN=D0096)
Resumable: sites already in OUT_JSON are skipped; OUT_JSON is rewritten after every site.
"""
import json, os, sys


def site_cmc(site):
    from optsearch.f1 import claims as CL, snapshot as SN
    from optsearch.f1.world import build_world
    w = build_world(site, 75, "hashimoto", base="clearing", rf=CL.RF_ON)
    return {str(N): float(c) for N, c in SN.c_mc(w).items()}


def main(out, sites, progress=None):
    res = json.load(open(out)) if os.path.exists(out) else {}
    for s in sites:
        if s not in res:
            res[s] = site_cmc(s)
            json.dump(res, open(out, "w"), indent=1, sort_keys=True)
        if progress:
            progress(s)
    json.dump(res, open(out, "w"), indent=1, sort_keys=True)
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:], progress=lambda s: print(f"snapshot {s}", flush=True))
