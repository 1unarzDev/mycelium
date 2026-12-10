"""C3a verdict from fetched screen jobs (frozen thresholds, PLAN D0136): keep a route cell if S_k >= 10 min (RMST cells)
or S_k >= 2 x MIE (psi cells), with the one-sided 95 % lower bound > 0. Pools sites by averaging per-site S (equal
weight) with a site-stratified bootstrap of the per-episode differences (raw npz), and reports per-site values.

  python -m optsearch.learn.c3a_verdict FETCH_DIR OUT_JSON
"""
import glob, json, os, sys
import numpy as np
from . import c3_routes as CR

RA = 1


def main(fetch, out_json):
    paths = [p for p in sorted(glob.glob(os.path.join(fetch, "**", "c3a_*_N16.json"), recursive=True))
             if json.load(open(p)).get("scale") == 1.0]                      # excludes the canary (scale 0.1)
    res = [json.load(open(p)) for p in paths]
    if not res:
        raise SystemExit("no c3a results found")
    cells = {}
    for r in res:
        site = r["site"]
        d = os.path.dirname([p for p in paths if os.path.basename(p) == f"c3a_{site}_N16.json"][0])
        for cid, c in r["cells"].items():
            z = np.load(os.path.join(d, f"c3a_{site}_N16_{c['world']}.npz"))
            rc = CR.RouteCfg(**c["route_cfg"])
            diff = CR.J_obj(z[f"{c['rule']}|tau"], rc, RA) - CR.J_obj(z[f"{c['twin']}|tau"], rc, RA)
            cells.setdefault(cid, {})[site] = dict(diff=diff, S=c["S"], rule=c["rule"], MIE=c.get("MIE_psi"),
                                                   psi=rc.psi_T is not None, n=len(diff))
    rng = np.random.default_rng(0)
    out = {}
    for cid, by in cells.items():
        sites = sorted(by)
        pt = float(np.mean([by[s]["diff"].mean() for s in sites]))
        bs = [np.mean([by[s]["diff"][rng.integers(0, by[s]["n"], by[s]["n"])].mean() for s in sites]) for _ in range(1000)]
        lo, hi, lb5 = (float(np.percentile(bs, q)) for q in (2.5, 97.5, 5))
        psi = by[sites[0]]["psi"]
        mie = float(np.mean([by[s]["MIE"] for s in sites])) if psi else None
        thr = 2 * mie if psi else 10.0
        keep = cid != "control" and cid != "all_rmst" and pt >= thr and lb5 > 0
        out[cid] = dict(S=pt, ci95=[lo, hi], lb95_one_sided=lb5, n_per_site={s: by[s]["n"] for s in sites},
                        units="psi-loss" if psi else "min", threshold=thr, MIE=mie, keep=bool(keep),
                        per_site={s: dict(S=by[s]["S"][0], ci95=by[s]["S"][1:3], rule=by[s]["rule"]) for s in sites},
                        sites_positive=int(sum(by[s]["S"][0] > 0 for s in sites)),
                        meaning=("K0: the rule's delivery delay vs the all-links-up twin (not a policy gap; the theorem's "
                                 "null is the learner's Delta_K0)") if cid == "control" else
                        "J(best rule) - J(its perfect-link twin, all links up from t = 0)")
    v = dict(cells=out, kept=[k for k, c in out.items() if c["keep"]],
             control_abs_le_2min=abs(out["control"]["S"]) <= 2 if "control" in out else None,
             wall_s={r["site"]: r["wall_s"] for r in res})
    json.dump(v, open(out_json, "w"), indent=1, default=float)
    for k, c in out.items():
        print(f"{k:9s} S {c['S']:8.3f} [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}] LB {c['lb95_one_sided']:.3f} "
              f"thr {c['threshold']:.3f} keep {c['keep']} pos {c['sites_positive']}/{len(c['per_site'])}")
    print("kept", v["kept"])


if __name__ == "__main__":
    main(*sys.argv[1:3])
