"""H-pair scorer (frozen with Docs/Research/optsearch/experiments/H-pair/prereg.md).

Per cell (effect[, profile], N): d_e = J(rule) - J(reference) per paired eval episode, J = min(tau*, 480) at r_a 50 m.
S = mean over sites of the site means (equal site weight). A cell is INCOMPLETE (no verdict) unless it has all 4 sites,
each with 1024 eval episodes at scale 1.
Gating looks: conf, mob_hiker, mob_dementia at N16 and N64 = 6 looks; one-sided Bonferroni alpha = 0.05 / 6.
LB = min(two-stage site-cluster bootstrap LB at alpha [resample sites, then episodes; 4000 draws, seed 0],
         t-interval LB on the 4 site means, 3 df, at alpha).
Gate per cell: S >= 20 min AND LB > 0. An effect passes if its gate is met at >= 1 N; S_mob passes if either profile
passes (both inside the 6-look correction). conf1 (t_conf = 1 reference) is reported only, never gating.

  python -m optsearch.learn.hpair_score FETCH_DIR OUT_JSON
"""
import glob, json, os, sys
import numpy as np

from scipy import stats

H, RA, GATE = 480, 1, 20.0
N_SITES, N_EVAL = 4, 1024
ALPHA = 0.05 / 6
GATING = ("conf", "mob_hiker", "mob_dementia")


def J(t):
    t = t[..., RA]
    return np.where(t >= 0, np.minimum(t, H), H).astype(float)


def main(fetch, out_json, B=4000):
    cells = {}
    for p in sorted(glob.glob(os.path.join(fetch, "**", "hpair_*.json"), recursive=True)):
        r = json.load(open(p))
        if tuple(r.get("roots", ())) != (151, 152):
            continue                                            # main key roots only (no canary / test)
        z = np.load(p[:-5] + ".npz")
        key = f"{r['effect']}{'_' + r['profile'] if r['effect'] == 'mob' else ''}_N{r['N']}"
        if r.get("scale", 1.0) != 1.0:
            continue
        cells.setdefault(key, {})[r["site"]] = dict(d=J(z["tau_rule"]) - J(z["tau_ref"]), rule=r["arms"]["rule"]["cfg"],
                                                    ref=r["arms"]["ref"]["cfg"], J_rule=r["J_rule"], J_ref=r["J_ref"])
    rng = np.random.default_rng(0)
    out = {}
    for k, by in sorted(cells.items()):
        sites = sorted(by)
        pt = float(np.mean([by[s]["d"].mean() for s in sites]))
        bs = []
        for _ in range(B):
            ss = rng.choice(sites, len(sites), replace=True)
            bs.append(np.mean([by[s]["d"][rng.integers(0, len(by[s]["d"]), len(by[s]["d"]))].mean() for s in ss]))
        lo, hi = (float(np.percentile(bs, q)) for q in (2.5, 97.5))
        lb_boot = float(np.percentile(bs, 100 * ALPHA))
        sm = np.array([by[s]["d"].mean() for s in sites])
        lb_t = float(sm.mean() - stats.t.ppf(1 - ALPHA, len(sm) - 1) * sm.std(ddof=1) / np.sqrt(len(sm))) \
            if len(sm) > 1 else float("nan")
        lb = min(lb_boot, lb_t)
        complete = len(sites) == N_SITES and all(len(by[s]["d"]) == N_EVAL for s in sites)
        gating = k.rsplit("_N", 1)[0] in GATING
        status = "INCOMPLETE" if not complete else ("PASS" if pt >= GATE and lb > 0 else "FAIL")
        out[k] = dict(S=pt, ci95=[lo, hi], lb_bonf=lb, lb_boot=lb_boot, lb_t=lb_t, status=status, gating=gating,
                      gate=bool(status == "PASS"), n_sites=len(sites),
                      n_per_site={s: len(by[s]["d"]) for s in sites},
                      per_site={s: dict(S=float(by[s]["d"].mean()), J_rule=by[s]["J_rule"], J_ref=by[s]["J_ref"],
                                        rule=by[s]["rule"], ref=by[s]["ref"]) for s in sites})
        print(f"{k:22s} S {pt:7.2f} [{lo:7.2f}, {hi:7.2f}] LB_bonf {lb:7.2f} {status} gating {gating}")
    eff = {}
    for k, c in out.items():
        e = k.rsplit("_N", 1)[0]
        if not c["gating"]:
            continue
        eff[e] = "PASS" if (eff.get(e) == "PASS" or c["status"] == "PASS") else \
            ("INCOMPLETE" if "INCOMPLETE" in (eff.get(e), c["status"]) else "FAIL")
    verdict = dict(S_conf=eff.get("conf"), S_mob="PASS" if "PASS" in (eff.get("mob_hiker"), eff.get("mob_dementia"))
                   else ("INCOMPLETE" if "INCOMPLETE" in (eff.get("mob_hiker"), eff.get("mob_dementia")) else "FAIL"))
    json.dump(dict(cells=out, effects=eff, verdict=verdict, gate_min=GATE, alpha_bonf=ALPHA), open(out_json, "w"),
              indent=1, default=float)
    print("effects:", eff, "verdict:", verdict)


if __name__ == "__main__":
    main(*sys.argv[1:3])
