"""Addendum A2 analysis (freeze/MVE-A2.md): class-level paired-branch and conditional estimators, pass rules.
usage: python -m optsearch.scripts.mve_a2_rob_analyze FETCHED_DIR OUT_DIR"""
import glob, json, os, sys, collections
import numpy as np

H = 480
RA = (25, 50, 100, 200)
VARS = ("rule", "gate", "mast", "both")


def J(t):
    return np.where(t < 0, H, np.minimum(t, H)).astype(float)


def load(d):
    out = []
    for f in glob.glob(os.path.join(d, "**", "cells.jsonl"), recursive=True):
        for l in open(f):
            r = json.loads(l)
            r["_npz"] = os.path.join(os.path.dirname(f), "cells", f"rob_{r['site']}_{r['motion']}_{r['N']}.npz")
            out.append(r)
    seen, res = set(), []
    for r in out:
        k = (r["site"], r["motion"], r["N"])
        if k not in seen and os.path.exists(r["_npz"]):
            seen.add(k)
            res.append(r)
    return res


def site_stats(rec, z, ri, idx):
    """per-variant dlat_P, dlat_C, H_comm (J8h) on episode index set idx"""
    g = lambda k, f: z[f"{k}||{f}"]
    ok = rec["sel"]["oracle"][ri]
    to, co = g(ok, "tau")[idx, ri], g(ok, "t_conf")[idx]
    det_o = co >= 0
    lat_o = (J(to) - co)[det_o].mean() if det_o.any() else np.nan
    s = {}
    for v in VARS:
        k = f"{v}|{rec['sel'][v][ri]}"
        tr, cr, fr = g(k, "tau")[idx, ri], g(k, "t_conf")[idx], g(k, "t_find")[idx]
        tb = g(k + "|branch", "tau")[idx, ri]
        det = fr >= 0
        s[f"{v}_dlatP"] = (J(tr) - J(tb))[det].mean() if det.any() else np.nan
        dc = cr >= 0
        s[f"{v}_dlatC"] = ((J(tr) - cr)[dc].mean() if dc.any() else np.nan) - lat_o
        s[f"{v}_H"] = J(tr).mean() - J(to).mean()
    return s


def main(fetched, out, B=500):
    recs = load(fetched)
    groups = collections.defaultdict(list)
    for r in recs:
        groups[(r["cls"], r["motion"], r["N"])].append(r)
    rng = np.random.default_rng(0)
    rows = []
    for key, rs in sorted(groups.items()):
        zs = [dict(np.load(r["_npz"])) for r in rs]          # preload (npz members decompress on every access)
        n = [r["n_eval"] for r in rs]
        for ri in (1, 2, 3):
            pts = [site_stats(r, z, ri, np.arange(k)) for r, z, k in zip(rs, zs, n)]
            mets = list(pts[0])
            pt = {m: float(np.nanmean([p[m] for p in pts])) for m in mets}
            for v in ("gate", "mast", "both"):
                pt[f"{v}_removed_frac"] = 1 - pt[f"{v}_dlatP"] / pt["rule_dlatP"] if pt["rule_dlatP"] else np.nan
            bs = collections.defaultdict(list)
            for _ in range(B):
                ss = rng.integers(0, len(rs), len(rs))
                ps = [site_stats(rs[s], zs[s], ri, rng.integers(0, n[s], n[s])) for s in ss]
                for m in mets:
                    bs[m].append(np.nanmean([p[m] for p in ps]))
                rp = np.nanmean([p["rule_dlatP"] for p in ps])
                for v in ("gate", "mast", "both"):
                    bs[f"{v}_removed_frac"].append(1 - np.nanmean([p[f"{v}_dlatP"] for p in ps]) / rp if rp else np.nan)
            ci = {m: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for m, v in bs.items()}
            rows.append(dict(cls=key[0], motion=key[1], N=key[2], r_a=RA[ri], n_sites=len(rs), sites=[r["site"] for r in rs],
                             in_share_eval=[r["in_share_eval"] for r in rs], est=pt, ci=ci,
                             site_est=pts, sel=[r["sel"] for r in rs]))
    verdicts = []
    for r in rows:
        if r["r_a"] != 50:
            continue
        robust = r["est"]["gate_dlatP"] >= 10 and r["ci"]["gate_dlatP"][0] > 0
        fixable = r["est"]["mast_removed_frac"] >= 0.75
        verdicts.append(dict(cls=r["cls"], motion=r["motion"], N=r["N"], robust=bool(robust), operationally_fixable=bool(fixable),
                             rule_dlatP=r["est"]["rule_dlatP"], rule_dlatP_ci=r["ci"]["rule_dlatP"],
                             gate_dlatP=r["est"]["gate_dlatP"], gate_dlatP_ci=r["ci"]["gate_dlatP"],
                             mast_dlatP=r["est"]["mast_dlatP"], mast_removed_frac=r["est"]["mast_removed_frac"],
                             mast_removed_frac_ci=r["ci"]["mast_removed_frac"], both_dlatP=r["est"]["both_dlatP"]))
    json.dump(dict(label="MVE-A2 Addendum A2 (freeze/MVE-A2.md), exploratory", rows=rows, pass_rules=verdicts),
              open(os.path.join(out, "addendum_A2.json"), "w"), indent=0, default=float)
    return rows, verdicts


if __name__ == "__main__":
    rows, v = main(sys.argv[1], sys.argv[2])
    for r in rows:
        e, c = r["est"], r["ci"]
        print(r["cls"], r["motion"][:4], f"N{r['N']}", f"ra{r['r_a']}", " ".join(
            f"{x}:P{e[x + '_dlatP']:+.1f}[{c[x + '_dlatP'][0]:+.0f},{c[x + '_dlatP'][1]:+.0f}] C{e[x + '_dlatC']:+.1f}" for x in VARS),
            f"mast_removed {e['mast_removed_frac']:.2f}")
    print(json.dumps(v, indent=0, default=float))
