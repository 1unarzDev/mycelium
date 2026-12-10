"""Addendum A1 analysis (freeze/MVE-A2.md): pool new eval blocks per site-cell; class-level two-stage bootstrap.
usage: python -m optsearch.scripts.mve_a2_add_analyze FETCHED_DIR ORIG_RAW OUT"""
import json, os, sys, glob, collections
import numpy as np
from optsearch.scripts.mve_a2_analyze import st, d_of, MET

RA = (25, 50, 100, 200)


def load(fetched):
    recs = []
    for f in glob.glob(os.path.join(fetched, "**", "cells.jsonl"), recursive=True):
        for l in open(f):
            d = json.loads(l)
            d["_npz"] = os.path.join(os.path.dirname(f), "cells",
                                     f"{d['site']}_{d['area']}_{d['motion']}_{d['N']}_{d['base']}_{d['rf']}_{d['layer']}_{d['tag']}.npz")
            recs.append(d)
    return recs


def site_arrays(recs, r, orig=None):
    """concatenate (tau, t_conf) of selected rule / oracle configs across blocks; checks selection equality."""
    tb, cb, to, co, sel = [], [], [], [], set()
    for d in recs:
        z = np.load(d["_npz"])
        row = d["rows"][r]
        sel.add((row["rule_cfg"], row["oracle_cfg"]))
        tb.append(z[row["rule_cfg"] + "|tau"][:, r]); cb.append(z[row["rule_cfg"] + "|t_conf"])
        to.append(z[row["oracle_cfg"] + "|tau"][:, r]); co.append(z[row["oracle_cfg"] + "|t_conf"])
    if orig is not None:
        z, row = orig
        rr = row["rows"][r]
        tb.append(z[rr["rule_cfg"] + "|tau"][:, r]); cb.append(z[rr["rule_cfg"] + "|t_conf"])
        to.append(z[rr["oracle_cfg"] + "|tau"][:, r]); co.append(z[rr["oracle_cfg"] + "|t_conf"])
    c = lambda x: np.concatenate(x).astype(float)
    return (c(tb), c(cb)), (c(to), c(co)), len(sel) == 1


def main(fetched, orig_raw, out, B=1000):
    recs = load(fetched)
    orig = {}
    for l in open(os.path.join(orig_raw, "cells.jsonl")):
        d = json.loads(l)
        k = (d["site"], d["area"], d["motion"], d["N"], d["base"], d["rf"], d["layer"])
        f = os.path.join(orig_raw, "cells", "_".join(map(str, k)) + ".npz")
        if k not in orig and os.path.exists(f):
            orig[k] = (np.load(f), d)
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for d in recs:
        by[(d["cls"], d["area"], d["motion"], d["N"], d["base"], d["rf"], d["layer"])][d["site"]].append(d)
    rng = np.random.default_rng(0)
    rows = []
    for key, sites in sorted(by.items()):
        for pooled in (False, True):
            for r in range(4):
                A = []
                same = True
                for s, ds in sorted(sites.items()):
                    ok_ = (s,) + key[1:]
                    a, b, sm = site_arrays(ds, r, orig.get(ok_) if pooled else None)
                    same &= sm
                    A.append((a, b))
                n = [len(a[0]) for a, b in A]
                site_pt = [d_of(st(*a, np.arange(k)), st(*b, np.arange(k))) for (a, b), k in zip(A, n)]
                pt = {m: float(np.nanmean([s[m] for s in site_pt])) for m in MET}
                Jb = float(np.mean([st(*a, np.arange(k))["J8h"] for (a, b), k in zip(A, n)]))
                bs = {m: [] for m in MET}
                for _ in range(B):
                    ss = rng.integers(0, len(A), len(A))
                    ds = []
                    for s in ss:
                        i = rng.integers(0, n[s], n[s])
                        ds.append(d_of(st(*A[s][0], i), st(*A[s][1], i)))
                    for m in MET:
                        bs[m].append(np.nanmean([x[m] for x in ds]))
                ci = {m: [float(np.nanpercentile(bs[m], 2.5)), float(np.nanpercentile(bs[m], 97.5))] for m in MET}
                resolved = {m: bool(ci[m][0] > 0 or ci[m][1] < 0 or (abs(ci[m][0]) <= (5 if m == "lat" else 0.05) and abs(ci[m][1]) <= (5 if m == "lat" else 0.05)))
                            for m in ("lat", "pdel30")}
                c, area, motion, N, base, rf, layer = key
                rows.append(dict(cls=c, area=area, motion=motion, N=N, base=base, rf=rf, layer=layer, r_a=RA[r],
                                 analysis="pooled_with_orig" if pooled else "primary_new_blocks", n_per_site=n,
                                 sites=sorted(sites), selection_identical_across_blocks=bool(same), est=pt, ci=ci,
                                 site_est=site_pt, J_best=Jb, pct=100 * pt["J8h"] / max(Jb, 1e-9), resolved=resolved))
    json.dump(dict(label="MVE-A2 addendum A1 (freeze/MVE-A2.md), exploratory", rows=rows),
              open(os.path.join(out, "addendum_A1.json"), "w"), indent=0, default=float)
    return rows


if __name__ == "__main__":
    rows = main(*sys.argv[1:4])
    for r in rows:
        if r["r_a"] == 50 and r["analysis"] == "primary_new_blocks":
            e, c = r["est"], r["ci"]
            print(r["cls"], r["motion"][:4], f"N{r['N']}", r["base"][:5], r["n_per_site"], f"dlat {e['lat']:+.1f} [{c['lat'][0]:+.1f},{c['lat'][1]:+.1f}]",
                  f"dP30 {e['pdel30']:+.3f} [{c['pdel30'][0]:+.3f},{c['pdel30'][1]:+.3f}]", f"H {e['J8h']:+.1f} [{c['J8h'][0]:+.1f},{c['J8h'][1]:+.1f}] {r['pct']:.1f}%",
                  "resolved", r["resolved"], "selsame", r["selection_identical_across_blocks"])
