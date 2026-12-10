"""MVE-A2 Addendum A3 analysis (freeze/MVE-A2.md A3). usage: python -m optsearch.scripts.mve_a3_analyze RAWDIR OUT.json"""
import glob, json, os, sys, collections, itertools
import numpy as np

H = 480
RI = {50: 1, 200: 3}
ARMS = ["g0r0s0", "g1r0s0", "g0r1s0", "g0r0s1", "g1r1s0", "g1r0s1", "g0r1s1", "g1r1s1"]
A1 = {("E2", "fast"): 9.6, ("E2", "hashimoto"): 5.7, ("E5", "fast"): 33.2, ("E5", "hashimoto"): 10.0}
A2 = {("E2", "fast"): 10.3, ("E2", "hashimoto"): 3.2, ("E5", "fast"): 9.2, ("E5", "hashimoto"): -2.1}


def J(t):
    return np.where(t < 0, H, np.minimum(t, H)).astype(float)


def load(raw):
    recs = {}
    for f in glob.glob(os.path.join(raw, "**", "a3_rows.jsonl"), recursive=True):
        d = os.path.dirname(f)
        for l in open(f):
            r = json.loads(l)
            k = (r["site"], r["motion"], r["arm"], r["block"])
            if k in recs:
                continue
            z = dict(np.load(os.path.join(d, "cells", f"{r['site']}_{r['motion']}_{r['arm']}_{r['block'].replace(':', '-')}.npz")))
            r["_z"] = z
            recs[k] = r
    return recs


def arrays(r, ra):
    ri = RI[ra]
    z = r["_z"]
    rs, os_ = r["rule_sel"][ri], r["oracle_sel"][ri]
    return (z[f"{rs}|tau"][:, ri].astype(float), z[f"{rs}|t_conf"].astype(float),
            z[f"{os_}|tau"][:, ri].astype(float), z[f"{os_}|t_conf"].astype(float))


def stat(a, idx):
    tr, cr, to, co = (x[idx] for x in a)
    dr, do = cr >= 0, co >= 0
    lat = lambda t, c, d: (J(t) - c)[d].mean() if d.any() else np.nan
    return dict(dlat=lat(tr, cr, dr) - lat(to, co, do), H=J(tr).mean() - J(to).mean())


def main(raw, out, B=1000):
    rng = np.random.default_rng(0)
    recs = load(raw)
    sites = sorted({k[0] for k in recs})
    classes = {c: [s for s in sites if s.startswith(c)] for c in ("E2", "E5")}
    res = {"factorial": [], "stability": []}
    # ---------------- A3.1 factorial (block 71:72)
    for c, ss in classes.items():
        for mot in ("hashimoto", "fast"):
            for ra in (50, 200):
                arrs = {(s, arm): arrays(recs[(s, mot, arm, "71:72")], ra) for s in ss for arm in ARMS if (s, mot, arm, "71:72") in recs}
                if len(arrs) < len(ss) * len(ARMS):
                    continue
                n = {s: len(arrs[(s, ARMS[0])][0]) for s in ss}

                def summarize(sel_sites, idx):
                    v = {arm: {m: np.nanmean([stat(arrs[(s, arm)], idx[s])[m] for s in sel_sites]) for m in ("dlat", "H")} for arm in ARMS}
                    bit = lambda arm, i: int(arm[1 + 2 * i])
                    eff = {}
                    for m in ("dlat", "H"):
                        for i, f in enumerate(("gate", "refix", "sublink")):
                            eff[f"main_{f}_{m}"] = np.mean([v[a][m] for a in ARMS if bit(a, i)]) - np.mean([v[a][m] for a in ARMS if not bit(a, i)])
                        for (i, f), (j, g) in itertools.combinations(enumerate(("gate", "refix", "sublink")), 2):
                            eff[f"int_{f}x{g}_{m}"] = np.mean([v[a][m] * (1 if bit(a, i) == bit(a, j) else -1) for a in ARMS]) / 1.0
                        eff[f"gate_only_minus_none_{m}"] = v["g1r0s0"][m] - v["g0r0s0"][m]
                        eff[f"full_minus_realism_only_{m}"] = v["g1r1s1"][m] - v["g0r1s1"][m]
                    return v, eff
                pt_v, pt_e = summarize(ss, {s: np.arange(n[s]) for s in ss})
                bs = collections.defaultdict(list)
                for _ in range(B):
                    ssel = list(rng.choice(ss, len(ss)))
                    idx = {s: rng.integers(0, n[s], n[s]) for s in set(ssel)}
                    v, e = summarize(ssel, idx)
                    for arm in ARMS:
                        for m in ("dlat", "H"):
                            bs[f"{arm}_{m}"].append(v[arm][m])
                    for k, x in e.items():
                        bs[k].append(x)
                ci = {k: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))] for k, x in bs.items()}
                res["factorial"].append(dict(cls=c, motion=mot, r_a=ra, sites=ss,
                                             arms={arm: {m: dict(est=float(pt_v[arm][m]), ci=ci[f"{arm}_{m}"]) for m in ("dlat", "H")} for arm in ARMS},
                                             effects={k: dict(est=float(x), ci=ci[k]) for k, x in pt_e.items()}))
    # ---------------- A3.2 stability (full bundle g1r1s1, blocks)
    blocks = sorted({k[3] for k in recs if k[2] == "g1r1s1"})
    for c, ss in classes.items():
        for mot in ("hashimoto", "fast"):
            have = [b for b in blocks if all((s, mot, "g1r1s1", b) in recs for s in ss)]
            if not have:
                continue
            arrs = {(s, b): arrays(recs[(s, mot, "g1r1s1", b)], 50) for s in ss for b in have}
            per_block = {b: float(np.mean([stat(arrs[(s, b)], np.arange(len(arrs[(s, b)][0])))["H"] for s in ss])) for b in have}
            pooled = float(np.mean(list(per_block.values())))
            bs = []
            for _ in range(B):
                bsel = list(rng.choice(have, len(have)))
                vals = []
                for b in bsel:
                    ssel = rng.choice(ss, len(ss))
                    vals.append(np.mean([stat(arrs[(s, b)], rng.integers(0, len(arrs[(s, b)][0]), len(arrs[(s, b)][0])))["H"] for s in ssel]))
                bs.append(np.mean(vals))
            lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
            res["stability"].append(dict(cls=c, motion=mot, r_a=50, blocks=have, per_block_H=per_block, pooled_H=pooled, ci=[lo, hi],
                                         halfwidth=(hi - lo) / 2, between_block_sd=float(np.std(list(per_block.values()), ddof=1)) if len(have) > 1 else None,
                                         A1=A1[(c, mot)], A1_inside=bool(lo <= A1[(c, mot)] <= hi), A2=A2[(c, mot)], A2_inside=bool(lo <= A2[(c, mot)] <= hi)))
    json.dump(dict(label="MVE-A2 Addendum A3 (freeze/MVE-A2.md), exploratory", **res), open(out, "w"), indent=1, default=float)
    return res


if __name__ == "__main__":
    r = main(sys.argv[1], sys.argv[2])
    for f in r["factorial"]:
        if f["r_a"] == 50:
            e = f["effects"]
            print(f["cls"], f["motion"], "r50", " ".join(f"{a}:{f['arms'][a]['dlat']['est']:+.1f}" for a in ARMS),
                  "| main dlat gate %+.1f refix %+.1f sublink %+.1f" % (e["main_gate_dlat"]["est"], e["main_refix_dlat"]["est"], e["main_sublink_dlat"]["est"]))
    for s in r["stability"]:
        print(s["cls"], s["motion"], "pooled H %+.1f [%+.1f, %+.1f]" % (s["pooled_H"], *s["ci"]), "blocks", {k: round(v, 1) for k, v in s["per_block_H"].items()},
              "A1 in", s["A1_inside"], "A2 in", s["A2_inside"])
