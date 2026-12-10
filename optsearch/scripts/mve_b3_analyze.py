"""MVE-B3 analysis: B3.1 (H10 vs strongest decoupled family), B3.2 (N=3 vs N=2), B3.3 (H1(b) rules).
usage: python -m optsearch.scripts.mve_b3_analyze OS_EXPERIMENTS_DIR   -> MVE-B3/results/b3_summary.json, figure"""
import collections, glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

E = sys.argv[1]
B2, B3 = f"{E}/MVE-B2/results", f"{E}/MVE-B3/results"


def jl(pattern):
    out = {}
    for fn in glob.glob(pattern):
        for l in open(fn):
            r = json.loads(l)
            out[r["cid"]] = r
    return out


def stats(v):
    v = np.asarray(v, float)
    if not len(v):
        return None
    return dict(n=int(len(v)), median=round(float(np.median(v)), 2), p90=round(float(np.percentile(v, 90)), 2),
                max=round(float(v.max()), 2), frac_ge3=round(float((v >= 3).mean()), 3),
                frac_ge10=round(float((v >= 10).mean()), 3))


def realistic(r):
    m = r["mech"]
    if m == "M1":
        return r["phi_mob"] == 0.3
    if m == "M2":
        return r["f"] == 0.1
    return m in ("M4", "M124")


rows = {c: r for c, r in jl(f"{B2}/rows_*.jsonl").items() if not r.get("posthoc")}
rel = jl(f"{B2}/decrelay_*.jsonl")
rel.update(jl(f"{B3}/decrelay_*.jsonl"))
S = {}
# ---------- B3.1 ----------
per = collections.defaultdict(list)
for c, r in rows.items():
    fam = min(r["decoupled"], rel[c]["decoupled_relay"]) if c in rel else None
    if fam is None:
        continue
    r["decfam"] = fam
    r["gap_decfam"] = 100 * (fam - r["optimal"]) / fam
    per[r["mech"]].append(r)
cover = {m: f"{len(v)}/{sum(1 for r in rows.values() if r['mech'] == m)}" for m, v in per.items()}
real = [r for v in per.values() for r in v if realistic(r)]
go = [m for m, v in per.items() if any(realistic(r) for r in v)
      and np.mean([r["gap_decfam"] >= 10 for r in v if realistic(r)]) >= 0.25]
allv = [r["gap_decfam"] for v in per.values() for r in v]
S["B3.1"] = dict(coverage=cover,
                 per_mech={m: dict(gap_vs_decfamily=stats([r["gap_decfam"] for r in v]),
                                   max_steps=round(max(r["decfam"] - r["optimal"] for r in v), 3)) for m, v in per.items()},
                 realistic=stats([r["gap_decfam"] for r in real]), all=stats(allv),
                 outcome="go" if go else ("kill" if real and max(r["gap_decfam"] for r in real) < 3 else "narrow"),
                 top=[dict(cid=r["cid"], mech=r["mech"], prior=r["prior"], gap=round(r["gap_decfam"], 2))
                      for r in sorted(real, key=lambda r: -r["gap_decfam"])[:5]])
# ---------- B3.2 ----------
n3 = jl(f"{B3}/n3_rows.jsonl")
pairs = collections.defaultdict(list)
for c, r3 in n3.items():
    r2 = rows.get(c)
    if r2 is None or c not in rel:
        continue
    fam2 = min(r2["decoupled"], rel[c]["decoupled_relay"])
    g2 = 100 * (fam2 - r2["optimal"]) / fam2
    pairs[r3["mech"]].append(dict(cid=c, real=realistic(r2), g2=g2, g3=r3["gap_vs_decfamily_pct"],
                                  b2=r2["gap_pct"], b3=r3["gap_pct"], o2=100 * (r2["optimal"] - r2["oracle"]) / r2["optimal"],
                                  o3=r3["opt_vs_oracle_pct"], v2=r2["optimal"], v3=r3["optimal"],
                                  dec2=r2["gap_vs_decoupled_pct"], dec3=r3["gap_vs_decoupled_pct"],
                                  s3=r3["gap_vs_decfamily_steps"], arg3=r3["decoupled_relay_arg"], bc3=r3["best_comparator"]))
b32 = {}
for m, v in pairs.items():
    b32[m] = dict(n=len(v), gap_decfam_N2=stats([x["g2"] for x in v]), gap_decfam_N3=stats([x["g3"] for x in v]),
                  delta_median=round(float(np.median([x["g3"] - x["g2"] for x in v])), 2),
                  gap_best_N2=stats([x["b2"] for x in v]), gap_best_N3=stats([x["b3"] for x in v]),
                  gap_decoupled_norelay_N2=stats([x["dec2"] for x in v]), gap_decoupled_norelay_N3=stats([x["dec3"] for x in v]),
                  oracle_headroom_N2=stats([x["o2"] for x in v]), oracle_headroom_N3=stats([x["o3"] for x in v]),
                  rmst_N3_over_N2_median=round(float(np.median([x["v3"] / x["v2"] for x in v])), 3),
                  max_steps_N3=round(max(x["s3"] for x in v), 3),
                  best_comparator_N3=dict(collections.Counter(x["bc3"] for x in v)),
                  relay_pins_used=dict(collections.Counter(x["arg3"][2] for x in v).most_common(4)))
allp = [x for v in pairs.values() for x in v]
if allp:
    realp = [x for x in allp if x["real"]]
    go3 = [m for m, v in pairs.items() if any(x["real"] for x in v)
           and np.mean([x["g3"] >= 10 for x in v if x["real"]]) >= 0.25]
    dmed = float(np.median([x["g3"] - x["g2"] for x in allp]))
    b32["_all"] = dict(n=len(allp), delta_median=round(dmed, 2), gap_decfam_N3=stats([x["g3"] for x in allp]),
                       outcome="go" if (go3 and dmed >= 1) else ("kill" if max(x["g3"] for x in allp) < 3 else "narrow"))
S["B3.2"] = b32
# ---------- B3.3 ----------
tp = f"{B3}/h1b_trees.json"
if os.path.exists(tp):
    trees = json.load(open(tp))
    ex = jl(f"{B3}/h1b_exec.jsonl")
    b33 = {"trees": {s: {role: {d: dict(tree=t[role][d]["tree"], test_regret_per_state=round(t[role][d]["test_regret_per_state"], 5))
                                for d in ("depth0", "depth1", "depth2")} | {"oracle_class": round(t[role]["test_oracle_class_regret"], 5)}
                         for role in t} for s, t in trees.items()}}
    bym = collections.defaultdict(list)
    for r in ex.values():
        bym[r["mech"]].append(r)
    for m, v in bym.items():
        pct = lambda a, b: [100 * (x[a] - x[b]) / x[a] for x in v]
        naive = [min(x["dec_str"], x["dec_proid"]) for x in v]
        rec = [((nv - x["dec_rule_full"]) / (nv - x["dec_optpost"])) for nv, x in zip(naive, v) if nv - x["dec_optpost"] > 1e-6]
        b33[m] = dict(n=len(v),
                      rule_full_vs_optpost_pct=stats(pct("dec_rule_full", "dec_optpost")),
                      rule_holder_vs_optpost_pct=stats(pct("dec_rule_holder", "dec_optpost")),
                      rule_full_vs_optimum_pct=stats(pct("dec_rule_full", "optimal")),
                      naive_vs_optpost_pct=stats([100 * (nv - x["dec_optpost"]) / nv for nv, x in zip(naive, v)]),
                      str_vs_optpost_pct=stats(pct("dec_str", "dec_optpost")),
                      proid_vs_optpost_pct=stats(pct("dec_proid", "dec_optpost")),
                      recovery_of_naive_gap=dict(median=round(float(np.median(rec)), 3) if rec else None,
                                                 p10=round(float(np.percentile(rec, 10)), 3) if rec else None,
                                                 n=len(rec)),
                      max_rule_regret_steps=round(max(x["dec_rule_full"] - x["dec_optpost"] for x in v), 3))
    S["B3.3"] = b33
# ---------- B3.4 two-valley toy ----------
toy = [json.loads(l) for l in open(f"{B3}/toy_rows.jsonl")] if os.path.exists(f"{B3}/toy_rows.jsonl") else []
if toy:
    b34 = {}
    for N in sorted({r["N"] for r in toy}):
        tn = [r for r in toy if r["N"] == N]
        grp = collections.defaultdict(list)
        for r in tn:
            grp[(r["mech"], "persistent" if r["theta"] > 0 else "iid", f"deep{r['deep']}")].append(r)
        real = [r for r in tn if r["theta"] > 0]
        go = [k for k, v in grp.items() if k[1] == "persistent" and np.mean([r["gap_vs_decfamily_pct"] >= 10 for r in v]) >= 0.25]
        hr = [r["opt_vs_oracle_pct"] for r in tn]
        b34[f"N{N}"] = dict(
            n=len(tn), gap_vs_decfamily=stats([r["gap_vs_decfamily_pct"] for r in tn]),
            gap_vs_best=stats([r["gap_pct"] for r in tn]), gap_vs_naive=stats([r["gap_vs_naive_pct"] for r in tn]),
            oracle_headroom=stats(hr), realistic_persistent=stats([r["gap_vs_decfamily_pct"] for r in real]),
            by_cell={"|".join(k): dict(gap_decfam_median=round(float(np.median([r["gap_vs_decfamily_pct"] for r in v])), 2),
                                       gap_decfam_max=round(float(max(r["gap_vs_decfamily_pct"] for r in v)), 2),
                                       max_steps=round(float(max(r["gap_vs_decfamily_steps"] for r in v)), 3),
                                       naive_median=round(float(np.median([r["gap_vs_naive_pct"] for r in v])), 2),
                                       headroom_median=round(float(np.median([r["opt_vs_oracle_pct"] for r in v])), 1))
                     for k, v in sorted(grp.items())},
            best_comparator=dict(collections.Counter(r["best_comparator"] for r in tn)),
            outcome="go" if go else ("kill" if max(r["gap_vs_decfamily_pct"] for r in tn) < 3 else "narrow"),
            go_cells=["|".join(k) for k in go])
    S["B3.4"] = b34
json.dump(S, open(f"{B3}/b3_summary.json", "w"), indent=1, default=str)
# figure: N2 vs N3
if allp:
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=150)
    cols = {"M0": "#257de0", "M1": "#f47230", "M4": "#00b894"}
    for m, v in pairs.items():
        ax.scatter([x["g2"] for x in v], [x["g3"] for x in v], s=16, color=cols.get(m, "#6a4ce2"), alpha=0.7,
                   linewidths=0, label=m)
    lim = max(4, max(max(x["g2"], x["g3"]) for x in allp) * 1.1)
    ax.plot([0, lim], [0, lim], color=INK2, lw=1, ls="--")
    ax.axhline(10, color=INK2, lw=0.8, ls=":")
    ax.set_xlim(-0.2, lim)
    ax.set_ylim(-0.2, max(lim, 10.5))
    ax.set_xlabel("N = 2: joint vs best decoupled planner (% RMST_H)", color=INK, fontsize=8)
    ax.set_ylabel("N = 3: same configuration", color=INK, fontsize=8)
    ax.set_title("Does the coupling gap grow with team size?", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout()
    fig.savefig(f"{E}/MVE-B3/gap_N2_vs_N3.png")
print(json.dumps({k: (v if k != "B3.3" else {kk: vv for kk, vv in v.items() if kk != "trees"}) for k, v in S.items()},
                 indent=1, default=str)[:6000])
