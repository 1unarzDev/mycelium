"""Aggregate MVE-B2 rows -> results.csv, summary.json, actionmap_summary.json, figures, freeze-rule outcome.

usage: python -m optsearch.scripts.mve_b2_analyze EXPDIR      (numpy/matplotlib only)
"""
import collections, csv, glob, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1]
rows = sorted([json.loads(l) for f in sorted(glob.glob(f"{D}/results/rows_*.jsonl")) for l in open(f)],
              key=lambda r: r["cid"])
seen, uniq = set(), []
for r in rows:
    if r["cid"] not in seen:
        seen.add(r["cid"])
        uniq.append(r)
rows = uniq
dr = {}
for f in glob.glob(f"{D}/results/decrelay_*.jsonl"):
    for l in open(f):
        x = json.loads(l)
        dr[x["cid"]] = x


def realistic(r):
    m = r["mech"]
    if m in ("M3", "M3ctl", "M0"):
        return False
    if m == "M1":
        return r["phi_mob"] == 0.3
    if m == "M2":
        return r["f"] == 0.1
    return True


for r in rows:
    naive = min(r["always_connected"], r["search_then_return"], r["proid"])
    r["opt_vs_oracle_pct"] = 100 * (r["optimal"] - r["oracle"]) / r["optimal"]
    r["naive_vs_oracle_pct"] = 100 * (naive - r["oracle"]) / naive
    r["decrule_vs_dec_pct"] = 100 * (r["decoupled_rulepost"] - r["decoupled"]) / r["decoupled_rulepost"]
    r["realistic"] = realistic(r) and not r.get("posthoc", False)
    if r["cid"] in dr:
        r["decoupled_relay_posthoc"] = dr[r["cid"]]["decoupled_relay"]
        fam = min(r["decoupled"], r["decoupled_relay_posthoc"])
    else:
        r["decoupled_relay_posthoc"] = None
        fam = r["decoupled"]
    r["gap_vs_decfamily_pct"] = 100 * (fam - r["optimal"]) / fam
    r["gap_vs_decfamily_steps"] = fam - r["optimal"]
cols = ["cid", "mech", "prior", "ridge", "shadow", "K", "H", "pd", "f", "delta_fa", "phi_mob", "mu", "eps",
        "s_beyond", "beta_s", "optimal", "oracle", "decoupled", "decoupled_rulepost", "dedicated_relay",
        "always_connected", "search_then_return", "proid", "best_comparator", "gap_pct", "gap_steps",
        "gap_vs_decoupled_pct", "gap_vs_naive_pct", "gap_vs_fixedsplit_pct", "opt_vs_oracle_pct",
        "naive_vs_oracle_pct", "decrule_vs_dec_pct", "pre_coupling_steps", "post_coupling_steps",
        "pre_disagree_frac", "realistic", "decoupled_relay_posthoc", "gap_vs_decfamily_pct", "gap_vs_decfamily_steps", "decoupled_arg", "dedicated_relay_r", "always_connected_theta",
        "proid_arg", "n_states", "secs"]
with open(f"{D}/results/results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, cols)
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in cols})


def stats(v):
    v = np.asarray(v, float)
    if len(v) == 0:
        return None
    return dict(n=int(len(v)), median=round(float(np.median(v)), 2), p90=round(float(np.percentile(v, 90)), 2),
                max=round(float(v.max()), 2), frac_ge10=round(float((v >= 10).mean()), 3),
                frac_ge3=round(float((v >= 3).mean()), 3))


by = collections.defaultdict(list)
for r in rows:
    by[r["mech"]].append(r)
summ = {}
for mech, g in by.items():
    col = lambda k, gg=g: [x[k] for x in gg]
    summ[mech] = dict(
        gap_best=stats(col("gap_pct")), gap_best_steps_max=round(max(col("gap_steps")), 3),
        gap_vs_decoupled=stats(col("gap_vs_decoupled_pct")),
        gap_vs_decfamily_posthoc=stats(col("gap_vs_decfamily_pct")),
        gap_vs_decfamily_steps_max=round(max(col("gap_vs_decfamily_steps")), 3), gap_vs_naive=stats(col("gap_vs_naive_pct")),
        gap_vs_fixedsplit=stats(col("gap_vs_fixedsplit_pct")), opt_vs_oracle=stats(col("opt_vs_oracle_pct")),
        naive_vs_oracle=stats(col("naive_vs_oracle_pct")), decrule_vs_dec=stats(col("decrule_vs_dec_pct")),
        pre_coupling_steps_median=round(float(np.median(col("pre_coupling_steps"))), 3),
        pre_coupling_steps_max=round(float(np.max(col("pre_coupling_steps"))), 3),
        post_coupling_steps_median=round(float(np.median(col("post_coupling_steps"))), 3),
        post_coupling_steps_max=round(float(np.max(col("post_coupling_steps"))), 3),
        pre_disagree_frac_median=round(float(np.median(col("pre_disagree_frac"))), 3),
        best_comparator_counts=dict(collections.Counter(col("best_comparator"))),
        realistic_gap_best=stats([x["gap_pct"] for x in g if x["realistic"]]),
        realistic_gap_vs_decoupled=stats([x["gap_vs_decoupled_pct"] for x in g if x["realistic"]]))
frozen = [r for r in rows if not r.get("posthoc", False)]
allg = np.array([r["gap_pct"] for r in frozen])
real = [r for r in rows if r["realistic"]]
go_mechs = [m for m in by if m != "M1ctl_static" and any(x["realistic"] for x in by[m])
            and np.mean([x["gap_pct"] >= 10 for x in by[m] if x["realistic"]]) >= 0.25]
outcome = "go" if go_mechs else ("kill" if allg.max() < 3 else "narrow")
# H10-specific reading (vs decoupled family only)
h10_go = [m for m in by if any(x["realistic"] for x in by[m])
          and np.mean([x["gap_vs_decoupled_pct"] >= 10 for x in by[m] if x["realistic"]]) >= 0.25]
h10_max = max(r["gap_vs_decoupled_pct"] for r in frozen)
summ["_all"] = dict(n=len(rows), gap_best=stats(allg), realistic_gap_best=stats([r["gap_pct"] for r in real]),
                    outcome_freeze_rule=outcome, go_mechs=go_mechs,
                    h10_vs_decfamily_posthoc=dict(stats=stats([r["gap_vs_decfamily_pct"] for r in frozen]),
                                                  realistic=stats([r["gap_vs_decfamily_pct"] for r in real])),
                    h10_vs_decoupled=dict(stats=stats([r["gap_vs_decoupled_pct"] for r in frozen]),
                                          realistic=stats([r["gap_vs_decoupled_pct"] for r in real]),
                                          go_mechs=h10_go,
                                          outcome="go" if h10_go else ("kill" if h10_max < 3 else "narrow")))
summ["_configs_gap_ge3"] = [{k: (round(r[k], 3) if isinstance(r[k], float) else r[k]) for k in
                             ("cid", "mech", "prior", "ridge", "shadow", "phi_mob", "mu", "gap_pct", "gap_steps",
                              "best_comparator", "gap_vs_decoupled_pct") if k in r}
                            for r in rows if r["gap_pct"] >= 3]
summ["_configs_dec_ge10"] = [{k: (round(r[k], 3) if isinstance(r[k], float) else r[k]) for k in
                              ("cid", "mech", "prior", "ridge", "shadow", "phi_mob", "mu", "gap_vs_decoupled_pct",
                               "pre_coupling_steps", "best_comparator", "pre_disagree_frac") if k in r}
                             for r in rows if r["gap_vs_decoupled_pct"] >= 10]
json.dump(summ, open(f"{D}/results/summary.json", "w"), indent=1, default=str)

# ---------- action map (H1 seed, R7 split) ----------
mech_of = {r["cid"]: r["mech"] for r in rows}
am = collections.defaultdict(list)
for f in sorted(glob.glob(f"{D}/results/actionmap_*.csv")):
    for row in csv.DictReader(open(f)):
        cid = int(row["cid"])
        if cid in mech_of:
            am[mech_of[cid]].append(row)
h1 = {}
for mech, rr in am.items():
    pre = [x for x in rr if x["phase"] == "pre"]
    post = [x for x in rr if x["phase"] == "post"]
    W = lambda xs: sum(float(x["w"]) for x in xs)
    d = dict(pre_mass=round(W(pre), 2), post_mass=round(W(post), 2))
    if pre:
        d["pre_agree_with_decoupled_w"] = round(W([x for x in pre if x["agree_dec"] == "True"]) / W(pre), 3)
        # where opt disagrees with decoupled pre-detection: what are the drones doing (relative to base)?
        dis = [x for x in pre if x["agree_dec"] == "False"]
        if dis:
            d["pre_disagree_qmin_median"] = round(float(np.median([min(float(x["qA"]), float(x["qB"])) for x in dis])), 3)
            d["pre_agree_qmin_median"] = round(float(np.median([min(float(x["qA"]), float(x["qB"]))
                                                                for x in pre if x["agree_dec"] == "True"])), 3)
    for kind in ("fix", "cue"):
        gg = [x for x in post if x["kind"] == kind]
        if not gg:
            continue
        tw_ = W(gg)
        for key in ("holder_vs_base", "holder_vs_tgt", "other_vs_base"):
            c = collections.Counter()
            for x in gg:
                c[x[key]] += float(x["w"])
            d[f"post_{kind}_{key}"] = {k: round(v / tw_, 3) for k, v in c.items()}
        y = np.array([x["holder_vs_base"] == "toward" for x in gg])
        wts = np.array([float(x["w"]) for x in gg])
        best = (0.0, None)
        for feat in ("q", "u"):
            xv = np.array([float(x[feat]) for x in gg])
            for th in np.unique(np.round(xv, 3)):
                for sgn, op in ((1, "<"), (-1, ">")):
                    pred = sgn * (xv - th) < 0
                    acc = float((wts * (pred == y)).sum() / tw_)
                    if acc > best[0]:
                        best = (acc, f"holder heads to base iff {feat} {op} {th}")
        base_rate = float((wts * y).sum() / tw_)
        d[f"post_{kind}_stump"] = dict(acc=round(best[0], 3), rule=best[1],
                                       majority=round(max(base_rate, 1 - base_rate), 3))
    h1[mech] = d
json.dump(h1, open(f"{D}/results/actionmap_summary.json", "w"), indent=1)

# ---------- figures ----------
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
order = [m for m in ["M0", "M1", "M1ctl_static", "M2", "M3", "M3ctl", "M4", "M124"] if m in by]
labels = {"M0": "M0 static (v1)", "M1": "M1 mobile subject", "M1ctl_static": "M1 ctl, static (post-hoc)", "M2": "M2 false alarms", "M3": "M3 elimination",
          "M3ctl": "M3 control", "M4": "M4 side channel", "M124": "M1+M2+M4"}


def style(ax):
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)


fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=150, sharey=True)
rng = np.random.default_rng(0)
for ax, key, title in ((axes[0], "gap_pct", "vs best tuned comparator (freeze metric)"),
                       (axes[1], "gap_vs_decfamily_pct", "vs tuned decoupled planners (R4; incl. post-hoc relay arm)")):
    for i, m in enumerate(order):
        v = np.array([r[key] for r in by[m]])
        ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=12, color="#257de0", alpha=0.5, linewidths=0)
        ax.plot([np.median(v)] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
    for x, txt in ((3, "3%"), (10, "10%")):
        ax.axvline(x, color=INK2, lw=1, ls="--")
        ax.text(x + 0.2, -0.6, txt, color=INK2, fontsize=8)
    ax.set_title(title, color=INK, fontsize=9, loc="left")
    ax.set_xlabel("gap, % of RMST_H (dots = configs, bar = median)", color=INK, fontsize=8)
    style(ax)
axes[0].set_yticks(range(len(order)), [labels[m] for m in order], color=INK, fontsize=9)
axes[0].invert_yaxis()
fig.suptitle("MVE-B2: how much the exact joint optimum beats structured policies", color=INK, fontsize=10, x=0.01,
             ha="left")
fig.tight_layout()
fig.savefig(f"{D}/gap_by_mechanism.png")

fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=150)
series = [("gap_pct", "joint vs best tuned comparator", "#257de0"),
          ("gap_vs_decoupled_pct", "joint vs decoupled, no pre-placed relay", "#f47230"),
          ("gap_vs_decfamily_pct", "joint vs decoupled incl. relay arm", "#f2a600"),
          ("gap_vs_naive_pct", "joint vs best naive rule (P1)", "#00b894"),
          ("opt_vs_oracle_pct", "perfect-comm oracle vs joint", "#6a4ce2")]
w = 0.16
for k, (col, lab, colr) in enumerate(series):
    vals = [float(np.max([r[col] for r in by[m]])) for m in order]
    ax.barh(np.arange(len(order)) + (k - 2) * w, vals, height=w * 0.9, color=colr, label=lab)
ax.set_yticks(range(len(order)), [labels[m] for m in order], color=INK, fontsize=9)
ax.invert_yaxis()
ax.axvline(10, color=INK2, lw=1, ls="--")
ax.set_xlabel("worst-case (max over configs) % of RMST_H", color=INK, fontsize=9)
ax.set_title("Largest gap per mechanism, and the communication headroom left", color=INK, fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8, loc="lower right")
style(ax)
fig.tight_layout()
fig.savefig(f"{D}/gap_max_vs_comparators.png")
print(json.dumps(summ["_all"], indent=1))
for m in order:
    s = summ[m]
    print(m, s["gap_best"], "| decfam", s["gap_vs_decfamily_posthoc"], "| dec", s["gap_vs_decoupled"], "| naive", s["gap_vs_naive"]["median"],
          s["gap_vs_naive"]["max"], "| oracle", s["opt_vs_oracle"]["median"], s["opt_vs_oracle"]["max"],
          "| pre/post med", s["pre_coupling_steps_median"], s["post_coupling_steps_median"], s["best_comparator_counts"])
