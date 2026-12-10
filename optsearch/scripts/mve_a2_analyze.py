"""MVE-A2 aggregation: class-level two-stage clustered bootstrap, go rule per freeze/MVE-A2.md, plots.

usage: python -m optsearch.scripts.mve_a2_analyze RAW OUT
"""
import json, os, sys, csv, collections
import numpy as np

H = 480
RA = (25, 50, 100, 200)
MET = ("J8h", "J2h", "lat", "pdel30", "pdel15", "pdel60", "psi60")


def load(raw):
    recs, seen = [], set()
    for l in open(os.path.join(raw, "cells.jsonl")):
        d = json.loads(l)
        k = (d["site"], d["area"], d["motion"], d["N"], d["base"], d["rf"], d["layer"])
        if k not in seen:
            seen.add(k)
            recs.append(d)
    return recs


def arrays(raw, rec, r):
    z = np.load(os.path.join(raw, "cells", f"{rec['site']}_{rec['area']}_{rec['motion']}_{rec['N']}_{rec['base']}_{rec['rf']}_{rec['layer']}.npz"))
    row = rec["rows"][r]
    g = lambda k: (z[k + "|tau"][:, r].astype(float), z[k + "|t_conf"].astype(float))
    return g(row["rule_cfg"]), g(row["oracle_cfg"])


def st(tau, tc, idx):
    tau, tc = tau[idx], tc[idx]
    f = tau >= 0
    tcen = np.where(f, np.minimum(tau, H), H)
    det = tc >= 0
    s = {"J8h": tcen.mean(), "J2h": np.minimum(tcen, 120).mean(), "pfound": f.mean(),
         "lat": (tcen[det] - tc[det]).mean() if det.any() else np.nan}
    for T in (15, 30, 60):
        s[f"pdel{T}"] = (f[det] & (tau[det] - tc[det] <= T)).mean() if det.any() else np.nan
    s["psi60"] = np.where(f, 2.0 ** (-tcen / 60), 0.0).mean()
    return s


def d_of(sb, so):
    return {"J8h": sb["J8h"] - so["J8h"], "J2h": sb["J2h"] - so["J2h"], "lat": sb["lat"] - so["lat"],
            "pdel15": so["pdel15"] - sb["pdel15"], "pdel30": so["pdel30"] - sb["pdel30"], "pdel60": so["pdel60"] - sb["pdel60"],
            "psi60": 100 * (1 - sb["psi60"] / max(so["psi60"], 1e-9))}


def main(raw, out, B=400):
    os.makedirs(out, exist_ok=True)
    recs = load(raw)
    groups = collections.defaultdict(list)
    for rec in recs:
        groups[(rec["cls"], rec["area"], rec["motion"], rec["N"], rec["base"], rec["rf"], rec["layer"])].append(rec)
    rng = np.random.default_rng(0)
    rows = []
    for key, rs in sorted(groups.items()):
        for r in range(4):
            A = [arrays(raw, rec, r) for rec in rs]
            n = [len(a[0][0]) for a in A]
            site_pt = [d_of(st(*a[0], np.arange(k)), st(*a[1], np.arange(k))) for a, k in zip(A, n)]
            pt = {m: float(np.nanmean([s[m] for s in site_pt])) for m in MET}
            Jb = float(np.mean([st(*a[0], np.arange(k))["J8h"] for a, k in zip(A, n)]))
            bs = {m: [] for m in MET}
            for _ in range(B):
                ss = rng.integers(0, len(rs), len(rs))
                ds = []
                for s in ss:
                    i = rng.integers(0, n[s], n[s])
                    ds.append(d_of(st(*A[s][0], i), st(*A[s][1], i)))
                for m in MET:
                    bs[m].append(np.nanmean([d[m] for d in ds]))
            ci = {m: [float(np.nanpercentile(bs[m], 2.5)), float(np.nanpercentile(bs[m], 97.5))] for m in MET}
            c, area, motion, N, base, rf, layer = key
            rows.append(dict(cls=c, area=area, motion=motion, N=N, base=base, rf=rf, layer=layer, r_a=RA[r],
                             n_sites=len(rs), est=pt, ci=ci, site_est=site_pt, J_best=Jb,
                             pct=100 * pt["J8h"] / max(Jb, 1e-9), best_rules=[rec["rows"][r]["best_rule"] for rec in rs]))
    # go rule (freeze/MVE-A2.md)
    def e6(row, m):
        x = [q for q in rows if q["cls"] == "E6" and all(q[k] == row[k] for k in ("area", "motion", "N", "base", "rf", "layer", "r_a"))]
        return x[0]["est"][m] if x else None
    go = []
    for row in rows:
        if row["rf"] != "on" or row["cls"] not in ("E1", "E2", "E5") or row["r_a"] > 100:
            continue
        trig = []
        if row["est"]["J8h"] >= 10 and row["pct"] >= 10 and row["ci"]["J8h"][0] > 0:
            trig.append("J8h")
        if row["est"]["lat"] >= 10 and row["ci"]["lat"][0] > 0:
            trig.append("lat")
        if row["est"]["pdel30"] >= 0.10 and row["ci"]["pdel30"][0] > 0:
            trig.append("pdel30")
        for m in trig:
            if row["n_sites"] >= 2 and all(s[m] > 0 for s in row["site_est"]):
                v6 = e6(row, m)
                if v6 is None or v6 < row["est"][m]:
                    go.append(dict(cell={k: row[k] for k in ("cls", "area", "motion", "N", "base", "rf", "layer", "r_a")},
                                   metric=m, est=row["est"][m], ci=row["ci"][m], pct=row["pct"], e6=v6))
    json.dump(dict(label="exploratory (freeze/MVE-A2.md)", go=len(go) > 0, go_cells=go, rows=rows),
              open(os.path.join(out, "results_class.json"), "w"), indent=0, default=float)
    with open(os.path.join(out, "results_class.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cls", "area", "motion", "N", "base", "rf", "layer", "r_a", "n_sites", "J_best", "pct"] +
                   sum([[m, m + "_lo", m + "_hi"] for m in MET], []) + ["best_rules"])
        for row in rows:
            w.writerow([row[k] for k in ("cls", "area", "motion", "N", "base", "rf", "layer", "r_a", "n_sites")] +
                       [round(row["J_best"], 1), round(row["pct"], 2)] +
                       sum([[round(row["est"][m], 3), round(row["ci"][m][0], 3), round(row["ci"][m][1], 3)] for m in MET], []) +
                       ["|".join(row["best_rules"])])
    plot(rows, out)
    return rows, go


def plot(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"E1": "#1b7837", "E2": "#2166ac", "E5": "#b2182b", "E6": "#d9a400"}
    combos = sorted({(r["motion"], r["area"], r["rf"]) for r in rows})
    fig, axes = plt.subplots(2, max(1, len(combos)), figsize=(4.2 * max(1, len(combos)), 7), squeeze=False)
    for j, (motion, area, rf) in enumerate(combos):
        for i, m in enumerate(("J8h", "lat")):
            ax = axes[i, j]
            xs = []
            for k, c in enumerate(("E1", "E2", "E5", "E6")):
                rr = sorted([r for r in rows if r["cls"] == c and r["motion"] == motion and r["area"] == area and r["rf"] == rf
                             and r["r_a"] == 50 and r["layer"] == "greedy"], key=lambda r: (r["N"], r["base"]))
                if not rr:
                    continue
                labels = [f"{r['N']}/{r['base'][:3]}" for r in rr]
                x = np.arange(len(rr)) + 0.12 * (k - 1.5)
                y = np.array([r["est"][m] for r in rr])
                lo = y - np.array([r["ci"][m][0] for r in rr])
                hi = np.array([r["ci"][m][1] for r in rr]) - y
                ax.errorbar(x, y, yerr=[lo, hi], fmt="o", ms=3, capsize=2, color=col[c], label=c)
                xs = labels
            ax.set_xticks(np.arange(len(xs)))
            ax.set_xticklabels(xs, rotation=60, fontsize=7)
            ax.axhline(0, color="k", lw=0.6)
            ax.axhline(10, color="grey", lw=0.6, ls="--")
            ax.set_title(f"{'H_comm 8h' if m == 'J8h' else 'latency | detected'} (min) {motion} {area}% rf={rf}", fontsize=8)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_mve_a2.png"), dpi=120)


if __name__ == "__main__":
    rows, go = main(sys.argv[1], sys.argv[2])
    print("GO" if go else "no go", len(go))
