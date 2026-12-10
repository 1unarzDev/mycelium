"""POST-HOC (audit 2026-12-01 issue 1; D0030 step 1): conditional-on-detection and urgency-weighted re-analysis of the
existing MVE-A outputs, best tuned rule vs perfect-comm oracle (selected configs exactly as in MVE-A). No new rollouts.

Per (class, area, motion, N, r_a), two-stage clustered bootstrap (sites within class, then CRN-paired episodes):
  lat        E[min(tau*,H) - t_conf | detected]          detected := a true object was confirmed (t_conf >= 0)
  pdel_T     P(tau* - t_conf <= T | detected), T = 15, 30, 60 min
  per_found  (J_rule - J_oracle) / P(found by H | oracle)          (headroom per found mission, min)
  Jpsi_h     E[psi(tau*)], psi(t) = 2^(-t/h) for h = 30, 60, 120 min (steep urgency; 0 if not found by H)
  Jland      E[psi_land(tau*)]: Adams 2007 land survival is flat until the 17 h CART cut, so within H = 8 h it equals
             P(found by H) x const (reported to show the land curve carries no urgency inside 8 h)
  rmst2h     E[min(tau*,120)]
All differences are rule - oracle in the 'cost' direction (positive = comm headroom).

usage: python -m optsearch.scripts.mve_a_conditional RAW OUTDIR
"""
import json, os, sys
import numpy as np

H = 480
RA = (25, 50, 100, 200)
HALF = (30, 60, 120)
TS = (15, 30, 60)


def load(raw):
    recs, seen = [], set()
    for l in open(os.path.join(raw, "cells.jsonl")):
        d = json.loads(l)
        k = (d["site"], d["area"], d["motion"], d["N"])
        if k not in seen:
            seen.add(k)
            recs.append(d)
    return recs


def arm_arrays(raw, rec, r):
    z = np.load(os.path.join(raw, "cells", f"{rec['site']}_{rec['area']}_{rec['motion']}_{rec['N']}.npz"))
    row = rec["rows"][r]
    out = {}
    for nm, a in (("rule", row["best_rule"]), ("oracle", "oracle")):
        k = f"{a}:{row['sel_cfg'][a]}"
        out[nm] = (z[k + "|tau"][:, r].astype(float), z[k + "|t_conf"].astype(float))
    return out


def stats(tau, tc, idx):
    tau, tc = tau[idx], tc[idx]
    found = tau >= 0
    tcens = np.where(found, np.minimum(tau, H), H)
    det = tc >= 0
    s = {"J8h": tcens.mean(), "rmst2h": np.minimum(tcens, 120).mean(), "pfound": found.mean()}
    lat = tcens[det] - tc[det]
    s["lat"] = lat.mean() if det.any() else np.nan
    for T in TS:
        s[f"pdel_{T}"] = ((found[det]) & (tau[det] - tc[det] <= T)).mean() if det.any() else np.nan
    for h in HALF:
        s[f"Jpsi_{h}"] = np.where(found, 2.0 ** (-tcens / h), 0.0).mean()
    s["Jland"] = found.mean()
    s["pdet"] = det.mean()
    return s


def diff(sr, so):
    d = {"dJ8h": sr["J8h"] - so["J8h"], "drmst2h": sr["rmst2h"] - so["rmst2h"], "dlat": sr["lat"] - so["lat"],
         "per_found": (sr["J8h"] - so["J8h"]) / max(so["pfound"], 1e-9)}
    for T in TS:
        d[f"dpdel_{T}"] = so[f"pdel_{T}"] - sr[f"pdel_{T}"]
    for h in HALF:
        d[f"dJpsi_{h}"] = so[f"Jpsi_{h}"] - sr[f"Jpsi_{h}"]
        d[f"dJpsi_{h}_pct"] = 100 * d[f"dJpsi_{h}"] / max(so[f"Jpsi_{h}"], 1e-9)
    d["dJland"] = so["Jland"] - sr["Jland"]
    return d


def main(raw, out, nb=400):
    os.makedirs(out, exist_ok=True)
    recs = load(raw)
    groups = {}
    for rec in recs:
        groups.setdefault((rec["cls"], rec["area"], rec["motion"], rec["N"]), []).append(rec)
    rng = np.random.default_rng(0)
    rows = []
    for (c, area, motion, N), rs in sorted(groups.items()):
        for r in range(4):
            arrs = [arm_arrays(raw, rec, r) for rec in rs]
            n = [len(a["rule"][0]) for a in arrs]
            full = [(stats(*a["rule"], np.arange(k)), stats(*a["oracle"], np.arange(k))) for a, k in zip(arrs, n)]
            pt = {kk: float(np.nanmean([diff(sr, so)[kk] for sr, so in full])) for kk in diff(*full[0])}
            arm = {f"{nm}_{kk}": float(np.nanmean([f[i][kk] for f in full])) for i, nm in ((0, "rule"), (1, "oracle"))
                   for kk in full[0][0]}
            bs = {kk: [] for kk in pt}
            for _ in range(nb):
                ss = rng.integers(0, len(rs), len(rs))
                ds = []
                for s in ss:
                    idx = rng.integers(0, n[s], n[s])
                    ds.append(diff(stats(*arrs[s]["rule"], idx), stats(*arrs[s]["oracle"], idx)))
                for kk in pt:
                    bs[kk].append(np.nanmean([d[kk] for d in ds]))
            ci = {kk: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for kk, v in bs.items()}
            rows.append(dict(cls=c, area=area, motion=motion, N=N, r_a=RA[r], n_sites=len(rs), est=pt, ci=ci, arms=arm,
                             best_rules=[rec["rows"][r]["best_rule"] for rec in rs]))
    json.dump(dict(label="post-hoc (audit issue 1, D0030 step 1); no new rollouts", definitions=__doc__, rows=rows),
              open(os.path.join(out, "conditional.json"), "w"), indent=0)
    plot(rows, out)
    return rows


def plot(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"E1": "#1b7837", "E2": "#2166ac", "E5": "#b2182b", "E6": "#d9a400"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, motion in zip(axes, ("static", "hashimoto", "fast")):
        for k, c in enumerate(("E1", "E2", "E5", "E6")):
            rr = sorted([r for r in rows if r["cls"] == c and r["area"] == 75 and r["motion"] == motion and r["r_a"] == 50],
                        key=lambda r: r["N"])
            if not rr:
                continue
            x = np.arange(len(rr)) + 0.1 * (k - 1.5)
            y = np.array([r["est"]["per_found"] for r in rr])
            lo = y - np.array([r["ci"]["per_found"][0] for r in rr])
            hi = np.array([r["ci"]["per_found"][1] for r in rr]) - y
            ax.errorbar(x, y, yerr=[lo, hi], fmt="o", ms=4, capsize=2, color=col[c], label=c)
            ax.set_xticks(np.arange(len(rr)))
            ax.set_xticklabels([f"N={r['N']}" for r in rr])
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"headroom per found mission (min), 75 %, {motion}, r_a=50")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_per_found.png"), dpi=130)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, T in zip(axes, TS):
        for k, c in enumerate(("E1", "E2", "E5", "E6")):
            rr = sorted([r for r in rows if r["cls"] == c and r["area"] == 75 and r["motion"] == "fast" and r["r_a"] == 50],
                        key=lambda r: r["N"])
            x = np.arange(len(rr)) + 0.1 * (k - 1.5)
            ax.plot(x, [r["arms"][f"oracle_pdel_{T}"] for r in rr], "o", color=col[c], label=f"{c} oracle")
            ax.plot(x, [r["arms"][f"rule_pdel_{T}"] for r in rr], "x", color=col[c], label=f"{c} rule")
            ax.set_xticks(np.arange(len(rr)))
            ax.set_xticklabels([f"N={r['N']}" for r in rr])
        ax.set_ylim(0, 1.02)
        ax.set_title(f"P(dispatched within {T} min | detected), 75 %, fast, r_a=50")
    axes[0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_pdel_given_detect.png"), dpi=130)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
