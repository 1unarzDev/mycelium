"""Aggregate MVE-A cells: per-site rows (csv), class-level clustered bootstrap, verdict per freeze, plots.

usage: python -m optsearch.scripts.mve_a_analyze RAW_DIR OUT_DIR
"""
import json, os, sys, csv
import numpy as np

RA = (25, 50, 100, 200)
H = 480
COMM = ("rtr", "sbd", "chain", "proid", "decoupled")
CLASSES = ("E1", "E2", "E5", "E6")


def load(raw):
    recs, seen = [], set()
    for l in open(os.path.join(raw, "cells.jsonl")):
        d = json.loads(l)
        k = (d["site"], d["area"], d["motion"], d["N"])
        if k not in seen:          # two workers may run the same cell; keep the first record
            seen.add(k)
            recs.append(d)
    return recs


def site_diff(raw, rec, r, h=H):
    z = np.load(os.path.join(raw, "cells", f"{rec['site']}_{rec['area']}_{rec['motion']}_{rec['N']}.npz"))
    row = rec["rows"][r]
    b = row["best_rule"]
    tb = z[f"{b}:{row['sel_cfg'][b]}|tau"][:, r]
    to = z[f"oracle:{row['sel_cfg']['oracle']}|tau"][:, r]
    tr = z[f"rtr:{row['sel_cfg']['rtr']}|tau"][:, r]
    ts = z[f"sbd:{row['sel_cfg']['sbd']}|tau"][:, r]
    J = lambda t: np.where(t < 0, h, np.minimum(t, h)).astype(float)
    return J(tb), J(to), J(tr), J(ts)


def class_boot(pairs, n=2000, seed=0):
    """pairs: list over sites of (a, b) per-episode arrays. Two-stage bootstrap of mean_site(mean(a-b)), plus J(a)."""
    rng = np.random.default_rng(seed)
    S = len(pairs)
    est = np.mean([np.mean(a - b) for a, b in pairs])
    Ja = np.mean([np.mean(a) for a, b in pairs])
    bs = []
    for _ in range(n):
        ss = rng.integers(0, S, S)
        v = []
        for s in ss:
            a, b = pairs[s]
            i = rng.integers(0, len(a), len(a))
            v.append(np.mean(a[i] - b[i]))
        bs.append(np.mean(v))
    return float(est), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], float(Ja)


def main(raw, out):
    recs = load(raw)
    os.makedirs(out, exist_ok=True)
    # ---- per-site csv ----
    with open(os.path.join(out, "results_sites.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["site", "cls", "area", "motion", "N", "r_a", "best_rule", "J8h_best", "J8h_oracle", "Hcomm8h",
                     "Hcomm8h_lo", "Hcomm8h_hi", "Hcomm8h_pct", "Hcomm2h", "Hcomm2h_lo", "Hcomm2h_hi", "sbd_effect8h",
                     "sbd_lo", "sbd_hi", "L_over_tau_best", "L_over_tau_oracle", "P8h_best", "P8h_oracle",
                     "conn_frac_rtr", "fd_per_ep_best"] + [f"J8h_{a}" for a in ("rtr", "sbd", "chain", "proid", "decoupled", "oracle")])
        for rec in recs:
            for row in rec["rows"]:
                b = row["best_rule"]
                wr.writerow([rec["site"], rec["cls"], rec["area"], rec["motion"], rec["N"], row["r_a"], b,
                             row["J_8h"][b], row["J_8h"]["oracle"], round(row["Hcomm_8h"], 2),
                             round(row["Hcomm_8h_ci"][0], 2), round(row["Hcomm_8h_ci"][1], 2),
                             round(row["Hcomm_8h_pct"], 2), round(row["Hcomm_2h"], 2), round(row["Hcomm_2h_ci"][0], 2),
                             round(row["Hcomm_2h_ci"][1], 2), round(row["sbd_effect_8h"], 2),
                             round(row["sbd_effect_8h_ci"][0], 2), round(row["sbd_effect_8h_ci"][1], 2),
                             row["L_over_tau_best"], row["L_over_tau_oracle"], row["P8h"][b], row["P8h"]["oracle"],
                             round(row["conn_frac"]["rtr"], 3), row["false_dispatch_per_ep"][b]] +
                            [row["J_8h"][a] for a in ("rtr", "sbd", "chain", "proid", "decoupled", "oracle")])
    # ---- class level ----
    groups = {}
    for rec in recs:
        groups.setdefault((rec["cls"], rec["area"], rec["motion"], rec["N"]), []).append(rec)
    cls_rows = []
    for (c, area, motion, N), rs in sorted(groups.items()):
        for r in range(4):
            for h, nm in ((H, "8h"), (120, "2h")):
                d = [site_diff(raw, rec, r, h) for rec in rs]
                est, ci, Jb = class_boot([(x[0], x[1]) for x in d])
                sb, sbci, _ = class_boot([(x[2], x[3]) for x in d], seed=1)
                cls_rows.append(dict(cls=c, area=area, motion=motion, N=N, r_a=RA[r], H=nm, n_sites=len(rs),
                                     Hcomm=round(est, 2), ci=[round(ci[0], 2), round(ci[1], 2)],
                                     J_best=round(Jb, 2), pct=round(100 * est / max(Jb, 1e-9), 2),
                                     sbd_effect=round(sb, 2), sbd_ci=[round(sbci[0], 2), round(sbci[1], 2)],
                                     best_rules=[rec["rows"][r]["best_rule"] for rec in rs]))
    # decomposition of H_comm (r_a = 50 m, 8 h): search part = shift in the time of the first confirmed true detection
    # (both capped at H); delivery part = the rest (post-confirmation latency difference)
    dec = []
    for (c, area, motion, N), rs in sorted(groups.items()):
        for r in range(4):
            parts = []
            for rec in rs:
                z = np.load(os.path.join(raw, "cells", f"{rec['site']}_{rec['area']}_{rec['motion']}_{rec['N']}.npz"))
                row = rec["rows"][r]
                g = lambda a, f: z[f"{a}:{row['sel_cfg'][a]}|{f}"]
                b = row["best_rule"]
                J = lambda a: np.where(g(a, "tau")[:, r] < 0, H, g(a, "tau")[:, r])
                T = lambda a: np.where(g(a, "t_conf") < 0, H, g(a, "t_conf"))
                parts.append((J(b).mean() - J("oracle").mean(), T(b).mean() - T("oracle").mean()))
            dJ, dT = np.mean(parts, 0)
            dec.append(dict(cls=c, area=area, motion=motion, N=N, r_a=RA[r], Hcomm=round(float(dJ), 2),
                            search_part=round(float(dT), 2), delivery_part=round(float(dJ - dT), 2)))
    with open(os.path.join(out, "decomposition.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(dec[0].keys()))
        wr.writeheader()
        wr.writerows(dec)
    json.dump(cls_rows, open(os.path.join(out, "results_class.json"), "w"), indent=0)
    with open(os.path.join(out, "results_class.csv"), "w", newline="") as f:
        keys = ["cls", "area", "motion", "N", "r_a", "H", "n_sites", "Hcomm", "ci", "J_best", "pct", "sbd_effect",
                "sbd_ci", "best_rules"]
        wr = csv.writer(f)
        wr.writerow(keys)
        for row in cls_rows:
            wr.writerow([row[k] for k in keys])
    # ---- go rule ----
    go_cells = []
    for row in cls_rows:
        if row["H"] != "8h" or row["area"] != 75 or row["motion"] != "hashimoto" or row["cls"] not in ("E1", "E2", "E5"):
            continue
        if row["r_a"] > 100:
            continue
        e6 = [x for x in cls_rows if x["cls"] == "E6" and x["area"] == 75 and x["motion"] == "hashimoto"
              and x["N"] == row["N"] and x["r_a"] == row["r_a"] and x["H"] == "8h"]
        ok = row["Hcomm"] >= 10 and row["pct"] >= 10 and row["ci"][0] > 0 and (not e6 or e6[0]["Hcomm"] < row["Hcomm"])
        if ok:
            go_cells.append(row)
    verdict_cells = [r for r in cls_rows if r["H"] == "8h" and r["area"] == 75 and r["motion"] == "hashimoto"]
    json.dump(dict(go=len(go_cells) > 0, go_cells=go_cells, go_rule_family=verdict_cells),
              open(os.path.join(out, "go_rule.json"), "w"), indent=0)
    plots(cls_rows, recs, out)
    return cls_rows, go_cells


def plots(cls_rows, recs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    col = {"E1": "#1b7837", "E2": "#2166ac", "E5": "#b2182b", "E6": "#d9a400"}
    Ns = sorted({r["N"] for r in cls_rows})
    fig, axes = plt.subplots(1, len(Ns), figsize=(4.2 * len(Ns), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, N in zip(axes, Ns):
        for k, c in enumerate(CLASSES):
            rr = [r for r in cls_rows if r["cls"] == c and r["N"] == N and r["area"] == 75 and r["motion"] == "hashimoto" and r["H"] == "8h"]
            if not rr:
                continue
            rr.sort(key=lambda r: r["r_a"])
            x = np.array([r["r_a"] for r in rr]) * (1 + 0.04 * (k - 1.5))
            y = np.array([r["Hcomm"] for r in rr])
            lo = y - np.array([r["ci"][0] for r in rr])
            hi = np.array([r["ci"][1] for r in rr]) - y
            ax.errorbar(x, y, yerr=[lo, hi], marker="o", ms=4, capsize=2, color=col[c], label=c)
        ax.axhline(0, color="k", lw=0.6)
        ax.axhline(10, color="grey", lw=0.6, ls="--")
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticks(RA)
        ax.set_xticklabels([str(r) for r in RA])
        ax.set_title(f"N = {N}, 75 % area, Hashimoto")
        ax.set_xlabel("r_a (m)")
    axes[0].set_ylabel("H_comm = J(best rule) − J(oracle), min (8 h)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_hcomm_ra.png"), dpi=130)
    # heat grid: class x (area, motion) for each N at r_a = 50
    areas = (50, 75, 95)
    mots = ("static", "hashimoto", "fast")
    fig, axes = plt.subplots(1, len(Ns), figsize=(4.6 * len(Ns), 3.4))
    axes = np.atleast_1d(axes)
    for ax, N in zip(axes, Ns):
        M = np.full((len(CLASSES), len(areas) * len(mots)), np.nan)
        for i, c in enumerate(CLASSES):
            for j, (a, m) in enumerate([(a, m) for a in areas for m in mots]):
                rr = [r for r in cls_rows if r["cls"] == c and r["N"] == N and r["area"] == a and r["motion"] == m and r["r_a"] == 50 and r["H"] == "8h"]
                if rr:
                    M[i, j] = rr[0]["Hcomm"]
        im = ax.imshow(M, cmap="RdBu_r", vmin=-30, vmax=30, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7)
        ax.set_yticks(range(len(CLASSES)))
        ax.set_yticklabels(CLASSES)
        ax.set_xticks(range(len(areas) * len(mots)))
        ax.set_xticklabels([f"{a}%\n{m[:4]}" for a in areas for m in mots], fontsize=7)
        ax.set_title(f"H_comm (min, 8 h), r_a = 50 m, N = {N}")
    fig.colorbar(im, ax=axes.tolist(), shrink=0.8)
    fig.savefig(os.path.join(out, "fig_hcomm_grid.png"), dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
