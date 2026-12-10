"""SIM-4 / D0059 (2): post-stratify X4-regime-001 by the in-area share of the evaluation block (no reruns).

Out-of-area subjects are never found (tau* censored at H), so for each site-cell and arm:
  J_adj   = m * E[min(tau*,H) | in area] + (1 - m) * H,      P8h_adj = m * P(found by H | in area)
with m = the prior mass of the search area (World.area_mass). Gaps best-rule - oracle use the same weights.
usage: python -m optsearch.scripts.x4_poststrat OUT_JSON [RAW_GLOB]
"""
import glob, json, os, re, sys, collections
import numpy as np
from optsearch.f0.world import build_world

H, RI = 480, 1
RAW = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/os-x4-regime-00*/*/x4_*.npz")


def main(out, pattern=RAW):
    mass, seen, cells = {}, set(), []
    for f in sorted(glob.glob(pattern)):
        m = re.search(r"x4_(\w+?)_(\d+)_(\w+)_N(\d+)_rf(on|off)\.npz", f)
        site, area, mot, N, rf = m.group(1), int(m.group(2)), m.group(3), int(m.group(4)), m.group(5)
        key = (site, area, mot, N, rf)
        if key in seen:
            continue
        seen.add(key)
        js = json.load(open(f[:-4] + ".json"))
        best = js["best_rule"]
        if (site, area) not in mass:
            mass[(site, area)] = build_world(site, area, "static").area_mass
        mm = mass[(site, area)]
        z = np.load(f)
        rec = dict(site=site, cls=site[:2], area=area, motion=mot, N=N, rf=rf, best_rule=best, m_area=mm, n=int(len(z["oracle|tau"])))
        for nm, arm in (("oracle", "oracle"), ("best", best)):
            t = z[f"{arm}|tau"][:, RI].astype(float)
            ia = z[f"{arm}|in_area0"].astype(bool)
            Jt = np.where(t < 0, H, np.minimum(t, H))
            Jt2 = np.minimum(Jt, 120)
            rec[f"{nm}_in_share"] = float(ia.mean())
            rec[f"{nm}_P8h_raw"] = float((t >= 0).mean())
            rec[f"{nm}_J8h_raw"] = float(Jt.mean())
            rec[f"{nm}_P8h_in"] = float((t[ia] >= 0).mean()) if ia.any() else np.nan
            rec[f"{nm}_J8h_in"] = float(Jt[ia].mean()) if ia.any() else np.nan
            rec[f"{nm}_J2h_in"] = float(Jt2[ia].mean()) if ia.any() else np.nan
            rec[f"{nm}_P8h_adj"] = mm * rec[f"{nm}_P8h_in"]
            rec[f"{nm}_J8h_adj"] = mm * rec[f"{nm}_J8h_in"] + (1 - mm) * H
            rec[f"{nm}_J2h_adj"] = mm * rec[f"{nm}_J2h_in"] + (1 - mm) * 120
        rec["dJ8h_raw"] = rec["best_J8h_raw"] - rec["oracle_J8h_raw"]
        rec["dJ8h_adj"] = rec["best_J8h_adj"] - rec["oracle_J8h_adj"]
        rec["pct_raw"] = 100 * rec["dJ8h_raw"] / rec["best_J8h_raw"]
        rec["pct_adj"] = 100 * rec["dJ8h_adj"] / rec["best_J8h_adj"]
        rec["per_found_adj"] = rec["dJ8h_adj"] / max(rec["oracle_P8h_adj"], 1e-9)
        cells.append(rec)
    agg = collections.defaultdict(list)
    for c in cells:
        agg[(c["area"], c["motion"], c["N"], c["rf"])].append(c)
    table = []
    for k, cs in sorted(agg.items()):
        mean = lambda f: float(np.nanmean([c[f] for c in cs]))
        table.append(dict(area=k[0], motion=k[1], N=k[2], rf=k[3], n_sites=len(cs), in_share_block=mean("oracle_in_share"),
                          m_area=mean("m_area"), oracle_P8h_raw=mean("oracle_P8h_raw"), oracle_P8h_adj=mean("oracle_P8h_adj"),
                          oracle_P8h_in=mean("oracle_P8h_in"), oracle_J8h_raw=mean("oracle_J8h_raw"), oracle_J8h_adj=mean("oracle_J8h_adj"),
                          dJ8h_raw=mean("dJ8h_raw"), dJ8h_adj=mean("dJ8h_adj"), pct_raw=mean("pct_raw"), pct_adj=mean("pct_adj"),
                          per_found_adj=mean("per_found_adj")))
    # flags: conclusions that change
    flags = []
    for (area, mot, rf) in sorted({(t["area"], t["motion"], t["rf"]) for t in table}):
        rows = sorted([t for t in table if (t["area"], t["motion"], t["rf"]) == (area, mot, rf)], key=lambda t: t["N"])
        Ns = [t["N"] for t in rows]
        raw = [t["oracle_P8h_raw"] for t in rows]
        adj = [t["oracle_P8h_adj"] for t in rows]
        if any(b < a - 0.01 for a, b in zip(raw, raw[1:])) and all(b >= a - 0.01 for a, b in zip(adj, adj[1:])):
            flags.append(f"{area}% {mot} rf={rf}: raw oracle P8h falls with N ({np.round(raw, 3).tolist()} at N={Ns}); "
                         f"post-stratified it is non-decreasing ({np.round(adj, 3).tolist()}).")
        for t in rows:
            if np.sign(round(t["dJ8h_raw"], 1)) != np.sign(round(t["dJ8h_adj"], 1)) or abs(t["dJ8h_adj"] - t["dJ8h_raw"]) > 2 or abs(t["pct_adj"] - t["pct_raw"]) > 1:
                flags.append(f"{area}% {mot} N{t['N']} rf={rf}: gap best-oracle {t['dJ8h_raw']:+.2f} -> {t['dJ8h_adj']:+.2f} min "
                             f"({t['pct_raw']:+.2f} -> {t['pct_adj']:+.2f} % of J)")
    json.dump(dict(label="post-hoc post-stratification by in-area share (SIM-4-largeN, D0059 item 2); no reruns",
                   method=__doc__, flags=flags, table=table, cells=cells), open(out, "w"), indent=0, default=float)
    return table, flags


if __name__ == "__main__":
    t, fl = main(sys.argv[1], *(sys.argv[2:3]))
    for r in t:
        print(r["area"], r["motion"], r["N"], r["rf"], f"share {r['in_share_block']:.3f}/{r['m_area']:.3f}",
              f"P8h raw {r['oracle_P8h_raw']:.3f} adj {r['oracle_P8h_adj']:.3f}", f"dJ raw {r['dJ8h_raw']:+.2f} adj {r['dJ8h_adj']:+.2f}",
              f"pct {r['pct_raw']:+.2f}->{r['pct_adj']:+.2f}")
    print("FLAGS:"); [print(" ", f) for f in fl]
