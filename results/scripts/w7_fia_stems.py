"""W7 task B: FIA plot stand structure near each dev site vs the simulator's stem model (world/stems.py).

Reads the USFS FIA DataMart state zips (PLOT, COND, TREE, P2VEG_SUBP_STRUCTURE; untrusted downloads, streamed from the
zip with the csv module, never extracted; run with python -I and PYTHONPATH unset: the site/sim side is computed by
w7_sim_stems.py and passed in as JSON).
usage: python -I w7_fia_stems.py <fia_raw_dir> <sim_stems.json> <out.json>

Per plot (latest annual measurement 2010+, PLOT_STATUS_CD 1, exactly one condition, forested, CONDPROP_UNADJ 1):
  N12  live trees/ha with DBH >= 12.7 cm (5.0 in)    = sum TPA_UNADJ x 2.47105 (subplot / macroplot expansion)
  QMD12, BA12; saplings 2.54-12.7 cm per ha (microplot TPA_UNADJ ~ 74.965) and their QMD
  top height = mean HT of the 100 thickest trees/ha (analogue of the CHM cell p90)
  SDI12 = N12 (QMD12 / 25.4 cm)^1.605 (Reineke, QMD form); RD_sim = SDI12 / SDI_MAX_SIM (stems.SDI_MAX = 1000)
  P2 vegetation structure: cover % by layer (1: 0-0.6 m, 2: 0.6-1.8, 3: 1.8-4.9, 4: > 4.9 m) and growth habit,
  mean over the plot's sampled subplots (east: a subsample of plots; PNW: all plots).
Matching: plots within 50 km of the IPP (public FIA coordinates are fuzzed up to ~1.6 km), elevation inside the
site tile's forested-cell p10-p90 elevation band +- 150 m, and forest-type groups that make up >= 80 % of those plots.
"""
import csv
import io
import json
import math
import sys
import zipfile

import numpy as np

STATES = {"E1a_smokies": ["TN", "NC"], "E1b_shenandoah": ["VA", "WV"], "E2a_ncascades": ["WA"],
          "E2b_olympic": ["WA"], "E5a_newriver": ["WV", "VA"], "E5b_columbia": ["OR", "WA"]}
R_KM = 50.0
ELEV_MARGIN_M = 150.0
TPA2HA = 2.47105
SDI_MAX_SIM = 1000.0
DBH_PER_H_SIM = 0.015
# FIA forest-type groups (FIADB user guide appendix D): lower bound of FORTYPCD -> group name
GROUPS = [(100, "white/red/jack pine"), (120, "spruce/fir"), (140, "longleaf/slash pine"), (160, "loblolly/shortleaf"),
          (170, "other eastern softwoods"), (180, "pinyon/juniper"), (200, "Douglas-fir"), (220, "ponderosa pine"),
          (240, "western white pine"), (260, "fir/spruce/mountain hemlock"), (280, "lodgepole pine"),
          (300, "hemlock/Sitka spruce"), (320, "western larch"), (340, "redwood"), (360, "other western softwoods"),
          (370, "California mixed conifer"), (380, "exotic softwoods"), (400, "oak/pine"), (500, "oak/hickory"),
          (600, "oak/gum/cypress"), (700, "elm/ash/cottonwood"), (800, "maple/beech/birch"), (900, "aspen/birch"),
          (910, "alder/maple"), (920, "western oak"), (940, "tanoak/laurel"), (950, "other western hardwoods"),
          (960, "other hardwoods"), (980, "tropical hardwoods"), (990, "exotic hardwoods"), (999, "nonstocked")]


def group(fortyp):
    g = None
    for lo, name in GROUPS:
        if fortyp >= lo:
            g = name
    return g


def rows(zpath):
    with zipfile.ZipFile(zpath) as z:
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        with z.open(name) as fh:
            rd = csv.reader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace", newline=""))
            hdr = next(rd)
            ix = {h: i for i, h in enumerate(hdr)}
            for row in rd:
                yield ix, row


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return math.nan


def hav_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def boot_med(x, rng, n=2000, f=np.median):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return None
    ii = rng.integers(0, x.size, (n, x.size))
    b, bm = np.median(x[ii], axis=1), x[ii].mean(axis=1)
    return dict(n=int(x.size), median=round(float(np.median(x)), 4), ci95=[round(float(np.percentile(b, 2.5)), 4),
                round(float(np.percentile(b, 97.5)), 4)], p25=round(float(np.percentile(x, 25)), 4),
                p75=round(float(np.percentile(x, 75)), 4), mean=round(float(x.mean()), 4),
                mean_ci95=[round(float(np.percentile(bm, 2.5)), 4), round(float(np.percentile(bm, 97.5)), 4)])


def main(raw, sim_json, out):
    sim = json.load(open(sim_json))
    states = sorted({s for v in STATES.values() for s in v})
    # ---- plots: latest annual measurement within R_KM of any site ------------------------------------------------
    latest = {}
    for st in states:
        for ix, r in rows(f"{raw}/{st}_PLOT.zip"):
            inv = int(fnum(r[ix["INVYR"]]) or 0)
            if not (2010 <= inv <= 2030) or r[ix["PLOT_STATUS_CD"]] != "1":
                continue
            lat, lon = fnum(r[ix["LAT"]]), fnum(r[ix["LON"]])
            near = {sid: hav_km(lat, lon, v["ipp_lat"], v["ipp_lon"]) for sid, v in sim.items() if st in STATES[sid]}
            near = {k: d for k, d in near.items() if d <= R_KM}
            if not near:
                continue
            key = (st, r[ix["UNITCD"]], r[ix["COUNTYCD"]], r[ix["PLOT"]])
            if key in latest and latest[key]["invyr"] >= inv:
                continue
            latest[key] = dict(cn=r[ix["CN"]], st=st, invyr=inv, lat=lat, lon=lon, elev_m=fnum(r[ix["ELEV"]]) * 0.3048,
                               near=near, p2veg=r[ix["P2VEG_SAMPLING_STATUS_CD"]])
    plots = {v["cn"]: v for v in latest.values()}
    print("plots within", R_KM, "km:", len(plots), flush=True)
    # ---- conditions: single forested condition covering the whole plot -------------------------------------------
    conds = {}
    for st in states:
        for ix, r in rows(f"{raw}/{st}_COND.zip"):
            cn = r[ix["PLT_CN"]]
            if cn in plots:
                conds.setdefault(cn, []).append(dict(status=r[ix["COND_STATUS_CD"]], prop=fnum(r[ix["CONDPROP_UNADJ"]]),
                                                     fortyp=fnum(r[ix["FORTYPCD"]]), cover=fnum(r[ix["LIVE_CANOPY_CVR_PCT"]]),
                                                     stdsz=r[ix["STDSZCD"]], age=fnum(r[ix["STDAGE"]]),
                                                     reserv=r[ix["RESERVCD"]], balive=fnum(r[ix["BALIVE"]])))
    keep = {}
    n_multi = 0
    for cn, cl in conds.items():
        if len(cl) == 1 and cl[0]["status"] == "1" and cl[0]["prop"] >= 0.999 and np.isfinite(cl[0]["fortyp"]):
            keep[cn] = dict(plots[cn], **cl[0], group=group(int(cl[0]["fortyp"])))
        elif any(c["status"] == "1" for c in cl):
            n_multi += 1
    print("single-condition forested plots:", len(keep), " multi-condition forested plots dropped:", n_multi, flush=True)
    # ---- trees ----------------------------------------------------------------------------------------------------
    trees = {cn: [] for cn in keep}
    for st in states:
        if not any(v["st"] == st for v in keep.values()):
            continue
        for ix, r in rows(f"{raw}/{st}_TREE.zip"):
            cn = r[ix["PLT_CN"]]
            if cn in trees and r[ix["STATUSCD"]] == "1":
                d, tpa = fnum(r[ix["DIA"]]), fnum(r[ix["TPA_UNADJ"]])
                if np.isfinite(d) and np.isfinite(tpa) and d >= 1.0:
                    trees[cn].append((d * 2.54, fnum(r[ix["HT"]]) * 0.3048, tpa * TPA2HA))
        print("trees read", st, flush=True)
    # ---- P2 vegetation structure ------------------------------------------------------------------------------------
    veg = {}
    for st in states:
        for ix, r in rows(f"{raw}/{st}_P2VEG_SUBP_STRUCTURE.zip"):
            cn = r[ix["PLT_CN"]]
            if cn in keep:
                v = veg.setdefault(cn, {"subp": set(), "cov": {}})
                v["subp"].add(r[ix["SUBP"]])
                k = (r[ix["GROWTH_HABIT_CD"]], r[ix["LAYER"]])
                v["cov"][k] = v["cov"].get(k, 0.0) + fnum(r[ix["COVER_PCT"]])
    # ---- per-plot metrics --------------------------------------------------------------------------------------------
    for cn, p in keep.items():
        a = np.array(trees[cn], float).reshape(-1, 3)
        dia, ht, w = a[:, 0], a[:, 1], a[:, 2]
        big, sap = dia >= 12.7, (dia >= 2.54) & (dia < 12.7)
        p["n12"] = float(w[big].sum())
        p["qmd12"] = float(math.sqrt((w[big] * dia[big] ** 2).sum() / p["n12"])) if p["n12"] > 0 else math.nan
        p["ba12"] = float((w[big] * math.pi * (dia[big] / 200.0) ** 2).sum())
        p["nsap"] = float(w[sap].sum())
        p["qmd_sap"] = float(math.sqrt((w[sap] * dia[sap] ** 2).sum() / p["nsap"])) if p["nsap"] > 0 else math.nan
        o = np.argsort(-dia)
        cum = np.cumsum(w[o])
        top = o[: int(np.searchsorted(cum, 100.0)) + 1]
        hv = np.isfinite(ht[top])
        p["h_top"] = float(np.average(ht[top][hv], weights=w[top][hv])) if hv.any() else math.nan
        p["sdi12"] = p["n12"] * (p["qmd12"] / 25.4) ** 1.605 if p["n12"] > 0 else 0.0
        p["rd_sim"] = p["sdi12"] / SDI_MAX_SIM
        # RD that reproduces FIA N12 when QMD follows the sim's rule 0.015 x top height (cover 1 in a forested plot)
        q_sim = max(DBH_PER_H_SIM * p["h_top"], 0.05) * 100.0 if np.isfinite(p["h_top"]) else math.nan
        p["rd_at_sim_qmd"] = p["n12"] / (SDI_MAX_SIM * (q_sim / 25.4) ** -1.605) if np.isfinite(q_sim) else math.nan
        p["qmd_per_h"] = p["qmd12"] / 100.0 / p["h_top"] if p["h_top"] > 5 else math.nan
        if cn in veg:
            ns = len(veg[cn]["subp"])
            cov = {f"{h}_L{l}": c / ns for (h, l), c in veg[cn]["cov"].items()}
            p["veg"] = cov
            p["veg_nsubp"] = ns
    # ---- per-site summaries --------------------------------------------------------------------------------------------
    rng = np.random.default_rng(7)
    res = dict(method=__doc__.split("Per plot")[1].strip(), source=dict(
        datamart="https://apps.fs.usda.gov/fia/datamart/CSV/<ST>_{PLOT,COND,TREE,P2VEG_SUBP_STRUCTURE}.zip",
        states=states, downloaded="2026-12-06"), sites={})
    for sid, sv in sim.items():
        near = [p for p in keep.values() if sid in p["near"] and p["n12"] > 0 and np.isfinite(p["h_top"])]
        lo, hi = sv["elev_forest_p10"] - ELEV_MARGIN_M, sv["elev_forest_p90"] + ELEV_MARGIN_M
        ev = [p for p in near if lo <= p["elev_m"] <= hi]
        gc = {}
        for p in ev:
            gc[p["group"]] = gc.get(p["group"], 0) + 1
        order = sorted(gc, key=lambda g: -gc[g])
        groups, acc = [], 0
        for g in order:
            groups.append(g); acc += gc[g]
            if acc >= 0.8 * len(ev):
                break
        mt = [p for p in ev if p["group"] in groups]

        def summ(ps):
            if len(ps) < 3:
                return dict(n_plots=len(ps))
            f = lambda k: [p.get(k, math.nan) for p in ps]
            hq = np.array([[p["h_top"], p["qmd12"] / 100.0] for p in ps if p["h_top"] > 5])
            slope = float((hq[:, 0] * hq[:, 1]).sum() / (hq[:, 0] ** 2).sum())   # QMD = a H through the origin
            bs = []
            for _ in range(2000):
                b = hq[rng.integers(0, len(hq), len(hq))]
                bs.append((b[:, 0] * b[:, 1]).sum() / (b[:, 0] ** 2).sum())
            lin = np.polyfit(hq[:, 0], hq[:, 1], 1)
            out = dict(n_plots=len(ps), n12_ha=boot_med(f("n12"), rng), qmd12_cm=boot_med(f("qmd12"), rng),
                       ba12_m2ha=boot_med(f("ba12"), rng), h_top_m=boot_med(f("h_top"), rng),
                       sdi12=boot_med(f("sdi12"), rng), rd_sim=boot_med(f("rd_sim"), rng),
                       rd_at_sim_qmd=boot_med(f("rd_at_sim_qmd"), rng),
                       qmd_per_h=boot_med(f("qmd_per_h"), rng),
                       qmd_vs_h_origin_slope=dict(a=round(slope, 5), ci95=[round(float(np.percentile(bs, 2.5)), 5),
                                                                          round(float(np.percentile(bs, 97.5)), 5)]),
                       qmd_vs_h_linear=dict(intercept_m=round(float(lin[1]), 4), slope=round(float(lin[0]), 5)),
                       saplings_ha=boot_med(f("nsap"), rng), qmd_sap_cm=boot_med(f("qmd_sap"), rng),
                       live_canopy_cover_pct=boot_med(f("cover"), rng),
                       reserved_share=round(float(np.mean([p["reserv"] == "1" for p in ps])), 3),
                       groups={g: sum(1 for p in ps if p["group"] == g) for g in sorted({p["group"] for p in ps})})
            vp = [p for p in ps if "veg" in p]
            if vp:
                def cov(habits, layers):
                    return [float(np.mean([min(100.0, sum(p["veg"].get(f"{h}_L{l}", 0.0) for h in habits))
                                           for l in layers])) for p in vp]
                out["p2veg"] = dict(n_plots=len(vp),
                                    shrub_L3_pct=boot_med(cov(["SH"], ["3"]), rng),
                                    woody_L3_pct=boot_med(cov(["SH", "TT", "NT"], ["3"]), rng),
                                    woody_L2_pct=boot_med(cov(["SH", "TT", "NT"], ["2"]), rng),
                                    tree_L4_pct=boot_med(cov(["TT", "NT"], ["4"]), rng),
                                    note="woody = shrubs (SH) + tally (TT) + non-tally (NT) tree species foliage in the "
                                         "layer; layer 2 = 0.6-1.8 m, layer 3 = 1.8-4.9 m (the 3-8 m flight band's "
                                         "lower part), layer 4 > 4.9 m; habit covers summed and capped at 100 %")
            return out

        fm = summ(mt)
        res["sites"][sid] = dict(sim=sv, elev_band_m=[round(lo), round(hi)], fia_all_50km=summ(near),
                                 fia_elev_matched=summ(ev), matched_groups=groups, fia_matched=fm)
        if "n12_ha" in fm:
            # what the sim's inputs would need to reproduce the matched FIA medians (the sim's height is the CHM p90)
            h_chm, q_sim = sv["h_p90_m"]["p50"], sv["qmd_cm"]["p50"]
            n_f, q_f, sdi_f = fm["n12_ha"]["median"], fm["qmd12_cm"]["median"], fm["sdi12"]["median"]
            res["sites"][sid]["implied"] = dict(
                chm_p90_over_fia_top_height=round(h_chm / fm["h_top_m"]["median"], 3),
                qmd_per_chm_h=round(q_f / 100.0 / h_chm, 5),
                qmd_per_true_h=fm["qmd_vs_h_origin_slope"],
                sdi=sdi_f, rd_vs_sdimax_1000=round(sdi_f / SDI_MAX_SIM, 3),
                rd_for_fia_n_at_current_qmd=round(n_f / (SDI_MAX_SIM * (q_sim / 25.4) ** -1.605), 3),
                sim_over_fia_stems=round(sv["stems_ha"]["p50"] / n_f, 3), sim_over_fia_qmd=round(q_sim / q_f, 3),
                saplings_per_m2_mean=round(fm["saplings_ha"]["mean"] / 1e4, 4),
                saplings_per_m2_mean_ci95=[round(v / 1e4, 4) for v in fm["saplings_ha"]["mean_ci95"]])
        print(sid, len(near), len(ev), len(mt), groups, flush=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
