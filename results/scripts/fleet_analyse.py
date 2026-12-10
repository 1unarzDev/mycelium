"""Fleet study analysis (SYSTEM §13 H1-H5; cells in fleet_study.py). Reads the eval_final checkpoints of the study tags
(results/fleet/study/runs/<prefix>_{smoke,s1,s2,s3}/ckpt_*.jsonl, or --tags), resolves aliased cells (identical configs
run once), and writes to results/fleet/study/ (or --out):
  cells.csv       per (cell, policy): n, POS_T, obj_rb, bound, POS / bound, duplicate share (all / other drones),
                  missed mass, fleet $, POS per $100k; real subjects: P(found), detection -> delivery latency split into
                  holding (no route) and transit, review, link share; false dispatches; clamps per class
  contrasts.csv   paired differences over common seeds with 95 % CIs (t quantile), per hypothesis
  study.json      both, plus the canopy strata and inputs
  tables.md       the H1-H5 tables in markdown (paste into BENCHMARKS.md)
Paired: every cell uses the same seeds (760000 + k), so differences between cells and between policies in a cell are
paired on the world draw (site, weather, subject, base placement). A difference of differences (e.g. coordination value
of C minus that of A) is paired the same way.
  python results/scripts/fleet_analyse.py [--prefix fleet] [--tags fleet_s1,fleet_s2] [--out DIR]
"""
import argparse, csv, glob, json, math, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fleet_study as FS                                              # noqa: E402

try:
    from scipy.stats import t as _T
    tq = lambda n: float(_T.ppf(0.975, max(n - 1, 1)))
except Exception:                                                     # pragma: no cover
    tq = lambda n: 1.96


# ---------------------------------------------------------------------------------------------------------------------
def load_rows(dirs):
    from eval_final import read_ckpts
    rows = []
    for d in dirs:
        for r in read_ckpts(d).values():
            if "error" not in r:
                rows.append(r)
    return rows


def index(rows):
    """(kind, regime, pol, seed) -> row; bound: (regime, seed, thr) -> row."""
    M, B = {}, {}
    for r in rows:
        if r["kind"] == "bound":
            B[(r["regime"], r["seed"], r["thr"])] = r
        else:
            M[(r["kind"], r["regime"], r["pol"], r["seed"])] = r
    return M, B


def resolve(M, B):
    """add aliased cells (fleet_study.ALIAS / BLANK_FROM) as copies under their own names."""
    for name, src in list(FS.ALIAS.items()) + [(k, v) for k, v in FS.BLANK_FROM.items()]:
        blank_only = name in FS.BLANK_FROM
        for (kind, rg, pol, s), r in list(M.items()):
            if rg == src and (not blank_only or kind == "blank"):
                M.setdefault((kind, name, pol, s), dict(r, regime=name, alias_of=src))
        for (rg, s, th), r in list(B.items()):
            if rg == src:
                B.setdefault((name, s, th), dict(r, regime=name))


_COVER = {}


def canopy_strata(sites):
    """site -> 'closed' | 'open' by mean canopy cover of the grid (split at the median of the study's sites)."""
    from optsearch.world import site as S
    for sid in sites:
        if sid not in _COVER:
            try:
                _COVER[sid] = float(np.mean(S.load(sid).cells["cover"]))
            except Exception:
                _COVER[sid] = float("nan")
    v = [c for c in (_COVER[s] for s in sites) if np.isfinite(c)]
    med = float(np.median(v)) if v else 0.5
    return {s: ("closed" if _COVER[s] > med else "open") for s in sites}, {s: round(_COVER[s], 3) for s in sites}, med


# ---------------------------------------------------------------------------------------------------------------------
def metric(r, key, B):
    """value of a named metric for a mission row (None when not applicable)."""
    if r is None:
        return None
    if key == "pos_over_bound":
        b = B.get((r["regime"], r["seed"], r["thr"]))
        return r["pos_T"] / b["bound_T"] if b and b["bound_T"] > 0 else None
    if key == "bound_T":
        b = B.get((r["regime"], r["seed"], r["thr"]))
        return b["bound_T"] if b else None
    if key == "obj_rb_min":
        return r["obj_rb"] / 60 if r.get("obj_rb") is not None else None
    if key == "found_uncond":
        return r["found"] * (1 - r["p_out"]) if r.get("found") is not None else None
    if key.endswith("_min") and key[:-4] + "_s" in r:
        v = r.get(key[:-4] + "_s")
        return v / 60 if v is not None else None
    v = r.get(key)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else (float(v) if isinstance(v, bool) else v)


BLANK_M = ["pos_T", "obj_rb_min", "bound_T", "pos_over_bound", "dup_share", "dup_other", "dup_self", "missed_mass",
           "missed_share", "lost", "util_T"]
REAL_M = ["found", "found_uncond", "lat_deliver_min", "lat_hold_min", "lat_route_min", "lat_review_min",
          "lat_actionable_min", "link_share", "hold_share", "false_dispatch", "dets_false", "lost"]


def ms(vals):
    x = np.array([v for v in vals if v is not None and np.isfinite(v)], float)
    if len(x) == 0:
        return None, None, 0
    if len(x) == 1:
        return float(x.mean()), None, 1
    return float(x.mean()), float(tq(len(x)) * x.std(ddof=1) / math.sqrt(len(x))), int(len(x))


def cell_table(M, B):
    out = []
    keys = sorted({(rg, pol) for (_, rg, pol, _) in M})
    for rg, pol in keys:
        bl = [r for (k, g, p, s), r in M.items() if k == "blank" and g == rg and p == pol]
        rl = [r for (k, g, p, s), r in M.items() if k == "real" and g == rg and p == pol]
        any_r = (bl or rl)[0]
        row = dict(cell=rg, hyp=rg.split("_")[0], team=any_r.get("team", ""), pol=pol, n_blank=len(bl), n_real=len(rl),
                   fleet_usd=any_r.get("fleet_usd"), alias_of=any_r.get("alias_of", ""))
        for k in BLANK_M:
            m, ci, n = ms([metric(r, k, B) for r in bl])
            row[k], row[k + "_ci"] = m, ci
        for k in REAL_M:
            m, ci, n = ms([metric(r, k, B) for r in rl])
            row["real_" + k], row["real_" + k + "_ci"] = m, ci
        if bl:                                           # ratio of means (the bound column of BENCHMARKS)
            pb = [(r["pos_T"], metric(r, "bound_T", B)) for r in bl if metric(r, "bound_T", B)]
            row["pos_over_bound_rom"] = float(np.mean([a for a, _ in pb]) / np.mean([b for _, b in pb])) if pb else None
        row["pos_per_100k"] = (row["pos_T"] / row["fleet_usd"] * 1e5) if row.get("pos_T") is not None and row["fleet_usd"] else None
        cl = {}
        for r in bl + rl:
            for k, v in r.items():
                if k.startswith("clamps_"):
                    cl[k] = cl.get(k, 0) + v
        nmis = max(len(bl) + len(rl), 1)
        row["clamps_per_mission"] = sum(cl.values()) / nmis
        row["clamps_by_class"] = ";".join(f"{k[7:]}:{v / nmis:.1f}" for k, v in sorted(cl.items()))
        out.append(row)
    return out


def paired(M, B, a, b, key, kind="blank", strat=None, sites_strat=None):
    """mean, 95 % CI half-width, n of metric(a) - metric(b) over common seeds. a / b: (regime, pol) or a list of
    ((regime, pol), sign) terms for differences of differences."""
    terms = [(a, 1.0), (b, -1.0)] if not isinstance(a, list) else a
    per = []
    seeds = None
    vals = []
    for (rg, pol), sg in terms:
        d = {s: metric(r, key, B) for (k, g, p, s), r in M.items() if k == kind and g == rg and p == pol}
        d = {s: v for s, v in d.items() if v is not None and np.isfinite(v)}
        if strat is not None:
            d = {s: v for s, v in d.items() if sites_strat.get(M[(kind, rg, pol, s)]["site"]) == strat}
        vals.append((d, sg))
        seeds = set(d) if seeds is None else seeds & set(d)
    if not seeds:
        return None, None, 0
    x = np.array([sum(sg * d[s] for d, sg in vals) for s in sorted(seeds)])
    if len(x) < 2:
        return float(x.mean()), None, len(x)
    return float(x.mean()), float(tq(len(x)) * x.std(ddof=1) / math.sqrt(len(x))), int(len(x))


# ---------------------------------------------------------------------------------------------------------------------
def contrasts(M, B, pols, strata):
    """the H1-H5 contrasts (fleet_study.cells naming)."""
    have = {g for (_, g, _, _) in M}
    C = []

    def add(hyp, label, a, b, keys, kind="blank", strat=None):
        for pol in pols:
            A = [((ra, pol), sg) for (ra, sg) in a] if isinstance(a, list) else (a, pol)
            Bb = None if isinstance(a, list) else (b, pol)
            regs = [ra for ra, _ in a] if isinstance(a, list) else [a, b]
            if not all(r in have for r in regs):
                continue
            for k in keys:
                m, ci, n = paired(M, B, A, Bb, k, kind, strat, strata) if Bb else paired(M, B, A, None, k, kind, strat, strata)
                if n:
                    C.append(dict(hyp=hyp, contrast=label, pol=pol, metric=k, kind=kind, stratum=strat or "all",
                                  mean=m, ci95=ci, n=n))

    KB = ["pos_T", "obj_rb_min", "dup_other", "missed_mass"]
    # H1 endurance at equal count, base 1.5 / 3 km, 6 h; interaction with base distance; equal cost
    for cls in ("B", "C", "C2"):
        for b in ("b15", "b30"):
            add("H1", f"4{cls} - 4A ({b})", f"H1_4{cls}_{b}", f"H1_4A_{b}", KB)
        add("H1", f"(4{cls} - 4A) at 3 km - at 1.5 km",
            [(f"H1_4{cls}_b30", 1.0), (f"H1_4A_b30", -1.0), (f"H1_4{cls}_b15", -1.0), (f"H1_4A_b15", 1.0)], None, KB)
    add("H1", "4C - 4A (6 h)", "H1_4C_6h", "H1_4A_6h", KB)
    for g in sorted(have):
        if g.startswith("H1_eq_") and g.endswith("A"):
            add("H1", f"{g[6:]} - 4C (equal $)", g, "H1_4C_b15", KB)
        elif g.startswith("H1_eq_") and g.endswith("C"):
            add("H1", f"{g[6:]} - 4A (equal $)", g, "H1_4A_b15", KB)
    # H2 links: perfect - real (blank and real), relays vs searchers, growth of the gap with endurance
    for tm in ("8A", "6A_2Ar", "8C", "6C_2Cr"):
        add("H2", f"{tm}: perfect - real radio", f"H2_{tm}_perfect", f"H2_{tm}_real", ["pos_T", "obj_rb_min"])
        add("H2", f"{tm}: perfect - real radio", f"H2_{tm}_perfect", f"H2_{tm}_real",
            ["found", "lat_deliver_min", "lat_actionable_min"], kind="real")
    for c in ("A", "C"):
        add("H2", f"6{c}+2{c}r - 8{c} (real radio)", f"H2_6{c}_2{c}r_real", f"H2_8{c}_real", ["pos_T", "obj_rb_min"])
        add("H2", f"6{c}+2{c}r - 8{c} (real radio)", f"H2_6{c}_2{c}r_real", f"H2_8{c}_real",
            ["found", "lat_deliver_min", "lat_hold_min"], kind="real")
    add("H2", "(perfect - real) 8C - 8A", [("H2_8C_perfect", 1.0), ("H2_8C_real", -1.0), ("H2_8A_perfect", -1.0),
                                           ("H2_8A_real", 1.0)], None, ["pos_T"])
    # r2 cells (fleet_study.R2): H2 relays vs searchers and perfect vs real radio for 4C at 3 km; H5 one big craft + 3A
    add("H2", "4C at 3 km: perfect - real radio", "H2_4C_b30_perfect", "H2_4C_b30_real", ["pos_T", "obj_rb_min"])
    add("H2", "4C at 3 km: perfect - real radio", "H2_4C_b30_perfect", "H2_4C_b30_real",
        ["found", "lat_deliver_min", "lat_hold_min", "lat_actionable_min"], kind="real")
    for tm in ("1E_3A", "1D_3A"):
        for ref, lab in (("H1_4A_b15", "4A"), ("H1_4C_b15", "4C")):
            add("H5", f"{tm.replace('_', '+')} - {lab}", f"H5_{tm}", ref, ["pos_T", "obj_rb_min", "dup_other", "missed_mass"])
            add("H5", f"{tm.replace('_', '+')} - {lab}", f"H5_{tm}", ref, ["pos_T"], strat="closed")
            add("H5", f"{tm.replace('_', '+')} - {lab}", f"H5_{tm}", ref, ["pos_T"], strat="open")
    # H3 coordination value = real comms - none, by size and class; C - A
    for n in (2, 4, 8, 16):                                  # coordination value = rule - rule_nc (claims ignored)
        for c in ("A", "C"):
            g = f"H3_{n}{c}_real"
            if g in have:
                for k in ("pos_T", "obj_rb_min", "dup_other", "missed_mass"):
                    m, ci, nn = paired(M, B, (g, "rule"), (g, "rule_nc"), k)
                    if nn:
                        C.append(dict(hyp="H3", contrast=f"{n}{c}: coordination value (rule - rule_nc)", pol="rule",
                                      metric=k, kind="blank", stratum="all", mean=m, ci95=ci, n=nn))
        gA, gC = f"H3_{n}A_real", f"H3_{n}C_real"
        if gA in have and gC in have:
            m, ci, nn = paired(M, B, [((gC, "rule"), 1.0), ((gC, "rule_nc"), -1.0), ((gA, "rule"), -1.0),
                                      ((gA, "rule_nc"), 1.0)], None, "pos_T")
            if nn:
                C.append(dict(hyp="H3", contrast=f"{n}: coordination value C - A", pol="rule", metric="pos_T",
                              kind="blank", stratum="all", mean=m, ci95=ci, n=nn))
    # H4 sensors
    for c in ("C", "A"):
        add("H4", f"4{c}: thermal_320 - thermal_640", f"H4_4{c}_t320", f"H4_4{c}_t640", ["pos_T", "obj_rb_min"])
        add("H4", f"4{c}: thermal_320 - thermal_640", f"H4_4{c}_t320", f"H4_4{c}_t640",
            ["found", "false_dispatch", "dets_false"], kind="real")
    add("H4", "4C@agx_opt: thermal_1280t (tiled) - thermal_640", "H4_4C_t1280t", "H4_4C_t640_agx", ["pos_T", "obj_rb_min"])
    add("H4", "4C@agx_opt: thermal_1280t (tiled) - thermal_640", "H4_4C_t1280t", "H4_4C_t640_agx",
        ["found", "false_dispatch", "dets_false"], kind="real")
    add("H4", "4C: orin_agx_opt - default computer (thermal_640)", "H4_4C_t640_agx", "H4_4C_t640", ["pos_T", "lost"])
    add("H4", "cheap-many 8A:t320 - reliable-few 4C:t1280t", "H4_8A_t320", "H4_4C_t1280t", ["pos_T", "obj_rb_min"])
    add("H4", "cheap-many 8A:t320 - reliable-few 4C:t1280t", "H4_8A_t320", "H4_4C_t1280t",
        ["found", "false_dispatch"], kind="real")
    # H5 mixed vs homogeneous, by canopy stratum
    for strat in (None, "closed", "open"):
        for tm in ("2D_4A", "1E_4A", "2C2_4A", "4A_2C"):
            add("H5", f"{tm.replace('_', '+')} - 6A", f"H5_{tm}", "H5_6A", ["pos_T", "obj_rb_min", "dup_other"], strat=strat)
        add("H5", "3A+1F - 4A", "H5_3A_1F", "H5_4A", ["pos_T", "obj_rb_min"], strat=strat)
    # policy contrast inside every cell: rollout - rule (paired), blank
    ro = [p for p in pols if p.startswith("ro")]
    for g in sorted(have):
        for p in ro:
            for k in ("pos_T", "obj_rb_min", "dup_other"):
                m, ci, n = paired(M, B, (g, p), (g, "rule"), k)
                if n:
                    C.append(dict(hyp=g.split("_")[0], contrast=f"{g}: {p} - rule", pol=p, metric=k, kind="blank",
                                  stratum="all", mean=m, ci95=ci, n=n))
    return C


# ---------------------------------------------------------------------------------------------------------------------
def f(v, d=3):
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def fci(m, ci, d=3):
    return "-" if m is None else (f"{m:+.{d}f} ± {ci:.{d}f}" if ci is not None else f"{m:+.{d}f}")


def markdown(cells, C, info):
    L = [f"### Fleet study ({info['tags']}; seeds {info['seeds']}; 95 % CIs, paired on seeds)", ""]
    for hyp in ("H1", "H2", "H3", "H4", "H5"):
        cs = [c for c in cells if c["hyp"] == hyp]
        if not cs:
            continue
        L += [f"**{hyp} cells**", "",
              "| cell | team | policy | n | POS_T | POS/bound | dup (other) | missed mass | $k | POS/$100k | found | "
              "deliver min (hold / transit) | link share | clamps/mission |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in cs:
            L.append(f"| {c['cell']} | {c['team']} | {c['pol']} | {c['n_blank']}/{c['n_real']} | "
                     f"{f(c['pos_T'])} ± {f(c['pos_T_ci'])} | {f(c.get('pos_over_bound_rom'), 2)} | "
                     f"{f(c['dup_share'], 2)} ({f(c['dup_other'], 2)}) | {f(c['missed_mass'], 3)} | "
                     f"{f(c['fleet_usd'] / 1000 if c['fleet_usd'] else None, 0)} | {f(c['pos_per_100k'], 3)} | "
                     f"{f(c['real_found'], 2)} | {f(c['real_lat_deliver_min'], 1)} ({f(c['real_lat_hold_min'], 1)} / "
                     f"{f(c['real_lat_route_min'], 1)}) | {f(c['real_link_share'], 2)} | {f(c['clamps_per_mission'], 1)} |")
        L.append("")
        cc = [c for c in C if c["hyp"] == hyp and ": ro" not in c["contrast"]]
        if cc:
            L += [f"**{hyp} contrasts**", "", "| contrast | policy | stratum | metric | mean ± 95 % CI | n |",
                  "|---|---|---|---|---|---|"]
            for c in cc:
                d = 1 if c["metric"].endswith("_min") else 4
                L.append(f"| {c['contrast']} | {c['pol']} | {c['stratum']} | {c['metric']} ({c['kind']}) | "
                         f"{fci(c['mean'], c['ci95'], d)} | {c['n']} |")
            L.append("")
    rc = [c for c in C if ": ro" in c["contrast"] and c["metric"] == "pos_T"]
    if rc:
        L += ["**Rollout - rule per cell (blank POS_T)**", "", "| cell | mean ± 95 % CI | n |", "|---|---|---|"]
        L += [f"| {c['contrast'].split(':')[0]} | {fci(c['mean'], c['ci95'], 4)} | {c['n']} |" for c in rc]
        L.append("")
    if info.get("clamps"):
        L += ["**Clamped plans per mission, by drone class and policy** (illegal plans the engine corrected; should be 0 "
              "once the planners are class-aware)", "", "| policy | class | missions with the class | clamps / mission |",
              "|---|---|---|---|"]
        L += [f"| {p} | {k} | {v['n']} | {v['per_mission']:.2f} |" for (p, k), v in sorted(info["clamps"].items())]
        L.append("")
    L.append(f"Canopy strata (H5; mean grid cover, split at {info['cover_median']:.2f}): "
             + ", ".join(f"{s} {info['cover'][s]} {info['strata'][s]}" for s in sorted(info['strata'])))
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prefix", default="fleet")
    ap.add_argument("--tags", default=None, help="comma list of tags under results/fleet/study/runs (default prefix_s1..s3)")
    ap.add_argument("--runs", default=FS.RUNS)
    ap.add_argument("--out", default=FS.OUT)
    a = ap.parse_args()
    tags = a.tags.split(",") if a.tags else [f"{a.prefix}_{s}" for s in ("s1", "s2", "s3")]
    dirs = [os.path.join(a.runs, t) for t in tags if os.path.isdir(os.path.join(a.runs, t))]
    if not dirs:
        sys.exit(f"no run directories for {tags} under {a.runs}")
    rows = load_rows(dirs)
    M, B = index(rows)
    resolve(M, B)
    pols = sorted({p for (_, _, p, _) in M}, key=lambda p: (p != "rule", p))
    sites = sorted({r["site"] for r in M.values()})
    strata, cover, med = canopy_strata(sites)
    cells = cell_table(M, B)
    C = contrasts(M, B, [p for p in pols if not p.startswith("mow") and p != "rule_nc"], strata)
    seeds = sorted({s for (_, _, _, s) in M})
    from optsearch.eval import fleet as FL
    clamps = {}
    for (kind, g, p, sd), r in M.items():                 # per class: missions whose team has the class
        if r.get("alias_of"):
            continue
        for cls in {gr["cls"] for gr in FL.parse_team(r.get("team") or "N1R0")}:
            e = clamps.setdefault((p, cls), dict(n=0, total=0))
            e["n"] += 1; e["total"] += r.get(f"clamps_{cls}", 0)
    clamps = {k: dict(v, per_mission=v["total"] / max(v["n"], 1)) for k, v in clamps.items()}
    info = dict(tags=",".join(tags), seeds=f"{seeds[0]}-{seeds[-1]} ({len(seeds)})" if seeds else "-", strata=strata,
                cover=cover, cover_median=med, n_rows=len(rows), clamps=clamps)
    os.makedirs(a.out, exist_ok=True)
    stem = "" if not a.tags else "_".join(tags) + "_"
    for name, rr in ((f"{stem}cells.csv", cells), (f"{stem}contrasts.csv", C)):
        if rr:
            keys = list(dict.fromkeys(k for r in rr for k in r))
            with open(os.path.join(a.out, name), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rr)
    info_j = dict(info, clamps={f"{p}|{k}": v for (p, k), v in clamps.items()})
    json.dump(dict(info=info_j, cells=cells, contrasts=C), open(os.path.join(a.out, f"{stem}study.json"), "w"), indent=1,
              default=float)
    md = markdown(cells, C, info)
    open(os.path.join(a.out, f"{stem}tables.md"), "w").write(md)
    print(md)
