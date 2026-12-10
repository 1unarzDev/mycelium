"""SIM-F1-claims analysis (prereg.md rev 3 sections 2-5, 8). Frozen with the prereg; run once on the fetched rows.
EXPLORATORY numbers. Inputs:
  RAW_DIR   fetched job outputs: rows_*.jsonl and cells/*.npz (any nesting)
  FREEZE    freeze.json: in_scope [sites], los_half {site: "los"|"obstructed"}, edge_opt, edge_pess, sites, tipping,
            dev, heldout, link_agreement (pre-treatment, freeze_compute.py)
  BOUNDS    bounds.json from f1/claims_bounds.py: {cell_id: {B2, B2_in (COMM-BLIND, gating), B2_kernel (sensitivity),
            U_curve}}
  SNAP      snapshot.json: {site: {N: c_mc}} (f1/snapshot.py on nominal worlds)
  OUT       verdict json
usage: python -m optsearch.f1.claims_analyze RAW_DIR FREEZE BOUNDS SNAP OUT

Missing-cell policy (prereg 7, one rule everywhere): a rule whose gating cells are not all present (missing, VOID by an
invariant failure, or a failed oracle check) is NOT TESTED; it never passes or fails on a partial set. Each status is
True (holds) / False (fails) / None (not tested), and the reason is listed.
"""
import glob, json, os, sys
import numpy as np

SEED = 20261202
B_SITE = 10000
H = 480
DOSE = (0.0, 10.0, 20.0, 30.0)          # D0113 link-offset dose-response grid (Delta_obs dB, obstructed links)
HUM_SUF = "|hum2-15"                     # D0113 human-check-delay secondary arm
FACTORS = ("links", "detection", "motion", "energy", "resolution")


# ------------------------------------------------------------------------------------------------------------ rows
def load_rows(raw):
    """Rows by cell id. Duplicate ids (the same cell written by two jobs) keep the first file in sorted order and are
    listed; rows with a failed oracle re-evaluation (oracle_check False) are VOID and dropped."""
    rows, dups, void = {}, [], []
    for f in sorted(glob.glob(os.path.join(raw, "**", "rows_*.jsonl"), recursive=True)):
        for l in open(f):
            r = json.loads(l)
            if r.get("oracle_check") is False:
                void.append(r["cell_id"]); continue
            if r["cell_id"] in rows:
                dups.append(r["cell_id"]); continue
            rows[r["cell_id"]] = r
    rows["__meta__"] = dict(duplicates=dups, void_oracle=void)
    return rows


def r50(rec):
    return next(x for x in rec["rows"] if x["r_a"] == 50)


def site_boot(vals, stat=np.mean, q=0.95, seed=SEED):
    """vals: {site: value}. Returns (point, one-sided bound at quantile q) of stat over sites (site bootstrap)."""
    v = np.array([x for x in vals.values() if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return None, None
    rng = np.random.default_rng(seed)
    bs = np.array([stat(rng.choice(v, len(v))) for _ in range(B_SITE)])
    return float(stat(v)), float(np.quantile(bs, q))


def ci90(vals, stat=np.mean):
    p, lo = site_boot(vals, stat, 0.05)
    _, hi = site_boot(vals, stat, 0.95)
    return dict(n=len(vals), point=p, ci90=[lo, hi])


def cid(site, base, mast, N, motion, gate, suffix="", blk="A"):
    return f"{site}|{base}|{mast}|{N}|{motion}|{gate}{suffix}#{blk}"


def _and(*xs):
    """Three-valued AND: False if any False, else None if any None, else True."""
    if any(x is False for x in xs):
        return False
    if any(x is None for x in xs):
        return None
    return True


def _dlat(rec):
    r = r50(rec)
    return r["dlat"][0], r["dlat"][3]                 # point, one-sided 95 % lower bound (5th percentile)


# ------------------------------------------------------------------------------------------------------------ (i)
def _i_rules(rows, sites, suf, Ns=(4, 16, 64)):
    res, missing = {}, []
    for N in Ns:
        ids = {s: cid(s, "clearing", 0, N, "hashimoto", 1, suf) for s in sites}
        miss = [c for c in ids.values() if c not in rows]
        missing += miss
        hc = {s: r50(rows[c])["Hc"][0] for s, c in ids.items() if c in rows}
        tw = {s: r50(rows[c]).get("Hc_twin", [None])[0] for s, c in ids.items() if c in rows}
        pt, ub = site_boot(hc, np.mean, 0.95)
        ptw, ubw = site_boot(tw, np.mean, 0.95)
        res[N] = dict(n_sites=len(hc), mean_Hc=pt, ub95=ub, pass_=None if miss else bool(ub <= 8.0),
                      mean_Hc_twin=ptw, ub95_twin=ubw,
                      twin_pass=None if (miss or len([x for x in tw.values() if x is not None]) < len(sites)) else bool(ubw <= 8.0))
    return res, missing


def claim_i(rows, fr, snap):
    out = {}
    sites, ep = fr["sites"], fr["edge_pess"]
    for tag, suf in (("nominal", ""), ("pessimistic_edge", f"|obs{ep:+g}")):
        res, missing = _i_rules(rows, sites, suf)
        c4 = {s: r50(rows[c])["contact_rule"] for s in sites if (c := cid(s, "clearing", 0, 4, "hashimoto", 1, suf)) in rows}
        c64 = {s: r50(rows[c])["contact_rule"] for s in sites if (c := cid(s, "clearing", 0, 64, "hashimoto", 1, suf)) in rows}
        d = {s: c64[s] - c4[s] for s in c4 if s in c64}
        dpt, dlb = site_boot(d, np.mean, 0.05)
        mpt, mlb = site_boot(c64, np.median, 0.05)
        ib_complete = len(d) == len(sites)
        out[tag] = dict(i_a=res, i_a_pass=_and(*(res[N]["pass_"] for N in res)),
                        i_a_pass_N16plus=_and(*(res[N]["pass_"] for N in (16, 64))), missing=missing,
                        i_b=dict(diff=dpt, diff_lb=dlb, median_c64=mpt, median_c64_lb=mlb,
                                 pass_=(bool(dlb >= 0.05 and mlb >= 0.90) if ib_complete else None)))
    # F011
    from optsearch.f1.snapshot import s1
    obs = {}
    for s in sites:
        for N in (4, 16, 64):
            c = cid(s, "clearing", 0, N, "hashimoto", 1)
            if c in rows and s in snap:
                obs[(s, N)] = (r50(rows[c])["contact_rule"], snap[s][str(N)] if str(N) in snap[s] else snap[s][N], s1(N))
    if len(obs) == 3 * len(sites):
        ss = sorted({k[0] for k in obs})
        def drmse(pick):
            e1 = [obs[k][1] - obs[k][0] for s in pick for k in obs if k[0] == s]
            e0 = [obs[k][2] - obs[k][0] for s in pick for k in obs if k[0] == s]
            return float(np.sqrt(np.mean(np.square(e1))) - np.sqrt(np.mean(np.square(e0))))
        rng = np.random.default_rng(SEED)
        bs = [drmse(rng.choice(ss, len(ss))) for _ in range(B_SITE)]
        out["i_c"] = dict(dRMSE=drmse(ss), ub95=float(np.quantile(bs, 0.95)), pass_=float(np.quantile(bs, 0.95)) <= 0.02)
    else:
        out["i_c"] = dict(pass_=None, note=f"not tested: {len(obs)}/{3 * len(sites)} cells with snapshot")
    return out


# ------------------------------------------------------------------------------------------------------------ (ii)
def _band(ub, lb):
    return "certified" if ub <= 10 else ("not certified" if lb > 25 else "borderline")


def claim_ii(rows, fr, bounds, suffix="", Ns=(16, 64), sites=None, bases=("clearing", "d200"), pre="|nofa"):
    """(ii) band on the COMM-BLIND B2 (bounds.json 'B2'). suffix '' = primary; HUM_SUF = hum_delay arm (bound of the
    undelayed twin); pre+suffix selects other arms (e.g. '|nofa|dense2', '|nofa|obs+11'). Missing -> not tested."""
    sites = sites if sites is not None else fr["sites"]
    void, cells, missing = [], [], []
    for s in sites:
        for N in Ns:
            for base in bases:
                c = cid(s, base, 0, N, "static", 1, pre + suffix)
                key = c.split("#")[0]
                bkey = key.replace(HUM_SUF, "")
                if c not in rows or (key not in bounds and bkey not in bounds):
                    missing.append(key); continue
                r, b = r50(rows[c]), bounds.get(key) or bounds[bkey]
                J, Jin = r["J_rule"][0], r["J_rule_in"][0]
                g = (J - b["B2"]) / b["B2"]
                gi = (Jin - b["B2_in"]) / b["B2_in"] if b.get("B2_in") else None
                g2 = (J - (b["B2"] + 2.0)) / (b["B2"] + 2.0)          # vs B2 + the 2-min human-check floor (hum arm)
                gk = (J - b["B2_kernel"]) / b["B2_kernel"] if b.get("B2_kernel") else None
                cells.append(dict(cell=key, site=s, gap=g, gap_in=gi, gap_floor2=g2, gap_kernel=gk, B2=b["B2"], J_rule=J))
                for nm in ("rule", "oracle", "twin"):
                    L = r.get(f"curve_lb_{nm}")
                    if L is not None and np.any(np.asarray(L) > np.asarray(b["U_curve"]) + 1e-9):
                        void.append(f"{key}:{nm}")
    if missing or not cells:
        return dict(n_cells=len(cells), band=None, pass_=None, missing=missing, VOID=bool(void), violations=void)

    def boot_med(field):
        x = np.array([c[field] for c in cells if c[field] is not None]) * 100
        st = np.array([c["site"] for c in cells if c[field] is not None])
        if len(x) == 0:
            return None, None, None
        us = np.unique(st)
        rng = np.random.default_rng(SEED)
        bs = [np.median(np.concatenate([x[st == u] for u in rng.choice(us, len(us))])) for _ in range(B_SITE)]
        return float(np.median(x)), float(np.quantile(bs, 0.95)), float(np.quantile(bs, 0.05))
    med, ub, lb = boot_med("gap")
    medi, ubi, lbi = boot_med("gap_in")
    medk, ubk, lbk = boot_med("gap_kernel")
    med2, ub2, lb2 = boot_med("gap_floor2")
    band = "VOID: (ii) not re-tested at F1" if void else _band(ub, lb)
    return dict(n_cells=len(cells), median_gap_pct=med, ub95=ub, lb05=lb, band=band, VOID=bool(void), violations=void,
                pass_=None if void else band == "certified", missing=[],
                in_area=dict(median_gap_pct=medi, ub95=ubi, lb05=lbi, band=_band(ubi, lbi) if ubi is not None else None),
                kernel_sensitivity=dict(median_gap_pct=medk, ub95=ubk, band=_band(ubk, lbk) if ubk is not None else None),
                floor2=dict(median_gap_pct=med2, ub95=ub2, band=_band(ub2, lb2) if ub2 is not None else None), cells=cells)


def claim_ii_link(rows, fr, bounds):
    """Q-link for (ii): the band rule on the 2 tipping sites' clearing N = 16 cells, at nominal and at each edge (same
    sites, same comm-blind bound). Q-link if the band at either edge differs from the band at nominal."""
    tip = fr["tipping"]
    nom = claim_ii(rows, fr, bounds, Ns=(16,), sites=tip, bases=("clearing",))
    out = dict(nominal=nom.get("band"))
    for tag, e in (("edge_opt", fr["edge_opt"]), ("edge_pess", fr["edge_pess"])):
        out[tag] = claim_ii(rows, fr, bounds, f"|obs{e:+g}", Ns=(16,), sites=tip, bases=("clearing",)).get("band")
    bands = [out["nominal"], out["edge_opt"], out["edge_pess"]]
    out["robust"] = None if any(b is None or str(b).startswith("VOID") for b in bands) else \
        (out["edge_opt"] == out["nominal"] and out["edge_pess"] == out["nominal"])
    return out


# ------------------------------------------------------------------------------------------------------------ (iii)
def _iii_primary(rows, ins, suffix=""):
    """(iii) primary rule on the in-scope sites; suffix '' = primary cells, HUM_SUF = hum_delay secondary arm."""
    site_pass = {}
    for s in ins:
        ok = True
        detail = {}
        for m in ("hashimoto", "fast"):
            a, b = rows.get(cid(s, "d200", 0, 4, m, 1, suffix, blk="A")), rows.get(cid(s, "d200", 0, 4, m, 1, suffix, blk="B"))
            if a is None or b is None:
                detail[m] = "missing"; continue
            (da, la), (db, lb) = _dlat(a), _dlat(b)
            detail[m] = dict(dlat_A=da, lb_A=la, dlat_B=db, lb_B=lb, mean=(da + db) / 2)
            ok = ok and bool(((da + db) / 2 >= 10.0) and la > 0 and lb > 0)
        if any(v == "missing" for v in detail.values()):
            ok = None                                  # missing-cell policy: never decided on a partial set
        site_pass[s] = dict(pass_=ok, **detail)
    vals = [v["pass_"] for v in site_pass.values()]
    if not ins or any(v is None for v in vals):
        return site_pass, None, None
    share = float(np.mean(vals))
    return site_pass, share, bool(share >= 2 / 3)


def _site_rule(rows, s, cellid):
    r = rows.get(cellid)
    if r is None:
        return None, None
    d, l = _dlat(r)
    return dict(dlat=d, lb=l), bool(d >= 10 and l > 0)


def claim_iii(rows, fr, raw):
    ins = fr["in_scope"]
    site_pass, share, ok = _iii_primary(rows, ins)
    res = dict(in_scope=ins, site_pass=site_pass, share=share, pass_=ok)
    # adverse end: the 2 tipping sites (in scope), fast, block A, optimistic edge + P.833 low (prereg 2 (iii), 8)
    eo = fr["edge_opt"]
    adv, tip_in = {}, [s for s in fr["tipping"] if s in ins]
    for s in tip_in:
        d, p = _site_rule(rows, s, f"{s}|d200|0|4|fast|1|obs{eo:+g}|low#A")
        adv[s] = dict(d or {}, pass_=p)
    res["adverse"] = adv
    res["adverse_pass"] = _and(*(v["pass_"] for v in adv.values())) if tip_in else None
    res["adverse_note"] = None if tip_in else "not tested at the adverse end (no tipping site in scope)"
    # shrinks with N (paired by key: same block-A eval keys for N 4 and 16)
    shr = {}
    for s in ins:
        ok_, miss_ = True, False
        for m in ("hashimoto", "fast"):
            r4, r16 = rows.get(cid(s, "d200", 0, 4, m, 1)), rows.get(cid(s, "d200", 0, 16, m, 1))
            if r4 is None or r16 is None:
                miss_ = True; continue
            d4, d16 = r50(r4)["dlat"], r50(r16)["dlat"]
            ok_ = ok_ and bool(d16[0] < d4[0] and d16[2] < d4[1])   # CIs separated (conservative stand-in)
        shr[s] = None if miss_ else ok_
    sv = list(shr.values())
    res["shrinks_with_N"] = dict(sites=shr, pass_=None if (not sv or any(v is None for v in sv)) else bool(np.mean(sv) >= 2 / 3))
    # mast ratio and RMST cost over fast N=4 cells of passing sites (mast cells use the no-mast N-drone oracle)
    ps = [s for s, v in site_pass.items() if v["pass_"]] if ok is not None else []
    num, den, hc, miss = {}, {}, {}, []
    for s in ps:
        a, mrec = rows.get(cid(s, "d200", 0, 4, "fast", 1)), rows.get(cid(s, "d200", 1, 4, "fast", 1))
        if a and mrec:
            num[s], den[s], hc[s] = r50(mrec)["dlat"][0], r50(a)["dlat"][0], r50(mrec)["Hc"][0]
        else:
            miss.append(s)
    if den and not miss:
        ss = list(den)
        ratio = lambda pick: 1 - sum(num[x] for x in pick) / max(sum(den[x] for x in pick), 1e-9)
        rng = np.random.default_rng(SEED)
        bs = [ratio(rng.choice(ss, len(ss))) for _ in range(B_SITE)]
        hpt, hlb = site_boot(hc, np.mean, 0.05)
        res["mast"] = dict(ratio=ratio(ss), ratio_lb=float(np.quantile(bs, 0.05)), ratio_pass=float(np.quantile(bs, 0.05)) >= 0.70,
                           Hc_mast=hpt, Hc_mast_lb=hlb, cost_pass=hpt is not None and hpt >= 5 and hlb > 0)
    else:
        res["mast"] = dict(ratio_pass=None, cost_pass=None, note="not tested" + (
            f": missing {miss}" if miss else (": primary not tested" if ok is None else ": no passing site")))
    # 915 MHz arm (same site rule, fast, block A, all in-scope sites)
    hw = {}
    for s in ins:
        d, p = _site_rule(rows, s, f"{s}|d200|0|4|fast|1|hw915m130#A")
        hw[s] = dict(d or {}, pass_=p)
    hv = [v["pass_"] for v in hw.values()]
    res["hw915"] = dict(sites=hw, pass_=None if (not hv or any(v is None for v in hv)) else bool(np.mean(hv) >= 2 / 3))
    # report-only equivalences (+-10 min, 90 % CI)
    rep = {}
    for s in fr["sites"]:
        for base, gate in (("clearing", 1), ("forward", 1), ("d200", 0)):
            c = cid(s, base, 0, 4, "fast", gate)
            if c in rows:
                d = r50(rows[c])["dlat"]
                rep[f"{s}|{base}|g{gate}"] = dict(dlat=d[0], within10=d[3] > -10 and d[4] < 10)
    res["report_only"] = rep
    return res


# ------------------------------------------------------------------------------------------------------------ arms
def pod_arm(rows, fr, bounds):
    """Q-pod: each claim's rule RESTRICTED to the cells the dense2 arm runs, applied identically to the nominal and the
    dense2 cells; a claim flips if the restricted outcome differs (prereg 2c)."""
    sites, ins = fr["sites"], fr["in_scope"]
    out = {}
    r_nom, _ = _i_rules(rows, sites, "", (4, 16))
    r_arm, _ = _i_rules(rows, sites, "|dense2", (4, 16))
    a0 = _and(*(r_nom[N]["pass_"] for N in r_nom)); a1 = _and(*(r_arm[N]["pass_"] for N in r_arm))
    out["i"] = dict(nominal=a0, dense2=a1, flips=None if None in (a0, a1) else a0 != a1)

    def iii_restricted(suf):
        v = [_site_rule(rows, s, cid(s, "d200", 0, 4, "fast", 1, suf))[1] for s in ins]
        return None if (not v or any(x is None for x in v)) else bool(np.mean(v) >= 2 / 3)
    b0, b1 = iii_restricted(""), iii_restricted("|dense2")
    out["iii"] = dict(nominal=b0, dense2=b1, flips=None if None in (b0, b1) else b0 != b1)
    nv = lambda b: None if (b is None or str(b).startswith("VOID")) else b
    c0 = nv(claim_ii(rows, fr, bounds, Ns=(16,)).get("band"))
    c1 = nv(claim_ii(rows, fr, bounds, "|dense2", Ns=(16,)).get("band"))
    out["ii"] = dict(nominal=c0, dense2=c1, flips=None if None in (c0, c1) else c0 != c1)
    return out


def hum_delay_arm(rows, fr, bounds, iii_pass):
    """D0113 secondary arm: the (iii) PRIMARY rule (nominal, >= 2/3 of in-scope sites; not the adverse end) with
    hum_delay U{2..15} min; reported at both settings. Complete only if all 4 x |in-scope| cells exist, else 'not run'.
    (ii) band at N = 16 on the in-scope sites at both settings (same site set)."""
    ins = fr["in_scope"]
    n_cells = sum(1 for s in ins for m in ("hashimoto", "fast") for b in "AB" if cid(s, "d200", 0, 4, m, 1, HUM_SUF, blk=b) in rows)
    complete = n_cells == 4 * len(ins) and len(ins) > 0
    sp, share, ok = _iii_primary(rows, ins, HUM_SUF)
    differs = (ok != iii_pass) if (complete and ok is not None and iii_pass is not None) else None
    if differs is None:
        wording = "human-check-delay arm not run (incomplete)" if not complete else "not compared (primary not tested)"
    elif not differs:
        wording = "same verdict with a 2-15 min human check"
    elif iii_pass:
        wording = "survives with an instant human check; fails with a 2-15 min check: depends on human-check delay"
    else:
        wording = "fails with an instant human check; survives with a 2-15 min check: depends on human-check delay"
    out = dict(iii=dict(site_pass=sp, share=share, pass_=ok, n_cells=n_cells, complete=complete,
                        verdict_differs=differs, wording=wording))
    ii0 = claim_ii(rows, fr, bounds, "", (16,), sites=ins)
    ii1 = claim_ii(rows, fr, bounds, HUM_SUF, (16,), sites=ins)
    out["ii_N16_in_scope"] = dict(primary_band=ii0.get("band"), primary_median=ii0.get("median_gap_pct"),
                                  hum_band=ii1.get("band"), hum_median=ii1.get("median_gap_pct"), hum_ub95=ii1.get("ub95"),
                                  hum_floor2=ii1.get("floor2"), n_cells_hum=ii1.get("n_cells", 0))
    return out


def dose_response(rows, fr):
    """D0113 link-offset dose-response (exploratory curve, decides nothing): per base (d200 claim configuration,
    clearing control), N and Delta_obs, the site mean of the link gap (best rule - its own perfect-link twin,
    RMST_8h, Hc_twin) and of dlat (rule - perfect-link oracle tuned at Delta = 0), with 90 % site-bootstrap
    intervals; plus the per-site canopy - clearing contrast. Fast motion, block A, r_a 50, report budget at every Delta."""
    out = {}
    for N in (4, 16):
        for base in ("d200", "clearing"):
            for d in DOSE:
                gap, dl = {}, {}
                for s in fr["sites"]:
                    r = rows.get(cid(s, base, 0, N, "fast", 1, f"|dose{d:+g}"))
                    if r is None:
                        continue
                    x = r50(r)
                    gap[s] = (x.get("Hc_twin") or [None])[0]
                    dl[s] = x["dlat"][0]
                g = {k: v for k, v in gap.items() if v is not None and np.isfinite(v)}
                l = {k: v for k, v in dl.items() if v is not None and np.isfinite(v)}
                cg, cl = ci90(g), ci90(l)
                out[f"{base}|N{N}|obs{d:+g}"] = dict(n_sites=len(g), link_gap=cg["point"], link_gap_ci90=cg["ci90"],
                                                     dlat=cl["point"], dlat_ci90=cl["ci90"], per_site_gap=g, per_site_dlat=l)
        for d in DOSE:
            a, b = out[f"d200|N{N}|obs{d:+g}"], out[f"clearing|N{N}|obs{d:+g}"]
            diff = {s: a["per_site_dlat"][s] - b["per_site_dlat"][s] for s in a["per_site_dlat"] if s in b["per_site_dlat"]}
            c = ci90(diff)
            out[f"canopy_minus_clearing_dlat|N{N}|obs{d:+g}"] = dict(n_sites=len(diff), mean=c["point"], ci90=c["ci90"])
    out["note"] = "reported curve; no 'flips at x dB' may be quoted from it (only the tipping rule, prereg 4, may)"
    return out


def gate_base_did(rows, fr):
    """Descriptive gate x base contrast: (canopy - clearing) x (gate on - off) in dlat, per N and motion (prereg 2 (iii))."""
    out = {}
    for N in (4, 16):
        for m in ("hashimoto", "fast"):
            v = {}
            for s in fr["sites"]:
                ids = [cid(s, "d200", 0, N, m, 1), cid(s, "d200", 0, N, m, 0), cid(s, "clearing", 0, N, m, 1), cid(s, "clearing", 0, N, m, 0)]
                if all(i in rows for i in ids):
                    a, b, c, d = (r50(rows[i])["dlat"][0] for i in ids)
                    v[s] = (a - b) - (c - d)
            out[f"N{N}|{m}"] = ci90(v)
    return out


def ablation(rows, fr, bounds):
    """Reading rule (prereg 5): factor responsible iff reverting it recovers >= 50 % of the F0 -> F1 change in the
    claim's statistic: (stat_noF - stat_F1) / (stat_F0 - stat_F1) >= 0.5. (iii): dlat, d200 fast N4 vs F0 canopy fast
    N4; (i): Hc, clearing hashimoto N16 vs F0 clearing hashimoto N16. (ii): no F0 (ii) cell -> gap change reported."""
    from optsearch.f1.claims import ABL_SITES
    out = {}
    for s in ABL_SITES:
        for tag, f1id, f0id, stat in (("iii", cid(s, "d200", 0, 4, "fast", 1), f"{s}|f0|canopy|4|fast|1", "dlat"),
                                      ("i", cid(s, "clearing", 0, 16, "hashimoto", 1), f"{s}|f0|clearing|16|hashimoto|1", "Hc")):
            for fac in FACTORS:
                nid = f1id.replace("#A", f"|no_{fac}#A")
                if not all(i in rows for i in (f1id, f0id, nid)):
                    out[f"{s}|{tag}|{fac}"] = dict(status=None); continue
                x1, x0, xn = (r50(rows[i])[stat][0] for i in (f1id, f0id, nid))
                den = x0 - x1
                frac = (xn - x1) / den if abs(den) > 1e-9 else None
                out[f"{s}|{tag}|{fac}"] = dict(F1=x1, F0=x0, reverted=xn, recovered=frac,
                                               responsible=None if frac is None else bool(frac >= 0.5))
        base = claim_ii(rows, fr, bounds, Ns=(16,), sites=[s], bases=("clearing",))
        for fac in FACTORS:
            r = claim_ii(rows, fr, bounds, f"|no_{fac}", Ns=(16,), sites=[s], bases=("clearing",))
            out[f"{s}|ii|{fac}"] = dict(gap_F1=base.get("median_gap_pct"), gap_reverted=r.get("median_gap_pct"))
    return out


def subsets(rows, fr, bounds, v):
    """Dev / held-out split (descriptive): (i-a) mean Hc per N, (iii) pass share, (ii) median gap."""
    out = {}
    for name in ("dev", "heldout"):
        ss = [s for s in fr["sites"] if s in fr.get(name, [])]
        sub = dict(fr, sites=ss, in_scope=[s for s in fr["in_scope"] if s in ss])
        ia, _ = _i_rules(rows, ss, "")
        sp, share, _ = _iii_primary(rows, sub["in_scope"])
        out[name] = dict(i_a_mean_Hc={N: ia[N]["mean_Hc"] for N in ia}, iii_share=share,
                         ii_median_gap=claim_ii(rows, sub, bounds).get("median_gap_pct"))
    return out


def agreement(rows, fr):
    """Per-cell F1 vs paired F0 agreement, per LOS / obstructed half (site-level split), and the Q-los trigger:
    obstructed-half agreement < 0.5 AND the 90 % CI of (LOS - obstructed) agreement lies above 0."""
    per = {}
    for half in ("los", "obstructed"):
        sites = [s for s, h in fr["los_half"].items() if h == half]
        ag_i, ag_iii = {}, {}
        for s in sites:
            vals = []
            for N in (4, 16, 64):
                f1, f0 = rows.get(cid(s, "clearing", 0, N, "hashimoto", 1)), rows.get(f"{s}|f0|clearing|{N}|hashimoto|1")
                if f1 and f0:
                    a, b = r50(f1)["Hc"], r50(f0)["Hc"]
                    vals.append(abs(a[0] - b[0]) <= 8 and ((a[4] <= 8) == (b[4] <= 8)))
            if len(vals) == 3:                         # complete sites only (missing-cell policy)
                ag_i[s] = float(np.mean(vals))
            vals = []
            for N in (4, 16):
                for m in ("hashimoto", "fast"):
                    f1, f0 = rows.get(cid(s, "d200", 0, N, m, 1)), rows.get(f"{s}|f0|canopy|{N}|{m}|1")
                    if f1 and f0:
                        a, b = r50(f1)["dlat"][0], r50(f0)["dlat"][0]
                        vals.append(np.sign(a) == np.sign(b) and abs(a - b) <= max(10.0, 0.5 * abs(b)))
            if len(vals) == 4:
                ag_iii[s] = float(np.mean(vals))
        per[half] = dict(i=ag_i, iii=ag_iii, n_sites=len(sites))
    out = {}
    for cl in ("i", "iii"):
        L, O = per["los"][cl], per["obstructed"][cl]
        if len(L) < per["los"]["n_sites"] or len(O) < per["obstructed"]["n_sites"] or not L or not O:
            out[cl] = dict(los=ci90(L), obstructed=ci90(O), q_los=None, note="not tested (missing F0/F1 cells)")
            continue
        rng = np.random.default_rng(SEED)
        lv, ov = np.array(list(L.values())), np.array(list(O.values()))
        diffs = [rng.choice(lv, len(lv)).mean() - rng.choice(ov, len(ov)).mean() for _ in range(B_SITE)]
        lo, hi = float(np.quantile(diffs, 0.05)), float(np.quantile(diffs, 0.95))
        out[cl] = dict(los=ci90(L), obstructed=ci90(O), diff=float(lv.mean() - ov.mean()), diff_ci90=[lo, hi],
                       q_los=bool(ov.mean() < 0.5 and lo > 0))
    out["link_level"] = fr.get("link_agreement", "not computed")
    return out


# ------------------------------------------------------------------------------------------------------------ table
def _word(status):
    return {True: "holds", False: "fails", None: "not tested"}[status]


def verdicts(v):
    """The prereg 8 verdict table: per claim, the primary rule at nominal, the adverse end, the final wording and the
    qualifiers. A qualifier whose cells did not run is printed 'not tested'."""
    i, ii, iii = v["i"], v["ii"], v["iii"]
    nom, edge = i["nominal"], i["pessimistic_edge"]
    t = []
    # (i-a)
    q = []
    prim = nom["i_a_pass"]
    if prim is False and nom["i_a_pass_N16plus"]:
        prim, q = True, q + ["Q-N16"]
    adv = edge["i_a_pass_N16plus"] if "Q-N16" in q else edge["i_a_pass"]
    if prim and not all(nom["i_a"][N]["twin_pass"] for N in (nom["i_a"] if "Q-N16" not in q else (16, 64))):
        q.append("Q-sel")
    if prim and adv is False:
        q.append(f"Q-link (flips at or before Delta = {v['edge_pess']:+g} dB)")
    t.append(dict(claim="(i-a) comms rarely bind", primary=_word(prim), adverse=_word(adv), qualifiers=q))
    t.append(dict(claim="(i-b) self-meshing", primary=_word(nom["i_b"]["pass_"]), adverse=_word(edge["i_b"]["pass_"]),
                  qualifiers=(["Q-link"] if nom["i_b"]["pass_"] and edge["i_b"]["pass_"] is False else [])))
    t.append(dict(claim="(i-c) F011", primary=_word(i["i_c"]["pass_"]), adverse="-", qualifiers=[]))
    # (ii)
    lk = v["ii_link"]
    q = []
    if lk["robust"] is False:
        q.append("Q-link")
    elif lk["robust"] is None:
        q.append("Q-link not tested")
    ib = ii.get("in_area", {}).get("band")
    if ib:
        q.append(f"Q-in: in-area gap {ii['in_area']['median_gap_pct']:.1f} % ({ib})")
    t.append(dict(claim="(ii) near-optimal", primary=ii.get("band") or "not tested", adverse=_word(lk["robust"]),
                  qualifiers=q))
    # (iii)
    q = []
    if iii["pass_"] and iii["adverse_pass"] is False:
        q.append("Q-link")
    hw = iii["hw915"]["pass_"]
    q.append("Q-2.4" if hw is False else ("Q-2.4 not tested" if hw is None else "915 MHz holds"))
    hd = v["hum_delay"]["iii"]
    q.append("Q-hum: " + hd["wording"] if hd["verdict_differs"] else ("Q-hum not tested" if hd["verdict_differs"] is None else "hum: same verdict"))
    t.append(dict(claim="(iii) binding regime", primary=_word(iii["pass_"]),
                  adverse=_word(iii["adverse_pass"]) if iii.get("adverse_note") is None else iii["adverse_note"], qualifiers=q))
    # cross-claim qualifiers
    for row, key in ((t[0], "i"), (t[3], "ii"), (t[4], "iii")):
        f = v["pod"][key]["flips"]
        row["qualifiers"].append("Q-pod" if f else ("Q-pod not tested" if f is None else "POD: no flip"))
    for row, key in ((t[0], "i"), (t[4], "iii")):
        ql = v["agreement"][key]["q_los"]
        row["qualifiers"].append("Q-los" if ql else ("Q-los not tested" if ql is None else "LOS: no restriction"))
    return t


def qualifiers(v):
    """Flat list of the triggered qualifiers (wording fixed in prereg 8)."""
    q = []
    nom = v["i"]["nominal"]
    if nom["i_a_pass"] is False and nom["i_a_pass_N16plus"]:
        q.append("Q-N16")
    if nom["i_a_pass"] and not all(nom["i_a"][N]["twin_pass"] for N in nom["i_a"]):
        q.append("Q-sel")
    if v["iii"].get("hw915", {}).get("pass_") is False:
        q.append("Q-2.4")
    if v.get("hum_delay", {}).get("iii", {}).get("verdict_differs"):
        q.append("Q-hum")
    return q


def check_freeze(fr):
    """One source of truth: the edges and in-scope list that named the cells (claims.py) must equal freeze.json."""
    from optsearch.f1 import claims as CL
    assert float(fr["edge_opt"]) == CL.EDGE_OPT and float(fr["edge_pess"]) == CL.EDGE_PESS, (fr["edge_opt"], fr["edge_pess"])
    assert tuple(fr["in_scope"]) == CL.IN_SCOPE, fr["in_scope"]
    assert tuple(fr["tipping"]) == CL.TIP_SITES and tuple(fr["sites"]) == CL.ALL_SITES


def main(raw, freeze, bounds_f, snap_f, out):
    rows = load_rows(raw)
    meta = rows.pop("__meta__")
    fr = json.load(open(freeze))
    check_freeze(fr)
    bounds = json.load(open(bounds_f)) if os.path.exists(bounds_f) else {}
    snap = json.load(open(snap_f)) if os.path.exists(snap_f) else {}
    v = dict(label="exploratory", n_rows=len(rows), rows_meta=meta, edge_pess=fr["edge_pess"], edge_opt=fr["edge_opt"],
             i=claim_i(rows, fr, snap), ii=claim_ii(rows, fr, bounds), ii_link=claim_ii_link(rows, fr, bounds),
             iii=claim_iii(rows, fr, raw), agreement=agreement(rows, fr))
    v["hum_delay"] = hum_delay_arm(rows, fr, bounds, v["iii"]["pass_"])
    v["pod"] = pod_arm(rows, fr, bounds)
    v["dose_response"] = dose_response(rows, fr)
    v["gate_base_did"] = gate_base_did(rows, fr)
    v["ablation"] = ablation(rows, fr, bounds)
    v["subsets"] = subsets(rows, fr, bounds, v)
    v["qualifiers"] = qualifiers(v)
    v["verdict_table"] = verdicts(v)
    json.dump(v, open(out, "w"), indent=1, default=float)
    return v


if __name__ == "__main__":
    main(*sys.argv[1:6])
