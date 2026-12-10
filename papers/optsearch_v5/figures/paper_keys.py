"""Every \\TBD key of main.tex from the producer files (results_keys.md is the contract).

    finals : results/final/<tag>/missions.csv + bound.csv            (eval_final.py --preset final)
    fleet  : results/fleet/study/contrasts.csv                         (fleet_analyse.py)
    stress : <stress dir>/summary.json + rows.jsonl                    (stress_suite.py, held-out run)

Used by make_figs.py --source final (keys merged into ../results_values.tex); runnable on its own:
    python papers/optsearch_v5/figures/paper_keys.py --final-dir results/final/final --base rule \
        [--fleet results/fleet/study] [--stress DIR] [--out papers/optsearch_v5/results_values.tex]
Missing inputs leave their keys undefined (the PDF then shows the red placeholder).
"""
import argparse, csv, json, math, os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(PAPER))

REGIMES = {"N3R1": "fin_N3R1", "N4R0": "fin_N4R0"}
FAMILIES = ["rule", "connected", "rendezvous", "returnrule", "mow_under", "mow_above"]
NAMES = {"rule": "GreedyRate", "connected": "Connected", "rendezvous": "Rendezvous", "returnrule": "ReturnRule",
         "mow_under": "lawnmower under", "mow_above": "lawnmower above"}
FIXED = {"roxcraq": "ro_xcraq", "rulerole": "rule_role", "rule": "rule", "connected": "connected",
         "rendezvous": "rendezvous", "returnrule": "returnrule", "mowunder": "mow_under", "mowabove": "mow_above"}


def aliases(base):
    a = dict(FIXED)
    a["base"] = base
    a["method"] = "ro_roles" if base == "rule" else f"ro_roles@{base}"
    a["learned"] = "rule_rl" if base == "rule" else f"rl@{base}"
    return a


def f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


# metric -> (kind, value(row, bound_lookup) or None, decimals); minutes for cost-type metrics
def _resc(c):
    return lambda r, b: (f(r.get("cost")) + (c - (f(r.get("c_loss_s")) or 600.0)) * f(r["lost"])) / 60 \
        if f(r.get("cost")) is not None else None


METRICS = {
    "found": ("real", lambda r, b: f(r["found"]) * (1 - (f(r.get("p_out")) or 0.0)), 3),
    "cost": ("real", lambda r, b: f(r.get("cost")) / 60 if f(r.get("cost")) is not None else None, 0),
    "objact": ("blank", lambda r, b: f(r.get("obj_act_rb")) / 60 if f(r.get("obj_act_rb")) is not None else None, 0),
    "obj": ("blank", lambda r, b: f(r.get("obj_rb")) / 60 if f(r.get("obj_rb")) is not None else None, 0),
    "pos": ("blank", lambda r, b: f(r.get("pos_T")), 3),
    "lost": ("real", lambda r, b: f(r.get("lost")), 2),
    "fd": ("real", lambda r, b: f(r.get("false_dispatch")), 1),
    "lat": ("real", lambda r, b: f(r.get("lat_actionable_s")) / 60
            if str(r.get("found")) in ("1", "True", "1.0") and f(r.get("lat_actionable_s")) is not None else None, 1),
    "link": ("real", lambda r, b: f(r.get("link_share"))
             if str(r.get("found")) in ("1", "True", "1.0") else None, 2),
    "cost0": ("real", _resc(0.0), 0),
    "cost1800": ("real", _resc(1800.0), 0),
}
TABLE_M = ["found", "cost", "objact", "obj", "pos", "lost", "fd"]


def ms(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return None, None, 0
    m = sum(v) / len(v)
    se = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) if len(v) > 1 else 0.0
    return m, se, len(v)


def fmt(m, se, nd, sign=False):
    s = f"{m:+.{nd}f}" if sign else f"{m:.{nd}f}"
    return s if se is None else f"{s} $\\pm$ {1.96 * se:.{nd}f}"


def read_csv(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def finals(tagdir, base):
    rows = read_csv(os.path.join(tagdir, "missions.csv"))
    bnd = read_csv(os.path.join(tagdir, "bound.csv")) if os.path.exists(os.path.join(tagdir, "bound.csv")) else []
    B = {(r["regime"], r["seed"], r["thr"]): f(r["bound_T"]) for r in bnd}
    A = aliases(base)
    out = {}
    out["eval.n_sites"] = str(len({r["site"] for r in rows if r["regime"] in REGIMES.values()}))
    seeds = {r["seed"] for r in rows if r["regime"] == "fin_N3R1"}
    out["eval.n_seeds"] = str(len(seeds))
    # index: (regime_key, kind, pol) -> {seed: row}; regime keys N3R1, N3R1A, N3R1B, ...
    idx = defaultdict(dict)
    for r in rows:
        for rk, rn in REGIMES.items():
            if r["regime"] != rn:
                continue
            idx[(rk, r["kind"], r["pol"])][r["seed"]] = r
            if r.get("set") in ("A", "B"):
                idx[(rk + r["set"], r["kind"], r["pol"])][r["seed"]] = r

    def vals(rk, pol, m):
        kind, fn, _ = METRICS[m]
        return {s: fn(r, B) for s, r in idx.get((rk, kind, pol), {}).items()}

    # best tuned baseline (lowest mean blank obj_act_rb in N3R1)
    best, bm = None, None
    for fam in FAMILIES:
        m, _, n = ms(vals("N3R1", fam, "objact").values())
        if n and (bm is None or m < bm):
            best, bm = fam, m
    if best:
        A["best"] = best
        out["fin.N3R1.best.name"] = NAMES.get(best, best)
    rks = sorted({k[0] for k in idx})
    for rk in rks:
        for al, pol in A.items():
            for m, (kind, fn, nd) in METRICS.items():
                mm, se, n = ms(vals(rk, pol, m).values())
                if n:
                    out[f"fin.{rk}.{al}.{m}"] = fmt(mm, se, nd)
            bl = idx.get((rk, "blank", pol), {})
            pb = [(f(r["pos_T"]), B.get((REGIMES[rk[:4]], s, r["thr"]))) for s, r in bl.items()]
            pb = [(a, b) for a, b in pb if a is not None and b]
            if pb:
                out[f"fin.{rk}.{al}.posb"] = f"{sum(a for a, _ in pb) / sum(b for _, b in pb):.2f}"
        for a, b in (("method", "base"), ("method", "best"), ("roxcraq", "method"), ("learned", "method"),
                     ("learned", "base")):
            if a not in A or b not in A:
                continue
            for m, (kind, fn, nd) in METRICS.items():
                va, vb = vals(rk, A[a], m), vals(rk, A[b], m)
                d = [va[s] - vb[s] for s in va if s in vb and va[s] is not None and vb[s] is not None]
                mm, se, n = ms(d)
                if n > 1:
                    out[f"fin.{rk}.d.{a}.{b}.{m}"] = fmt(mm, se, max(nd, 1) if m in ("cost", "objact", "obj") else nd,
                                                        sign=True)
    out["method.base"] = NAMES.get(base, base)

    # cross-regime and extra-regime keys (static control, links-bind regime, detector threshold 0.1)
    by = defaultdict(dict)                                   # (regime name, kind, pol) -> {seed: row}
    for r in rows:
        by[(r["regime"], r["kind"], r["pol"])][r["seed"]] = r

    def v(reg, pol, m):
        kind, fn, _ = METRICS[m]
        return {s_: fn(r, B) for s_, r in by.get((reg, kind, pol), {}).items()}

    def dkey(key, ra, pa, rb, pb, m):
        va, vb = v(ra, pa, m), v(rb, pb, m)
        d = [va[x] - vb[x] for x in va if x in vb and va[x] is not None and vb[x] is not None]
        mm, se, n = ms(d)
        if n > 1:
            nd = METRICS[m][2]
            out[key] = fmt(mm, se, max(nd, 1) if m in ("cost", "objact", "obj") else nd, sign=True)

    static = EXTRA.get("static", "fin_N4R0")                 # 4 searchers, no relay, same seeds
    for m in METRICS:
        dkey(f"fin.N3R1.d.method.rule4.{m}", "fin_N3R1", A["method"], static, "rule", m)
    lb = EXTRA.get("lb")                                     # links-bind regime: (real, perfect, static) names
    if lb:
        real, perf = lb[0], lb[1]
        out["fin.LB.regime"] = EXTRA.get("lb_label", real)
        for m in ("objact", "pos", "obj", "cost", "found"):
            dkey(f"fin.LB.d.perfect.real.{m}", perf, base, real, base, m)
            dkey(f"fin.LB.d.method.base.{m}", real, A["method"], real, base, m)
            if len(lb) > 2:
                dkey(f"fin.LB.d.method.rule4.{m}", real, A["method"], lb[2], "rule", m)
    t1 = EXTRA.get("thr01")                                  # regime name of the threshold-0.1 sensitivity
    if t1:
        for al, pol in A.items():
            for m, (kind, fn, nd) in METRICS.items():
                mm, se, n = ms(v(t1, pol, m).values())
                if n:
                    out[f"fin.thr01.{al}.{m}"] = fmt(mm, se, nd)
        for m in METRICS:
            dkey(f"fin.thr01.d.method.base.{m}", t1, A["method"], t1, base, m)
    return out


EXTRA = {}      # set by all_keys / CLI: static, lb (real, perfect[, static]), lb_label, thr01


FLEET = {
    "fleet.H1.4C-4A.b15.pos": ("4C - 4A (b15)", "pos_T", "all", "rule"),
    "fleet.H1.4C-4A.b30.pos": ("4C - 4A (b30)", "pos_T", "all", "rule"),
    "fleet.H1.4C-4A.b30-b15.pos": ("(4C - 4A) at 3 km - at 1.5 km", "pos_T", "all", "rule"),
    "fleet.H3.coord.8A.dup": ("8A: coordination value (rule - rule_nc)", "dup_other", "all", "rule"),
    "fleet.H5.1E3A-4A.pos": ("1E+3A - 4A", "pos_T", "all", "rule"),
    "fleet.H5.1D3A-4A.pos": ("1D+3A - 4A", "pos_T", "all", "rule"),
    "fleet.H5.1E3A-4A.closed.pos": ("1E+3A - 4A", "pos_T", "closed", "rule"),
    "fleet.H5.1E3A-4A.open.pos": ("1E+3A - 4A", "pos_T", "open", "rule"),
    "fleet.H2.6A2Ar-8A.pos": ("6A+2Ar - 8A (real radio)", "pos_T", "all", "rule"),
    "fleet.H2.6A2Ar-8A.lat": ("6A+2Ar - 8A (real radio)", "lat_deliver_min", "all", "rule"),
    "fleet.H2.4Cb30.perfect-real.pos": ("4C at 3 km: perfect - real radio", "pos_T", "all", "rule"),
    "fleet.H1.RO-rule.4A.pos": ("H1_4A_b15: ro_roles - rule", "pos_T", "all", "ro_roles"),
    "fleet.H1.RO-rule.4C.pos": ("H1_4C_b15: ro_roles - rule", "pos_T", "all", "ro_roles"),
}
for _n in (2, 4, 8):
    for _c in ("A", "C"):
        FLEET[f"fleet.H3.coord.{_n}{_c}.pos"] = (f"{_n}{_c}: coordination value (rule - rule_nc)", "pos_T", "all", "rule")


def fleet(d):
    p = os.path.join(d, "contrasts.csv")
    if not os.path.exists(p):
        return {}
    rows = read_csv(p)
    out = {}
    for key, (lab, met, strat, pol) in FLEET.items():
        for r in rows:
            if r["contrast"] == lab and r["metric"] == met and r.get("stratum", "all") == strat and r["pol"] == pol:
                m, ci = f(r["mean"]), f(r["ci95"])
                if m is not None:
                    nd = 1 if met.endswith("_min") else 4
                    out[key] = f"{m:+.{nd}f}" + (f" $\\pm$ {ci:.{nd}f}" if ci is not None else "")
                break
    return out


STRESS_SCN = ["ridge_lora", "burst_halow", "fail_rate", "walker", "thermal_poor", "hazard_hi_unknown"]


def stress(d, pol):
    p = os.path.join(d, "summary.json")
    if not os.path.exists(p):
        return {}
    S = json.load(open(p))["summary"]
    out = {"stress.n_scenarios": str(len(S))}
    for scn in STRESS_SCN:
        pv = S.get(scn, {}).get(pol, {}).get("paired_vs_ref")
        if pv and pv.get("d_cost") and pv["d_cost"][0] is not None:
            m, se = pv["d_cost"]
            out[f"stress.{scn}.method.dcost"] = fmt(m / 60, (se or 0) / 60, 1, sign=True)
    rp = os.path.join(d, "rows.jsonl")
    if os.path.exists(rp):
        R = defaultdict(dict)
        for line in open(rp):
            r = json.loads(line)
            if "error" not in r and r.get("pol") == pol and r.get("cost") is not None:
                R[r["scenario"]][r["seed"]] = r["cost"]
        a, b = R.get("glimpse_lost_fail", {}), R.get("glimpse_lost", {})
        dd = [(a[s] - b[s]) / 60 for s in a if s in b]
        m, se, n = ms(dd)
        if n > 1:
            out["stress.glimpse_lost_fail.method.dcost"] = fmt(m, se, 1, sign=True)
    return out


def all_keys(final_dir=None, base="rule", fleet_dir=None, stress_dir=None, stress_pol=None, extra=None):
    """extra: {static: regime, lb: [real, perfect, static?], lb_label: text, thr01: regime}; defaults from the
    environment PAPER_KEYS_EXTRA (JSON) so make_figs.py needs no new flags."""
    EXTRA.clear()
    EXTRA.update(json.loads(os.environ.get("PAPER_KEYS_EXTRA", "{}")))
    EXTRA.update(extra or {})
    out = {}
    if final_dir and os.path.exists(os.path.join(final_dir, "missions.csv")):
        out.update(finals(final_dir, base))
    if fleet_dir:
        out.update(fleet(fleet_dir))
    if stress_dir:
        out.update(stress(stress_dir, stress_pol or aliases(base)["method"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-dir", default=os.path.join(REPO, "results/final/final"))
    ap.add_argument("--base", default="rule", help="the method's base family (B of ro_roles@B)")
    ap.add_argument("--fleet", default=os.path.join(REPO, "results/fleet/study"))
    ap.add_argument("--stress", default=None)
    ap.add_argument("--stress-pol", default=None)
    ap.add_argument("--extra", default=None, help='JSON, e.g. {"lb": ["fin_N3R1_lora", "fin_N3R1_lora_perfect", '
                    '"fin_N4R0_lora"], "lb_label": "LoRa, 3+1", "thr01": "fin_N3R1_thr01"}')
    ap.add_argument("--out", default=None, help="write \\defresult lines here (default: print)")
    a = ap.parse_args()
    k = all_keys(a.final_dir, a.base, a.fleet, a.stress, a.stress_pol, json.loads(a.extra) if a.extra else None)
    lines = [f"\\defresult{{{key}}}{{{k[key]}}}" for key in sorted(k)]
    if a.out:
        with open(a.out, "w") as fh:
            fh.write("% generated by figures/paper_keys.py. Do not edit by hand.\n" + "\n".join(lines) + "\n")
    else:
        print("\n".join(lines))


if __name__ == "__main__":
    main()
