"""F1-bound-tight v2 analysis (Docs/Research/optsearch/experiments/F1-bound-tight/prereg_v2.md, D0179). Run once, on
the cluster.

  python -m optsearch.f1.bound_tight_analyze_v2 V2_DIR TIGHT_JSON[,...] L0_BOUNDS FREEZE GOLDEN_JSON OUT_JSON

V2_DIR      outputs of f1/bound_tight_eval.py on the fresh root (rows_*_v2.jsonl, cells/*_V2.npz, any nesting)
others      as bound_tight_analyze (v1); the bounds are the frozen v1 batch's (key-free, deterministic)

Differences from v1 (all fixed in prereg_v2 before any v2 number): (1) the 'L >= L0' numerics check uses the golden's
1 % relative tolerance (the shared tangent / grid rounding), all other checks unchanged; (2) rule values and per-episode
tau come from the fresh-key evaluation; (3) PRIMARY (descriptive, no decision rule) = per-cell certificates C = J_rule - B_T
(minutes) with the one-sided 95 % UB C_ub = UB95(J_rule) - B_T ('at most' statements use C_ub); the v1 gap statistic and its 15 % rule are kept as a secondary; (4) input
integrity: every cell's v1 rule must reproduce bitwise on the first 8 v1 eval keys (else a numerics failure).
"""
import glob, json, os, sys
import numpy as np

from optsearch.f1.bound_tight_analyze import (J, boot_ub, sup_band, site_median, golden_gate, arm_speed, CELLS, SEED,
                                              B_SITE)

L0_TOL = 0.01


def load_v2(d):
    rows = {}
    for f in sorted(glob.glob(os.path.join(d, "**", "rows_*_v2.jsonl"), recursive=True)):
        for l in open(f):
            r = json.loads(l)
            rows.setdefault(r["cell_id"], r)
    npz = {}
    for f in sorted(glob.glob(os.path.join(d, "**", "cells", "*_V2.npz"), recursive=True)):
        npz.setdefault(os.path.basename(f), f)
    return rows, npz


def summ(x):
    x = np.asarray(x, float)
    return dict(n=len(x), median=float(np.median(x)), iqr=[float(np.percentile(x, 25)), float(np.percentile(x, 75))],
                p90=float(np.percentile(x, 90)), min=float(x.min()), max=float(x.max()))


def main(v2, tight_fs, l0_f, freeze_f, golden_f, out):
    fr = json.load(open(freeze_f))
    g_status, g_det = golden_gate(golden_f)
    rows, npz = load_v2(v2)
    T = {}
    for f in tight_fs.split(","):
        for k, v in json.load(open(f)).items():
            T.setdefault(k, v)
    L0 = json.load(open(l0_f))
    cells, viol, numer, missing = {}, [], [], []
    for s in fr["sites"]:
        for base, N in CELLS:
            c = f"{s}|{base}|0|{N}|static|1|nofa"
            zf = npz.get(c.replace("|", "_") + "_V2.npz")
            if c not in T or c + "#V2" not in rows or zf is None:
                missing.append(c); continue
            t = T[c]["levels"]
            if rows[c + "#V2"].get("repro_v1") is not True:
                numer.append(f"{c}: v1 rule does not reproduce bitwise on the first v1 eval keys")
            r50 = next(x for x in rows[c + "#V2"]["rows"] if x["r_a"] == 50)
            jr, jr_ub = r50["J_rule"][0], r50["J_rule"][4]                 # point, one-sided 95 % UB (paired boot)
            lad = {"L0": L0[c]["B2"], **{L: t[L]["B"] for L in ("L1", "L2", "L3")}}
            for L in ("L1", "L2", "L3"):
                if lad[L] < lad["L0"] * (1 - L0_TOL):
                    numer.append(f"{c}: {L} {lad[L]:.3f} < L0 {lad['L0']:.3f} - 1 %")
                chk = [t[L].get("check")] if "check" in t[L] else [x.get("check") for x in t[L]["per_speed"].values()]
                if not all(k and k["ok"] for k in chk):
                    numer.append(f"{c}: {L} envelope check failed")
            z = np.load(zf)
            arms = sorted({k.split("|")[0] for k in z.files if k.endswith("|tau")})
            for a in arms:
                v = arm_speed(a)
                if v is None:
                    numer.append(f"{c}: arm {a} has no :s0/:s1 speed suffix"); continue
                tau = z[f"{a}|tau"][:, 1]
                ub = boot_ub(J(tau))
                B_v = t["L3"]["per_speed"][v]["B"]
                if ub < B_v:
                    viol.append(dict(cell=c, arm=a, kind="mean", ub95=ub, B_T_v=B_v, v=v))
                U = np.array(t["L3"]["per_speed"][v]["U"])
                lo = sup_band(tau)
                if np.any(lo > U + 1e-9):
                    tt = int(np.argmax(lo - U))
                    viol.append(dict(cell=c, arm=a, kind="curve", t=tt, lower=float(lo[tt]), U=float(U[tt])))
            BT = lad["L3"]
            cells[(s, base, N)] = dict(J_rule=jr, J_rule_ub95=jr_ub, **{f"B_{L}": lad[L] for L in lad},
                                       cert_min=jr - BT, cert_ub_min=jr_ub - BT,
                                       **{f"g_{L}": (jr - lad[L]) / lad[L] for L in lad}, rule=r50["rule"])
    complete = not missing and g_status != "missing"
    valid = complete and not viol and not numer and g_status == "ok"
    res = dict(label="exploratory", prereg="prereg_v2.md", n_cells=len(cells), missing=missing, violations=viol,
               numerics=numer, golden=dict(status=g_status, entries=g_det))
    status = "not tested" if not complete else ("VOID" if not valid else "valid")
    subsets = {"all": lambda k: True}
    for sub in ("dev", "heldout"):
        for N in (16, 64):
            subsets[f"{sub}_N{N}"] = (lambda sub, N: lambda k: k[0] in fr[sub] and k[2] == N)(sub, N)
    for N in (16, 64):
        subsets[f"N{N}"] = (lambda N: lambda k: k[2] == N)(N)
    for sub in ("dev", "heldout"):
        subsets[sub] = (lambda sub: lambda k: k[0] in fr[sub])(sub)
    prim = dict(status=status)
    if valid:
        cert = {}
        for key, sel in subsets.items():
            x = {k: v["cert_min"] for k, v in cells.items() if sel(k)}
            xu = [cells[k]["cert_ub_min"] for k in x]
            if x:
                pt, ub = site_median(x, 0.975)
                _, lb = site_median(x, 0.025)
                cert[key] = dict(**summ(list(x.values())), median_ci95=[lb, ub], ub=summ(xu),
                                 frac_cub_le_10=float(np.mean(np.array(xu) <= 10)),
                                 frac_cub_le_20=float(np.mean(np.array(xu) <= 20)))
        a = cert["all"]
        prim.update(label="descriptive (no decision rule)", certificates=cert,
                    scope=("(ii) scope: static subject, no false alarms, realism bundle, r_a 50 m, 480-min cap; the "
                           "bound keeps DESIGN.md's left-optimistic items (transit credited as search, 1 region/min "
                           "moves, free intra-region moves, continuous sweeps)"),
                    sentence=(f"Per cell, the frozen rule's expected capped time-to-find exceeds a provable lower bound "
                              f"by at most C_ub (one-sided 95%); across the {a['n']} cells C_ub has median "
                              f"{a['ub']['median']:.0f} min (IQR {a['ub']['iqr'][0]:.0f}-{a['ub']['iqr'][1]:.0f}, p90 "
                              f"{a['ub']['p90']:.0f}). This caps any planner's gain; it is not an attained optimality "
                              f"gap."))
    res["primary"] = prim
    lad_stats = {}
    for L in ("L0", "L1", "L2", "L3"):
        g = {k: v[f"g_{L}"] for k, v in cells.items()}
        if g:
            pt, ub = site_median(g, 0.95)
            _, lb = site_median(g, 0.05)
            lad_stats[L] = dict(median_gap=pt, ub95=ub, lb05=lb)
    res["ladder"] = lad_stats
    if valid:
        x = lad_stats["L3"]
        st_ = ("restore" if x["ub95"] <= 0.15 else "withdrawn" if x["lb05"] > 0.15 else "borderline")
        res["secondary_gap"] = dict(status=st_, **x,
                                    sentence=(f"median gap {100 * x['median_gap']:.1f}% [{100 * x['lb05']:.1f}, "
                                              f"{100 * x['ub95']:.1f}]" + ("; the near-optimality claim stays withdrawn"
                                                                          if st_ != "restore" else "")))
    else:
        res["secondary_gap"] = dict(status=status)
    res["cells"] = {"|".join(map(str, k)): v for k, v in cells.items()}
    json.dump(res, open(out, "w"), indent=1, default=float)
    rd = os.environ.get("CRANE_RUN_DIR")
    if rd:
        json.dump(dict(ok=1, n_cells=len(cells), n_viol=len(viol), status=status),
                  open(os.path.join(rd, "metrics.json"), "w"))
    return res


if __name__ == "__main__":
    main(*sys.argv[1:7])
