"""F1-bound-tight analysis (Docs/Research/optsearch/experiments/F1-bound-tight/prereg.md). Run once, on the cluster.

  python -m optsearch.f1.bound_tight_analyze RAW_DIR TIGHT_JSON[,TIGHT_JSON...] L0_BOUNDS FREEZE GOLDEN_JSON OUT_JSON

RAW_DIR     SIM-F1-claims fetched outputs (rows_*.jsonl and cells/*.npz, any nesting)
TIGHT_JSON  outputs of f1/bound_tight.py run (comma-separated; merged, first wins)
L0_BOUNDS   SIM-F1-claims bounds.json (frozen comm-blind B2)
FREEZE      SIM-F1-claims freeze.json (sites, dev / heldout)
GOLDEN_JSON output of f1/bound_tight.py golden (hard gate: must hold E6a_superstition|16 and every entry must pass
            bound_tight.golden_ok, recomputed here from the recorded numbers)
"""
import glob, json, os, sys
import numpy as np

H, SEED, B_SITE = 480, 20261202, 10000
CELLS = [(b, N) for b in ("clearing", "d200") for N in (16, 64)]


def J(t):
    return np.where(t < 0, H, np.minimum(t, H)).astype(float)


def boot_ub(x, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    return float(np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)], 95))


def sup_band(tau, B=500, seed=1):
    tt = np.arange(H + 1)
    t = np.where(tau < 0, H + 1, tau)
    srt = np.sort(t)
    f = lambda s: np.searchsorted(s, tt, side="right") / len(s)
    P = f(srt)
    rng = np.random.default_rng(seed)
    sup = [np.max(f(np.sort(t[rng.integers(0, len(t), len(t))])) - P) for _ in range(B)]
    return P - float(np.quantile(sup, 0.95))


def site_median(vals, q):
    v = np.array(list(vals.values()), float)
    sites = sorted({k[0] for k in vals})
    by = {s: [vals[k] for k in vals if k[0] == s] for s in sites}
    rng = np.random.default_rng(SEED)
    bs = [np.median(np.concatenate([by[s] for s in rng.choice(sites, len(sites))])) for _ in range(B_SITE)]
    return float(np.median(v)), float(np.quantile(bs, q))


GOLDEN_REQUIRED = ("E6a_superstition|16",)


def golden_gate(golden_f):
    """(status, details): 'ok' | 'missing' | 'failed'. Direction: a larger detection curve gives a LOWER bound, so the
    module at frozen settings must give B_here <= B_frozen + tiny (and within 1 % below; curve >= frozen curve)."""
    from optsearch.f1.bound_tight import golden_ok
    if not golden_f or not os.path.exists(golden_f):
        return "missing", {}
    G = json.load(open(golden_f))
    det = {k: dict(B_here=v["B_here"], B_frozen=v["B_frozen"], rel=v["rel"], F_min=v["F_minus_frozen"]["min"],
                   ok=golden_ok(v["B_here"], v["B_frozen"], v["F_minus_frozen"]["min"])) for k, v in G.items()}
    if any(k not in det for k in GOLDEN_REQUIRED):
        return "missing", det
    return ("ok" if all(d["ok"] for d in det.values()) else "failed"), det


def arm_speed(a):
    suf = a.rsplit(":", 1)[-1]
    return {"s0": "7", "s1": "15"}.get(suf)


def main(raw, tight_fs, l0_f, freeze_f, golden_f, out):
    from optsearch.f1 import claims_analyze as CA
    g_status, g_det = golden_gate(golden_f)
    fr = json.load(open(freeze_f))
    rows = CA.load_rows(raw); rows.pop("__meta__")
    T = {}
    for f in tight_fs.split(","):
        for k, v in json.load(open(f)).items():
            T.setdefault(k, v)
    L0 = json.load(open(l0_f))
    npz = {}
    for f in sorted(glob.glob(os.path.join(raw, "**", "cells", "*.npz"), recursive=True)):
        npz.setdefault(os.path.basename(f), f)
    cells, viol, numer, missing = {}, [], [], []
    for s in fr["sites"]:
        for base, N in CELLS:
            c = f"{s}|{base}|0|{N}|static|1|nofa"
            if c not in T or c + "#A" not in rows:
                missing.append(c); continue
            t = T[c]["levels"]
            jr = CA.r50(rows[c + "#A"])["J_rule"][0]
            lad = {"L0": L0[c]["B2"], **{L: t[L]["B"] for L in ("L1", "L2", "L3")}}
            for L in ("L1", "L2", "L3"):
                if lad[L] < lad["L0"] * (1 - 1e-6):
                    numer.append(f"{c}: {L} {lad[L]:.3f} < L0 {lad['L0']:.3f}")
                chk = [t[L].get("check")] if "check" in t[L] else [x.get("check") for x in t[L]["per_speed"].values()]
                if not all(k and k["ok"] for k in chk):
                    numer.append(f"{c}: {L} envelope check failed")
            z = np.load(npz[c.replace("|", "_") + "_A.npz"])
            arms = sorted({k.split("|")[0] for k in z.files if k.endswith("|tau")})
            for a in arms:
                v = arm_speed(a)
                if v is None:
                    numer.append(f"{c}: arm {a} has no :s0/:s1 speed suffix"); continue
                tau = z[f"{a}|tau"][:, 1]
                ub = boot_ub(J(tau))
                B_v = t["L3"]["per_speed"][v]["B"]                           # the bound at the arm's own speed (>= B_T)
                if ub < B_v:
                    viol.append(dict(cell=c, arm=a, kind="mean", ub95=ub, B_T_v=B_v, v=v))
                U = np.array(t["L3"]["per_speed"][v]["U"])
                lo = sup_band(tau)
                if np.any(lo > U + 1e-9):
                    tt = int(np.argmax(lo - U))
                    viol.append(dict(cell=c, arm=a, kind="curve", t=tt, lower=float(lo[tt]), U=float(U[tt])))
            cells[(s, base, N)] = dict(J_rule=jr, **{f"B_{L}": lad[L] for L in lad},
                                       **{f"g_{L}": (jr - lad[L]) / lad[L] for L in lad},
                                       share_loose=(lad["L3"] - lad["L0"]) / max(jr - lad["L0"], 1e-9),
                                       slack_min=jr - lad["L3"])
    res = dict(label="exploratory", n_cells=len(cells), missing=missing, violations=viol, numerics=numer,
               golden=dict(status=g_status, entries=g_det))
    complete = not missing and g_status != "missing"
    valid = complete and not viol and not numer and g_status == "ok"
    lad_stats = {}
    for L in ("L0", "L1", "L2", "L3"):
        g = {k: v[f"g_{L}"] for k, v in cells.items()}
        if g:
            pt, ub = site_median(g, 0.95)
            _, lb = site_median(g, 0.05)
            lad_stats[L] = dict(median_gap=pt, ub95=ub, lb05=lb)
    res["ladder"] = lad_stats
    if not complete:
        res["primary"] = dict(status="not tested", reason=f"{len(missing)} cells missing" if missing else "golden missing")
    elif not valid:
        res["primary"] = dict(status="VOID", reason="validity violation(s)" if viol else
                              "golden check failed" if g_status != "ok" else "numerical check(s) failed")
    else:
        x = lad_stats["L3"]
        band = ("restore" if x["ub95"] <= 0.15 else "withdrawn" if x["lb05"] > 0.15 else "borderline")
        res["primary"] = dict(status=band, median_gap=x["median_gap"], ub95=x["ub95"], lb05=x["lb05"],
                              share_loose_median=float(np.median([v["share_loose"] for v in cells.values()])))
    by = {}
    for key, sel in (("N16", lambda k: k[2] == 16), ("N64", lambda k: k[2] == 64),
                     ("clearing", lambda k: k[1] == "clearing"), ("d200", lambda k: k[1] == "d200"),
                     ("dev", lambda k: k[0] in fr["dev"]), ("heldout", lambda k: k[0] in fr["heldout"]),
                     ("canopy_E1E2E5", lambda k: k[0][:2] in ("E1", "E2", "E5")),
                     ("open_E3E6", lambda k: k[0][:2] in ("E3", "E6"))):
        g = [v["g_L3"] for k, v in cells.items() if sel(k)]
        by[key] = dict(n=len(g), median_gap_L3=float(np.median(g)) if g else None)
    by["site"] = {s: float(np.median([v["g_L3"] for k, v in cells.items() if k[0] == s])) for s in fr["sites"]
                  if any(k[0] == s for k in cells)}
    res["by"] = by
    # secondary (OP-54): slack in minutes = J_rule - B_T per cell; J_rule - B_T bounds what ANY planner could still gain
    # in that cell (B_T <= every policy's J). Median with site-clustered bootstrap, overall, by subset and N.
    sl = {}
    for key, sel in (("all", lambda k: True), ("N16", lambda k: k[2] == 16), ("N64", lambda k: k[2] == 64),
                     ("dev", lambda k: k[0] in fr["dev"]), ("heldout", lambda k: k[0] in fr["heldout"]),
                     ("dev_N16", lambda k: k[0] in fr["dev"] and k[2] == 16),
                     ("dev_N64", lambda k: k[0] in fr["dev"] and k[2] == 64),
                     ("heldout_N16", lambda k: k[0] in fr["heldout"] and k[2] == 16),
                     ("heldout_N64", lambda k: k[0] in fr["heldout"] and k[2] == 64)):
        x = {k: v["slack_min"] for k, v in cells.items() if sel(k)}
        if x:
            pt, ub = site_median(x, 0.975)
            _, lb = site_median(x, 0.025)
            sl[key] = dict(n=len(x), median_min=pt, ci95=[lb, ub], max_min=float(max(x.values())))
    res["slack_minutes"] = sl
    if valid and "all" in sl:
        res["slack_sentence"] = (f"remaining improvement for any planner is at most {sl['all']['median_min']:.0f} min "
                                 f"(median over cells; 95% CI {sl['all']['ci95'][0]:.0f}-{sl['all']['ci95'][1]:.0f})")
    res["cells"] = {"|".join(map(str, k)): v for k, v in cells.items()}
    json.dump(res, open(out, "w"), indent=1, default=float)
    rd = os.environ.get("CRANE_RUN_DIR")
    if rd:
        json.dump(dict(ok=1, n_cells=len(cells), n_viol=len(viol)), open(os.path.join(rd, "metrics.json"), "w"))
    return res


if __name__ == "__main__":
    main(*sys.argv[1:7])
