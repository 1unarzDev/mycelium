"""X3-verify-001 analysis: differences vs the tuned baseline B with paired world-bootstrap CIs.

usage: python -m optsearch.verify.analyze RAW OSDIR
"""
import json, os, sys
import numpy as np
PHASES = ("BLOCK", "LOST", "CONFIRM", "DELIVER", "HUMAN", "EVID", "STALE", "OTHER")   # = runner.PHASES (no jax import here)

H = 480
R = 1          # r_a = 50 m
B_REPS = 2000


def load(raws):
    """raws: one raw dir or several separated by ':' (local run + fetched campaign job dirs)."""
    cells = []
    for raw in raws.split(":"):
        for l in open(os.path.join(raw, "cells.jsonl")):
            c = json.loads(l)
            c["_raw"] = raw
            cells.append(c)
    seen = {}
    for c in cells:                       # a re-run of the same cell (interrupted box) keeps the first copy
        seen.setdefault((c["site"], c["N"], c["comm"], c["lam"]), c)
    cells = list(seen.values())
    for c in cells:
        z = np.load(os.path.join(c["_raw"], "cells", f"{c['site']}_{c['N']}_{c['comm']}_lam{c['lam']:g}.npz"))
        ev = {}
        for k in z.files:
            p, f = k.split("|")
            ev.setdefault(p, {})[f] = z[k]
        c["ev"] = ev
    return cells


def stats(d, idx):
    tau = d["tau"][idx, R].astype(float)
    tc = d["t_conf"][idx].astype(float)
    found = tau >= 0
    tcen = np.where(found, np.minimum(tau, H), H)
    det = tc >= 0
    s = {"J8h": tcen.mean(), "pfound": found.mean(), "pdet": det.mean(),
         "lat": (tcen[det] - tc[det]).mean() if det.any() else np.nan,
         "nfd": d["nfd"][idx, R].mean(),
         "fd_per_disp": d["nfd"][idx, R].sum() / max(d["disp_n"][idx, R].sum(), 1)}
    for T in (15, 30, 60):
        s[f"pdel{T}"] = (found[det] & (tau[det] - tc[det] <= T)).mean() if det.any() else np.nan
    for hl in (30, 60, 120):
        s[f"psi{hl}"] = np.where(found, 2.0 ** (-tcen / hl), 0.0).mean()
    return s


METRICS = ("J8h", "pdel15", "pdel30", "pdel60", "nfd", "fd_per_disp", "psi30", "psi60", "psi120", "lat", "pfound")


def diff_fn(dx, db, k, idx):
    sx, sb = stats(dx, idx), stats(db, idx)
    if k.startswith("psi"):
        return 100 * (sx[k] / max(sb[k], 1e-12) - 1)        # relative %, + = X better
    return sx[k] - sb[k]


def _all_diffs(pairs, idx_list):
    """mean over cells of every metric difference + per-found, computing stats once per (cell, resample)."""
    acc = {k: [] for k in METRICS}
    pf = []
    for (dx, db), i in zip(pairs, idx_list):
        sx, sb = stats(dx, i), stats(db, i)
        for k in METRICS:
            acc[k].append(100 * (sx[k] / max(sb[k], 1e-12) - 1) if k.startswith("psi") else sx[k] - sb[k])
        pf.append((sx["J8h"] - sb["J8h"]) / max(sb["pfound"], 1e-9))
    out = {k: np.mean(v) for k, v in acc.items()}
    out["per_found_min"] = np.mean(pf)
    return out


def boot_all(pairs, rng, reps=B_REPS):
    ns = [len(dx["tau"]) for dx, _ in pairs]
    pt = _all_diffs(pairs, [np.arange(n) for n in ns])
    bs = [_all_diffs(pairs, [rng.integers(0, n, n) for n in ns]) for _ in range(reps)]
    return {k: [float(pt[k]), [float(np.nanpercentile([b[k] for b in bs], 2.5)),
                               float(np.nanpercentile([b[k] for b in bs], 97.5))]] for k in pt}


def boot_cells(pairs, k, rng, reps=B_REPS):
    return tuple(boot_all(pairs, rng, reps)[k])


def per_found(pairs, rng):
    return tuple(boot_all(pairs, rng, 500)["per_found_min"])


def phases(d):
    det = d["t_conf"] >= 0
    ph = d["phase"][det].mean(0)
    out = {p: round(float(v), 2) for p, v in zip(PHASES, ph)}
    out["latency_mean"] = round(float(d["phase"][det].sum(1).mean() + 1), 2)
    tau = d["tau"][det, R]
    L = np.where(tau < 0, H, np.minimum(tau, H)) - d["t_conf"][det]
    out["latency_median"] = float(np.median(L)) if det.any() else None
    out["lost_events_per_det"] = round(float(d["lost_neg"][det].mean() + d["lost_rel"][det].mean()), 3)
    out["lost_by_negative_look_per_det"] = round(float(d["lost_neg"][det].mean()), 3)
    out["min_per_loss"] = round(float(ph[1] / max(d["lost_neg"][det].mean() + d["lost_rel"][det].mean(), 1e-9)), 1)
    out["human_rejects_true_per_det"] = round(float(d["hum_rej"][det].mean()), 3)
    out["censored_given_det"] = round(float((tau < 0).mean()), 3)
    out["n_det"] = int(det.sum())
    return out


def main(raw, osdir):
    rng = np.random.default_rng(0)
    cells = load(raw)
    res = {"cells": [], "pooled": {}, "lambda_sensitivity": {}}
    for c in cells:
        ev = c["ev"]
        row = {k: c[k] for k in ("site", "N", "comm", "lam", "n_t", "n_e", "sel", "sel_cfg")}
        row["arms"] = {p: {k: round(float(v), 4) for k, v in stats(d, np.arange(len(d["tau"]))).items()} for p, d in ev.items()}
        row["phases"] = {p: phases(d) for p, d in ev.items()}
        row["diff_vs_B"] = {}
        for p in ev:
            if p == "B":
                continue
            bc = boot_all([(ev[p], ev["B"])], rng, 500)
            row["diff_vs_B"][p] = {k: [round(bc[k][0], 3), [round(bc[k][1][0], 3), round(bc[k][1][1], 3)]]
                                   for k in ("J8h", "pdel15", "pdel30", "pdel60", "nfd", "psi60", "per_found_min")}
        res["cells"].append(row)
    groups = {}
    for c in cells:
        groups.setdefault((c["comm"], c["lam"]), []).append(c)
    for (comm, lam), cs in groups.items():
        key = f"{comm}|lam{lam:g}"
        pols = sorted({p for c in cs for p in c["ev"]} - {"B"})
        out = {"cells": [f"{c['site']}_N{c['N']}" for c in cs]}
        for p in pols:
            pairs = [(c["ev"][p], c["ev"]["B"]) for c in cs if p in c["ev"]]
            out[p] = boot_all(pairs, rng)
            for Nsel in sorted({c["N"] for c in cs}):
                pn = [(c["ev"][p], c["ev"]["B"]) for c in cs if p in c["ev"] and c["N"] == Nsel]
                if pn:
                    bn = boot_all(pn, rng, 1000)
                    out[p][f"J8h_N{Nsel}"] = bn["J8h"]
                    out[p][f"per_found_N{Nsel}"] = bn["per_found_min"]
                    out[p][f"pdel30_N{Nsel}"] = bn["pdel30"]
                    out[p][f"psi60_N{Nsel}"] = bn["psi60"]
            pa = [(c["ev"][p], c["ev"]["B"]) for c in cs if p in c["ev"] and c["N"] in (4, 128)]
            if pa:
                out[p]["J8h_N4_128"] = boot_all(pa, rng, 1000)["J8h"]
        (res["pooled"] if lam == 19.0 else res["lambda_sensitivity"])[key] = out
    json.dump(res, open(os.path.join(osdir, "results.json"), "w"), indent=1, default=float)
    # short console table
    for key, out in list(res["pooled"].items()) + list(res["lambda_sensitivity"].items()):
        for p in out:
            if p == "cells":
                continue
            o = out[p]
            print(f"{key:14s} {p:3s} dJ8h={o['J8h'][0]:+6.2f} {np.round(o['J8h'][1], 2).tolist()} "
                  f"perfound={o['per_found_min'][0]:+6.1f} {np.round(o['per_found_min'][1], 1).tolist()} "
                  f"dP15={o['pdel15'][0]:+.3f} dP30={o['pdel30'][0]:+.3f} dP60={o['pdel60'][0]:+.3f} "
                  f"dnfd={o['nfd'][0]:+.3f} psi60={o['psi60'][0]:+.2f}% {np.round(o['psi60'][1], 2).tolist()}")
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
