"""Figure data from an r0_score.py --out JSON: ladder table and per-condition dot-plot table.

  python -m optsearch.campaign.r0_figdata SCORE_JSON OUT_PREFIX [--B 2000]

OUT_PREFIX_ladder.csv : N (or 'all'), rung, n, J8h_mean, ci_lo, ci_hi (site-cluster bootstrap 95 %), gain_vs_prev_mean,
                        gain_ci_lo, gain_ci_hi (paired, same bootstrap); rungs R0, R0o, R1, R1s, R2..R6, R7, twin.
OUT_PREFIX_dots.csv   : one row per condition: cond, site, N, J8h of R0, R7, twin, d = R0 - R7.
"""
import argparse, csv, json
import numpy as np

RUNGS = ("R0", "R0o", "R1", "R1s", "R2", "R3", "R4", "R5", "R6", "R7", "twin")
PREV = {"R0o": "R0", "R1": "R0o", "R1s": "R1", "R2": "R1", "R3": "R2", "R4": "R3", "R5": "R4", "R6": "R5", "R7": "R6",
        "twin": "R7"}


def site_boot(rows, f, B, seed=0):
    sites = sorted({r["site"] for r in rows})
    v = np.array([f(r) for r in rows], float)
    if len(sites) < 2:
        return float("nan"), float("nan")
    idx = {s: np.array([i for i, r in enumerate(rows) if r["site"] == s]) for s in sites}
    rng = np.random.default_rng(seed)
    m = [v[np.concatenate([idx[sites[p]] for p in rng.integers(0, len(sites), len(sites))])].mean() for _ in range(B)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("score")
    ap.add_argument("prefix")
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    rows = json.load(open(a.score))["conditions"]
    out = []
    for N in ["all"] + sorted({r["N"] for r in rows}):
        rs = rows if N == "all" else [r for r in rows if r["N"] == N]
        for k in RUNGS:
            rk = [r for r in rs if k in r["J"]]
            if not rk:
                continue
            lo, hi = site_boot(rk, lambda r: r["J"][k], a.B)
            row = {"N": N, "rung": k, "n": len(rk), "J8h_mean": np.mean([r["J"][k] for r in rk]), "ci_lo": lo, "ci_hi": hi}
            p = PREV.get(k)
            rp = [r for r in rk if p in r["J"]]
            if rp:
                row["gain_vs_prev_mean"] = np.mean([r["J"][p] - r["J"][k] for r in rp])
                row["gain_ci_lo"], row["gain_ci_hi"] = site_boot(rp, lambda r: r["J"][p] - r["J"][k], a.B)
            out.append(row)
    keys = ["N", "rung", "n", "J8h_mean", "ci_lo", "ci_hi", "gain_vs_prev_mean", "gain_ci_lo", "gain_ci_hi"]
    with open(a.prefix + "_ladder.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        for r in out:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    with open(a.prefix + "_dots.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "site", "N", "J8h_R0", "J8h_R7", "J8h_twin", "d"])
        for r in rows:
            w.writerow([r["cond"], r["site"], r["N"], round(r["J"]["R0"], 3), round(r["J"]["R7"], 3),
                        round(r["J"].get("twin", float("nan")), 3), round(r["d"], 3)])
    print(f"{a.prefix}_ladder.csv ({len(out)} rows), {a.prefix}_dots.csv ({len(rows)} rows)")


if __name__ == "__main__":
    main()
