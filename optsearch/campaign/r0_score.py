"""Score R0-sweep records (dev or held-out): R0 IAMSAR pattern vs the tuned rule, and the rule ladder.

  python -m optsearch.campaign.r0_score DIR [--out summary.json] [--B 2000]
  python -m optsearch.campaign.r0_score DIR --heldout --code SHA [--out ...]      (prereg_heldout.md: strict mode)

DIR is searched recursively for r0_*.json (r0_mved_* excluded; nothing else is skipped). Per condition (paired on the
job's eval keys):
  R0   = the tuned sweep arm ('sweep:<gi>', the headline R0 as coded, D0137)
  R7   = the cell's best tuned rule: X4's best_rule cfg (dev: cfgs[0]) or the cell's own selection (held-out: auto)
  twin = the tuned perfect-link twin (dev: the 'oracle:*' cfg; held-out: auto.sel['oracle'])
  d    = J8h(R0) - J8h(R7)   (RMST over 8 h at r_a = 50 m, minutes; > 0 = the rule dispatches sooner)
A condition is a baseline (R0) win iff J8h(R0) <= J8h(R7).
Per N and pooled: mean d with two 95 % bootstrap CIs (primary: cluster bootstrap over sites; secondary: over
conditions), median, min, max; per-found-mission d = mean over conditions of d / P8h(twin); fraction of conditions
won by the rule (d > 0) and by >= 5 min; P(dispatch <= 2 h) for R0, R7, twin; the ladder (mean J8h per rung and each
step's mean paired gain; R1s reported against R1).
Verdicts: 'rule beats R0' needs the pooled primary CI lower bound > 0; any N whose mean d <= 0 is a baseline win at that
N (escalate, no reframe); the kill rule (|d| < 5 min in > 50 % of conditions) makes the ladder the headline.
Strict (--heldout): exactly 63 unique conditions, wp = heldout, manifest c50b7c92..., keys 5101/5102, every job's code
sha = --code, every record has R7, R0 and twin; retries are deduplicated (the latest valid attempt, logged). Any
violation raises.
"""
import argparse, glob, json, os
import numpy as np

RUNGS = ("R0", "R0o", "R1", "R1s", "R2", "R3", "R4", "R5", "R6", "R7", "twin")
HO_HASH = "c50b7c923f4f725309d191b0b50fd554f4922c1ee813be8e29bdc091d16b1779"
HO_N_COND = 63


def arms_of(d):
    a = d["arms"]
    r0 = next(k for k in a if k.startswith("sweep:"))
    if d.get("auto"):
        rule, twin = d["auto"]["sel"][d["auto"]["best_rule"]], d["auto"]["sel"]["oracle"]
    else:
        rule = d["cfgs"][0] if d.get("cfgs") else None
        twin = next((c for c in d.get("cfgs", []) if c.startswith("oracle:")), None)
    out = {"R0": r0, "R7": rule, "twin": twin}
    for r, k in ((d.get("ladder") or {}).get("sel") or {}).items():
        out[r] = k
    if "R0o:0" in a:
        out["R0o"] = "R0o:0"
    return {r: k for r, k in out.items() if k is not None and k in a}


def _ci(stats):
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def boot(rows, B, by_site, seed=0):
    d = np.array([r["d"] for r in rows], float)
    if len(d) < 2:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    if not by_site:
        return _ci([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
    sites = sorted({r["site"] for r in rows})
    if len(sites) < 2:
        return [float("nan")] * 2
    idx = {s: np.array([i for i, r in enumerate(rows) if r["site"] == s]) for s in sites}
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(sites), len(sites))
        out.append(d[np.concatenate([idx[sites[p]] for p in pick])].mean())
    return _ci(out)


def summarize(rows, B):
    d = np.array([r["d"] for r in rows])
    pf = np.array([r["d_per_found"] for r in rows])
    s = {"n": len(rows), "n_sites": len({r["site"] for r in rows}), "d_mean": float(d.mean()),
         "d_mean_ci_site": boot(rows, B, True), "d_mean_ci_cond": boot(rows, B, False),
         "d_median": float(np.median(d)), "d_min": float(d.min()), "d_max": float(d.max()),
         "d_per_found_mean_of_ratios": float(np.nanmean(pf)) if np.isfinite(pf).any() else None,
         "frac_rule_faster": float((d > 0).mean()), "frac_rule_faster_5min": float((d >= 5).mean()),
         "frac_baseline_win": float((d <= 0).mean()), "frac_within_5min": float((np.abs(d) < 5).mean()),
         "P2h": {k: float(np.mean([r["P2h"][k] for r in rows if k in r["P2h"]])) for k in ("R0", "R7", "twin")
                 if any(k in r["P2h"] for r in rows)},
         "twin_minus_R7_mean": float(np.mean([r["J"]["twin"] - r["J"]["R7"] for r in rows if "twin" in r["J"]]))
         if any("twin" in r["J"] for r in rows) else None}
    lad = {}
    for k in RUNGS:
        v = [r["J"][k] for r in rows if k in r["J"]]
        if v:
            lad[k] = {"n": len(v), "J8h_mean": float(np.mean(v))}
    steps = {}
    chain = [r for r in RUNGS if r != "R1s"]          # R1s is a variant, not a rung (D0112): reported as R1s vs R1
    for a, b in list(zip(chain[:-1], chain[1:])) + [("R1s", "R1")]:
        v = [r["J"][a] - r["J"][b] for r in rows if a in r["J"] and b in r["J"]]
        if v:
            steps[f"{a}->{b}"] = {"n": len(v), "gain_mean": float(np.mean(v))}
    s["ladder"], s["ladder_steps"] = lad, steps
    return s


def job_meta(f):
    """(code sha, metrics ok) of the fetched job directory holding record f (None if not found)."""
    d = os.path.dirname(f)
    while d and d != "/":
        p, m = os.path.join(d, "provenance.json"), os.path.join(d, "metrics.json")
        if os.path.exists(p) or os.path.exists(m):
            code = json.load(open(p)).get("resolved", {}).get("optsearch_code") if os.path.exists(p) else None
            ok = json.load(open(m)).get("ok") == 1 if os.path.exists(m) else False
            return code, ok
        d = os.path.dirname(d)
    return None, False


def load(dirn, strict=False, code=None):
    recs, log = {}, []
    for f in sorted(glob.glob(os.path.join(dirn, "**", "r0_*.json"), recursive=True)):
        if os.path.basename(f).startswith("r0_mved_"):
            continue
        d = json.load(open(f))
        cond = f"{d['site']}_{d['area']}_{d['motion']}_N{d['N']}"
        jc, ok = job_meta(f)
        if strict:
            if not ok:
                log.append(f"skip invalid attempt {f}")
                continue
            if d.get("wp") != "heldout" or d.get("wp_manifest_hash") != HO_HASH:
                raise SystemExit(f"{f}: wp={d.get('wp')} manifest={d.get('wp_manifest_hash')} (want heldout {HO_HASH[:8]})")
            if d.get("seeds") != {"tune": 5101, "eval": 5102}:
                raise SystemExit(f"{f}: seeds {d.get('seeds')} != 5101/5102")
            if code and jc != code:
                raise SystemExit(f"{f}: code {jc} != {code}")
        if cond in recs:
            old = recs[cond]
            keep = f if os.path.getmtime(f) >= os.path.getmtime(old[0]) else old[0]
            log.append(f"duplicate {cond}: kept {keep}, dropped {old[0] if keep == f else f}")
            if keep == old[0]:
                continue
        recs[cond] = (f, d)
    if strict and len(recs) != HO_N_COND:
        raise SystemExit(f"{len(recs)} unique conditions, want {HO_N_COND}")
    rows = []
    for cond, (f, d) in sorted(recs.items()):
        m = arms_of(d)
        need = ("R0", "R7", "twin") if strict else ("R0", "R7")
        miss = [k for k in need if k not in m]
        if miss:
            raise SystemExit(f"{f}: missing arms {miss}")
        J = {r: d["arms"][k]["J8h"] for r, k in m.items()}
        twin_p = d["arms"][m["twin"]]["P8h"] if "twin" in m else float("nan")
        rows.append({"cond": cond, "site": d["site"], "N": d["N"], "wp": d.get("wp", "dev"), "file": f,
                     "J": J, "d": J["R0"] - J["R7"], "d_per_found": (J["R0"] - J["R7"]) / max(twin_p, 1e-9),
                     "P2h": {r: d["arms"][m[r]]["P2h"] for r in ("R0", "R7", "twin") if r in m}})
    return rows, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--code")
    a = ap.parse_args()
    if a.heldout and not a.code:
        raise SystemExit("--heldout needs --code SHA (the frozen snapshot)")
    rows, log = load(a.dir, a.heldout, a.code)
    if not rows:
        raise SystemExit("no records")
    out = {"n_conditions": len(rows), "log": log, "pooled": summarize(rows, a.B),
           "by_N": {int(N): summarize([r for r in rows if r["N"] == N], a.B) for N in sorted({r["N"] for r in rows})},
           "conditions": rows}
    p = out["pooled"]
    out["verdict"] = {
        "rule_beats_R0": bool(p["d_mean_ci_site"][0] > 0) if np.isfinite(p["d_mean_ci_site"][0])
        else bool(p["d_mean_ci_cond"][0] > 0),
        "baseline_win_N": [N for N, s in out["by_N"].items() if s["d_mean"] <= 0],
        "kill_rule": p["frac_within_5min"] > 0.5}
    if out["verdict"]["baseline_win_N"]:
        out["flag"] = f"baseline win at N {out['verdict']['baseline_win_N']}: report and escalate (no reframe)"
    if out["verdict"]["kill_rule"]:
        out["kill_rule"] = "R0 within 5 min of the rule in > 50 % of conditions: headline becomes the ladder; escalate"
    print(json.dumps({k: v for k, v in out.items() if k != "conditions"}, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
