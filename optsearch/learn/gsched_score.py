"""G-SCHED scorer (prereg: Docs/Research/optsearch/experiments/G-SCHED/prereg.md; byte copy learn/GSCHED_PREREG.md).

  python -m optsearch.learn.gsched_score FETCH_DIR OUT_DIR CAMPAIGNS CODE_REF [RADIO]

CAMPAIGNS is a comma list (e.g. os-gsched-001,os-gsched-002: a follow-on campaign of the same code_ref is accepted).
Numpy only. Inputs: gs_<site>_N<N>_<arm>[_r<radio>].json/.npz whose campaign is listed, code_ref matches and radio
matches (default 'f1'); duplicates kept once if their tau arrays are identical, else the cell is INCOMPLETE (logged).
keys_sha must agree across all arms of a (site, N) inside load, else every cell of that (site, N) is INCOMPLETE.
J = min(tau*, 480) at r_a = 50 m, paired per episode.
Gate (N16): S = ci3g - ci3s. Decomposition (report only): ci3 - ci3g, ci3g - clairg, clairg - clairs, ci3g - clairs.
Ceiling breach (report only, no rerun): 12 one-sided tests {ci3, ci3g} vs ci3s and clairg vs clairs at 4 sites;
breach if the per-site paired (1 - 0.05/12) upper bound of (arm - reference) < -2 min; a breach labels the verdict
INVALID and the gate numbers are still reported.
"""
import glob, json, os, sys
import numpy as np

H, RA, B = 480, 1, 4000
SITES = ("E1a_smokies", "E2a_ncascades", "E2b_olympic", "E5b_columbia")
ARMS = ("ci3", "ci3g", "ci3s", "clairg", "clairs")
N_EVAL = 1024
T_975_DF3 = 3.182446305284263            # one-sided 0.025, df 3 (single gating look)
BREACH = (("ci3", "ci3s"), ("ci3g", "ci3s"), ("clairg", "clairs"))
N_BREACH = 12
Z_BREACH = 2.638257                      # one-sided normal quantile at 1 - 0.05 / 12
MARGIN = -2.0
GATE_N = 16
FUND_MIN = 10.0


def Jof(tau):
    t = tau[:, RA].astype(float)
    return np.where(t >= 0, np.minimum(t, H), H)


def load(fetch, camps, code, log, radio="f1"):
    cells, bad = {}, set()
    camps = set(camps.split(",")) if isinstance(camps, str) else set(camps)
    for f in sorted(glob.glob(os.path.join(fetch, "**", "gs_*_N*_*.json"), recursive=True)):
        if f.endswith(".metrics.json"):
            continue
        r = json.load(open(f))
        if r.get("campaign") not in camps or r.get("radio", "f1") != radio or r.get("code_ref") != code or r.get("scale") != 1.0 or tuple(r["roots"]) != (6301, 6302):
            continue
        tau = np.load(f[:-5] + ".npz")["tau"]
        k = (r["site"], r["N"], r["arm"])
        if k in cells:
            if not np.array_equal(cells[k][1], tau):
                bad.add(k)
                log(f"duplicate differs: {k} -> INCOMPLETE")
            else:
                log(f"duplicate identical: {k} kept once")
            continue
        cells[k] = (r, tau)
    for s in SITES:                                   # paired keys: one keys_sha per (site, N) across arms
        for N in (16, 64):
            ks = {cells[(s, N, a)][0].get("keys_sha") for a in ARMS if (s, N, a) in cells}
            if len(ks) > 1 or None in ks:
                for a in ARMS:
                    if (s, N, a) in cells:
                        bad.add((s, N, a))
                log(f"keys_sha mismatch or missing at {s} N{N}: {sorted(map(str, ks))} -> INCOMPLETE")
    return cells, bad


def contrast(cells, N, a, b, rng):
    """S = mean over sites of mean paired (J_a - J_b); LB/UB = worse of the two-stage site-cluster bootstrap and the
    t-interval on the 4 site means (df 3), each one-sided at 0.025. Per-site paired 95 % CI too."""
    d = [Jof(cells[(s, N, a)][1]) - Jof(cells[(s, N, b)][1]) for s in SITES]
    m = np.array([x.mean() for x in d])
    S = float(m.mean())
    bs = []
    for _ in range(B):
        ss = rng.integers(0, len(d), len(d))
        bs.append(np.mean([d[i][rng.integers(0, len(d[i]), len(d[i]))].mean() for i in ss]))
    blo, bhi = np.percentile(bs, [2.5, 97.5])
    se = m.std(ddof=1) / np.sqrt(len(m))
    tlo, thi = S - T_975_DF3 * se, S + T_975_DF3 * se
    per = {}
    for s, x in zip(SITES, d):
        sb = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(1000)]
        per[s] = dict(mean=float(x.mean()), lo=float(np.percentile(sb, 2.5)), hi=float(np.percentile(sb, 97.5)))
    return dict(S=S, LB=float(min(blo, tlo)), UB=float(max(bhi, thi)), boot=[float(blo), float(bhi)],
                t=[float(tlo), float(thi)], site_means=m.round(3).tolist(), per_site=per)


def breach_test(cells, N, a, b):
    out = {}
    for s in SITES:
        d = Jof(cells[(s, N, a)][1]) - Jof(cells[(s, N, b)][1])
        ub = d.mean() + Z_BREACH * d.std(ddof=1) / np.sqrt(len(d))
        out[s] = dict(mean=float(d.mean()), ub=float(ub), breach=bool(ub < MARGIN))
    return out


def main(fetch, out, camp, code, radio="f1"):
    os.makedirs(out, exist_ok=True)
    logs = []
    log = lambda s: (logs.append(s), print(s, flush=True))
    cells, bad = load(fetch, camp, code, log, radio)
    rng = np.random.default_rng(0)
    res = dict(campaigns=camp, code_ref=code, radio=radio, gate_N=GATE_N, fund_min=FUND_MIN, by_N={})
    for N in (16, 64):
        need = [(s, N, a) for s in SITES for a in ARMS]
        miss = [k for k in need if k not in cells or k in bad or cells[k][1].shape[0] != N_EVAL]
        rN = dict(missing=[list(k) for k in miss])
        if miss:
            rN["verdict"] = "INCOMPLETE"
            res["by_N"][N] = rN
            continue
        J = {a: float(np.mean([Jof(cells[(s, N, a)][1]).mean() for s in SITES])) for a in ARMS}
        gap = contrast(cells, N, "ci3g", "ci3s", rng)                      # GATE: scheduling headroom under CI-3
        dec = {"ci3-ci3g": contrast(cells, N, "ci3", "ci3g", rng),          # greedy scheduling gain
               "ci3g-clairg": contrast(cells, N, "ci3g", "clairg", rng),    # identity (confirm) share, greedy sched
               "clairg-clairs": contrast(cells, N, "clairg", "clairs", rng),  # scheduling share under clair confirm
               "ci3g-clairs": contrast(cells, N, "ci3g", "clairs", rng)}    # total (old gate; decomposition only)
        bt = {f"{a}-{b}": breach_test(cells, N, a, b) for a, b in BREACH}
        breach = [f"{k}@{s}" for k, v in bt.items() for s, x in v.items() if x["breach"]]
        assert sum(len(v) for v in bt.values()) == N_BREACH
        if gap["S"] >= FUND_MIN and gap["LB"] > 0:
            v = "FUND"
        elif gap["UB"] < FUND_MIN:
            v = "CLOSED (for this action space and rule class: value of truth within the family)"
        else:
            v = "NEITHER"
        if breach:
            v = f"INVALID (report only; ceiling breach {', '.join(breach)}; gate would read {v})"
        if N != GATE_N:
            v = "report-only: " + v
        SW = ("n_park", "n_reassign", "n_preempt", "n_pick")
        swaps = {a: {k: float(np.mean([cells[(s, N, a)][0]["diag"].get(k, 0.0) for s in SITES])) for k in SW}
                 for a in ARMS}                                       # L3: swap counts per arm next to the gap
        rN.update(swaps_per_episode=swaps, J=J, gap_ci3g_minus_ci3s=gap, decomposition=dec, ceiling_breach=breach, breach_tests=bt, verdict=v,
                  cfg={a: {s: cells[(s, N, a)][0]["cfg"] for s in SITES} for a in ARMS},
                  diag={a: {s: cells[(s, N, a)][0]["diag"] for s in SITES} for a in ARMS})
        res["by_N"][N] = rN
        log(f"N{N}: {v}  gap {gap['S']:.2f} [{gap['LB']:.2f}, {gap['UB']:.2f}]  J {J}  swaps/ep "
            f"{ {a: round(sum(x.values()), 2) for a, x in swaps.items()} }")
    res["log"] = logs
    json.dump(res, open(os.path.join(out, "gsched_result.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main(*sys.argv[1:6])
