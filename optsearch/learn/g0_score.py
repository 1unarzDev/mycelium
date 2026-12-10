"""G0 confirm-ladder scorer (frozen with Docs/Research/optsearch/experiments/G0-confirm/prereg.md).

Input: learn/g0_confirm.py results (g0_<site>_N<N>_<arm>.json + .npz) whose `campaign` and `code_ref` equal the
arguments, main roots (171, 172), scale 1 only; canary / test roots are never read. Retried jobs: duplicates per
(site, N, arm) are kept once if their tau arrays are identical (logged); differing duplicates make the cell
INCOMPLETE (logged). No mtime choice.
J = min(tau*, 480) at r_a = 50 m per eval episode; all arms share the 1024 eval keys (checked via keys_sha).

Per N and per contrast X - Y (paired per episode): S = mean over sites of the site means (equal site weight);
ci95 = two-stage site-cluster bootstrap (resample sites, then episodes; 4000 draws, seed 0);
LB = min(bootstrap alpha quantile, t-interval LB on the 4 site means, 3 df), UB = max(the two upper bounds);
alpha one-sided = 0.05 / 2 (Bonferroni over the two gating looks below).

Gating looks, N16 only (pre-declared; N64 is reported, never gating):
  FUND   : gap = J(CI-3) - J(clair) >= 10 min AND LB > 0       -> fund the learning slice (fleet confirm scheduling)
  CLOSED : UB(gap) < 10 min                                     -> CI-3 closes the confirmation gap (headline)
  else NEITHER; INCOMPLETE unless all 6 arms x 4 sites x 1024 eval episodes at scale 1 exist for the N.
Ceiling check (reported, not gated): for every N, site and k in 0..3, if J(CI-k) - J(clair) has a per-site paired
episode 95 % upper bound below 0 (mean + 1.96 se < 0), the clairvoyant is breached and the N's result is INVALID.
best_ci - clair: per site the rung k in 0..3 with the lowest J on its tuning keys (J_tune), contrast as above (reported).
Reported (no verdict): the ladder J by rung, S*_k = J(CI-k) - J(clair) for k = 0..3, J(CI-k) - J(perf), J(CI-k) - J(CI-3),
per site, chosen configs, and the diagnostics (looks, releases of real / false candidates, false dispatches).

  python -m optsearch.learn.g0_score FETCH_DIR OUT_JSON CAMPAIGN CODE_REF
"""
import glob, json, os, sys
import numpy as np
from scipy import stats

H, RA, GATE = 480, 1, 10.0
MAIN = (171, 172)
ARMS = ("ci0", "ci1", "ci2", "ci3", "clair", "perf")
SITES = ("E1a_smokies", "E2a_ncascades", "E2b_olympic", "E5b_columbia")
N_EVAL = 1024
ALPHA = 0.05 / 2
GATE_N = 16
CONTRASTS = [("ci3", "clair")] + [(f"ci{k}", "clair") for k in (0, 1, 2)] + \
    [(f"ci{k}", "perf") for k in range(4)] + [(f"ci{k}", "ci3") for k in (0, 1, 2)] + [("perf", "clair")]


def J(t):
    t = t[..., RA]
    return np.where(t >= 0, np.minimum(t, H), H).astype(float)


def contrast(by_site, rng, B=4000):
    sites = sorted(by_site)
    sm = np.array([by_site[s].mean() for s in sites])
    pt = float(sm.mean())
    bs = []
    for _ in range(B):
        ss = rng.choice(sites, len(sites), replace=True)
        bs.append(np.mean([by_site[s][rng.integers(0, len(by_site[s]), len(by_site[s]))].mean() for s in ss]))
    bs = np.asarray(bs)
    if len(sm) > 1:
        h = stats.t.ppf(1 - ALPHA, len(sm) - 1) * sm.std(ddof=1) / np.sqrt(len(sm))
        lb_t, ub_t = pt - h, pt + h
    else:
        lb_t = ub_t = float("nan")
    lb_b, ub_b = float(np.percentile(bs, 100 * ALPHA)), float(np.percentile(bs, 100 * (1 - ALPHA)))
    return dict(S=pt, ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                lb=float(min(lb_b, lb_t)), ub=float(max(ub_b, ub_t)), lb_boot=lb_b, lb_t=float(lb_t), ub_boot=ub_b,
                ub_t=float(ub_t), per_site={s: float(by_site[s].mean()) for s in sites})


def main(fetch, out_json, campaign, code_ref):
    files, log, conflict = {}, [], set()
    for p in glob.glob(os.path.join(fetch, "**", "g0_*_N*_*.json"), recursive=True):
        if p.endswith(".metrics.json"):
            continue
        r = json.load(open(p))
        if r.get("study") != "G0-confirm" or tuple(r.get("roots", ())) != MAIN or r.get("scale", 1.0) != 1.0 or \
                r.get("campaign") != campaign or r.get("code_ref") != code_ref:
            continue
        k = (r["N"], r["arm"], r["site"])
        if k in files:
            same = np.array_equal(np.load(p[:-5] + ".npz")["tau"], np.load(files[k][0][:-5] + ".npz")["tau"])
            log.append(f"duplicate {k}: {files[k][0]} vs {p}: {'identical, kept once' if same else 'DIFFER'}")
            if not same:
                conflict.add(k[:2])
            continue
        files[k] = (p, r)
    data = {}
    for (N, arm, site), (p, r) in files.items():
        z = np.load(p[:-5] + ".npz")
        data.setdefault(N, {}).setdefault(arm, {})[site] = dict(J=J(z["tau"]), r=r,
                                                                 diag={k: float(np.mean(z[k])) for k in
                                                                       ("n_looks", "rel_true", "rel_false") if k in z},
                                                                 nfd=float(np.mean(z["nfd"][..., RA])) if "nfd" in z else None)
    rng = np.random.default_rng(0)
    out = dict(alpha_one_sided=ALPHA, gate_min=GATE, gate_N=GATE_N, campaign=campaign, code_ref=code_ref, log=log,
               cells={})
    for N in sorted(data):
        D = data[N]
        complete = not any(c[0] == N for c in conflict) and all(set(D.get(a, {})) == set(SITES) and all(len(D[a][s]["J"]) == N_EVAL for s in SITES)
                       for a in ARMS)
        shas = {D[a][s]["r"].get("keys_sha") for a in D for s in D[a]}
        keys_ok = all(len({D[a][s]["r"].get("keys_sha") for a in D if s in D[a]}) == 1 for s in SITES)
        cell = dict(complete=bool(complete), keys_identical_per_site=bool(keys_ok), n_key_shas=len(shas),
                    J={a: dict(mean=float(np.mean([D[a][s]["J"].mean() for s in D[a]])),
                               per_site={s: float(D[a][s]["J"].mean()) for s in sorted(D[a])},
                               cfg={s: D[a][s]["r"]["cfg"] for s in sorted(D[a])},
                               diag={s: dict(D[a][s]["diag"], nfd=D[a][s]["nfd"]) for s in sorted(D[a])})
                       for a in ARMS if a in D},
                    contrasts={})
        for x, y in CONTRASTS:
            if x in D and y in D:
                ss = sorted(set(D[x]) & set(D[y]))
                if ss:
                    cell["contrasts"][f"{x}-{y}"] = contrast({s: D[x][s]["J"] - D[y][s]["J"] for s in ss}, rng)
        ss = [s for s in SITES if all(s in D.get(f"ci{k}", {}) for k in range(4)) and s in D.get("clair", {})]
        if ss:
            pick = {s: min(range(4), key=lambda k: D[f"ci{k}"][s]["r"]["J_tune"]) for s in ss}
            c = contrast({s: D[f"ci{pick[s]}"][s]["J"] - D["clair"][s]["J"] for s in ss}, rng)
            cell["contrasts"]["best_ci-clair"] = dict(c, k_per_site={s: f"ci{pick[s]}" for s in ss})
        breach = []
        for s in ss:
            for k in range(4):
                d = D[f"ci{k}"][s]["J"] - D["clair"][s]["J"]
                ub = d.mean() + 1.96 * d.std(ddof=1) / np.sqrt(len(d))
                if ub < 0:
                    breach.append(dict(site=s, rung=f"ci{k}", d=float(d.mean()), ub95=float(ub)))
        cell["ceiling_breach"] = breach
        g = cell["contrasts"].get("ci3-clair")
        if not complete or not keys_ok or g is None:
            status = "INCOMPLETE"
        elif breach:
            status = "INVALID"
        elif g["S"] >= GATE and g["lb"] > 0:
            status = "FUND"
        elif g["ub"] < GATE:
            status = "CLOSED"
        else:
            status = "NEITHER"
        cell.update(status=status, gating=(N == GATE_N))
        out["cells"][f"N{N}"] = cell
        for k, c in cell["contrasts"].items():
            print(f"N{N} {k:12s} S {c['S']:7.2f} [{c['ci95'][0]:7.2f}, {c['ci95'][1]:7.2f}] LB {c['lb']:7.2f} UB {c['ub']:7.2f}")
        print(f"N{N} status {status} gating {N == GATE_N} complete {complete}")
    gc = out["cells"].get(f"N{GATE_N}")
    out["verdict"] = dict(G0=gc["status"] if gc else "INCOMPLETE", N=GATE_N)
    json.dump(out, open(out_json, "w"), indent=1, default=float)
    print("verdict:", out["verdict"], "log:", log)


if __name__ == "__main__":
    main(*sys.argv[1:5])
