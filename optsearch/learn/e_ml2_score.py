"""E-ML2 scorer (frozen with Docs/Research/optsearch/experiments/E-ML2-perception/prereg.md, FROZEN v2). Code gap G6.

Input: learn/e_ml2.py results (eml2_<site>_N<N>_<arm>.json + .npz) whose campaign and code_ref equal the arguments,
main roots (311, 312), scale 1 only (records on the canary / test roots are skipped; a record on any G0 / H-pair-F1 /
C2 root is VOID (d), never silently dropped). Duplicates per (site, N, arm) are kept once if tau is identical (logged);
differing duplicates make that (N, arm, site) cell INCOMPLETE (and so its block).

J = min(tau at r_a = 50 m, 480). Contrast X - Y per N, paired per episode: S = mean over sites of the site means;
two-stage site-cluster bootstrap (4000 draws, seed 0); LB = min(bootstrap quantile, t-interval on the site means,
n_sites - 1 df), UB = max of the two (g0_score's contrast, with the alpha as a parameter).

Per N (gates need BOTH N16 and N64; intersection-union):
  Gate 1  dJ(R2) = J(R0.P0) - J(R2.P0) >= 5 and LB > 0, one-sided 0.025     CLOSED if UB < 5 at both N
  Gate 2  any of Mp, Mm, Qp, Qm: J(arm) - J(R0.P0) >= 3 and LB > 0 at 0.025 / 4    CLOSED if every UB < 3 at both N
  Splits (two-sided 95 %, descriptive): R0 - R2c (confirm), R2c - R2 (negative evidence); Mp - Mpc, Mm - Mmc
  Descriptive (0.025 / 34): 9 ROC steps (R1, R2, RP vs R0 at P0..P2), 8 pd steps (P1, P2 vs P0 at R0, R1, R2, RP)
  INVALID (ROC conclusions at P0 of that N): J(R1.P0) - J(RP.P0) or J(R2.P0) - J(RP.P0) has UB < 0 at 0.025 / 2
VOID (N16, G0's 4 sites): (a) any A/A not bitwise; (b) |J(RP.P0) - 285.1243| > max(3, 2 SE); (c) |J(R0.P0) - 312.3318|
> max(3, 2 SE); SE = sqrt(SE_E-ML2^2 + SE_G0^2), SE_X = sqrt(sum_s var_s(J) / n_eval) / 4 (G0 references and SEs
frozen from os-g0-confirm-004, code 8a823589); (d) keys_sha differs within a (site, N); (e) a result without the det
flag. INCOMPLETE unless all 19 arms x 8 sites x 1024 episodes exist for BOTH N.

  python -m optsearch.learn.e_ml2_score FETCH_DIR OUT_JSON CAMPAIGN CODE_REF
"""
import glob, json, os, sys
import numpy as np

B_BOOT = 4000          # bootstrap draws (prereg); a module constant so the synthetic scorer test can run small

H, RA = 480, 1
MAIN = (311, 312)
N_EVAL = 1024
NS = (16, 64)
DET = "--xla_gpu_deterministic_ops=true"
G0_REF = {"R0.P0": (312.3318, 2.9835), "RP.P0": (285.1243, 3.0551)}      # J, SE (G0 N16, 4 sites)
G1_MIN, G2_MIN, A = 5.0, 3.0, 0.025


def J(t):
    t = t[..., RA]
    return np.where(t >= 0, np.minimum(t, H), H).astype(float)


def contrast(by_site, alpha, rng, B=None):
    from scipy import stats
    B = B_BOOT if B is None else B
    sites = sorted(by_site)
    sm = np.array([by_site[s].mean() for s in sites])
    pt = float(sm.mean())
    bs = np.asarray([np.mean([by_site[s][rng.integers(0, len(by_site[s]), len(by_site[s]))].mean()
                              for s in rng.choice(sites, len(sites), replace=True)]) for _ in range(B)])
    h = stats.t.ppf(1 - alpha, len(sm) - 1) * sm.std(ddof=1) / np.sqrt(len(sm)) if len(sm) > 1 else float("nan")
    lb_b, ub_b = float(np.percentile(bs, 100 * alpha)), float(np.percentile(bs, 100 * (1 - alpha)))
    return dict(S=pt, lb=float(min(lb_b, pt - h)), ub=float(max(ub_b, pt + h)), alpha=alpha,
                per_site={s: float(by_site[s].mean()) for s in sites})


def load(fetch, camp, code, log):
    """-> data {N: {arm: {site: {J, r}}}}, complete {N: bool}, incomplete cells, VOID (d) root findings.
    SITES is the 8-site design counsel adopted (OP-337); the 4-site fallback was not adopted, so it is not scored."""
    from .e_ml2 import ARMS, SITES, G0_ROOTS
    g0 = {x for rr in G0_ROOTS for x in rr}
    files, bad, void_roots = {}, set(), []
    for f in sorted(glob.glob(os.path.join(fetch, "**", "eml2_*.json"), recursive=True)):
        if f.endswith(".metrics.json"):
            continue
        r = json.load(open(f))
        if r.get("study") != "E-ML2" or r.get("campaign") != camp or r.get("code_ref") != code:
            continue
        roots = tuple(r.get("roots", ()))
        if set(roots) & g0:
            void_roots.append(f"(d) {os.path.basename(f)} on roots {roots} (a G0 / H-pair-F1 / C2 root)")
            continue
        if roots != MAIN or r.get("scale") != 1.0:
            continue                                          # canary / test roots or a reduced scale: not scored
        k = (r["N"], r["arm"], r["site"])
        tau = np.load(f[:-5] + ".npz")["tau"]
        if k in files or k in bad:
            same = k in files and np.array_equal(files[k][1], tau)
            log(f"duplicate {k}: {'identical, kept once' if same else 'DIFFERS: cell INCOMPLETE'}")
            if not same:
                bad.add(k)
                files.pop(k, None)
            continue
        files[k] = (r, tau)
    data = {}
    for (N, arm, site), (r, tau) in files.items():
        data.setdefault(N, {}).setdefault(arm, {})[site] = dict(J=J(tau), r=r)
    cells = []
    for N in NS:
        for a in ARMS:
            for s in SITES:
                v = data.get(N, {}).get(a, {}).get(s)
                if v is None or len(v["J"]) != N_EVAL:
                    cells.append([N, a, s])
    complete = {N: not any(c[0] == N for c in cells) for N in NS}
    return data, complete, cells, void_roots


def main(fetch, out_json, camp, code):
    logs = []
    log = lambda m: (logs.append(m), print(m, flush=True))
    rng = np.random.default_rng(0)
    data, complete, cells, void_roots = load(fetch, camp, code, log)
    res = dict(campaign=camp, code_ref=code, complete=complete, incomplete_cells=cells, log=logs, per_N={})
    if void_roots:
        res.update(void=void_roots, verdict="VOID")
        json.dump(res, open(out_json, "w"), indent=1)
        return res
    if not all(complete.values()):
        res["verdict"] = "INCOMPLETE"
        json.dump(res, open(out_json, "w"), indent=1)
        return res
    void = []
    for N, D in data.items():
        shas = {s: {D[a][s]["r"]["keys_sha"] for a in D} for s in D["R0.P0"]}
        if any(len(v) != 1 for v in shas.values()):
            void.append(f"(d) keys_sha differs within a site at N{N}")
        if any(DET not in D[a][s]["r"].get("xla_flags", "") for a in D for s in D[a]):
            void.append(f"(e) a result without the det flag at N{N}")
        if any(not D["R0.P0"][s]["r"].get("aa", {}).get("bitwise") for s in D["R0.P0"]):
            void.append(f"(a) A/A not bitwise at N{N}")
    D16 = data[16]
    from .hpair_f1 import SITES as G0S
    for arm, tag in (("RP.P0", "(b)"), ("R0.P0", "(c)")):
        x = [D16[arm][s]["J"] for s in G0S]
        j = float(np.mean([v.mean() for v in x]))
        se = float(np.sqrt(sum(v.var(ddof=1) for v in x) / N_EVAL) / len(G0S))
        ref, se0 = G0_REF[arm]
        tol = max(3.0, 2 * np.hypot(se, se0))
        res.setdefault("reproduction", {})[arm] = dict(J=j, ref=ref, diff=j - ref, tol=tol)
        if abs(j - ref) > tol:
            void.append(f"{tag} {arm} {j:.2f} vs G0 {ref:.2f} (tol {tol:.2f})")
    res["void"] = void
    d = lambda D, x, y: {s: D[x][s]["J"] - D[y][s]["J"] for s in D[x]}
    for N, D in data.items():
        c = dict(gate1=contrast(d(D, "R0.P0", "R2.P0"), A, rng),
                 gate2={m: contrast(d(D, m, "R0.P0"), A / 4, rng) for m in ("Mp", "Mm", "Qp", "Qm")},
                 split=dict(confirm=contrast(d(D, "R0.P0", "R2c"), A, rng),
                            neg_evidence=contrast(d(D, "R2c", "R2.P0"), A, rng),
                            Mp_lnq=contrast(d(D, "Mp", "Mpc"), A, rng), Mm_lnq=contrast(d(D, "Mm", "Mmc"), A, rng)),
                 invalid={r: contrast(d(D, f"{r}.P0", "RP.P0"), A / 2, rng) for r in ("R1", "R2")},
                 descriptive={})
        for p in ("P0", "P1", "P2"):
            for r in ("R1", "R2", "RP"):
                c["descriptive"][f"R0-{r}.{p}"] = contrast(d(D, f"R0.{p}", f"{r}.{p}"), A / 34, rng)
        for r in ("R0", "R1", "R2", "RP"):
            for p in ("P1", "P2"):
                c["descriptive"][f"{r}.P0-{r}.{p}"] = contrast(d(D, f"{r}.P0", f"{r}.{p}"), A / 34, rng)
        c["invalid_roc"] = any(v["ub"] < 0 for v in c["invalid"].values())
        c["ceiling_confirm_P0"] = contrast(d(D, "R0.P0", "RP.P0"), A, rng)
        c["clip_bind_share_looks"] = {s: D["Mp"][s]["r"].get("clip_bind_share_looks") for s in D["Mp"]}
        res["per_N"][N] = c
    P = res["per_N"]
    g1 = [P[N]["gate1"] for N in NS]
    g2 = [P[N]["gate2"] for N in NS]
    inv = any(P[N]["invalid_roc"] for N in NS)
    res["gate1"] = ("INVALID" if inv else "PASS" if all(g["S"] >= G1_MIN and g["lb"] > 0 for g in g1)
                    else "CLOSED" if all(g["ub"] < G1_MIN for g in g1) else "NOT SHOWN >= 5 min")
    res["gate2"] = ("PASS" if all(any(v["S"] >= G2_MIN and v["lb"] > 0 for v in g.values()) for g in g2)
                    else "CLOSED" if all(all(v["ub"] < G2_MIN for v in g.values()) for g in g2)
                    else "NOT SHOWN >= 3 min")
    res["verdict"] = "VOID" if void else f"gate1 {res['gate1']}; gate2 {res['gate2']}"
    json.dump(res, open(out_json, "w"), indent=1, default=float)
    log(res["verdict"])
    return res


if __name__ == "__main__":
    main(*sys.argv[1:5])
