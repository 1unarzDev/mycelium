"""X2-bound-001: B2 LP bound vs the exact T10 optimum over the MVE-B v1 sweep (scripts/mve_b.py configs).

Usage: python -m optsearch.bound.x2_sweep OUT.json
For pd = 1 the reference is T10 (exact, m = 1). For pd < 1, T10's capped DP is not a Bayesian model (t10_ref.py),
so the reference is the certified sandwich [L, U] of t10_ref (m = 6, escalated to 7 if the bound lies inside).
"""
import itertools, json, sys, time

import numpy as np

from optsearch.bound.t10_lp import lp_bound
from optsearch.bound.t10_ref import sandwich
from optsearch.exact.t10 import T10

OUT = sys.argv[1]
K = 6
priors = {
    "near": np.exp(-np.arange(1, K + 1) / 2.0),
    "flat": np.ones(K),
    "far": np.exp(np.arange(1, K + 1) / 2.0),
    "bimodal": np.array([3, 1, .3, .3, 1, 3.0]),
}
rows = []
perfect_cache = {}
t0 = time.time()
for (pn, pr), ridge, shadow, (pd, m), H, rd_scale in itertools.product(
        priors.items(), [2, 3, 4], [0.0, 0.1, 0.3], [(1.0, 1), (0.6, 3)], [18, 30], [1.0, 0.6]):
    rho_b = np.r_[1.0, [0.95 if c <= ridge else shadow for c in range(1, K + 1)]]
    rho_d = np.r_[1.0, 0.95, 0.8, 0.4, 0.1, 0.0, 0.0][:K + 1] * np.r_[1, [rd_scale] * K]
    rho_d[0] = 1.0
    mdl = T10(K=K, H=H, pd=pd, m=m, eps=0.1, p=pr, rho_b=rho_b, rho_d=rho_d)
    tc = time.time()
    V1, _, V2 = mdl.solve()
    t10_capped = mdl.rmst(V1)
    if pd >= 1:
        L = U = t10_capped
        mref = 1
    else:
        mref = 6
        L, U = sandwich(mdl, mref, V2=V2)
    t_ref = time.time() - tc
    r = dict(prior=pn, ridge=ridge, shadow=shadow, pd=pd, H=H, rd_scale=rd_scale, t10_capped=t10_capped)
    tl = {}
    for kind in ("exact", "envelope", "free"):
        ts = time.time()
        sol = lp_bound(mdl, kind, V2=V2, return_duals=(kind == "envelope"))
        tl[kind] = time.time() - ts
        r[f"bound_{kind}"] = sol["bound"]
        if kind == "envelope":
            mu = sol["mu"]                                        # K x (H+1) x P
            Mtot = mu.sum(0)                                      # (H+1) x P: price of a drone at y at time T
            own = np.zeros_like(Mtot)
            for x in range(K):
                own[:, x + 1] += mu[x, :, x + 1]                  # search part: cell y's own copy
            r["price_total"] = float(Mtot.sum())
            r["price_relay_share"] = float(1 - own.sum() / max(Mtot.sum(), 1e-12))
            r["price_schedule"] = Mtot.round(5).tolist()
    if pd < 1 and L < max(r["bound_exact"], r["bound_envelope"], r["bound_free"]) - 1e-9:
        mref = 7
        L, U = sandwich(mdl, mref, V2=V2)
    key = (pn, pd, H)
    if key not in perfect_cache:
        perf = T10(K=K, H=H, pd=pd, m=1 if pd >= 1 else 3, eps=0.1, p=pr, rho_b=np.ones(K + 1), rho_d=np.ones(K + 1))
        _, _, V2p = perf.solve() if pd >= 1 else (None, None, perf.solve_deliver()[0])
        if pd >= 1:
            V1p, _, _ = perf.solve()
            Lp = Up = perf.rmst(V1p)
        else:
            Lp, Up = sandwich(perf, 7, V2=V2p)
        bp = lp_bound(perf, "exact", V2=V2p)["bound"]
        bp_free = lp_bound(perf, "free", V2=V2p)["bound"]
        perfect_cache[key] = dict(perfect_L=Lp, perfect_U=Up, perfect_bound=bp, perfect_bound_free=bp_free)
    r.update(perfect_cache[key])
    r.update(opt_L=L, opt_U=U, ref_m=mref, t_ref_s=t_ref, t_lp_s=tl)
    for kind in ("exact", "envelope", "free"):
        r[f"valid_{kind}"] = bool(r[f"bound_{kind}"] <= L + 1e-9)
        r[f"gap_{kind}_pct"] = 100 * (U - r[f"bound_{kind}"]) / U          # upper estimate (U >= OPT)
        r[f"gap_{kind}_pct_lo"] = 100 * (L - r[f"bound_{kind}"]) / L       # lower estimate
    r["gap_commblind_pct"] = 100 * (U - r["perfect_bound"]) / U            # Lemma 5.1-type bound
    r["valid_commblind"] = bool(r["perfect_bound"] <= L + 1e-9)
    rows.append(r)
    print(len(rows), pn, ridge, shadow, pd, H, rd_scale, f"opt[{L:.4f},{U:.4f}]",
          {k: round(r[f'gap_{k}_pct'], 2) for k in ('exact', 'envelope', 'free')},
          f"cb {r['gap_commblind_pct']:.1f}", f"{time.time()-t0:.0f}s", flush=True)
    json.dump(rows, open(OUT, "w"), indent=1)
print("done", time.time() - t0)
