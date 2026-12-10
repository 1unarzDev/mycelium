"""X2-bound-001 analysis: gap statistics from sweep.json, and price (lambda) drift on toys.

Usage: python -m optsearch.bound.x2_analyze EXPDIR
"""
import json, sys

import numpy as np

from optsearch.bound.t10_lp import lp_bound
from optsearch.exact.t10 import T10

D = sys.argv[1]
rows = json.load(open(f"{D}/sweep.json"))


def stats(v):
    v = np.asarray(v, float)
    return dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)), max=float(v.max()),
                mean=float(v.mean()), min=float(v.min()))


res = dict(n=len(rows))
for kind in ("exact", "envelope", "free", "commblind"):
    key = f"gap_{kind}_pct" if kind != "commblind" else "gap_commblind_pct"
    res[f"gap_{kind}"] = stats([r[key] for r in rows])
    res[f"valid_{kind}_all"] = all(r[f"valid_{kind}"] for r in rows)
    res[f"max_violation_{kind}"] = float(max(r[f"bound_{kind}" if kind != "commblind" else "perfect_bound"]
                                             - r["opt_L"] for r in rows))
    for pd in (1.0, 0.6):
        res[f"gap_{kind}_pd{pd}"] = stats([r[key] for r in rows if r["pd"] == pd])
res["gap_envelope_lo"] = stats([r["gap_envelope_pct_lo"] for r in rows])
res["ref_width_pct"] = stats([100 * (r["opt_U"] - r["opt_L"]) / r["opt_U"] for r in rows])
res["t10_capped_minus_trueL_pd06"] = stats([r["t10_capped"] - r["opt_L"] for r in rows if r["pd"] < 1])
res["relay_price_share"] = stats([r["price_relay_share"] for r in rows])
# perfect comms: bound vs exact (pd=1) and vs sandwich (pd=0.6)
pc = {}
for r in rows:
    pc[(r["prior"], r["pd"], r["H"])] = (r["perfect_bound"], r["perfect_L"], r["perfect_U"])
res["perfect_comms"] = [dict(prior=k[0], pd=k[1], H=k[2], bound=v[0], opt_L=v[1], opt_U=v[2],
                             gap_pct_vs_U=100 * (v[2] - v[0]) / v[2]) for k, v in pc.items()]
# worst cells by envelope gap
w = sorted(rows, key=lambda r: -r["gap_envelope_pct"])[:8]
res["worst_envelope"] = [{k: r[k] for k in ("prior", "ridge", "shadow", "pd", "H", "rd_scale", "opt_L", "opt_U",
                                              "bound_exact", "bound_envelope", "bound_free", "gap_envelope_pct")}
                         for r in w]
# by-factor medians
for f in ("prior", "shadow", "ridge", "H", "pd"):
    res[f"gap_envelope_by_{f}"] = {str(v): float(np.median([r["gap_envelope_pct"] for r in rows if r[f] == v]))
                                   for v in sorted(set(r[f] for r in rows), key=str)}

# ---- price drift: the base belief changes only at deliveries; how much does the price schedule move? ----
K = 6
drift = []
priors = {"near": np.exp(-np.arange(1, K + 1) / 2.0), "far": np.exp(np.arange(1, K + 1) / 2.0),
          "bimodal": np.array([3, 1, .3, .3, 1, 3.0])}
for pn, pr in priors.items():
    for ridge, shadow in ((2, 0.0), (3, 0.1)):
        rho_b = np.r_[1.0, [0.95 if c <= ridge else shadow for c in range(1, K + 1)]]
        rho_d = np.r_[1.0, 0.95, 0.8, 0.4, 0.1, 0.0, 0.0]
        base = None
        for cleared in (0, 1, 2, 3):
            p = pr.copy() / pr.sum() * 0.9
            p[:cleared] = 0.0                        # negative evidence delivered for cells 1..cleared (pd = 1)
            eps = 0.1 / (0.1 + p.sum())              # posterior out-of-area mass
            mdl = T10(K=K, H=18, pd=1.0, m=1, eps=eps, p=np.maximum(p, 1e-12), rho_b=rho_b, rho_d=rho_d)
            sol = lp_bound(mdl, "envelope", return_duals=True)
            M = sol["mu"].sum(0)                     # (H+1) x P
            relay = M.copy()
            for x in range(K):
                relay[:, x + 1] -= sol["mu"][x, :, x + 1]
            if base is None:
                base = (M, relay)
            # temporal smoothness of the schedule within one belief
            tv = float(np.abs(np.diff(M[1:], axis=0)).sum() / max(np.abs(M[1:]).sum(), 1e-12))
            drift.append(dict(prior=pn, ridge=ridge, shadow=shadow, cleared=cleared,
                              rel_change_vs_prior=float(np.abs(M - base[0]).sum() / max(np.abs(base[0]).sum(), 1e-12)),
                              relay_rel_change=float(np.abs(relay - base[1]).sum() / max(np.abs(base[1]).sum(), 1e-12)),
                              step_to_step_tv=tv,
                              relay_share=float(relay.sum() / max(M.sum(), 1e-12)),
                              argmax_relay_cell=int(np.argmax(relay.sum(0)))))
res["price_drift"] = drift
json.dump(res, open(f"{D}/results.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("price_drift", "worst_envelope", "perfect_comms")},
                 indent=1))
for d in drift:
    print(d)
