"""MVE-B: exact gap between the centralised optimum and simple comm rules on T10 (P1), with behaviour statistics."""
import itertools, json, sys, time
import numpy as np
from optsearch.exact.t10 import T10, evaluate_all

OUT = sys.argv[1]
K = 6
priors = {
    "near": np.exp(-np.arange(1, K + 1) / 2.0),          # mass near the base (ISRID ring-like)
    "flat": np.ones(K),
    "far": np.exp(np.arange(1, K + 1) / 2.0),            # mass behind the ridge (drainage beyond)
    "bimodal": np.array([3, 1, .3, .3, 1, 3.0]),
}
rows = []
t0 = time.time()
for (pn, pr), ridge, shadow, (pd, m), H, rd_scale in itertools.product(
        priors.items(), [2, 3, 4], [0.0, 0.1, 0.3], [(1.0, 1), (0.6, 3)], [18, 30], [1.0, 0.6]):
    rho_b = np.r_[1.0, [0.95 if c <= ridge else shadow for c in range(1, K + 1)]]
    rho_d = np.r_[1.0, 0.95, 0.8, 0.4, 0.1, 0.0, 0.0][:K + 1] * np.r_[1, [rd_scale] * K]
    rho_d[0] = 1.0
    mdl = T10(K=K, H=H, pd=pd, m=m, eps=0.1, p=pr, rho_b=rho_b, rho_d=rho_d)
    r = evaluate_all(mdl)
    r.update(prior=pn, ridge=ridge, shadow=shadow, pd=pd, H=H, rd_scale=rd_scale)
    rows.append(r)
json.dump(rows, open(OUT, "w"), indent=1)
g = np.array([r["gap_pct"] for r in rows])
print(f"{len(rows)} configs in {time.time()-t0:.0f}s; gap% median {np.median(g):.1f} p90 {np.percentile(g,90):.1f} max {g.max():.1f}; >=10%: {(g>=10).mean():.2f}")
