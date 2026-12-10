"""paired comparison vs a reference policy on (team, seed): mean diff and SE for etd_rb, pos_T, found."""
import json, sys, math
from collections import defaultdict
import numpy as np
ref = sys.argv[1]; files = sys.argv[2:]
rows = [(lambda d: d.get("r", d))(json.loads(l)) for f in files for l in open(f)]
by = defaultdict(dict)
for r in rows:
    by[(r["team"], r["seed"])][r["pol"]] = r
pols = sorted({r["pol"] for r in rows})
teams = sorted({r["team"] for r in rows})
for tm in teams:
    for p in pols:
        if p == ref: continue
        prs = [(v[p], v[ref]) for (t, s), v in by.items() if t == tm and p in v and ref in v]
        if not prs: continue
        out = [f"{tm:5} {p:9} vs {ref:7} n={len(prs):3d}"]
        for f in ("etd_rb", "pos_T", "lost", "fd", "obj", "found"):
            if f not in prs[0][0] or f not in prs[0][1]:
                continue
            d = np.array([a[f] - b[f] for a, b in prs], float)
            out.append(f"d{f}={d.mean():+.4g}±{d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else 0:.3g}")
        out.append(f"ref posT={np.mean([b['pos_T'] for a, b in prs]):.4f} lost={np.mean([b['lost'] for a, b in prs]):.2f}")
        wr = np.mean([a["wall"] for a, b in prs]) / np.mean([b["wall"] for a, b in prs])
        out.append(f"wall×{wr:.2f}")
        print("  ".join(out))
