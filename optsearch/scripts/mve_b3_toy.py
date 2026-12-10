"""MVE-B3.4: two-valley ridge toy with persistent shadowing (freeze/MVE-B3.md B3.4).
usage: python -m optsearch.scripts.mve_b3_toy OUT.jsonl N"""
import itertools, json, os, sys, time
from optsearch.exact.t12 import toy, evaluate_all

out, N = sys.argv[1], int(sys.argv[2])
done = {(json.loads(l)["cfg"], json.loads(l)["N"]) for l in open(out)} if os.path.exists(out) else set()
fh = open(out, "a")
grid = list(itertools.product(["deep", "mouth", "flat", "onevalley"], [0.0, 0.1], [0.8, 0.0], ["M0", "M1a", "M1b"]))
grid.sort(key=lambda g: (g[2] != 0.8, g))            # persistent (realistic) first
for prior, deep, theta, mech in grid:
    cfg = f"{prior}|{deep}|{theta}|{mech}"
    if (cfg, N) in done:
        continue
    t0 = time.time()
    m = toy(prior, deep, theta, mech, N=N).build(keep_index=False)
    r = evaluate_all(m)
    r.update(cfg=cfg, prior=prior, deep=deep, theta=theta, mech=mech, N=N, secs=time.time() - t0)
    fh.write(json.dumps(r) + "\n")
    fh.flush()
    print(cfg, N, f"gap {r['gap_pct']:.2f} decfam {r['gap_vs_decfamily_pct']:.2f} naive {r['gap_vs_naive_pct']:.2f} "
          f"oracle {r['opt_vs_oracle_pct']:.1f} best {r['best_comparator']} {r['secs']:.0f}s", flush=True)
print("TOY DONE", flush=True)
