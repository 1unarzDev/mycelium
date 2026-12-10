"""MVE-B3.2: N = 3 on the frozen MVE-B2 M0/M1/M4 grids (freeze/MVE-B3.md B3.2).
usage: python -m optsearch.scripts.mve_b3_n3 OUT.jsonl [N]"""
import json, os, sys, time
import numpy as np
from optsearch.scripts.mve_b2 import configs, link_vecs, PRIORS
from optsearch.exact.t11n import T11N
from optsearch.exact.t11n_baselines import evaluate_all


def makeN(c, N):
    K = c["K"]
    rb, rd = link_vecs(K, c["ridge"], c["shadow"])
    kw = {k: c[k] for k in ("pd", "m", "f", "delta_fa", "phi_mob", "mu", "neg_delivery", "elim", "beta_s") if k in c}
    if "s_beyond" in c:
        kw["s"] = np.r_[1.0, [0.9 if x <= c["ridge"] else c["s_beyond"] for x in range(1, K + 1)]]
    return T11N(N=N, K=K, H=c["H"], p=PRIORS[c["prior"]](K), eps=c.get("eps", 0.1), rho_b=rb, rho_d=rd, **kw).build()


if __name__ == "__main__":
    out = sys.argv[1]
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    done = {json.loads(l)["cid"] for l in open(out)} if os.path.exists(out) else set()
    fh = open(out, "a")
    cfgs = [c for c in configs() if c["mech"] in ("M0", "M4", "M1")]
    cfgs.sort(key=lambda c: (c["mech"] == "M1", c["cid"]))
    for c in cfgs:
        if c["cid"] in done:
            continue
        t0 = time.time()
        m = makeN(c, N)
        r = evaluate_all(m)
        r.update(cid=c["cid"], mech=c["mech"], N=N, secs=time.time() - t0)
        fh.write(json.dumps(r) + "\n")
        fh.flush()
        print(c["cid"], c["mech"], f"gap {r['gap_pct']:.2f} decfam {r['gap_vs_decfamily_pct']:.2f} "
              f"dec {r['gap_vs_decoupled_pct']:.2f} oracle {r['opt_vs_oracle_pct']:.2f} {r['secs']:.0f}s", flush=True)
    print("N3 DONE", flush=True)
