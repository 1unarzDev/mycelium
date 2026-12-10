"""Cap check: re-evaluate pd<1 configs under a VALID look-cap model ('pess': sensor yields nothing on a cell already
looked m times) and, for a few M1 configs, at m = 4 (both modes). usage: python -m ... OUT.jsonl"""
import json, os, sys, time
from optsearch.scripts.mve_b2 import configs, make
from optsearch.exact.t11_baselines import evaluate_all, decoupled_relay_fast

out = sys.argv[1]
done = {(json.loads(l)["cid"], json.loads(l)["mode"], json.loads(l)["m"]) for l in open(out)} if os.path.exists(out) else set()
fh = open(out, "a")
C = configs()
m1 = [c for c in C if c["mech"] == "M1" and c["phi_mob"] == 0.3 and c["mu"] == 0.3] + \
     [c for c in C if c["cid"] in (154, 156, 77, 80)]
m2 = [c for c in C if c["mech"] == "M2" and c["f"] == 0.1 and c["delta_fa"] == 6 and c["shadow"] == 0.0]
m124 = [c for c in C if c["mech"] == "M124" and c["s_beyond"] == 0.3 and c["shadow"] == 0.0]
jobs = [(c, "pess", c["m"]) for c in m1]
jobs += [(c, mode, 4) for c in C if c["cid"] in (77, 154, 156, 1) for mode in ("pess", "opt")]
jobs += [(c, "pess", 2) for c in m2[:2] + m124[:2]]
jobs += [(c, "pess", c["m"]) for c in m2 + m124]
for c, mode, mm in jobs:
    if (c["cid"], mode, mm) in done:
        continue
    t0 = time.time()
    cc = dict(c, m=mm)
    mdl = make(cc)
    mdl.cap_mode = mode
    if mode != "opt":   # rebuild with the mode set before enumeration
        from optsearch.exact.t11 import T11
        mdl = T11(**{k: getattr(mdl, k) for k in ("K", "H", "p", "eps", "rho_b", "rho_d", "pd", "f", "m", "alpha",
                                                  "delta_fa", "phi_mob", "mu", "neg_delivery", "elim", "s", "beta_s",
                                                  "share")}, cap_mode=mode)
        mdl.p = mdl.p / mdl.p.sum() * (1 - mdl.eps)
        mdl.build()
    mdl.index = None
    r = evaluate_all(mdl)
    for k in ("_policy", "_dec_mask", "_plan"):
        r.pop(k, None)
    v, arg = decoupled_relay_fast(mdl)
    fam = min(r["decoupled"], v)
    r.update(cid=c["cid"], mech=c["mech"], mode=mode, m=mm, decoupled_relay=v, decoupled_relay_arg=arg,
             gap_vs_decfamily_pct=100 * (fam - r["optimal"]) / fam, secs=time.time() - t0)
    fh.write(json.dumps(r, default=str) + "\n")
    fh.flush()
    print(c["cid"], c["mech"], mode, mm, f"opt {r['optimal']:.4f} gap {r['gap_pct']:.2f} decfam {r['gap_vs_decfamily_pct']:.2f} "
          f"naive {r['gap_vs_naive_pct']:.2f} {r['secs']:.0f}s", flush=True)
    del mdl
print("CAP DONE", flush=True)
