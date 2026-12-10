"""F1-bound-tight v2 integrity diagnostic (D0188 / counsel OP-113). Not a result: measures WHY 11/60 cells' v1 arms did
not reproduce bitwise on the first 8 v1 eval keys, and how large the mismatch is.

For each named (ii) cell, with the frozen world / runner (claims.block_ii semantics):
  (a) repro8 : every v1 arm on the first 8 v1 eval keys (root 92), one joint call (as bound_tight_eval's check)
  (b) full   : the v1 eval batch EXACTLY as SIM-F1-claims ran it: every evaluated arm jointly on all n_e v1 eval keys
               (claims.run with the same config order and chunking)
Both are compared with the v1 cell npz tau (all r_a columns): n episodes differing, max |d tau| (min), d J (r_a 50).
Run once with and once without XLA_FLAGS=--xla_gpu_deterministic_ops=true (set by the job, recorded here).

  python -m optsearch.f1.bound_tight_diag OUT --v1 DIR --cells CID[,CID...] [--heldout]
"""
import argparse, glob, json, os, time
import numpy as np

from optsearch.f1 import claims as CL
from optsearch.f1.bound_tight_eval import v1_cell

REPRO = 8


def cmp(a, b):
    a, b = np.asarray(a), np.asarray(b)
    d = a != b
    ep = d.any(axis=tuple(range(1, a.ndim))) if a.ndim > 1 else d
    Ja, Jb = CL.J(a[:, 1]), CL.J(b[:, 1])
    fin = (a >= 0) & (b >= 0)
    return dict(n=int(len(a)), n_ep_diff=int(ep.sum()), n_val_diff=int(d.sum()),
                max_abs_dtau=float(np.abs(np.where(fin, a - b, 0)).max()) if d.any() else 0.0,
                n_found_flip=int(((a >= 0) != (b >= 0)).sum()), dJ_mean=float(Ja.mean() - Jb.mean()))


def main():
    from optsearch.campaign.run import repoint
    from optsearch.f1 import env as E
    from optsearch.f1.world import build_world
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--v1", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--heldout", action="store_true")
    a = ap.parse_args()
    if a.heldout:
        os.environ.setdefault("OPTSEARCH_EVAL_TOKEN", "D0096")
    repoint()
    os.makedirs(os.path.join(a.out, "tau"), exist_ok=True)
    flags = os.environ.get("XLA_FLAGS", "")
    det = "--xla_gpu_deterministic_ops=true" in flags
    res = dict(xla_flags=flags, deterministic=det, cells={})
    p0 = CL.nofa()
    try:
        for cid in a.cells.split(","):
            site, base, _, N = cid.split("|")[:4]
            N = int(N)
            t0 = time.time()
            sel, arms, z1 = v1_cell(a.v1, cid)
            w = build_world(site, 75, "static", base=base, rf=CL.RF_ON)
            S = E.to_static(w)
            n_e = CL.GATING[N][1]
            ke = CL.keys(S, w.area_mass, CL.BLOCK_ROOTS["A"][1], n_e)
            byname = {c[0]: c for c in CL.configs(w, N)}
            r8 = dict(zip(arms, CL.run(S, w, N, ke[:REPRO], [byname[k] for k in arms])))
            full = dict(zip(arms, CL.run(S, w, N, ke, [byname[k] for k in arms])))
            out = {}
            for k in arms:
                v1 = np.asarray(z1[f"{k}|tau"])
                out[k] = dict(repro8=cmp(r8[k]["tau"], v1[:REPRO]), full=cmp(full[k]["tau"], v1),
                              full_first8_vs_repro8=cmp(full[k]["tau"][:REPRO], r8[k]["tau"]))
            np.savez_compressed(os.path.join(a.out, "tau", cid.replace("|", "_") + ("_det" if det else "_nondet") + ".npz"),
                                **{f"{k}|repro8": np.asarray(r8[k]["tau"]) for k in arms},
                                **{f"{k}|full": np.asarray(full[k]["tau"]) for k in arms})
            res["cells"][cid] = dict(arms=out, secs=round(time.time() - t0, 1), n_e=n_e)
            json.dump(res, open(os.path.join(a.out, f"diag_{'det' if det else 'nondet'}_{site[:3]}.json"), "w"),
                      indent=1)
            CL.heartbeat(cid)
    finally:
        CL.restore(p0)
    json.dump(res, open(os.path.join(a.out, f"diag_{'det' if det else 'nondet'}_{a.cells.split('|')[0][:3]}.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
