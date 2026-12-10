"""F1-bound-tight v2 (prereg_v2.md, D0179): fresh-key evaluation of the FROZEN SIM-F1-claims (ii) selections.

No tuning. For each (ii) cell (static, no false alarms, realism bundle; base {clearing, d200} x N {16, 64}) every
configuration that SIM-F1-claims evaluated in that cell (the selected rules, twins, best 15 m/s rules, fixed config,
oracles; read from the v1 cell npz, key 'sel' and the '|tau' arms) is re-evaluated on FRESH evaluation keys
(root 9901; canary 9907; disjoint from every root used in optsearch), with the frozen world build and runner
(f1/claims.block_ii semantics: nofa(), RF_ON, GATING n_e). Each cell first re-runs EVERY v1 arm on the first 8 v1
evaluation keys (root 92) and records whether tau (all r_a columns) reproduces v1 bitwise (repro_v1; the code snapshot differs from the
claims snapshot only by additive, trace-time-gated changes; this checks it). Output per site: rows_<site>_v2.jsonl (cell_id '<cid>#V2',
claims-style rows) and cells/<cid>_V2.npz (per-episode arrays, same field names as v1).

  python -m optsearch.f1.bound_tight_eval OUT --site S --v1 DIR [--root eval|canary] [--N 16,64] [--bases clearing,d200]
                                          [--heldout]
"""
import argparse, glob, hashlib, json, os, time
import numpy as np

from optsearch.f1 import claims as CL

ROOTS = {"eval": 9901, "canary": 9907}
REPRO = 8


def v1_cell(v1, cid):
    name = cid.replace("|", "_") + "_A.npz"
    fs = sorted(glob.glob(os.path.join(v1, "**", "cells", name), recursive=True))
    if not fs:
        raise SystemExit(f"v1 npz missing for {cid}")
    z = np.load(fs[0])
    arms = sorted({k.split("|")[0] for k in z.files if k.endswith("|tau")})
    return json.loads(str(z["sel"])), arms, z


def main():
    from optsearch.campaign.run import repoint
    from optsearch.f1 import env as E
    from optsearch.f1.world import build_world
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--site", required=True)
    ap.add_argument("--v1", required=True)
    ap.add_argument("--root", default="eval", choices=list(ROOTS))
    ap.add_argument("--N", default="16,64")
    ap.add_argument("--bases", default="clearing,d200")
    ap.add_argument("--heldout", action="store_true")
    a = ap.parse_args()
    if a.heldout:
        os.environ.setdefault("OPTSEARCH_EVAL_TOKEN", "D0096")
    wp = repoint()
    os.makedirs(os.path.join(a.out, "cells"), exist_ok=True)
    rows_f = os.path.join(a.out, f"rows_{a.site}_v2.jsonl")
    done = {json.loads(l)["cell_id"] for l in open(rows_f)} if os.path.exists(rows_f) else set()
    root = ROOTS[a.root]
    t_all = time.time()
    p0 = CL.nofa()
    try:
        for N in [int(x) for x in a.N.split(",")]:
            for base in a.bases.split(","):
                cid = f"{a.site}|{base}|0|{N}|static|1|nofa"
                if cid + "#V2" in done:
                    continue
                t0 = time.time()
                sel, arms, z1 = v1_cell(a.v1, cid)
                w = build_world(a.site, 75, "static", base=base, rf=CL.RF_ON)
                S = E.to_static(w)
                n_e = CL.GATING[N][1]
                ke = CL.keys(S, w.area_mass, root, n_e)
                byname = {c[0]: c for c in CL.configs(w, N)}
                assert all(k in byname for k in arms), [k for k in arms if k not in byname]
                # reproduction check: EVERY v1 arm on the first REPRO v1 eval keys (root 92), all r_a columns of tau,
                # must match v1 bitwise
                k1 = CL.keys(S, w.area_mass, CL.BLOCK_ROOTS["A"][1], n_e)[:REPRO]
                rep = dict(zip(arms, CL.run(S, w, N, k1, [byname[k] for k in arms])))
                repro_arms = {k: bool(np.array_equal(np.asarray(rep[k]["tau"]), np.asarray(z1[f"{k}|tau"])[:REPRO]))
                              for k in arms}
                repro = all(repro_arms.values())
                ev = dict(zip(arms, CL.run(S, w, N, ke, [byname[k] for k in arms])))
                np.savez_compressed(os.path.join(a.out, "cells", cid.replace("|", "_") + "_V2.npz"),
                                    **{f"{k}|{f}": np.asarray(v[f]) for k, v in ev.items()
                                       for f in ("tau", "t_conf", "in_area0", "conn_steps", "fly_steps") if f in v},
                                    sel=json.dumps(sel))
                rows = []
                for ri in CL.RIS:
                    r, o = sel["rule"][ri], sel["oracle"][ri]
                    if r in ev:
                        m = CL.metrics(ev[r], ev.get(o), ri)
                        rows.append(dict(r_a=CL.RA[ri], rule=r, oracle=o, twin=sel["twin"][ri], rule_s15=sel["s15"][ri], **m))
                rec = dict(cell_id=cid + "#V2", key_block="V2", key_root=root, site=a.site, block="ii_v2", N=N,
                           motion="static", base=base, rf=list(CL.RF_ON), n_e=len(ke), arms=arms, rows=rows,
                           repro_v1=repro, repro_arms=repro_arms, repro_n=REPRO, keys_sha=hashlib.sha256(np.ascontiguousarray(ke).tobytes()).hexdigest()[:16],
                           secs=round(time.time() - t0, 1), label="exploratory (F1-bound-tight v2)")
                with open(rows_f, "a") as f:
                    f.write(json.dumps(rec, default=float) + "\n")
                CL.heartbeat(cid)
    finally:
        CL.restore(p0)
    json.dump(dict(ok=1, site=a.site, root=root, secs=round(time.time() - t_all, 1), wp_manifest_hash=wp),
              open(os.path.join(a.out, f"v2_{a.site}.metrics.json"), "w"))


if __name__ == "__main__":
    main()
