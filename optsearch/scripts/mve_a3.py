"""MVE-A2 Addendum A3 driver (freeze/MVE-A2.md A3): gate-isolation factorial and RMST stability blocks.

usage: python -m optsearch.scripts.mve_a3 OUT --site S --motion m --arms g1r1s1,g1r0s0,... --block 71:72 [--N 16]
Arm label gXrYsZ: gate (imagery_dispatch) X, refix_canopy Y, sublink Z (named via env.rf_flags).
Keys: f0.checks.balanced_keys(S, area_mass, root, n, pool=16384), I14 checked and recorded.
"""
import argparse, json, os, time
import numpy as np
from optsearch.scripts import mve_a2 as A2
from optsearch.f0 import env as E
from optsearch.f0.checks import balanced_keys, in_area_share, i14_ok, key_hash
from optsearch.f0.world import build_world

H = 480
FIELDS = ("tau", "t_find", "t_conf", "nfd", "in_area0", "conn_steps", "fly_steps", "disp_n", "disp_c", "disp_p")


def J(t):
    return np.where(t < 0, H, np.minimum(t, H)).astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--site", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--block", required=True)
    ap.add_argument("--N", type=int, default=16)
    ap.add_argument("--n-tune", type=int, default=64)
    ap.add_argument("--n-eval", type=int, default=2048)
    a = ap.parse_args()
    from optsearch.f0 import rollout as RO
    A2.run_batch = RO.run_batch          # keep campaign.run's heartbeat on run_cell batches
    os.makedirs(os.path.join(a.out, "cells"), exist_ok=True)
    for blk in a.block.split(","):
        run_block(a, blk)


def run_block(a, blk):
    a.block = blk
    tr, er = (int(x) for x in blk.split(":"))
    w0 = build_world(a.site, 75, "static")
    S0 = E.to_static(w0)
    m = float(w0.area_mass)
    kt = balanced_keys(S0, m, tr, a.n_tune, pool=16384)
    ke = balanced_keys(S0, m, er, a.n_eval, pool=16384)
    i14 = {}
    for nm, k in (("tune", kt), ("eval", ke)):
        sh = in_area_share(S0, k)
        ok, z = i14_ok(sh, m, len(k))
        i14[nm] = dict(share=sh, area_mass=m, z=float(z), ok=bool(ok), sha256=key_hash(k))
    assert i14["tune"]["ok"] and i14["eval"]["ok"], i14
    for arm in a.arms.split(","):
        g, r, s = int(arm[1]), int(arm[3]), int(arm[5])
        t0 = time.time()
        w = build_world(a.site, 75, a.motion, base="canopy", rf=E.rf_flags(gate=g, refix=r, sublink=s))
        tune, best, ev, neps = A2.run_cell(w, a.N, len(kt), len(ke), keys_t=kt, keys_e=ke, fields=FIELDS)
        rows = A2.cell_summary(tune, best, ev)
        rec = dict(site=a.site, cls=a.site[:2], motion=a.motion, N=a.N, base="canopy", arm=arm, gate=g, refix=r, sublink=s,
                   block=a.block, i14=i14, n_tune=len(kt), n_eval=len(ke), secs=round(time.time() - t0, 1),
                   rule_sel=[tune["sel"][best[ri]][ri] for ri in range(4)], oracle_sel=tune["sel"]["oracle"],
                   rows=[{k: rr[k] for k in ("r_a", "best_rule", "Hcomm_J8h", "Hcomm_J8h_ci", "dlat", "dlat_ci", "dpdel30")} for rr in rows])
        keep = {k: ev[k] for k in set(rec["rule_sel"]) | set(rec["oracle_sel"])}
        np.savez_compressed(os.path.join(a.out, "cells", f"{a.site}_{a.motion}_{arm}_{a.block.replace(':', '-')}.npz"),
                            **{f"{k}|{f}": np.asarray(v).astype(np.int32) if np.asarray(v).dtype.kind in "iub" else v
                               for k, d in keep.items() for f, v in d.items()})
        with open(os.path.join(a.out, "a3_rows.jsonl"), "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        print(f'RC-PROGRESS {{"a3": "{a.site} {a.motion} {arm} {a.block}"}}', flush=True)


if __name__ == "__main__":
    main()
