"""MVE-A2 addendum A1 driver (freeze/MVE-A2.md, Addendum A1): extra evaluation seed blocks on fixed cells.

Imports optsearch.scripts.mve_a2 as a module (so campaign.run's chunk override applies), re-runs the frozen tuning
(PRNGKey(11), deterministic -> same selected configs, oracle/rule parity unchanged) and evaluates on new blocks.

usage: python -m optsearch.scripts.mve_a2_add OUT --sites S1,S2 --motions m --N 16 --base canopy --rf on
          --eval-keys 21,22 --n-eval 2048 [--area 75] [--layer greedy]
Writes OUT/cells.jsonl (records with "tag": "k<key>") and OUT/cells/<site>_..._<tag>.npz.
"""
import argparse, json, os, time
import numpy as np
from optsearch.scripts import mve_a2 as M
from optsearch.f0.world import build_world


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sites", required=True)
    ap.add_argument("--motions", default="hashimoto,fast")
    ap.add_argument("--N", type=int, default=16)
    ap.add_argument("--area", type=int, default=75)
    ap.add_argument("--base", default="canopy")
    ap.add_argument("--rf", default="on")
    ap.add_argument("--layer", default="greedy")
    ap.add_argument("--eval-keys", default="21")
    ap.add_argument("--n-eval", type=int, default=2048)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "cells"), exist_ok=True)
    n_t, _ = M.budget(a.N)
    log = open(os.path.join(a.out, "run.log"), "a")
    for site in a.sites.split(","):
        for motion in a.motions.split(","):
            w = build_world(site, a.area, motion, base=a.base, rf=M.RF_ON if a.rf == "on" else M.RF_OFF)
            for k in [int(x) for x in a.eval_keys.split(",")]:
                t0 = time.time()
                tune, best, ev, n_eps = M.run_cell(w, a.N, n_t, a.n_eval, tune_key=M.TUNE_KEY, eval_key=k, layer=a.layer)
                rows = M.cell_summary(tune, best, ev)
                tag = f"k{k}"
                rec = dict(site=site, cls=site[:2], area=a.area, motion=motion, N=a.N, base=a.base, rf=a.rf, layer=a.layer,
                           tag=tag, eval_key=k, sim_release=M.SIM_RELEASE, n_tune=n_t, n_eval=a.n_eval, episodes=n_eps,
                           secs=round(time.time() - t0, 1), chunk=M.chunk_for(a.N, w.Rp), tune_sel=tune["sel"], rows=rows)
                with open(os.path.join(a.out, "cells.jsonl"), "a") as f:
                    f.write(json.dumps(rec, default=float) + "\n")
                np.savez_compressed(os.path.join(a.out, "cells", f"{site}_{a.area}_{motion}_{a.N}_{a.base}_{a.rf}_{a.layer}_{tag}.npz"),
                                    **{f"{kk}|{ff}": v for kk, d in ev.items() for ff, v in d.items()})
                r1 = rows[1]
                print(f"{site} {motion} N{a.N} {a.base} {tag}: {n_eps} eps {rec['secs']:.0f}s chunk {rec['chunk']} "
                      f"dlat={r1['dlat']:+.1f} {np.round(r1['dlat_ci'], 1).tolist()} H={r1['Hcomm_J8h']:+.1f}", file=log, flush=True)
    os.makedirs(os.path.join(os.environ.get("CRANE_RUN_DIR", a.out), "artifacts"), exist_ok=True)


if __name__ == "__main__":
    main()
