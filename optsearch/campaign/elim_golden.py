"""OP-9 golden test (cluster job): dispatch-by-elimination flag off = bitwise identical to the pre-flag code.

  python -m optsearch.campaign.run optsearch.campaign.elim_golden OUT --old-src DIR [--keys 64]

Runs the same tiny rollouts twice, in two fresh subprocesses: once with the pre-flag snapshot on PYTHONPATH
(--old-src, e.g. $PWD/src/optsearch_old/Tools/ForestSearch, shipped as a second code repo) and once with this
snapshot; compares every output array of every case bitwise. Cases: E6b_joshuatree area 50 x {static, fast} x
N {4, 16}, rf on (gate, refix, sublink), configs rtr:0, sbd:1, decoupled:1 and the perfect-link twin oracle:rtr0, on
PRNGKey(4102) keys. Then (new code only) the same cases with rf_flags(..., elim=True): reports J8h / P8h / false
dispatches with and without elimination (a smoke, not a headroom estimate). The reference runs twice (determinism
control) and every subprocess sets --xla_gpu_deterministic_ops=true (cal_p is a float scatter-add: GPU atomics,
incidents #345/#347). Writes OUT/elim.metrics.json (golden_ok, n_arrays, n_mismatch, n_control_mismatch,
max_abs_diff, elim_*) and exits 1 on any mismatch.
"""
import argparse, json, os, subprocess, sys
import numpy as np

DUMP = r'''
import os, sys, numpy as np, jax
from optsearch.f0 import world as W, env as E
if os.environ.get("OPTSEARCH_WP_DIR"):
    W.WP_DIR = os.environ["OPTSEARCH_WP_DIR"]
if os.environ.get("OPTSEARCH_BASES_DIR"):
    d = list(W.staged_base_links.__defaults__); d[-1] = os.environ["OPTSEARCH_BASES_DIR"]
    W.staged_base_links.__defaults__ = tuple(d)
from optsearch.f0.rollout import run_batch, stack
from optsearch.scripts.mve_a2 import configs
out, n, elim = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"
keys = np.asarray(jax.random.split(jax.random.PRNGKey(4102), n))
res = {}
for motion in ("static", "fast"):
    for N in (4, 16):
        rf = E.rf_flags(gate=1, refix=1, sublink=1, elim=True) if elim else E.rf_flags(gate=1, refix=1, sublink=1)
        w = W.build_world("E6b_joshuatree", 50, motion, base="clearing", rf=rf)
        S = E.to_static(w)
        cf = {f"{c[0]}:{c[1]}": c for c in configs(w, N)}
        for nm in ("rtr:0", "sbd:1", "decoupled:1", "oracle:rtr0"):
            c = cf[nm]
            o = run_batch(S, N, keys, stack([c[3]] * n), stack([c[2]] * n), 480, chunk=n)
            for k, v in o.items():
                res[f"{motion}|{N}|{nm}|{k}"] = v
np.savez(out, **res)
print("dumped", len(res), "arrays", flush=True)
'''


_cnt = [0]


def dump(src, out, n, elim):
    # cal_p (f0/env.py: jnp.zeros(9).at[bins].add(wv * bB)) is a float scatter-add, which XLA lowers to GPU atomics:
    # its summation order (last bits) varies run to run. Incidents #345/#347 (16/272 mismatches, all cal_p, same with
    # the original expression order). Deterministic ops make every array reproducible, so the golden stays bitwise.
    xf = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true").strip()
    env = dict(os.environ, PYTHONPATH=src, XLA_FLAGS=xf)
    r = subprocess.run([sys.executable, "-c", DUMP, out, str(n), "1" if elim else "0"], env=env, capture_output=True,
                       text=True)
    print(r.stdout[-2000:], r.stderr[-3000:], flush=True)
    if r.returncode:
        raise SystemExit(f"dump failed ({src})")
    _cnt[0] += 1
    print(f'RC-PROGRESS {{"done": {_cnt[0]}, "total": 4}}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--old-src", required=True)
    ap.add_argument("--keys", type=int, default=64)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    new_src = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    po, pc, pn, pe = (os.path.join(a.out, f) for f in ("old.npz", "old2.npz", "new.npz", "new_elim.npz"))
    dump(a.old_src, po, a.keys, False)
    dump(a.old_src, pc, a.keys, False)          # determinism control: the reference against itself
    dump(new_src, pn, a.keys, False)
    x, c, y = np.load(po), np.load(pc), np.load(pn)
    ctl = [k for k in x.files if not np.array_equal(x[k], c[k])]
    bad = sorted(set(x.files) ^ set(y.files)) + [k for k in x.files if k in y.files and not np.array_equal(x[k], y[k])]
    diff = {k: float(np.max(np.abs(x[k].astype(np.float64) - y[k].astype(np.float64)))) for k in bad if k in y.files}
    m = {"golden_ok": int(not bad and not ctl and len(x.files) > 0), "n_arrays": len(x.files), "n_mismatch": len(bad),
         "n_control_mismatch": len(ctl), "max_abs_diff": max(diff.values()) if diff else 0.0}
    os.remove(pc)
    dump(new_src, pe, a.keys, True)
    z = np.load(pe)
    H, RI = 480, 1
    for case in sorted({k.rsplit("|", 1)[0] for k in y.files}):
        t0, t1 = y[case + "|tau"][:, RI], z[case + "|tau"][:, RI]
        j0 = np.where(t0 >= 0, np.minimum(t0, H), H).mean()
        j1 = np.where(t1 >= 0, np.minimum(t1, H), H).mean()
        tag = case.replace("|", "_").replace(":", "")
        m[f"elim_dJ8h_{tag}"] = round(float(j1 - j0), 2)                  # < 0 = elimination dispatches sooner
        m[f"elim_dnfd_{tag}"] = round(float(z[case + "|nfd"][:, RI].mean() - y[case + "|nfd"][:, RI].mean()), 3)
    os.remove(pe)
    json.dump(m, open(os.path.join(a.out, "elim.metrics.json"), "w"))
    print("golden:", json.dumps({k: m[k] for k in ("golden_ok", "n_arrays", "n_mismatch", "n_control_mismatch",
                                                    "max_abs_diff")}), "new-vs-old:", bad[:6], "control:", ctl[:6],
          flush=True)
    if not m["golden_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
