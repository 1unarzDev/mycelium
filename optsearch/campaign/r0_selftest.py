"""R0-sweep-002 self-test on a box (os-r0-test-*): heartbeat patch is bitwise-neutral, ladder and --wp heldout run.

  python -m optsearch.campaign.run optsearch.campaign.r0_selftest OUT --cells CELL [--wp dev|heldout] [--budget 16/32]

Runs sweep_r0.run (with --ladder) twice on the same tiny cell: once with the UNPATCHED runners (f0.rollout, f0.sweep,
f0.ladder reloaded, which drops campaign.run's heartbeat wrappers) and once after campaign.run.patch_progress().
Chunks are forced to 64 episodes so every batch is split (the patch re-chunks). Compares every array of the two npz
files and every arm statistic; writes OUT/selftest.metrics.json (bitwise_ok, n_arrays, heartbeat_lines) and exits 1
on any mismatch.
"""
import argparse, contextlib, glob, importlib, io, json, os, sys
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cells", required=True)
    ap.add_argument("--wp", default="dev", choices=("dev", "heldout"))
    ap.add_argument("--budget", default="16/32")
    ap.add_argument("--keys", default=None)
    ap.add_argument("--r0-m", default="3")
    a = ap.parse_args()
    import optsearch.scripts.mve_a2 as A2
    A2.chunk_for = lambda N, Rp: 64
    from optsearch.f0 import rollout, sweep, ladder
    from optsearch.campaign import sweep_r0 as R, run as RUN
    for m in (rollout, sweep, ladder):          # fresh, unpatched module functions
        importlib.reload(m)
    importlib.reload(R)
    assert "_patch_rollout" not in sweep.run_sweep_batch.__qualname__
    cells = R.parse(a.cells)
    bud = tuple(map(int, a.budget.split("/")))
    kw = dict(keys=tuple(map(int, a.keys.split("/"))) if a.keys else None, r0_m=tuple(int(m) for m in a.r0_m.split(",")))
    R.run(os.path.join(a.out, "unpatched"), cells, True, a.wp, "r0-selftest", bud, **kw)
    RUN.patch_progress()
    assert "_patch_rollout" in sweep.run_sweep_batch.__qualname__
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        R.run(os.path.join(a.out, "patched"), cells, True, a.wp, "r0-selftest", bud, **kw)
    hb = sum(l.startswith("RC-PROGRESS") for l in buf.getvalue().splitlines())
    sys.stdout.write(buf.getvalue())
    n, bad, arms_eq = 0, [], True
    for f in sorted(glob.glob(os.path.join(a.out, "unpatched", "r0_*.npz"))):
        x, y = np.load(f), np.load(f.replace("unpatched", "patched"))
        if sorted(x.files) != sorted(y.files):
            bad.append(os.path.basename(f) + ":files")
            continue
        n += len(x.files)
        bad += [f"{os.path.basename(f)}:{k}" for k in x.files if not np.array_equal(x[k], y[k])]
        jx, jy = json.load(open(f[:-4] + ".json")), json.load(open(f.replace("unpatched", "patched")[:-4] + ".json"))
        arms_eq &= jx["arms"] == jy["arms"]
    m = {"bitwise_ok": int(n > 0 and not bad and arms_eq), "n_arrays": n, "n_mismatch": len(bad),
         "heartbeat_lines": hb, "wp": a.wp}
    json.dump(m, open(os.path.join(a.out, "selftest.metrics.json"), "w"))
    print("selftest:", json.dumps(m), bad[:10], flush=True)
    if not m["bitwise_ok"] or hb == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
