"""Cluster CPU wrapper for the SIM-F1-claims analysis inputs (added 2026-12-05, push6h W1; infra only, NOT frozen).

  python3 -m optsearch.f1.cluster_job bounds RAW_DIR OUT_JSON [--heldout-token] [--kernel]
        -> the frozen f1/claims_bounds.main(RAW_DIR, OUT_JSON, kernel), unchanged (--kernel adds the prereg's
           support-kernel B2 sensitivity on nominal-link cells, as claims_bounds --kernel does). Prereg 2 (ii) / 7 say
           "local CPU"; run on cluster CPU instead because the host is out of swap: same code, no numerical change.
  python3 -m optsearch.f1.cluster_job snapshot OUT_JSON SITE [SITE ...] [--heldout-token]
        -> f1/claims_snapshot.main (non-frozen (i-c) driver, pending orchestrator approval)

What campaign/run.py does for GPU jobs, without importing jax (CPU boxes may not have it):
  * repoints the WorldPack dir / staged-base cache and checks the manifest hash (campaign.run.repoint, unchanged);
  * prints RC-PROGRESS {"done": k, "total": n} for the guard's stall rule. For bounds, bound.bound_cell is wrapped to
    print after each call; the wrapper returns the call's result untouched (no numerical change);
  * writes $CRANE_RUN_DIR/metrics.json on success (the guard's valid outcome).
Outputs are resumable: both drivers skip keys already in OUT_JSON and rewrite it after every cell / site.
"""
import json, os, socket, sys, time


def main(argv):
    mode, args = argv[0], [a for a in argv[1:] if a not in ("--heldout-token", "--kernel")]
    if "--heldout-token" in argv:
        os.environ.setdefault("OPTSEARCH_EVAL_TOKEN", "D0096")
    t0 = time.time()
    from optsearch.campaign.run import repoint
    wp_hash = repoint()
    done = [0]
    if mode == "bounds":
        raw, out = args
        from optsearch.f1 import bound as BD, claims_bounds as CB
        n = 2 * sum(1 for k in CB.cells(raw) if "|hum" not in k)      # B2 + B2_in per computed cell (upper bound)
        orig = BD.bound_cell

        def bound_cell(*a, **kw):
            r = orig(*a, **kw)
            done[0] += 1
            print(f'RC-PROGRESS {{"done": {done[0]}, "total": {n}}}', flush=True)
            return r
        BD.bound_cell = bound_cell
        # One cell at a time (input handling only): the frozen driver is called on a one-row RAW dir with the shared
        # OUT_JSON, so it skips cells already bounded and a hum cell still finds its undelayed twin (sorted order puts
        # the twin first). A cell on which the frozen bound raises is recorded in <OUT>.failed.json with the error and
        # left out of OUT_JSON ("not computable"); the remaining cells still run (os-f1-bounds-1/-3: the frozen
        # bound.region_detection raises on the (ii) ablation cell |nofa|no_resolution, "zero-size array").
        import tempfile, traceback
        failed = {}
        for key, rec in sorted(CB.cells(raw).items()):
            with tempfile.TemporaryDirectory() as td:
                with open(os.path.join(td, "rows_one.jsonl"), "w") as f:
                    f.write(json.dumps(rec) + "\n")
                try:
                    res = CB.main(td, out, kernel="--kernel" in argv)
                except Exception as e:
                    failed[key] = dict(error=f"{type(e).__name__}: {e}", where=traceback.format_exc().splitlines()[-3:])
                    print(f"BOUND FAILED {key}: {type(e).__name__}: {e}", flush=True)
                    json.dump(failed, open(out[:-5] + ".failed.json", "w"), indent=1)
        res = json.load(open(out)) if os.path.exists(out) else {}
        m = {"n_bounds": len(res), "n_failed": len(failed)}
    elif mode == "snapshot":
        out, sites = args[0], args[1:]
        from optsearch.f1 import claims_snapshot as CS

        def prog(s):
            done[0] += 1
            print(f'RC-PROGRESS {{"done": {done[0]}, "total": {len(sites)}}}', flush=True)
        res = CS.main(out, sites, progress=prog)
        m = {"n_sites": len(res)}
    else:
        raise SystemExit(__doc__)
    rd = os.environ.get("CRANE_RUN_DIR")
    if rd:
        m.update(ok=1, secs=round(time.time() - t0, 1), mode=mode, wp_manifest_hash=wp_hash, host=socket.gethostname())
        json.dump(m, open(os.path.join(rd, "metrics.json"), "w"), indent=1)
        print("metrics.json:", json.dumps(m))


if __name__ == "__main__":
    main(sys.argv[1:])
