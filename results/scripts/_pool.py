"""Parallel mission runner shared by the result scripts. One site load per worker process.
Uses ProcessPoolExecutor: if a worker is OOM-killed (shared machine) the run fails loudly (BrokenProcessPool) instead of
hanging forever as multiprocessing.Pool.map does. With ckpt=<path.jsonl>, finished jobs are checkpointed and a rerun
skips them."""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed

_SITE = {}


def _site(sid):
    from optsearch.world import site as S
    if sid not in _SITE:
        _SITE[sid] = S.load(sid)
    return _SITE[sid]


def _key(job):
    return json.dumps(job, sort_keys=True, default=str)


def pmap(fn, jobs, procs=None, ckpt=None):
    procs = procs or min(8, os.cpu_count() or 4)
    done = {}
    if ckpt and os.path.exists(ckpt):
        for line in open(ckpt):
            rec = json.loads(line)
            done[rec["k"]] = rec["r"]
    todo = [j for j in jobs if _key(j) not in done]
    if todo:
        f = open(ckpt, "a") if ckpt else None
        with ProcessPoolExecutor(procs) as ex:
            futs = {ex.submit(fn, j): j for j in todo}
            for n, fu in enumerate(as_completed(futs), 1):
                j = futs[fu]
                done[_key(j)] = r = fu.result()
                if f:
                    f.write(json.dumps({"k": _key(j), "r": r}, default=float) + "\n")
                    f.flush()
                if n % max(1, len(todo) // 20) == 0:
                    print(f"  {n}/{len(todo)}", file=sys.stderr, flush=True)
        if f:
            f.close()
    return [done[_key(j)] for j in jobs]
