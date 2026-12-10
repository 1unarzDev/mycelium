"""MVE-B3.1: relay-arm decoupled planner on M2 / M124 configs (freeze/MVE-B3.md B3.1).
usage: python -m optsearch.scripts.mve_b3_relay OUT.jsonl"""
import json, os, sys, time
from optsearch.scripts.mve_b2 import configs, make
from optsearch.exact.t11_baselines import decoupled_relay_fast

out = sys.argv[1]
done = {json.loads(l)["cid"] for l in open(out)} if os.path.exists(out) else set()
fh = open(out, "a")
cfgs = [c for c in configs() if c["mech"] in ("M124", "M2")]
cfgs.sort(key=lambda c: (c["mech"] != "M124", c.get("f", 0) != 0.1, c["cid"]))
for c in cfgs:
    if c["cid"] in done:
        continue
    t0 = time.time()
    m = make(c)
    m.index = None
    v, arg = decoupled_relay_fast(m)
    fh.write(json.dumps(dict(cid=c["cid"], mech=c["mech"], decoupled_relay=v, decoupled_relay_arg=arg)) + "\n")
    fh.flush()
    print(c["cid"], c["mech"], round(v, 4), arg, f"{time.time()-t0:.0f}s", flush=True)
print("B31 DONE", flush=True)
