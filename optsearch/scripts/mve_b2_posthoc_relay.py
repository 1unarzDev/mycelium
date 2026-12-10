"""Post-hoc (labelled): R4 decoupled planner with a separately placed relay, for the cheap mechanisms (+ any M2 done).

usage: python -m optsearch.scripts.mve_b2_posthoc_relay EXPDIR/results MECHS(comma)
"""
import json, glob, sys, time
from optsearch.scripts.mve_b2 import configs, posthoc_configs, make
from optsearch.exact.t11_baselines import decoupled_relay

out, mechs = sys.argv[1], sys.argv[2].split(",")
done = set()
for fn in glob.glob(f"{out}/decrelay_*.jsonl"):
    done |= {json.loads(l)["cid"] for l in open(fn)}
fh = open(f"{out}/decrelay_{sys.argv[2].replace(',', '_')}.jsonl", "a")
for c in configs() + posthoc_configs():
    if c["mech"] not in mechs or c["cid"] in done:
        continue
    t0 = time.time()
    m = make(c)
    v, arg = decoupled_relay(m)
    fh.write(json.dumps(dict(cid=c["cid"], mech=c["mech"], decoupled_relay=v, decoupled_relay_arg=arg)) + "\n")
    fh.flush()
    print(c["cid"], c["mech"], round(v, 3), arg, f"{time.time()-t0:.0f}s", flush=True)
