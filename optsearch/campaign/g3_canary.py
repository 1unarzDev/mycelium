"""G3 canary (G3.md section 7 item 1): largest shapes on one box. (a) the H-G3-1 N = 64 hashimoto gate-on canopy and
canopy+mast cells of site 1 (real cells, kept); (b) an N = 128 clearing static H-G3-2-shaped probe (timing / memory
only, stored under probe/, never analysed)."""
import os, sys, time, json, subprocess
from optsearch.campaign import g3 as G3

out = sys.argv[1]
site = sys.argv[2]
G3.setup(os.environ.get("OPTSEARCH_WP_DIR"), os.environ.get("OPTSEARCH_BASES_DIR"))
G3.KEYFILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "g3_keys.npz")


def peak():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return None


t = {}
t0 = time.time()
G3.hg31_site(out, site, Ns=(64,), bases=("canopy", "canopy+mast"), motions=("hashimoto",), gates=(1,))
t["hg31_N64_canopy+mast_s"] = round(time.time() - t0, 1)
t["mem_after_hg31"] = peak()
t0 = time.time()
G3.hg32_site(os.path.join(out, "probe"), site, Ns=(128,), motions=("static",), v1_ok=True)
t["probe_hg32_N128_s"] = round(time.time() - t0, 1)
t["mem_after_probe"] = peak()
json.dump(t, open(os.path.join(out, "g3canary_timings.json"), "w"))   # not *.metrics.json: the queue accepts numeric metrics only
print("canary timings", json.dumps(t), flush=True)
