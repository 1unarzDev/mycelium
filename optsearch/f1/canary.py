"""S5 Vast canary (<= $1): throughput / peak memory at N 16 and 64 x 75 % (synthetic same-shape products), then NC5
F0-limit equivalence at N = 64 (the cells too heavy for the local host). Needs only the shipped WorldPacks.
  python -m optsearch.campaign.run optsearch.f1.canary $CRANE_RUN_DIR/artifacts [--B 64] [--nc5-B 128]
"""
import argparse, json, os, time

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--cells", default="16:75,64:75")
    ap.add_argument("--nc5-B", type=int, default=128)
    ap.add_argument("--nc5-Ns", default="64")
    a = ap.parse_args()
    from optsearch.f1 import perf, nc5
    t0 = time.time()
    perf.probe(a.out, [tuple(int(x) for x in c.split(":")) for c in a.cells.split(",")], a.B, "E2b_olympic")
    nc5.main(a.out, [int(x) for x in a.nc5_Ns.split(",")], ["E2b_olympic", "E5b_columbia"], a.nc5_B)
    json.dump(dict(canary_secs=round(time.time() - t0)), open(os.path.join(a.out, "canary.metrics.json"), "w"))
