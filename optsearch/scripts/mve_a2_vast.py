"""Submit MVE-A2 cells (and leftover MVE-A N=64 x 95 % cells) to Vast via W11's optsearch.campaign path.

One job = one cell (site, area, motion, N, base, rf, layer), run by optsearch.scripts.mve_a2 (same frozen protocol,
seeds and budget as local runs); outputs land in $CRANE_RUN_DIR/artifacts/{cells.jsonl, cells/*.npz} and are merged
into the local raw dir after fetch (duplicates: first record wins in the analysis).

usage: python -m optsearch.scripts.mve_a2_vast plan|canary|submit|merge CAMPAIGN [--max N]
"""
import json, os, sys, glob
from optsearch.f0.world import SITES

RAW = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/mve_a2")
EST = {(75, 16): 60, (75, 64): 300, (75, 128): 900, (95, 16): 90, (95, 64): 900, (95, 128): 4000}   # s per cell on a 5070 Ti (canary: 95 % N16 = 67 s)


def done_local():
    f = os.path.join(RAW, "cells.jsonl")
    if not os.path.exists(f):
        return set()
    return {(d["site"], d["area"], d["motion"], d["N"], d["base"], d["rf"], d["layer"]) for d in map(json.loads, open(f))}


def plan():
    """Priority: rf=on first (primary family); greedy 95 % N16/64; rh 75 % clearing/canopy N16/64; then rf=off;
    then N=128 x 95 %. Cells handled by local workers (75 % greedy rf on N16/64/128, rf off N16/64) are excluded."""
    d = done_local()
    out = []
    for rf in ("on", "off"):
        for (area, N, layer, bases) in ((95, 16, "greedy", ("clearing", "canopy", "forward")),
                                        (95, 64, "greedy", ("clearing", "canopy", "forward")),
                                        (75, 16, "rh", ("clearing", "canopy", "forward")), (75, 64, "rh", ("clearing", "canopy", "forward")),
                                        (75, 128, "greedy", ("clearing", "canopy", "forward")) if rf == "off" else (None,) * 4,
                                        (75, 128, "rh", ("clearing", "canopy", "forward")),
                                        (95, 128, "greedy", ("clearing", "canopy", "forward"))):
            if area is None:
                continue
            for motion in ("hashimoto", "fast"):
                for base in bases:
                    for s in SITES:
                        c = (s, area, motion, N, base, rf, layer)
                        if c not in d:
                            out.append(c)
    return out


def module_cmd(c):
    s, area, motion, N, base, rf, layer = c
    return (f"optsearch.scripts.mve_a2 run $CRANE_RUN_DIR/artifacts --areas {area} --Ns {N} --motions {motion} "
            f"--bases {base} --rf {rf} --layers {layer} --sites {s}")


def chunks(cells, max_s=5400):
    """group cells sharing a JIT shape (same area, N, motion, base, rf, layer), up to ~90 min per job"""
    groups = {}
    for c in cells:
        groups.setdefault(c[1:], []).append(c[0])
    out = []
    for g, sites in groups.items():
        e = EST[(g[0], g[2])] * (2 if g[5] == "rh" else 1)
        k = max(1, int(max_s // e))
        for i in range(0, len(sites), k):
            out.append((sites[i:i + k], g, e * len(sites[i:i + k])))
    return out


def jobs_chunked(cells, campaign, code, data, start=1):
    from optsearch.campaign import jobs as J
    js = []
    for i, (sites, g, e) in enumerate(chunks(cells), start):
        area, motion, N, base, rf, layer = g
        cmd = (f"optsearch.scripts.mve_a2 run $CRANE_RUN_DIR/artifacts --areas {area} --Ns {N} --motions {motion} "
               f"--bases {base} --rf {rf} --layers {layer} --sites {','.join(sites)}")
        js.append(J.make_job(f"os.mvea2.{campaign}.{i:04d}", campaign, cmd, code, data, est_s=min(e, 14000),
                             vram_gb=(6 if (N >= 128 and area == 95) else 3), purpose=f"optsearch MVE-A2 {area} {motion} N{N} {base} rf {rf} {layer}",
                             lineage="os-mve-a2", wp_hash="6928e114953d6aac94db5cdd29b61acd69efec5933ec488aaf688fb9d03a11f0"))
    return js


def jobs_for(cells, campaign, code, data, canary_first=True):
    from optsearch.campaign import jobs as J
    js = []
    for i, c in enumerate(cells):
        js.append(J.make_job(f"os.mvea2.{campaign}.{i:04d}", campaign, module_cmd(c), code, data,
                             est_s=EST[(c[1], c[3])] * (2 if c[6] == "rh" else 1),
                             vram_gb=8 if c[3] >= 64 else 4, canary=(canary_first and i == 0),
                             purpose=f"optsearch MVE-A2 cell {' '.join(str(x).split('_')[0] for x in c)}"))
    return js


def merge(fetched_dir):
    """Append fetched cells.jsonl lines and npz files into RAW."""
    n = 0
    with open(os.path.join(RAW, "cells.jsonl"), "a") as out:
        for f in glob.glob(os.path.join(fetched_dir, "**", "cells.jsonl"), recursive=True):
            for l in open(f):
                out.write(l)
                n += 1
            for z in glob.glob(os.path.join(os.path.dirname(f), "cells", "*.npz")):
                dst = os.path.join(RAW, "cells", os.path.basename(z))
                if not os.path.exists(dst):
                    os.link(z, dst) if os.stat(z).st_dev == os.stat(RAW).st_dev else __import__("shutil").copy(z, dst)
    return n


if __name__ == "__main__":
    cmd, camp = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "os-mvea2-1")
    mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None
    cells = plan()
    if cmd == "plan":
        tot = sum(EST[(c[1], c[3])] * (2 if c[6] == "rh" else 1) for c in cells) / 3600
        print(len(cells), "cells", round(tot, 1), "box-hours (prov.)")
        acc = 0
        for i, c in enumerate(cells):
            acc += EST[(c[1], c[3])] * (2 if c[6] == "rh" else 1) / 3600
            if i % 48 == 47:
                print(i + 1, c, round(acc, 1))
    elif cmd in ("canary", "submit"):
        from optsearch.campaign import jobs as J
        cells = cells[:mx] if mx else cells
        if cmd == "canary":
            code, data = J.snap_code("MVE-A2 F0-0.2"), J.snap_data()
            js = jobs_for(cells, camp, code, data)
            print(J.submit(js[:1], os.path.join(RAW, "vast", f"{camp}_canary.json")))
        else:
            meta = json.load(open(os.path.join(RAW, "vast", f"{camp}_canary_meta.json")))
            code, data = meta["code"], meta["data"]                 # same batch: same code sha as the canary
            rest = [c for c in cells if c != tuple(meta["cells"][0])]
            if "--max-hours" in sys.argv:                      # budget cap: keep the priority prefix
                cap, acc, keep = float(sys.argv[sys.argv.index("--max-hours") + 1]) * 3600, 0.0, []
                for c in rest:
                    acc += EST[(c[1], c[3])] * (2 if c[6] == "rh" else 1)
                    if acc > cap:
                        break
                    keep.append(c)
                rest = keep
            js = jobs_chunked(rest, camp, code, data)
            print(len(js), "jobs", round(sum(j["est_seconds"] for j in js) / 3600, 1), "est box-hours")
            if "--dry" not in sys.argv:
                print(J.submit(js, os.path.join(RAW, "vast", f"{camp}_rest.json")))
        if cmd == "canary":
            json.dump({"code": code, "data": data, "cells": cells}, open(os.path.join(RAW, "vast", f"{camp}_canary_meta.json"), "w"))
    elif cmd == "merge":
        print(merge(sys.argv[3]))
