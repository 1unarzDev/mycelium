"""G-COMMS prerequisite (cluster CPU job): F1 products at a new area (95 %) for the G-COMMS sites, unchanged builders.

  python3 -m optsearch.campaign.gcomms_products OUT SITE [SITE ...] [--area 95]
Runs f1/products/build.build(site, area) then f1/products/itm.build_itm(site, area) with F1P_DIR / F1_RAW pointed into
OUT (the builders' module paths are repointed; no numerical change). Prints RC-PROGRESS per stage and writes
OUT/../metrics.json-compatible OUT/products.metrics.json {"built": [...], "secs": ...}.
"""
import json, os, sys, time


def main(argv):
    area = int(argv[argv.index("--area") + 1]) if "--area" in argv else 95
    args = [a for i, a in enumerate(argv) if a != "--area" and (i == 0 or argv[i - 1] != "--area")]
    out, sites = args[0], args[1:]
    os.makedirs(out, exist_ok=True)
    from optsearch.campaign.run import repoint
    repoint()
    from optsearch.f1.products import build as B, data as D, itm as I
    B.F1P_DIR = os.path.join(out, "f1_products")
    D.F1_RAW = os.path.join(out, "f1_raw")
    os.makedirs(B.F1P_DIR, exist_ok=True)
    t0, built, n = time.time(), [], 2 * len(sites)
    for k, s in enumerate(sites):
        B.build(s, area)
        print(f'RC-PROGRESS {{"done": {2 * k + 1}, "total": {n}}}', flush=True)
        I.build_itm(s, area)
        print(f'RC-PROGRESS {{"done": {2 * k + 2}, "total": {n}}}', flush=True)
        built.append(f"{s}_a{area}")
    import shutil
    shutil.rmtree(D.F1_RAW, ignore_errors=True)            # raw DTM / CHM tiles: not artifacts
    json.dump({"built": built, "secs": round(time.time() - t0, 1)}, open(os.path.join(out, "products.metrics.json"), "w"))


if __name__ == "__main__":
    main(sys.argv[1:])
