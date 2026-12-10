"""Build (NOT submit) the C4 job files: dev cells (campaign/c4_run.py dev) and held-out config-selection cells (c4_run.py ho).

  python -m optsearch.campaign.c4_submit OUT_DIR [--code SHA] [--camp os-c4-001]

Writes OUT_DIR/c4_canary.json, c4_jobs.json, c4_sizing.json. The coordinator submits: canary first (research wait), set
the per-job limit from the canary's measured secs (#191), then the batch with the same campaign and code sha.
Timing model: X4-regime-001 measured secs per cell (results.csv, area 75, rf on, the 4 dev sites, mean over motions), x
the episode ratio of the C4 cell to the X4 cell (dev: + perfect twin eval, R0 12-point sweep, R1 2 configs = x1.36;
ho: 20 configs on tune AND eval blocks, no oracle twins = x1.6). $ from X4: $6-9 per 176,899 cell-seconds.
"""
import argparse, csv, json, os
import numpy as np

DEV = ("E1a_smokies", "E2b_olympic", "E5b_columbia", "E6b_joshuatree")
HO = ("E1d_whitemtns", "E2c_rainier", "E2d_trinity", "E3b_sierra", "E5c_hellscanyon", "E5d_redriver", "E6c_organ")
PROFILES = ("dementia", "hiker", "hunter")                # 3 profiles (G-MECH: all 5 pass; these span the fitted range)
DEV_MOTIONS = PROFILES + ("hashimoto", "static", "fast")
HO_MOTIONS = PROFILES + ("hashimoto",)
DEV_NS, HO_NS = (4, 16, 64, 256), (16, 64)
F_DEV, F_HO = 1.36, 1.6
USD_PER_S = (6.0 / 176899.4, 9.0 / 176899.4)
X4_CSV = os.path.join(os.path.dirname(__file__), "../../../../Docs/Research/optsearch/experiments/X4-regime-001/results.csv")
TARGET_JOB_S = 3600
OWNER = "optsearch-w4"
# os-c4-canary-1 (RTX 5080 16 GB): measured secs per cell; unmeasured shapes = X4 model x 1.24 (ho N64 canary / model)
CANARY_S = {("dev", 256): 1159.0, ("dev", 4): 79.0, ("ho", 64): 702.0}
CANARY_SCALE = 1.24
STOP = "C4 (HANDOFF_6H section 4): run once; C4 cap $4.5; no re-rolls; on a trip cancel + new campaign"


def harden(j, ho, metric):
    """Per-job JAX/numba caches (no shared dirs), timeout, metrics-only expect (as campaign/r0_submit.py)."""
    run = j["spec"]["run"]
    old = "JAX_COMPILATION_CACHE_DIR=/workspace/jaxcache "
    assert old in run
    run = run.replace(old, 'JAX_COMPILATION_CACHE_DIR="$C/jax" NUMBA_CACHE_DIR="$C/numba" ')
    j["spec"]["run"] = run.replace("; export ", '; C="$(mktemp -d /tmp/os-c4.XXXXXX)"; export ', 1)
    j["spec"]["lineage"] = "os-c4"
    j["timeout_s"] = int(2 * j["est_seconds"] + 600)          # per-job limit from the canary (#191)
    j["expect"] = {"owner": OWNER, "metrics": [metric], "stop": STOP}
    assert "/workspace/jaxcache" not in j["spec"]["run"]
    if ho:
        assert '/src/optsearch_wp_ho"' in j["spec"]["run"] and "c50b7c92" in j["spec"]["run"]
    return j


def preset(motion, site):
    if motion in ("hashimoto", "static", "fast", "runner"):
        return motion
    return f"{motion}_{'dm' if site.startswith('E6') else 'tm'}"


def x4_secs():
    r = [x for x in csv.DictReader(open(X4_CSV)) if x["area"] == "75" and x["rf"] == "on" and x["site"] in DEV]
    return {N: float(np.mean([float(x["secs"]) for x in r if x["N"] == str(N)])) for N in DEV_NS}


def pack(cells, per_cell_s, N, max_s=TARGET_JOB_S):
    k = max(1, int(max_s // max(per_cell_s, 1)))
    return [cells[i:i + k] for i in range(0, len(cells), k)]


def build(out, code, camp, canary_camp=None):
    from optsearch.campaign import jobs as J, snapshot as SN
    from optsearch.campaign import g3_submit as G
    data_dev = "997da61262e728d5e5fbae52899050a74bd1faec"            # campaign/wpdata HEAD (manifest 6928e114...)
    data_ho = "3c79f46fef8e146019f6debeb13f790f603aa0d3"             # campaign/wpdata_heldout HEAD (manifest c50b7c92...)
    wp_dev = "6928e114953d6aac94db5cdd29b61acd69efec5933ec488aaf688fb9d03a11f0"
    xs = x4_secs()
    tag = code[:7]

    def dev_job(jid, cells, est, canary=False):
        cs = ",".join(f"{s}:{m}:{N}" for s, m, N in cells)
        return harden(J.make_job(jid, camp, f"optsearch.campaign.c4_run dev $CRANE_RUN_DIR/artifacts --cells {cs}", code,
                                 data_dev, est_s=est, vram_gb=5, canary=canary, lineage="os-c4", wp_hash=wp_dev,
                                 purpose="optsearch C4: behaviour profiles x N 4-256 (R0, R1, best rule, chain, perfect twin)"),
                      False, "c4_cells")

    def ho_job(jid, cells, est, canary=False):
        cs = ",".join(f"{s}:{m}:{N}" for s, m, N in cells)
        j = G.job(jid, camp, f"optsearch.campaign.c4_run ho $CRANE_RUN_DIR/artifacts --cells {cs}", code, data_ho, est,
                  canary=canary, purpose="optsearch C4: universal / conditioned / specific rule configs on G3 held-out")
        return harden(j, True, "c4ho_cells")

    wave_camp = camp
    camp = canary_camp or camp
    canary = [dev_job(f"os.c4.{tag}.canary.dev", [("E1a_smokies", "hiker_tm", 256), ("E1a_smokies", "hashimoto", 4)],
                      xs[256] * F_DEV * 2.2 + xs[4] * F_DEV, canary=True),
              ho_job(f"os.c4.{tag}.canary.ho", [("E3b_sierra", "hashimoto", 64)], xs[64] * F_HO * 2.2, canary=True)]
    camp = wave_camp
    jobs, size = [], {"dev": {}, "ho": {}}
    for N in DEV_NS:
        cells = [(s, preset(m, s), N) for s in DEV for m in DEV_MOTIONS]
        per = CANARY_S.get(("dev", N), xs[N] * F_DEV * CANARY_SCALE)
        for i, grp in enumerate(pack(cells, per, N)):
            jobs.append(dev_job(f"os.c4.{tag}.dev.N{N}.{i:03d}", grp, per * len(grp)))
        size["dev"][N] = dict(cells=len(cells), per_cell_s=round(per), s=round(per * len(cells)))
    for N in HO_NS:
        cells = [(s, preset(m, s), N) for s in HO for m in HO_MOTIONS]
        per = CANARY_S.get(("ho", N), xs[N] * F_HO * CANARY_SCALE)
        for i, grp in enumerate(pack(cells, per, N)):
            jobs.append(ho_job(f"os.c4.{tag}.ho.N{N}.{i:03d}", grp, per * len(grp)))
        size["ho"][N] = dict(cells=len(cells), per_cell_s=round(per), s=round(per * len(cells)))
    tot_s = sum(v["s"] for b in size.values() for v in b.values()) + sum(j["est_seconds"] for j in canary)
    sizing = dict(code=code, campaign=camp, x4_mean_secs_area75=xs, factors={"dev": F_DEV, "ho": F_HO}, blocks=size,
                  n_jobs=len(jobs), n_canary=len(canary), n_cells=sum(v["cells"] for b in size.values() for v in b.values()),
                  est_cell_s=tot_s, est_usd=[round(tot_s * u, 2) for u in USD_PER_S], cap_usd=4.5,
                  note="per-job limit: set from the canary (#191); N256 a75 is the largest dev shape, E3b N64 the ho one")
    os.makedirs(out, exist_ok=True)
    json.dump({"jobs": canary}, open(os.path.join(out, "c4_canary.json"), "w"), indent=1)
    json.dump({"jobs": jobs}, open(os.path.join(out, "c4_jobs.json"), "w"), indent=1)
    json.dump(sizing, open(os.path.join(out, "c4_sizing.json"), "w"), indent=1, default=float)
    print(json.dumps(sizing, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--code", default="SNAPSHOT_SHA_TBD_take_J.snap_code_then_rebuild")
    ap.add_argument("--camp", default="os-c4-001")
    ap.add_argument("--canary-camp", default=None, help="campaign for the canary file (default: --camp)")
    a = ap.parse_args()
    build(a.out, a.code, a.camp, a.canary_camp)
