"""Submit X4-regime-001 (canary, then the sized batch). Example of the campaign path for other workstreams.

  python -m optsearch.campaign.x4_submit canary --campaign os-x4-regime-001 [--code SHA] [--data SHA]
  python -m optsearch.campaign.x4_submit batch  --campaign os-x4-regime-001 --sizing sizing.json [--dry-run]

sizing.json: {"code": sha, "data": sha, "budget": {"256": [16, 96], ...}, "ms_per_ep": {"N:area": ms, ...},
              "target_job_s": 3600, "vram_gb": {"N:area": gb, ...}, "skip": ["site:area:motion:N:rf", ...]}
"""
import argparse, json, os
from . import jobs as J
from . import snapshot as SN
from .x4_regime import BUDGET, cell_name

SITES = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia",
         "E6a_superstition", "E6b_joshuatree"]
RAW = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch")
WP_HASH = "6928e114953d6aac94db5cdd29b61acd69efec5933ec488aaf688fb9d03a11f0"
PURPOSE = "optsearch X4-regime-001 (H6 exploratory): F0-0.2 comm-headroom regime map, N 4-256 x area x motion"
CANARY_CELLS = "E6b_joshuatree:50:static:4:on,E1a_smokies:50:hashimoto:4:on"
PROBE = ",".join(f"E1a_smokies:{a}:hashimoto:{n}" for a, n in ((75, 64), (75, 128), (75, 256), (95, 16), (95, 64),
                                                              (95, 128), (95, 256), (50, 256)))


def all_cells():
    main = [(s, a, m, n, "on") for n in (4, 16, 64, 128, 256) for a in (50, 75, 95)
            for m in ("static", "hashimoto", "fast") for s in SITES]
    sens = [(s, 75, m, n, "off") for n in (16, 64) for m in ("static", "hashimoto", "fast") for s in SITES]
    return main + sens


def canary(a):
    code = a.code or J.snap_code("X4-regime-001")
    data = a.data or SN.data_head()
    cmd = (f"optsearch.campaign.x4_regime probe --out $CRANE_RUN_DIR/artifacts --shapes {PROBE} && "
           f"python3 -m optsearch.campaign.run optsearch.campaign.x4_regime run --out $CRANE_RUN_DIR/artifacts "
           f"--cells {CANARY_CELLS}")
    job = J.make_job(f"os.x4r001.{code[:7]}.canary", a.campaign, cmd, code, data, est_s=1500,
                     vram_gb=12, canary=True, purpose=PURPOSE, lineage="os-x4-regime", wp_hash=WP_HASH)
    out = J.submit([job], os.path.join(RAW, a.campaign, "jobs_canary.json"))
    json.dump({"code": code, "data": data, "campaign": a.campaign}, open(os.path.join(RAW, a.campaign, "snap.json"), "w"))
    print(out)


def plan_jobs(sz):
    """Group cells by (N, area) (one JIT shape per job), split into jobs of about target_job_s."""
    budget = {k: tuple(v) for k, v in sz.get("budget", {}).items()}       # keys "N" or "N:area"
    skip = set(sz.get("skip", [])) | set(CANARY_CELLS.split(","))
    only = sz.get("only")                               # e.g. ["256:*", "128:95"] (N:area patterns)
    groups = {}
    for c in all_cells():
        key = ":".join(map(str, c))
        if key in skip:
            continue
        if only and not any(o in (f"{c[3]}:{c[1]}", f"{c[3]}:*") for o in only):
            continue
        groups.setdefault((c[3], c[1]), []).append(c)
    jobs = []
    for (N, area), cells in sorted(groups.items()):
        n_t, n_e = budget.get(f"{N}:{area}", budget.get(str(N), BUDGET[N]))
        eps = n_t * 40 + n_e * 11                       # ~11 distinct selected configs per cell (MVE-A2 median)
        ms = sz["ms_per_ep"][f"{N}:{area}"]
        # + overhead: world build, bootstrap, and ~3 XLA compiles per cell at ~2 min each for N >= 64 (canary probe)
        per_cell = eps * ms / 1000 * 1.15 + (30 if N <= 16 else 150)   # tuning shape compiles once per job
        k = max(1, int(sz.get("target_job_s", 3600) // per_cell))
        for i in range(0, len(cells), k):
            chunk = cells[i:i + k]
            jobs.append(dict(N=N, area=area, cells=chunk, est_s=int(per_cell * len(chunk) + (90 if N <= 16 else 300)),
                             nt_ne=(n_t, n_e),
                             vram_gb=sz.get("vram_all", sz.get("vram_gb", {}).get(f"{N}:{area}", 4))))
    return jobs


def size(a):
    """Fill ms/ep for every (N, area) from the canary probe (box timings), cost the grid, shrink N=256 budgets if needed.
    Unprobed shapes: interpolate log-log in N within an area; areas without a probe at that N scale by the 95 % / 75 %
    ratio at the same N. A conservative factor covers rule/oracle mix and hashimoto (the probe uses hashimoto)."""
    import math
    pr = json.load(open(a.probe))["probes"]
    ms = {}
    for p in pr:
        _, area, _, N = p["shape"].split(":")
        ms[(int(N), int(area))] = p["ms_per_ep"]
    for p in a.extra or []:                              # e.g. 4:50=0.5 from the canary's real cells
        k, v = p.split("=")
        n, ar = k.split(":")
        ms[(int(n), int(ar))] = float(v)
    Ns = (4, 16, 64, 128, 256)
    def fill(area):
        known = sorted((n, v) for (n, ar), v in ms.items() if ar == area)
        out = {}
        for n in Ns:
            if (n, area) in ms:
                out[n] = ms[(n, area)]
                continue
            lo = [k for k in known if k[0] < n]
            hi = [k for k in known if k[0] > n]
            if lo and hi:
                (n0, v0), (n1, v1) = lo[-1], hi[0]
                t = (math.log(n) - math.log(n0)) / (math.log(n1) - math.log(n0))
                out[n] = math.exp(math.log(v0) + t * (math.log(v1) - math.log(v0)))
            elif hi:
                (n1, v1) = hi[0]
                out[n] = v1 * (n / n1)
            else:
                (n0, v0) = lo[-1]
                out[n] = v0 * (n / n0) ** 1.5
        return out
    table = {area: fill(area) for area in (50, 75, 95)}
    sz = {"code": a.code, "data": a.data, "target_job_s": a.job_s,
          "ms_per_ep": {f"{n}:{ar}": round(v * a.safety, 2) for ar, d in table.items() for n, v in d.items()},
          "budget": {}, "vram_gb": {}}
    peak = {(int(p["shape"].split(":")[3]), int(p["shape"].split(":")[1])): p.get("peak_gb") or 0 for p in pr}
    for n in Ns:
        for ar in (50, 75, 95):
            pk = max([v for (nn, aa), v in peak.items() if nn >= n and aa >= ar] or [2])
            sz["vram_gb"][f"{n}:{ar}"] = int(min(14, max(3, math.ceil(pk * 1.5 + 1))))
    if a.budget:
        sz["budget"] = {k: v for k, v in (x.split("=") for x in a.budget.split(","))}
        sz["budget"] = {k: [int(t) for t in v.split("/")] for k, v in sz["budget"].items()}
    jobs = plan_jobs(sz)
    gh = sum(j["est_s"] for j in jobs) / 3600
    by = {}
    for j in jobs:
        by[(j["N"], j["area"])] = by.get((j["N"], j["area"]), 0) + j["est_s"] / 3600
    for k in sorted(by):
        print(k, f"{by[k]:.2f} GPU-h", "ms/ep", sz["ms_per_ep"][f"{k[0]}:{k[1]}"])
    print(f"{len(jobs)} jobs, {gh:.1f} GPU-h -> ${gh * a.dph:.2f} at ${a.dph}/GPU-h (slot sharing not counted)")
    sz["est_gpu_h"], sz["est_usd"] = round(gh, 2), round(gh * a.dph, 2)
    json.dump(sz, open(a.out, "w"), indent=1)


def batch(a):
    sz = json.load(open(a.sizing))
    code, data = sz["code"], sz["data"]
    plan = plan_jobs(sz)
    js = []
    for i, p in enumerate(plan):
        cells = ",".join(":".join(map(str, c)) for c in p["cells"])
        cmd = (f"optsearch.campaign.x4_regime run --out $CRANE_RUN_DIR/artifacts --cells {cells} "
               f"--budget {p['N']}={p['nt_ne'][0]}/{p['nt_ne'][1]}")
        canary = bool(sz.get("canary_first")) and i == 0
        js.append(J.make_job(f"os.x4r{a.campaign.split('-')[-1]}.{code[:7]}.N{p['N']}a{p['area']}.{i:03d}", a.campaign, cmd,
                             code, data, est_s=p["est_s"], vram_gb=p["vram_gb"], purpose=PURPOSE,
                             lineage="os-x4-regime", wp_hash=WP_HASH, env=sz.get("env"), canary=canary))
    if a.only_first:
        js = js[:1]
    elif a.skip_first:
        js = js[1:]
    tot = sum(p["est_s"] for p in plan)
    print(f"{len(js)} jobs, {sum(len(p['cells']) for p in plan)} cells, est {tot / 3600:.1f} GPU-h "
          f"(max job {max(p['est_s'] for p in plan) / 60:.0f} min)")
    path = os.path.join(RAW, a.campaign, "jobs_canary.json" if a.only_first else "jobs_batch.json")
    if a.dry_run:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump({"jobs": js}, open(path, "w"), indent=1)
        for p in plan:
            print(p["N"], p["area"], len(p["cells"]), p["est_s"], p["vram_gb"])
        return
    print(J.submit(js, path)[-3000:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["canary", "size", "batch"])
    ap.add_argument("--probe")
    ap.add_argument("--extra", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--budget", default="")
    ap.add_argument("--job-s", type=int, default=3600)
    ap.add_argument("--dph", type=float, default=0.25)
    ap.add_argument("--safety", type=float, default=1.3)
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--code")
    ap.add_argument("--data")
    ap.add_argument("--sizing")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only-first", action="store_true", help="submit only job 0 (the canary)")
    ap.add_argument("--skip-first", action="store_true", help="submit all but job 0 (after the canary is valid)")
    a = ap.parse_args()
    {"canary": canary, "size": size, "batch": batch}[a.cmd](a)
