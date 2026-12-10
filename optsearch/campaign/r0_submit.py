"""R0-sweep-002 job files (C2, HANDOFF_6H section 4): canary, dev wave, held-out wave.

  python -m optsearch.campaign.r0_submit canary  [--campaign os-r0-sweep-002] [--code SHA] [--submit]
  python -m optsearch.campaign.r0_submit dev     [--campaign os-r0-sweep-002] --code SHA      (writes the file only)
  python -m optsearch.campaign.r0_submit heldout [--campaign os-r0-sweep-ho-001] --code SHA   (writes the file only)

Dev: the 216 X4-regime-001 conditions (8 sites x areas 50/75/95 x static/hashimoto/fast x N 4/16/64, rf on, clearing
base), paired on X4's evaluation keys (4102) with X4's selected best rule, rtr and perfect-link twin configs, the sweep
tuned over its 12-point grid, plus the rule ladder (--ladder), plus `mved` (5 MVE-D cells). One job per
(N, area, motion) group of 8 sites (one JIT shape family). The canary is the largest group (N64 area 95 fast, ladder on)
plus one canopy MVE-D cell, so every artifact-naming block (r0_*, r0_mved_*) is covered (D0125); the dev file holds
the remaining jobs (same campaign and code sha).
Held-out (frozen before running): the 7 G3 sites x area 75 x 3 motions x N 4/16/64 = 63 conditions, CFG 'auto'
(X4's own tuning on the held-out cell), ladder on, data repo optsearch_wp_ho (manifest c50b7c92...).
Every job: lineage os-r0-sweep, per-job JAX/numba caches under mktemp (no shared dirs), metrics-only expect.
"""
import argparse, csv, json, os
from . import jobs as J
from . import snapshot as SN

RAW = SN.RAW
X4 = os.path.join(SN.REPO, "Docs/Research/optsearch/experiments/X4-regime-001/results.csv")
WP_HASH = "6928e114953d6aac94db5cdd29b61acd69efec5933ec488aaf688fb9d03a11f0"
HO_NAME, HO_REPO = "optsearch_wp_ho", os.path.join(RAW, "campaign", "wpdata_heldout")
HO_HASH = "c50b7c923f4f725309d191b0b50fd554f4922c1ee813be8e29bdc091d16b1779"
HO_KEYS = "5101/5102"                               # prereg_heldout (review 2026-12-05): fresh roots, dev used 4101/4102
HO_SITES = ("E1d_whitemtns", "E2c_rainier", "E2d_trinity", "E3b_sierra", "E5c_hellscanyon", "E5d_redriver", "E6c_organ")
MOTIONS = ("static", "hashimoto", "fast")
PURPOSE = "optsearch R0-sweep-002 (C2): IAMSAR pattern vs tuned rules + rule ladder, paired on X4 eval keys"
LINEAGE = "os-r0-sweep"
OWNER = "optsearch-w2"
STOP = "R0-sweep-002 (C2, HANDOFF_6H section 4): run once; C2 cap $5.5; no re-rolls; on a trip cancel + new campaign"
# box ms per episode (R0-sweep-001 sizing from X4 probes; rule, sweep and ladder runners assumed equal)
MS = {(4, 50): 2.0, (16, 50): 3.0, (64, 50): 20.0, (4, 75): 2.5, (16, 75): 4.0, (64, 75): 40.73, (4, 95): 3.0,
      (16, 95): 5.29, (64, 95): 103.53}
BUDGET = {4: (64, 384), 16: (64, 384), 64: (32, 192)}
VRAM = {4: 3, 16: 3, 64: 4}                         # measured peaks: X4 probe 1.02 GB at N64 a95 (rule runner); W2 local sweep run
CANARY_MVED = "E2b_75f_canopy_N16"
MVED_ALL = ("E2b_75h_canopy_N16", "E2b_75f_canopy_N16", "E5b_75h_canopy_N16", "E5b_75f_canopy_N16", "E5b_75h_clearing_N16")


def cell_eps(N, n_cfg, ladder=True):
    n_t, n_e = BUDGET[N]
    return 12 * n_t + n_e + n_cfg * n_e + ((26 * n_t + 8 * n_e) if ladder else 0)


def compile_s(N, area):
    # per cell: Rp differs by site, so each cell recompiles its batch shapes (~8 distinct with the ladder)
    return {4: 40, 16: 60, 64: {50: 150, 75: 240, 95: 360}[area]}[N]


def dev_cells():
    rows = [r for r in csv.DictReader(open(X4)) if r["rf"] == "on" and r["N"] in ("4", "16", "64")]
    assert len(rows) == 216, len(rows)
    g = {}
    for r in rows:
        cf = list(dict.fromkeys([r["best_rule.cfg"], r["rtr.cfg"], r["oracle.cfg"]]))
        spec = ":".join([r["site"], r["area"], r["motion"], r["N"], "on"] + [x for c in cf for x in c.split(":")])
        g.setdefault((int(r["N"]), int(r["area"]), r["motion"]), []).append((spec, len(cf)))
    return g


def per_job_caches(run):
    old = "JAX_COMPILATION_CACHE_DIR=/workspace/jaxcache "
    assert old in run
    run = run.replace(old, 'JAX_COMPILATION_CACHE_DIR="$C/jax" NUMBA_CACHE_DIR="$C/numba" ')
    return run.replace("; export ", '; C="$(mktemp -d /tmp/os-r0.XXXXXX)"; export ', 1)


def job(jid, camp, cmd, code, data, est, vram, canary=False, ho=False):
    j = J.make_job(jid, camp, cmd, code, data, est_s=est, vram_gb=vram, canary=canary, purpose=PURPOSE,
                   lineage=LINEAGE, wp_hash=HO_HASH if ho else WP_HASH)
    run = per_job_caches(j["spec"]["run"])
    if ho:
        j["repos"][1] = {"name": HO_NAME, "url": HO_REPO, "ref": data}
        run = run.replace(f'/src/{SN.DATA_NAME}"', f'/src/{HO_NAME}"')
    j["spec"]["run"] = run
    j["timeout_s"] = int(3 * est + 1800)
    j["expect"] = {"owner": OWNER, "metrics": ["r0_cells"], "stop": STOP}
    return j


TARGET_S = 4500                                     # <= 75 min per job (README: at most ~90 min)


def chunks(key, cells, extra_per_cell=0):
    """Split a group's cells into jobs of about TARGET_S."""
    N, area, _ = key
    per = max(cell_eps(N, k) * MS[(N, area)] / 1000 * 1.3 + compile_s(N, area) + extra_per_cell for _, k in cells)
    k = max(1, int((TARGET_S - 120) // per))
    n = -(-len(cells) // k)
    k = -(-len(cells) // n)                             # balance
    return [cells[i:i + k] for i in range(0, len(cells), k)]


def group_job(key, cells, code, data, camp, tag, ho=False, canary=False, extra_cmd="", part=0):
    N, area, motion = key
    eps = sum(cell_eps(N, k) for _, k in cells)
    est = int(eps * MS[(N, area)] / 1000 * 1.3 + len(cells) * compile_s(N, area) + 120)
    cmd = (f"optsearch.campaign.sweep_r0 run $CRANE_RUN_DIR/artifacts --ladder"
           + (f" --wp heldout --keys {HO_KEYS} --r0-m 2,3" if ho else "") + f" --cells {','.join(s for s, _ in cells)}" + extra_cmd)
    return job(f"os.r0s002.{tag}.{code[:7]}.N{N}a{area}{motion[0]}.{part}", camp, cmd, code, data, est, VRAM[N], canary,
               ho), eps


def mved_cmd(cells):
    return f"python3 -m optsearch.campaign.run optsearch.campaign.sweep_r0 mved $CRANE_RUN_DIR/artifacts --cells {cells}"


def build(a):
    code = a.code or J.snap_code("R0-sweep-002: sweep heartbeat + ladder + --wp heldout")
    data = a.data or (SN.git("rev-parse", "HEAD", cwd=HO_REPO) if a.cmd == "heldout" else SN.data_head())
    out = []
    if a.cmd in ("canary", "dev"):
        g = dev_cells()
        ck = (64, 95, "fast")
        if a.cmd == "canary":
            j, eps = group_job(ck, chunks(ck, g[ck])[0], code, data, a.campaign, "dev", canary=True,
                               extra_cmd=" && " + mved_cmd(CANARY_MVED))
            j["est_seconds"] += 120
            j["timeout_s"] = int(3 * j["est_seconds"] + 1800)
            out.append((j, eps + 12 * 64 + 384))
        else:
            for k in sorted(g, key=lambda k: (-k[0], -k[1], k[2])):
                for p, cs in enumerate(chunks(k, g[k])):
                    if (k, p) == (ck, 0):
                        continue                        # the canary's cells
                    out.append(group_job(k, cs, code, data, a.campaign, "dev", part=p))
            rest = ",".join(c for c in MVED_ALL if c != CANARY_MVED)
            mj = job(f"os.r0s002.mved.{code[:7]}", a.campaign,
                     f"optsearch.campaign.sweep_r0 mved $CRANE_RUN_DIR/artifacts --cells {rest}", code, data,
                     est=4 * 300 + 120, vram=4)
            mj["expect"]["metrics"] = ["r0m_cells"]
            out.append((mj, 4 * (12 * 64 + 384)))
    elif a.cmd == "dev_r0m2":
        g = dev_cells()
        for k in sorted(g, key=lambda k: (-k[0], -k[1], k[2])):
            N, area, motion = k
            n_t, n_e = BUDGET[N]
            cells = [(":".join(sp.split(":")[:5]), 0) for sp, _ in g[k]]
            per = (12 * n_t + n_e) * MS[(N, area)] / 1000 * 1.3 + compile_s(N, area) / 3
            est = int(len(cells) * per + 120)
            cmd = (f"optsearch.campaign.sweep_r0 run $CRANE_RUN_DIR/artifacts --r0-m 2 --exp R0-sweep-002-m2 "
                   f"--cells {','.join(c for c, _ in cells)}")
            out.append((job(f"os.r0s002m2.{code[:7]}.N{N}a{area}{motion[0]}", a.campaign, cmd, code, data, est, VRAM[N]),
                        len(cells) * (12 * n_t + n_e)))
    else:
        for N in (64, 16, 4):
            for m in MOTIONS:
                n_t, n_e = BUDGET[N]
                add1 = 40 * n_t + 8 * n_e + 12 * n_t   # 'auto' = X4's tuning (40 x n_t + ~11 x n_e); R0 m in {2,3}: +12 x n_t
                cells = [(f"{s}:75:{m}:{N}:on:auto", 3) for s in HO_SITES]
                for p, cs in enumerate(chunks((N, 75, m), cells, add1 * MS[(N, 75)] / 1000 * 1.3)):
                    j, eps = group_job((N, 75, m), cs, code, data, a.campaign, "ho", ho=True, part=p)
                    add = len(cs) * add1
                    j["est_seconds"] += int(add * MS[(N, 75)] / 1000 * 1.3)
                    j["timeout_s"] = int(3 * j["est_seconds"] + 1800)
                    out.append((j, eps + add))
    js = [j for j, _ in out]
    gh = sum(j["est_seconds"] for j in js) / 3600
    n_cells = sum(len(j["spec"]["run"].split("--cells ")[1].split(" ")[0].split(",")) for j in js)
    summ = {"cmd": a.cmd, "campaign": a.campaign, "code": code, "data": data, "jobs": len(js), "cells_first_block": n_cells,
            "episodes": sum(e for _, e in out), "est_gpu_h": round(gh, 2), "usd_at_0.25_per_gpu_h": round(gh * 0.25, 2),
            "max_job_min": round(max(j["est_seconds"] for j in js) / 60, 1)}
    path = a.out or os.path.join(RAW, a.campaign, f"jobs_{a.cmd}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump({"jobs": js}, open(path, "w"), indent=1)
    json.dump(summ, open(path[:-5] + ".summary.json", "w"), indent=1)
    print(json.dumps(summ))
    if a.submit:
        if a.cmd != "canary":
            raise SystemExit("this push submits only the canary; the waves wait for its valid result and the cap")
        print(J.submit(js, path)[-2000:])
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["canary", "dev", "heldout", "dev_r0m2"])
    ap.add_argument("--campaign")
    ap.add_argument("--code")
    ap.add_argument("--data")
    ap.add_argument("--out")
    ap.add_argument("--submit", action="store_true")
    a = ap.parse_args()
    a.campaign = a.campaign or {"heldout": "os-r0-sweep-ho-001", "dev_r0m2": "os-r0-m2-001"}.get(a.cmd, "os-r0-sweep-002")
    build(a)
