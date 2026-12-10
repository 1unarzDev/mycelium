"""G3 confirmatory assembly (local): fetch -> completeness per site -> inputs.json -> frozen g3_analyze.py analyze.

  python -m optsearch.campaign.g3_confirm status   CAMP...            per-site H-G3-1 completeness only (no values)
  python -m optsearch.campaign.g3_confirm assemble OUTDIR CAMP...     inputs.json (complete sites, run order)
  python -m optsearch.campaign.g3_confirm analyze  OUTDIR             frozen analysis -> g3_results.json
"""
import glob, json, os, subprocess, sys
import numpy as np

RAW = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch")
SITES = ["E2d_trinity", "E5c_hellscanyon", "E2c_rainier", "E3b_sierra", "E1d_whitemtns", "E6c_organ", "E5d_redriver"]
X5 = os.path.expanduser("~/worktrees/platform-drones/Docs/Research/optsearch/experiments/X5-regime-fit-001")
PRED = os.path.expanduser("~/worktrees/platform-drones/Docs/Research/optsearch/experiments/G3-prep/g3_predictions.json")
NEAR = ["E2c_rainier", "E5d_redriver"]
EXPECTED_CELLS = 4 * 3 * 2 * 2          # (canopy, canopy+mast, clearing, forward) x N x motion x gate


def records(camps, name):
    out = []
    for c in camps:
        for f in sorted(glob.glob(os.path.join(RAW, c, "*", "**", name), recursive=True)):
            if "/probe/" in f:
                continue
            for l in open(f):
                if l.strip():
                    out.append(json.loads(l))
    return out


def hg31_by_site(camps):
    recs = {}
    for r in records(camps, "hg31_rows.jsonl"):
        if r.get("explore"):
            continue                                 # exploratory arms are kept separate
        recs.setdefault(r["cell_id"], r)             # identical-key reruns: keep the first
    by = {}
    for cid, r in recs.items():
        by.setdefault(cid.split("|")[0], {})[cid] = r
    return by


def status(camps):
    by = hg31_by_site(camps)
    return {s: len(by.get(s, {})) for s in SITES}


def assemble(outdir, camps):
    by = hg31_by_site(camps)
    complete = []
    for s in SITES:                                   # run order; stop counting at the first incomplete site? no: complete sites only
        if len(by.get(s, {})) == EXPECTED_CELLS:
            complete.append(s)
    hg31 = [row for s in complete for r in by[s].values() for row in r["rows"]]
    v1 = {}
    for r in records(camps, "v1.jsonl"):
        v1.setdefault(r["site"], bool(r["V1"]))
    hg32 = []
    seen = set()
    for r in records(camps, "hg32_rows.jsonl"):
        k = (r["site"], r["motion"], r["N"])
        if k not in seen and r["site"] in complete:
            seen.add(k)
            hg32.append(dict(site=r["site"], motion=r["motion"], N=r["N"], c=r["c"]))
    hg33, hg34 = [], []
    for c in camps:
        for f in glob.glob(os.path.join(RAW, c, "*", "**", "hg33_cells.json"), recursive=True):
            hg33 += [r for r in json.load(open(f)) if r["site"] in complete]
        for f in glob.glob(os.path.join(RAW, c, "*", "**", "hg34_cells.json"), recursive=True):
            hg34 += [{k: r[k] for k in ("site", "role", "gap_bk", "dDa", "dDa_lo", "dDa_hi")} for r in json.load(open(f)) if r["site"] in complete]
    from optsearch.campaign import g3 as G3
    G3.setup(os.path.join(RAW, "worldpacks_heldout"), os.path.join(RAW, "f0_bases_heldout"), log_bins=False)
    rugged = G3.rugged(complete)
    inputs = dict(hg31=hg31, hg32=hg32, hg33=hg33, hg34=hg34, v1={s: v for s, v in v1.items() if s in complete},
                  near_sites=NEAR, rugged_sites=rugged)
    os.makedirs(outdir, exist_ok=True)
    json.dump(inputs, open(os.path.join(outdir, "inputs.json"), "w"), indent=1, default=float)
    meta = dict(complete_sites=complete, n_complete=len(complete), cells_per_site={s: len(by.get(s, {})) for s in SITES},
                hg31_rows=len(hg31), hg32_rows=len(hg32), hg33_cells=len(hg33), hg34_cells=len(hg34), v1=inputs["v1"],
                rugged_sites=rugged)
    json.dump(meta, open(os.path.join(outdir, "assembly.json"), "w"), indent=1)
    return meta


def analyze(outdir):
    r = subprocess.run([sys.executable, os.path.join(X5, "g3_analyze.py"), "analyze", os.path.join(outdir, "inputs.json"), PRED,
                        os.path.join(outdir, "g3_results.json")], capture_output=True, text=True, cwd=os.getcwd())
    open(os.path.join(outdir, "g3_analyze.log"), "w").write(r.stdout + r.stderr)
    return r.returncode


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "status":
        print(json.dumps(status(sys.argv[2:])))
    elif cmd == "assemble":
        print(json.dumps(assemble(sys.argv[2], sys.argv[3:]), default=float))
    elif cmd == "analyze":
        print("exit", analyze(sys.argv[2]))
