"""MVE-A2 provenance.json, diagnostics.json, unfinished_cells.json. usage: mve_a2_finalize.py RAW OUT"""
import json, os, sys, glob, subprocess, hashlib, datetime as dt
import xml.etree.ElementTree as ET
import numpy as np

raw, out = sys.argv[1:3]
repo = os.path.expanduser("~/worktrees/platform-drones")
sha = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
man = hashlib.sha256(open(os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/worldpacks/manifest.json"), "rb").read()).hexdigest()
f0dir = os.path.join(repo, "Tools/ForestSearch/optsearch/f0")
code = {f: hashlib.sha256(open(os.path.join(f0dir, f), "rb").read()).hexdigest()[:16] for f in sorted(os.listdir(f0dir)) if f.endswith(".py")}
recs, seen = [], set()
for l in open(os.path.join(raw, "cells.jsonl")):
    d = json.loads(l)
    k = (d["site"], d["area"], d["motion"], d["N"], d["base"], d["rf"], d["layer"])
    if k not in seen:
        seen.add(k)
        recs.append(d)
prov = dict(experiment="MVE-A2", git_sha=sha, git_state="uncommitted (optsearch/f0, planners, scripts, tests untracked)",
            sim_release="F0-0.2", f0_code_sha256_16=code, worldpack_manifest_hash=man, worldpack_manifest_sha256=man,
            seed_block={"tuning": "PRNGKey(11) split n_t", "eval": "PRNGKey(12) split n_e", "controls": "PRNGKey(13)/(14)"},
            tier="F0", freeze_ref="Docs/Research/optsearch/experiments/freeze/MVE-A2.md", cost_usd=0,
            hardware="local RTX 4070 Ti SUPER shared with other workstreams; nice 15",
            started=open(os.path.join(raw, "started")).read().strip(),
            finished=dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            n_cells=len(recs), episodes=int(sum(r["episodes"] for r in recs)), raw=raw)
json.dump(prov, open(os.path.join(out, "provenance.json"), "w"), indent=1)

inv = {}
for f in sorted(glob.glob(os.path.join(out, "f002_*.xml"))):
    t = ET.parse(f).getroot()
    ts = t if t.tag == "testsuite" else t.find("testsuite")
    inv[os.path.basename(f)] = {c.get("name"): ("fail" if (c.find("failure") is not None or c.find("error") is not None) else "pass")
                                for c in ts.iter("testcase")}
ctl = {os.path.basename(f): json.load(open(f)) for f in glob.glob(os.path.join(raw, "controls_rf*.json"))}
i11 = {}
for r in recs:
    for row in r["rows"]:
        for a, (c, n) in row["I11"].items():
            k = f"{r['rf']}:{a}@r{row['r_a']}"
            i11.setdefault(k, [0, 0]); i11[k][0] += c; i11[k][1] += n
flags = [k for k, (c, n) in i11.items() if n >= 30 and c / n < 0.9 - 3 * np.sqrt(0.09 / n) - 0.03]
diag = dict(invariants=inv, invariants_all_pass=all(v == "pass" for d in inv.values() for v in d.values()),
            invariant_configs={"f002_default.xml": "flags off, clearing base (F0-0.1 behaviour)",
                               "f002_canopy.xml": "rf on + canopy base", "f002_remote.xml": "rf on + remote base",
                               "f002_forward.xml": "rf on + forward base"},
            controls=ctl, controls_pass=all(v["pass"] for c in ctl.values() for v in c.values()),
            default_reproduces_F0_0_1="bitwise: E6b 75 % hashimoto N=4 MVE-A cell rerun on F0-0.2 code gives identical tuning and J",
            I11={k: dict(correct=c, dispatches=n, frac=round(c / max(n, 1), 4)) for k, (c, n) in sorted(i11.items())},
            I11_flags=flags,
            cell_seconds_median={f"{a}_{n}": float(np.median([r["secs"] for r in recs if r["area"] == a and r["N"] == n]))
                                 for a in (75, 95) for n in (16, 64, 128) if any(r["area"] == a and r["N"] == n for r in recs)})
json.dump(diag, open(os.path.join(out, "diagnostics.json"), "w"), indent=1)

from optsearch.f0.world import SITES
allc = [(s, a, m, n, b, rf, L) for a in (75, 95) for n in (16, 64, 128) for m in ("hashimoto", "fast")
        for b in ("clearing", "canopy", "forward") for rf in ("on", "off") for L in ("greedy", "rh") for s in SITES]
done = {(r["site"], r["area"], r["motion"], r["N"], r["base"], r["rf"], r["layer"]) for r in recs}
sec = diag["cell_seconds_median"]
scale = {(75, 16): 50, (75, 64): 240, (75, 128): 660, (95, 16): 180, (95, 64): 1000, (95, 128): 4000}   # s, shared GPU
unf = []
for c in allc:
    if c not in done:
        s = sec.get(f"{c[1]}_{c[3]}", scale[(c[1], c[3])]) * (2.0 if c[6] == "rh" else 1.0)
        unf.append(dict(zip(("site", "area", "motion", "N", "base", "rf", "layer"), c), est_s_shared_gpu=round(s)))
tot = sum(u["est_s_shared_gpu"] for u in unf) / 3600
json.dump(dict(n_unfinished=len(unf), est_hours_shared_local_gpu=round(tot, 1), est_hours_dedicated_4090=round(tot / 3, 1),
               est_usd_vast_4090_at_0p45=round(tot / 3 * 0.45, 2),
               note="N=128 x 95 % needs ~85 MB of evidence state per episode (chunks of ~5); rh layer ~2x greedy cost. "
                    "Vast use needs a committed bundle + the WorldPack cache (135 MB) on the worker.",
               cells=unf), open(os.path.join(out, "unfinished_cells.json"), "w"), indent=0)
print(json.dumps(dict(cells=len(recs), unfinished=len(unf), est_h=round(tot, 1), inv=diag["invariants_all_pass"],
                      ctl=diag["controls_pass"], I11_flags=flags)))
