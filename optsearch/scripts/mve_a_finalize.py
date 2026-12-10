"""Write MVE-A provenance.json, diagnostics.json, verdict.json. usage: mve_a_finalize.py RAW OUTDIR JUNIT_XML PREC_DIR"""
import json, os, sys, subprocess, hashlib, datetime as dt
import xml.etree.ElementTree as ET
import numpy as np

raw, out, junit, prec = sys.argv[1:5]
repo = os.path.expanduser("~/worktrees/platform-drones")
sha = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
man = hashlib.sha256(open(os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/worldpacks/manifest.json"), "rb").read()).hexdigest()
code = {f: hashlib.sha256(open(os.path.join(repo, "Tools/ForestSearch/optsearch/f0", f), "rb").read()).hexdigest()[:16]
        for f in sorted(os.listdir(os.path.join(repo, "Tools/ForestSearch/optsearch/f0"))) if f.endswith(".py")}
recs = []
seen = set()
for l in open(os.path.join(raw, "cells.jsonl")):
    d = json.loads(l)
    k = (d["site"], d["area"], d["motion"], d["N"])
    if k not in seen:
        seen.add(k)
        recs.append(d)
finished = dt.datetime.now().astimezone().isoformat(timespec="seconds")
prov = dict(experiment="MVE-A", git_sha=sha, git_state="uncommitted (optsearch/f0, scripts, tests untracked)",
            sim_release="F0-0.1", f0_code_sha256_16=code, worldpack_manifest_sha256=man, worldpack_manifest_hash=man,
            seed_block={"tuning": "jax PRNGKey(1) split n_t", "eval": "jax PRNGKey(2) split n_e",
                        "controls": "same blocks on control worlds", "dev_smoke_seen_before_freeze": "PRNGKey(0)"},
            tier="F0", freeze_ref="Docs/Research/optsearch/experiments/freeze/MVE-A.md", cost_usd=0,
            hardware="local RTX 4070 Ti SUPER (shared with other workstreams), nice 15",
            started=open(os.path.join(raw, "started")).read().strip(), finished=finished,
            n_cells=len(recs), episodes=int(sum(r["episodes"] for r in recs)),
            post_hoc_runs={"precision_replicate": prec + " (75 % area, n_t=512/128, n_e=2048/512; post-hoc)",
                           "endurance_120min": "~/.cache/drones-runs/2026-12/optsearch/mve_a_endur120 (post-hoc)"},
            raw=raw)
json.dump(prov, open(os.path.join(out, "provenance.json"), "w"), indent=1)

# diagnostics
t = ET.parse(junit).getroot()
ts = t if t.tag == "testsuite" else t.find("testsuite")
tests = {c.get("name"): ("fail" if (c.find("failure") is not None or c.find("error") is not None) else "pass")
         for c in ts.iter("testcase")}
ctl = json.load(open(os.path.join(raw, "controls.json")))
thr = [r["ep_hours_per_min"] for r in recs if r["N"] == 16 and r["area"] == 75]
i11 = {}
for r in recs:
    for row in r["rows"]:
        for a, (c, n, p) in row["I11"].items():
            k = f"{a}@r{row['r_a']}"
            i11.setdefault(k, [0, 0, 0])
            i11[k][0] += c; i11[k][1] += n; i11[k][2] += p
i11s = {k: dict(correct=v[0], dispatches=v[1], frac_correct=round(v[0] / max(v[1], 1), 4),
                mean_pred=round(v[2] / max(v[1], 1), 4),
                flag=bool(v[1] >= 30 and v[0] / v[1] < 0.9 - 3 * np.sqrt(0.09 / v[1]) - 0.03)) for k, v in sorted(i11.items())}
fd = {}
for r in recs:
    for row in r["rows"]:
        for a, v in row["false_dispatch_per_ep"].items():
            fd.setdefault(a, []).append(v)
diag = dict(invariants=tests, invariants_all_pass=all(v == "pass" for v in tests.values()),
            controls={k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in ctl.items()},
            controls_pass=all(v["pass"] for v in ctl.values()),
            throughput={"episode_hours_per_min_N16_75pct_cell_median": float(np.median(thr)) if thr else None,
                        "note": "measured per cell incl. jit/selection overhead while 2-3 processes shared the GPU; target >= 1e4"},
            I11_dispatch_calibration=i11s, I11_flags=[k for k, v in i11s.items() if v["flag"]],
            false_dispatch_per_episode_mean={a: float(np.mean(v)) for a, v in fd.items()},
            link_sensitivity_plus30dB_obstructed={"E2a_75": "mean P(base link) 0.137 -> 0.125, frac pairs P>0.5 0.141 -> 0.140",
                                               "E6b_75": "0.232 -> 0.222, 0.353 -> 0.351",
                                               "conclusion": "ITM-level pessimism on obstructed paths barely moves up/down; not rerun"})
json.dump(diag, open(os.path.join(out, "diagnostics.json"), "w"), indent=1)
print(json.dumps({k: diag[k] for k in ("invariants_all_pass", "controls_pass", "throughput", "I11_flags")}, indent=1))

# unfinished frozen cells (D0025: nothing dropped; listed with cost)
from optsearch.f0.world import SITES
allc = [(s, a, m, n) for a in (75, 50, 95) for m in ("hashimoto", "static", "fast") for n in (16, 4, 64) for s in SITES]
donek = {(r["site"], r["area"], r["motion"], r["N"]) for r in recs}
secs = {}
for r in recs:
    secs.setdefault((r["area"], r["N"]), []).append(r["secs"])
fallback = {(95, 64): 750.0}
unf = []
for c in allc:
    if c not in donek:
        s = float(np.median(secs[(c[1], c[3])])) if (c[1], c[3]) in secs else fallback.get((c[1], c[3]), 300.0)
        unf.append(dict(site=c[0], area=c[1], motion=c[2], N=c[3], est_local_gpu_s_shared=round(s)))
tot_h = sum(u["est_local_gpu_s_shared"] for u in unf) / 3600
json.dump(dict(n_unfinished=len(unf), est_local_hours_shared_gpu=round(tot_h, 2),
               est_local_hours_dedicated_gpu=round(tot_h / 2, 2),
               est_vast=f"~{tot_h / 3:.1f} RTX-4090 box-hours (~${tot_h / 3 * 0.45:.2f} at $0.45/h), assuming ~1.5x a 4070 Ti S and no sharing",
               note="per-cell times measured on this run while 2-3 F0 processes shared one RTX 4070 Ti SUPER; workers that "
                    "resume automatically: python -m optsearch.scripts.mve_a run RAW [--areas 95 --Ns 64 --n64-95]",
               cells=unf), open(os.path.join(out, "unfinished_cells.json"), "w"), indent=1)
print("unfinished", len(unf), "est h (shared)", round(tot_h, 2))
