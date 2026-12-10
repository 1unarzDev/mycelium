"""Submit G3 confirmatory jobs (G3.md section 7). Held-out data ship as their own repo 'optsearch_wp_ho' (worldpacks_heldout
+ f0_bases_heldout); the run line is jobs.run_line with D pointed at it and the held-out manifest hash enforced.

  python -m optsearch.campaign.g3_submit data                  build + push the held-out data repo, print sha
  python -m optsearch.campaign.g3_submit canary CAMP           canary job
  python -m optsearch.campaign.g3_submit hg31 CAMP [--sites ..] [--dry]
"""
import json, os, shlex, subprocess, sys
from optsearch.campaign import jobs as J, snapshot as SN

RAW = SN.RAW
HO_NAME = "optsearch_wp_ho"
HO_REPO = os.path.join(RAW, "campaign", "wpdata_heldout")
HO_HASH = "c50b7c923f4f725309d191b0b50fd554f4922c1ee813be8e29bdc091d16b1779"
SITES = ["E2d_trinity", "E5c_hellscanyon", "E2c_rainier", "E3b_sierra", "E1d_whitemtns", "E6c_organ", "E5d_redriver"]
STATE = os.path.join(RAW, "g3", "submit_state.json")
ENV = {"OPTSEARCH_EP_BYTES": "4.2", "OPTSEARCH_CHUNK_GB": "1.0"}


def data():
    import shutil
    for sub, src in (("worldpacks", os.path.join(RAW, "worldpacks_heldout")), ("f0_bases", os.path.join(RAW, "f0_bases_heldout"))):
        d = os.path.join(HO_REPO, sub)
        os.makedirs(d, exist_ok=True)
        for f in sorted(os.listdir(src)):
            if f.endswith(".npz") or f == "manifest.json":
                s_, d_ = os.path.join(src, f), os.path.join(d, f)
                if os.path.exists(d_):
                    os.unlink(d_)
                try:
                    os.link(s_, d_)
                except OSError:
                    shutil.copy2(s_, d_)
    if not os.path.isdir(os.path.join(HO_REPO, ".git")):
        SN.git("init", "-q", cwd=HO_REPO)
    SN.git("add", "-A", cwd=HO_REPO)
    if SN.git("status", "--porcelain", cwd=HO_REPO):
        SN.git("commit", "-qm", f"optsearch held-out WorldPacks (manifest {HO_HASH[:12]})", cwd=HO_REPO, env=SN.ENV_ID)
    sha = SN.git("rev-parse", "HEAD", cwd=HO_REPO)
    SN.bundle_push(HO_NAME, HO_REPO, sha)
    return sha


def run_line(module_cmd):
    return J.run_line(module_cmd, HO_HASH, env=ENV).replace(f'/src/{SN.DATA_NAME}"', f'/src/{HO_NAME}"')


def job(jid, camp, module_cmd, code, dsha, est_s, canary=False, purpose="optsearch G3 confirmatory"):
    j = J.make_job(jid, camp, module_cmd, code, dsha, est_s=est_s, vram_gb=4, canary=canary, lineage="os-g3", purpose=purpose)
    j["repos"][1] = {"name": HO_NAME, "url": HO_REPO, "ref": dsha}
    j["spec"]["run"] = run_line(module_cmd)
    return j


def hg31_jobs(camp, code, dsha, sites, skip=()):
    js = []
    for si, s in enumerate(sites):
        js.append(job(f"os.g3.{camp}.{s[:3]}.n4", camp, f"optsearch.campaign.g3 hg31 $CRANE_RUN_DIR/artifacts --site {s} --Ns 4",
                      code, dsha, 16 * 165 * 1.0, purpose="optsearch G3 H-G3-1 confirmatory cells N4"))
        js.append(job(f"os.g3.{camp}.{s[:3]}.n16", camp, f"optsearch.campaign.g3 hg31 $CRANE_RUN_DIR/artifacts --site {s} --Ns 16",
                      code, dsha, 16 * 75 * 1.0, purpose="optsearch G3 H-G3-1 confirmatory cells N16"))
        for m in ("hashimoto", "fast"):
            for g in ("on", "off"):
                if (s, m, g) in skip:
                    continue
                js.append(job(f"os.g3.{camp}.{s[:3]}.n64{m[0]}{g}", camp,
                              f"optsearch.campaign.g3 hg31 $CRANE_RUN_DIR/artifacts --site {s} --Ns 64 --motions {m} --gates {g}",
                              code, dsha, 3.5 * 400 * 1.3, purpose="optsearch G3 H-G3-1 confirmatory cells N64"))
    return js


def sec_jobs(kind, camp, code, dsha, sites, extra=None):
    """Secondaries (G3.md section 7 items 3-7), one job per site (or per cell list for H-G3-4)."""
    js = []
    if kind == "v1":
        for s in sites:
            js.append(job(f"os.g3.{camp}.{s[:3]}.v1", camp, f"optsearch.campaign.g3 v1 $CRANE_RUN_DIR/artifacts --site {s}",
                          code, dsha, 1200, purpose="optsearch G3 V1 positive control (fixed oracle, root 63)"))
    elif kind == "hg32":
        for s in sites:
            ok = " --v1-ok" if extra[s] else ""
            for m in ("hashimoto", "static"):
                js.append(job(f"os.g3.{camp}.{s[:3]}.hg32{m[0]}", camp,
                              f"optsearch.campaign.g3 hg32 $CRANE_RUN_DIR/artifacts --site {s} --motions {m}{ok}",
                              code, dsha, 2400, purpose="optsearch G3 H-G3-2 self-meshing contact cells"))
    elif kind == "hg33":
        for s in sites:
            cells = ",".join(f"{s}:{b}:{N}" for N in (16, 64) for b in ("clearing", "canopy"))
            js.append(job(f"os.g3.{camp}.{s[:3]}.hg33", camp, f"optsearch.campaign.g3 hg33 $CRANE_RUN_DIR/artifacts --cells {cells}",
                          code, dsha, 3000, purpose="optsearch G3 H-G3-3 certification gap vs B2 bound"))
    elif kind == "hg34":
        for i, c in enumerate(extra):
            js.append(job(f"os.g3.{camp}.hg34.{i:02d}", camp, f"optsearch.campaign.g3 hg34 $CRANE_RUN_DIR/artifacts --cells {':'.join(map(str, c))}",
                          code, dsha, 1800, purpose="optsearch G3 H-G3-4 delay-aware threshold Bk vs Da"))
    elif kind == "explore":
        for s in sites:
            js.append(job(f"os.g3.{camp}.{s[:3]}.expl", camp,
                          f"optsearch.campaign.g3 hg31 $CRANE_RUN_DIR/artifacts --site {s} --Ns 16 --bases canopy --gates on --explore",
                          code, dsha, 1500, purpose="optsearch G3 exploratory paired-branch + gate-alone arms"))
    return js


if __name__ == "__main__":
    cmd = sys.argv[1]
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    st = json.load(open(STATE)) if os.path.exists(STATE) else {}
    if cmd == "data":
        st["data_sha"] = data()
        print("held-out data sha", st["data_sha"])
    elif cmd == "canary":
        camp = sys.argv[2]
        st["code_sha"] = J.snap_code("G3 confirmatory (F0 snap-23 + G3 runners)")
        j = job(f"os.g3.{camp}.canary", camp, f"optsearch.campaign.g3_canary $CRANE_RUN_DIR/artifacts {SITES[0]}",
                st["code_sha"], st["data_sha"], 3600, canary=True, purpose="optsearch G3 canary: largest shapes N64 mast + N128 probe")
        print(J.submit([j], os.path.join(RAW, "g3", f"{camp}_canary.json")))
        st["campaign"] = camp
    elif cmd == "hg31":
        camp = sys.argv[2]
        sites = sys.argv[sys.argv.index("--sites") + 1].split(",") if "--sites" in sys.argv else SITES
        js = hg31_jobs(camp, st["code_sha"], st["data_sha"], sites, skip={(SITES[0], "hashimoto", "on")})
        print(len(js), "jobs", round(sum(j["est_seconds"] for j in js) / 3600, 1), "est job-h")
        if "--dry" not in sys.argv:
            print(J.submit(js, os.path.join(RAW, "g3", f"{camp}_hg31.json")))
    elif cmd in ("v1", "hg32", "hg33", "hg34", "explore"):
        camp = sys.argv[2]
        sites = sys.argv[sys.argv.index("--sites") + 1].split(",") if "--sites" in sys.argv else SITES
        extra = json.load(open(sys.argv[sys.argv.index("--extra") + 1])) if "--extra" in sys.argv else None
        if cmd == "hg34":
            extra = [tuple(c) for c in extra]
        js = sec_jobs(cmd, camp, st["code_sha"], st["data_sha"], sites, extra)
        print(len(js), "jobs", round(sum(j["est_seconds"] for j in js) / 3600, 1), "est job-h")
        if "--dry" not in sys.argv:
            print(J.submit(js, os.path.join(RAW, "g3", f"{camp}_{cmd}.json")))
    json.dump(st, open(STATE, "w"), indent=1)
