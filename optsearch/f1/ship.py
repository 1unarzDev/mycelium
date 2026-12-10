"""Ship F1 products to rented boxes as their own repo 'optsearch_f1p' (pattern of campaign/g3_submit.py's held-out
repo). Jobs get a third repos[] entry and OPTSEARCH_F1P_DIR=$PWD/src/optsearch_f1p. Held-out sites use G3's repo
'optsearch_wp_ho' (worldpacks_heldout + f0_bases_heldout) as their WorldPack data.

  python -m optsearch.f1.ship data [--area 75]      -> builds/pushes the products repo, prints sha + manifest hash
"""
import hashlib, json, os, shutil, sys
from optsearch.campaign import snapshot as SN, jobs as J

F1P_NAME = "optsearch_f1p"
F1P_REPO = os.path.join(SN.RAW, "campaign", "f1pdata")
SRC = os.path.join(SN.RAW, "f1_products")
DEV = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia",
       "E6a_superstition", "E6b_joshuatree"]
HELDOUT = ["E1d_whitemtns", "E2c_rainier", "E2d_trinity", "E3b_sierra", "E5c_hellscanyon", "E5d_redriver", "E6c_organ"]


def manifest(area=75):
    m = {}
    for s in DEV + HELDOUT:
        for suf in ("", "_itm", "_det_dense2"):           # dense2: D0099 detection arm tables (freeze_compute --kappa)
            f = os.path.join(SRC, f"{s}_a{area}{suf}.npz")
            if suf == "_det_dense2" and not os.path.exists(f):
                continue
            m[os.path.basename(f)] = hashlib.sha256(open(f, "rb").read()).hexdigest()
    return m


def data(area=75, push=True):
    os.makedirs(F1P_REPO, exist_ok=True)
    man = manifest(area)
    for f in man:
        s_, d_ = os.path.join(SRC, f), os.path.join(F1P_REPO, f)
        if os.path.exists(d_):
            os.unlink(d_)
        try:
            os.link(s_, d_)
        except OSError:
            shutil.copy2(s_, d_)
    json.dump(man, open(os.path.join(F1P_REPO, "manifest.json"), "w"), indent=1, sort_keys=True)
    if not os.path.isdir(os.path.join(F1P_REPO, ".git")):
        SN.git("init", "-q", cwd=F1P_REPO)
    SN.git("add", "-A", cwd=F1P_REPO)
    mh = hashlib.sha256(open(os.path.join(F1P_REPO, "manifest.json"), "rb").read()).hexdigest()
    if SN.git("status", "--porcelain", cwd=F1P_REPO):
        SN.git("commit", "-qm", f"optsearch F1 products a{area} (manifest {mh[:12]})", cwd=F1P_REPO, env=SN.ENV_ID)
    sha = SN.git("rev-parse", "HEAD", cwd=F1P_REPO)
    if push:
        SN.bundle_push(F1P_NAME, F1P_REPO, sha)
    return sha, mh


def make_job(jid, camp, module_cmd, code, wp_sha, f1p_sha, heldout=False, est_s=1800, vram_gb=6, canary=False,
             purpose="optsearch F1 claims (exploratory)"):
    from optsearch.campaign import g3_submit as GS
    env = {"OPTSEARCH_F1P_DIR": "$PWD/src/" + F1P_NAME}
    if heldout:
        line = J.run_line(module_cmd, GS.HO_HASH, env=env).replace(f'/src/{SN.DATA_NAME}"', f'/src/{GS.HO_NAME}"')
    else:
        line = J.run_line(module_cmd, "6928e114953d6aac94db5cdd29b61acd69efec5933ec488aaf688fb9d03a11f0", env=env)
    # the run line cd's into the code repo before its exports, so $PWD there is NOT the job root: derive the products
    # path from $D (absolute, set before the cd). os-f1-claims-1 canary died on the $PWD form (2026-12-02).
    line = line.replace("OPTSEARCH_F1P_DIR='$PWD/src/optsearch_f1p'", 'OPTSEARCH_F1P_DIR="${D%/*}/optsearch_f1p"')
    assert 'OPTSEARCH_F1P_DIR="${D%/*}/optsearch_f1p"' in line, "F1P env not rewritten"
    j = J.make_job(jid, camp, module_cmd, code, wp_sha, est_s=est_s, vram_gb=vram_gb, canary=canary, lineage="os-f1",
                   purpose=purpose)
    j["spec"]["run"] = line
    if heldout:
        j["repos"][1] = {"name": GS.HO_NAME, "url": GS.HO_REPO, "ref": wp_sha}
    j["repos"].append({"name": F1P_NAME, "url": F1P_REPO, "ref": f1p_sha})
    return j


if __name__ == "__main__":
    if sys.argv[1] == "data":
        a = int(sys.argv[sys.argv.index("--area") + 1]) if "--area" in sys.argv else 75
        print(*data(a))
