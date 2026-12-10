"""Code and data snapshots for rented-GPU jobs, without touching the owner's branch, index or working tree.

  python -m optsearch.campaign.snapshot code [--note TEXT]   -> builds refs/optsearch/snap-<n>, bundles it, prints sha
  python -m optsearch.campaign.snapshot data                 -> builds/pushes the WorldPack data repo, prints sha
  python -m optsearch.campaign.snapshot show                 -> lists snapshots (snap refs + data repo head)

code: a parentless commit built with a temporary index (GIT_INDEX_FILE) holding ONLY Tools/ForestSearch/optsearch
(no __pycache__). It is parentless on purpose: the owner's HEAD tree is ~485 MB and its history ~1.9 GB, which would
all go into the bundle; a root commit of the optsearch dirs is <1 MB. The commit lives under refs/optsearch/ (never a
branch, never pushed to a remote); `research bundle push` uploads it to the coordinator, where workers fetch it.

data: the 8 dev WorldPacks (~131 MB, already-compressed npz) plus manifest.json and the f0_bases cache, as a one-commit
repo in ~/.cache/drones-runs/2026-12/optsearch/campaign/wpdata (hard links, no copy). Pushed once as repo
'optsearch_wp'; jobs check it out at $PWD/src/optsearch_wp. Rebuilt (new sha) only if a pack changes.
"""
import argparse, hashlib, json, os, subprocess, sys, tempfile

REPO = os.path.expanduser("~/worktrees/platform-drones")
CODE_PATHS = ["Tools/ForestSearch/optsearch"]
CODE_NAME = "optsearch_code"
DATA_NAME = "optsearch_wp"
RAW = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch")
DATA_REPO = os.path.join(RAW, "campaign", "wpdata")
RESEARCH = os.path.expanduser("~/research-cluster/bin/research")
LOG = os.path.join(RAW, "campaign", "snapshots.jsonl")
ENV_ID = {"GIT_AUTHOR_NAME": "optsearch-campaign", "GIT_AUTHOR_EMAIL": "optsearch@local",
          "GIT_COMMITTER_NAME": "optsearch-campaign", "GIT_COMMITTER_EMAIL": "optsearch@local"}


def git(*a, cwd=REPO, env=None, check=True):
    r = subprocess.run(["git", *a], cwd=cwd, env={**os.environ, **(env or {})}, capture_output=True, text=True)
    if check and r.returncode:
        raise SystemExit(f"git {' '.join(a)} failed: {r.stderr.strip()[-500:]}")
    return r.stdout.strip()


def bundle_push(name, path, sha):
    r = subprocess.run([RESEARCH, "bundle", "push", "-p", "drones", name, path, sha], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"bundle push failed: {(r.stderr or r.stdout)[-600:]}")
    return (r.stdout + r.stderr).strip()


def _log(rec):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


def code_snapshot(note="", push=True):
    with tempfile.TemporaryDirectory(prefix="os-snap-") as td:
        env = {"GIT_INDEX_FILE": os.path.join(td, "index"), **ENV_ID}
        git("read-tree", "--empty", env=env)
        git("add", "-f", "--", *CODE_PATHS, ":(exclude)**/__pycache__/**", ":(exclude)**/*.pyc", env=env)
        tree = git("write-tree", env=env)
    head = git("rev-parse", "HEAD")
    msg = f"optsearch snapshot (tree {tree[:12]}; worktree HEAD {head[:12]}; untracked optsearch dirs) {note}".strip()
    sha = git("commit-tree", tree, "-m", msg, env=ENV_ID)
    refs = git("for-each-ref", "--format=%(refname) %(objectname)", "refs/optsearch/").splitlines()
    for line in refs:                                   # same tree already snapshotted: reuse its ref
        ref, s = line.split()
        if ref.startswith("refs/optsearch/snap-") and git("rev-parse", f"{s}^{{tree}}") == tree:
            sha = s
            break
    else:
        n = 1 + max([int(l.split()[0].rsplit("-", 1)[1]) for l in refs if l.startswith("refs/optsearch/snap-")] or [0])
        ref = f"refs/optsearch/snap-{n}"
        git("update-ref", ref, sha)
    out = bundle_push(CODE_NAME, REPO, sha) if push else ""
    _log({"kind": "code", "ref": ref, "sha": sha, "tree": tree, "worktree_head": head, "note": note, "push": out[-200:]})
    return sha, ref


def manifest_hash(wp_dir):
    return hashlib.sha256(open(os.path.join(wp_dir, "manifest.json"), "rb").read()).hexdigest()


def data_snapshot(push=True):
    src_wp, src_b = os.path.join(RAW, "worldpacks"), os.path.join(RAW, "f0_bases")
    os.makedirs(DATA_REPO, exist_ok=True)
    for sub, src in (("worldpacks", src_wp), ("f0_bases", src_b)):
        dst = os.path.join(DATA_REPO, sub)
        os.makedirs(dst, exist_ok=True)
        for f in sorted(os.listdir(src)):
            if not (f.endswith(".npz") or f == "manifest.json"):
                continue
            s, d = os.path.join(src, f), os.path.join(dst, f)
            if os.path.exists(d) and os.path.getsize(d) == os.path.getsize(s) and os.path.samefile(s, d):
                continue
            if os.path.exists(d):
                os.unlink(d)
            try:
                os.link(s, d)
            except OSError:
                import shutil
                shutil.copy2(s, d)
    if not os.path.isdir(os.path.join(DATA_REPO, ".git")):
        git("init", "-q", cwd=DATA_REPO)
    git("add", "-A", cwd=DATA_REPO)
    if git("status", "--porcelain", cwd=DATA_REPO):
        git("commit", "-qm", f"optsearch WorldPacks (manifest {manifest_hash(os.path.join(DATA_REPO, 'worldpacks'))[:12]})",
            cwd=DATA_REPO, env=ENV_ID)
    sha = git("rev-parse", "HEAD", cwd=DATA_REPO)
    out = bundle_push(DATA_NAME, DATA_REPO, sha) if push else ""
    _log({"kind": "data", "sha": sha, "wp_manifest_hash": manifest_hash(os.path.join(DATA_REPO, "worldpacks")),
          "push": out[-200:]})
    return sha


def data_head():
    return git("rev-parse", "HEAD", cwd=DATA_REPO)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["code", "data", "show"])
    ap.add_argument("--note", default="")
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "code":
        sha, ref = code_snapshot(a.note, not a.no_push)
        print(sha, ref)
    elif a.cmd == "data":
        print(data_snapshot(not a.no_push))
    else:
        print(git("for-each-ref", "--format=%(refname) %(objectname) %(creatordate:iso)", "refs/optsearch/"))
        if os.path.isdir(os.path.join(DATA_REPO, ".git")):
            print("data", data_head(), manifest_hash(os.path.join(DATA_REPO, "worldpacks")))


if __name__ == "__main__":
    main()
