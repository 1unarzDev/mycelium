"""rc-job/1 specs for optsearch on rented GPU boxes (CLUSTER_RECIPE.md, verified pattern), submit / cancel / status.

Library use (W3, W5, ...):
    from optsearch.campaign import jobs as J
    code = J.snap_code("why")                       # refs/optsearch/snap-<n> + bundle (or reuse an identical tree)
    data = J.snap_data()                            # WorldPack repo sha (pushed once)
    js = [J.make_job(f"os.mycamp.{i:03d}", "os-mycamp-1", "optsearch.scripts.mve_a2 run $CRANE_RUN_DIR/artifacts --Ns 64",
                     code, data, est_s=1800, vram_gb=4, canary=(i == 0)) for i in range(n)]
    J.submit(js, "/path/jobs.json")                 # canary first: submit [js[0]], wait, then the rest (same campaign/sha)

CLI:
    python -m optsearch.campaign.jobs status CAMPAIGN
    python -m optsearch.campaign.jobs cancel CAMPAIGN        # cancels every queued/leased job of the campaign

Each job: one (module, cell-chunk). The module is run through optsearch.campaign.run (WorldPack repointing,
metrics.json). Outputs go to $CRANE_RUN_DIR/artifacts (uploaded as 'raw' artifacts; fetch with campaign.fetch).
"""
import json, os, shlex, subprocess, sys
from . import snapshot as SN

RESEARCH = SN.RESEARCH
PROJECT = "drones"
SUBMITTER = "optsearch-w11"
NEEDS_TAGS = ["cloud-ok", "jax", "rented"]


def snap_code(note=""):
    return SN.code_snapshot(note)[0]


def snap_data():
    return SN.data_snapshot()


def run_line(module_cmd, wp_hash=None, pip=(), env=None):
    """The spec.run shell line. module_cmd: 'optsearch.x.y ARGS' (shell words; $CRANE_RUN_DIR expands on the box)."""
    pip_l = (f"python3 -m pip install -q --no-cache-dir --break-system-packages {' '.join(map(shlex.quote, pip))} "
             f"|| python3 -m pip install -q --no-cache-dir {' '.join(map(shlex.quote, pip))}; ") if pip else ""
    return ('set -e; S="$PWD/src/' + SN.CODE_NAME + '"; D="$PWD/src/' + SN.DATA_NAME + '"; '
            'test -d "$S/Tools/ForestSearch/optsearch" || { echo "repo missing at $S" >&2; ls -la "$PWD" "$PWD/src" >&2; exit 3; }; '
            'test -f "$D/worldpacks/manifest.json" || { echo "worldpacks missing at $D" >&2; ls -la "$PWD/src" >&2; exit 3; }; '
            'cd "$S/Tools/ForestSearch"; '
            'export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=/workspace/jaxcache '
            'XLA_FLAGS="--xla_cpu_multi_thread_eigen=false --xla_gpu_force_compilation_parallelism=1" '
            'OMP_NUM_THREADS=${CRANE_CPUS:-2} MKL_NUM_THREADS=${CRANE_CPUS:-2} PYTHONPATH="$S/Tools/ForestSearch" '
            'OPTSEARCH_WP_DIR="$D/worldpacks" OPTSEARCH_BASES_DIR="$D/f0_bases"'
            + (f' OPTSEARCH_WP_HASH={wp_hash}' if wp_hash else '')
            + ''.join(f' {k}={shlex.quote(str(v))}' for k, v in (env or {}).items()) + '; '
            'mkdir -p $CRANE_RUN_DIR/artifacts; ' + pip_l +
            'python3 -m optsearch.campaign.run ' + module_cmd)


def make_job(job_id, campaign, module_cmd, code_sha, data_sha, est_s=1800, vram_gb=4, canary=False, priority=None,
             pip=(), purpose="optsearch F0 campaign", lineage=None, wp_hash=None, max_attempts=3, env=None):
    return {"schema": "rc-job/1", "job_id": job_id, "kind": "gpu_command", "purpose": purpose,
            "est_seconds": int(est_s), "submitter": SUBMITTER, "campaign": campaign,
            "priority": priority if priority is not None else (0 if canary else 2), "seeds": [0],
            "repos": [{"name": SN.CODE_NAME, "url": SN.REPO, "ref": code_sha},
                      {"name": SN.DATA_NAME, "url": SN.DATA_REPO, "ref": data_sha}],
            "max_attempts": max_attempts,
            "needs": {"os": ["linux"], "gpu": True, "vram_gb": vram_gb, "tags": NEEDS_TAGS},
            "spec": {"run": run_line(module_cmd, wp_hash, pip, env), "lineage": lineage or campaign,
                     **({"canary": True} if canary else {})}}


def submit(jobs, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump({"jobs": jobs}, open(path, "w"), indent=1)
    r = subprocess.run([RESEARCH, "submit", "-p", PROJECT, path], capture_output=True, text=True)
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode or any(w in out.lower() for w in ("refused", "rejected", "invalid")):
        raise SystemExit(f"submit refused (exit {r.returncode}):\n{out[-2000:]}")
    return out


def status(campaign):
    r = subprocess.run([RESEARCH, "status", "-p", PROJECT, "--campaign", campaign], capture_output=True, text=True)
    return r.stdout


def job_ids(campaign, states=("queued", "leased")):
    return [l.split()[1] for l in status(campaign).splitlines() if l.split() and l.split()[0] in states]


def cancel(campaign):
    ids = job_ids(campaign)
    if not ids:
        return "nothing queued or leased"
    r = subprocess.run([RESEARCH, "cancel", "-p", PROJECT, *ids], capture_output=True, text=True)
    return r.stdout + r.stderr


if __name__ == "__main__":
    cmd, camp = sys.argv[1], sys.argv[2]
    print(status(camp) if cmd == "status" else cancel(camp))
