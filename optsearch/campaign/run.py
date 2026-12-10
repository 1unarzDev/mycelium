"""Job-side entry point: run any optsearch module on a rented box with the WorldPacks repointed.

  python -m optsearch.campaign.run MODULE [ARGS...]

f0/world.py hard-codes WP_DIR (~/.cache/drones-runs/2026-12/optsearch/worldpacks) and the staged-base cache dir. On a
box the data come from the optsearch_wp repo checked out next to the code. This wrapper:
  * points optsearch.f0.world.WP_DIR at $OPTSEARCH_WP_DIR and the f0_bases cache at $OPTSEARCH_BASES_DIR (when set);
  * checks the WorldPack manifest hash against $OPTSEARCH_WP_HASH (when set) so a job never runs on the wrong data;
  * runs MODULE as __main__ with ARGS (runpy, same process, so the repointing holds);
  * on success writes $CRANE_RUN_DIR/metrics.json (what the queue's guard counts as a valid outcome), merging any
    $CRANE_RUN_DIR/artifacts/*.metrics.json the module wrote.
Nothing here changes simulator behaviour.
"""
import glob, json, os, re, runpy, socket, subprocess, sys, time


def repoint():
    from optsearch.f0 import world as W
    wp = os.environ.get("OPTSEARCH_WP_DIR")
    if wp:
        W.WP_DIR = wp
    bases = os.environ.get("OPTSEARCH_BASES_DIR")
    if bases:
        d = list(W.staged_base_links.__defaults__)
        d[-1] = bases
        W.staged_base_links.__defaults__ = tuple(d)
    want = os.environ.get("OPTSEARCH_WP_HASH")
    got = W.manifest_hash()
    if want and got != want:
        raise SystemExit(f"WorldPack manifest hash {got} != expected {want}")
    return got


def patch_chunk():
    """OPTSEARCH_CHUNK_SCALE=k multiplies mve_a2.chunk_for by k; or OPTSEARCH_EP_BYTES (e.g. 4.2): size vmap chunks from the measured per-episode memory, ~4.2 B per N^2*Rp element
    (X4 canary: 0.35 GB/episode at N=256, Rp=1280), instead of mve_a2.chunk_for's 32 B, which leaves GPUs launch-bound.
    OPTSEARCH_CHUNK_GB (default 1.0) is the chunk's memory budget. Affects modules that import optsearch.scripts.mve_a2
    (e.g. campaign.x4_regime), not mve_a2 itself when run as __main__. Episodes keep their own keys: no science change."""
    eb = os.environ.get("OPTSEARCH_EP_BYTES")
    sc = os.environ.get("OPTSEARCH_CHUNK_SCALE")        # alias: k x mve_a2's chunk (k = 32 / 4.2 ~ 7.6 is equivalent)
    if not eb and not sc:
        return None
    from optsearch.scripts import mve_a2
    gb = float(os.environ.get("OPTSEARCH_CHUNK_GB", "1.0"))   # safe at vram_gb 6 (largest buffer ~9 B/elem)
    if eb:
        mve_a2.chunk_for = lambda N, Rp: int(max(4, min(4096, gb * 1e9 // (float(eb) * N * N * Rp))))
        return f"{eb} B/elem, {gb} GB"
    base = mve_a2.chunk_for
    mve_a2.chunk_for = lambda N, Rp: int(max(4, min(4096, base(N, Rp) * float(sc))))
    return f"scale {sc}"


def patch_progress():
    """Heartbeat for the guard's stall detector (R2 flags a job whose progress.done is unchanged for 20 min): print an
    RC-PROGRESS line with a growing "done" after every f0.rollout.run_batch, f0.sweep.run_sweep_batch,
    f0.ladder.run_sector_batch AND f1.rollout.run_batch chunk (F1 added
    2026-12-03: the claims runner's own heartbeat has no "done" field, so the guard saw F1 jobs as quiet). Applies to
    modules that import run_batch after this patch (normal imports, including function-level imports)."""
    from optsearch.f0 import rollout as RO
    cnt = [0]
    _patch_rollout(RO, cnt)
    # f0/sweep.run_sweep_batch (R0 IAMSAR pattern; 2026-12-05 incident: R0's 12-config tuning looked stalled) and the
    # ladder's sector-greedy runner: same chunked heartbeat. Callers look these up as module attributes at call time.
    from optsearch.f0 import sweep as SW
    _patch_rollout(SW, cnt, "run_sweep_batch")
    try:
        from optsearch.f0 import ladder as LD
        _patch_rollout(LD, cnt, "run_sector_batch")
    except ImportError:                                # older snapshots without the ladder module
        pass
    try:
        from optsearch.f1 import rollout as RO1
        _patch_rollout(RO1, cnt)
    except Exception:                                  # F1 deps missing on an F0-only box: F0 heartbeat still works
        pass


def _patch_rollout(RO, cnt, attr="run_batch"):
    orig = getattr(RO, attr)

    def run_batch(S, N, keys, flags, prms, H, chunk=None):
        B = keys.shape[0]
        ch = chunk or B
        outs = []
        for s0 in range(0, B, ch):
            sl = slice(s0, min(B, s0 + ch))
            import jax
            outs.append(orig(S, N, keys[sl], jax.tree.map(lambda x: x[sl], flags), jax.tree.map(lambda x: x[sl], prms),
                             H, chunk=ch))
            cnt[0] += 1
            print(f'RC-PROGRESS {{"done": {cnt[0]}, "total": {cnt[0] + 1}}}', flush=True)
        return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
    import numpy as np
    setattr(RO, attr, run_batch)


def gpu_name():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return None


ART_OK = re.compile(r"^[A-Za-z0-9._-][A-Za-z0-9._/-]{0,199}$")    # coordinator artifacts.ts ART_NAME (name = "artifacts/<rel>")


def sanitize_artifacts(adir):
    """Rename artifact files whose upload name the coordinator would refuse (os-f1-claims-2, incidents 256/257: '+' in
    'dose+10' / 'obs+11'). Bijective: '+' -> '_PLUS_', any other refused char c -> '_X<hex>_' ('_PLUS_' and '_X' never
    occur in optsearch names); names still over 200 chars are shortened with a sha1 tag. Writes
    artifacts/renamed.json {new_rel: original_rel}; campaign/fetch.py restores the original names on download."""
    import hashlib
    mapping = {}
    for path in sorted(glob.glob(os.path.join(adir, "**", "*"), recursive=True)):
        if not os.path.isfile(path):
            continue
        rel = os.path.relpath(path, adir).replace(os.sep, "/")
        if ART_OK.match("artifacts/" + rel):
            continue
        new = "".join(c if re.match(r"[A-Za-z0-9._/-]", c) else ("_PLUS_" if c == "+" else f"_X{ord(c):x}_") for c in rel)
        if not ART_OK.match("artifacts/" + new):
            root, ext = os.path.splitext(new)
            new = root[:150] + "_" + hashlib.sha1(rel.encode()).hexdigest()[:12] + ext
        os.makedirs(os.path.dirname(os.path.join(adir, new)) or adir, exist_ok=True)
        os.replace(path, os.path.join(adir, new))
        mapping[new] = rel
    if mapping:
        json.dump(mapping, open(os.path.join(adir, "renamed.json"), "w"), indent=1)
    return mapping


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    mod, args = sys.argv[1], sys.argv[2:]
    t0 = time.time()
    wp_hash = repoint()
    chunk = patch_chunk()
    patch_progress()
    from optsearch.f0 import SIM_RELEASE
    sys.argv = [mod] + args
    runpy.run_module(mod, run_name="__main__", alter_sys=True)
    rd = os.environ.get("CRANE_RUN_DIR")
    if rd:
        ren = sanitize_artifacts(os.path.join(rd, "artifacts")) if os.path.isdir(os.path.join(rd, "artifacts")) else {}
        m = {"ok": 1, "secs": round(time.time() - t0, 1), "module": mod, "args": " ".join(args),
             "sim_release": SIM_RELEASE, "wp_manifest_hash": wp_hash, "chunk_patch": chunk, "host": socket.gethostname(), "gpu": gpu_name()}
        try:
            import jax
            m["jax"] = jax.__version__
            m["device"] = str(jax.devices()[0])
        except Exception:
            pass
        arts = glob.glob(os.path.join(rd, "artifacts", "**", "*"), recursive=True)
        m["n_artifacts"] = sum(os.path.isfile(a) for a in arts)
        m["n_renamed"] = len(ren)
        for f in sorted(glob.glob(os.path.join(rd, "artifacts", "*.metrics.json"))):
            try:
                m.update({k: v for k, v in json.load(open(f)).items() if isinstance(v, (int, float, str))})
            except Exception:
                pass
        json.dump(m, open(os.path.join(rd, "metrics.json"), "w"), indent=1)
        print("metrics.json:", json.dumps(m))


if __name__ == "__main__":
    main()
