"""MVE-D canary (one Vast job): throughput/peak-memory probe on the four cell shapes + a scaled base job and a short
learner job on E5b_75h_N16, both evaluated on a NON-frozen block (PRNGKey(99), 64 episodes) so no eval-block data is
touched. Writes $CRANE_RUN_DIR/artifacts/canary.metrics.json (+ per-step JSONs).
usage: python -m optsearch.learn.mve_d_canary OUT"""
import argparse, json, os, sys, time, traceback
from . import mve_d as D


def ns(cmd="learn", **kw):
    """All CLI defaults of optsearch.learn.mve_d (so new options can never be missing), canary overrides on top."""
    base = dict(seed=99, eval_key=99, n_eval=64)
    base.update(kw)
    out = base.pop("out", ".")
    return D.default_args(cmd, out, **base)


def main():
    D.STALL_S = 600.0          # canary: fail fast with stacks if anything stalls
    out = sys.argv[1]
    cells = sys.argv[2].split(",") if len(sys.argv) > 2 else ["E5b_75h_N16", "E5b_75h_N64", "E5b_95f_N16", "E5b_95f_N64"]
    os.makedirs(out, exist_ok=True)
    m, ok = {}, True
    for cell in cells:
        t0 = time.time()
        try:
            D.cmd_bench(ns("bench", out=out, cell=cell))
            b = json.load(open(os.path.join(out, f"bench_{cell}.json")))
            m[f"{cell}_ppo_sps"] = round(b["ppo_env_steps_per_s"], 1)
            m[f"{cell}_rule_sps"] = round(b["rule_env_steps_per_s"], 1)
            m[f"{cell}_compile_s"] = round(b["compile_s"], 1)
        except Exception as e:
            traceback.print_exc()
            m[f"{cell}_bench_error"] = repr(e)[:200]
        m[f"{cell}_bench_s"] = round(time.time() - t0, 1)
        try:
            import jax
            st = jax.devices()[0].memory_stats() or {}
            m[f"{cell}_peak_gb"] = round(st.get("peak_bytes_in_use", 0) / 1e9, 2)
        except Exception:
            pass
    for name, fn, a in (("base", D.cmd_base, ns("base", out=out, cell=cells[0], sh_scale=0.125)),
                        ("learn", D.cmd_learn, ns("learn", out=out, cell=cells[0], bc_steps=250_000, steps=1_000_000))):
        t0 = time.time()
        try:
            fn(a)
            m[f"{name}_ok"] = 1
        except Exception as e:
            traceback.print_exc()
            m[f"{name}_ok"] = 0
            m[f"{name}_error"] = repr(e)[:200]
            ok = False
        m[f"{name}_s"] = round(time.time() - t0, 1)
    # chain path: a segment that stops after 3 updates and exports, then a resume from the export (other ckpt dir)
    t0 = time.time()
    try:
        c = cells[0]
        os.environ["CRANE_CHECKPOINT_DIR"] = os.path.join(out, "ck_seg1")
        D.cmd_learn(ns("learn", out=out, cell=c, seed=98, bc_steps=50_000, steps=300_000, max_updates_job=3))
        os.environ["CRANE_CHECKPOINT_DIR"] = os.path.join(out, "ck_seg2")
        D.cmd_learn(ns("learn", out=out, cell=c, seed=98, bc_steps=50_000, steps=300_000,
                       resume_from=os.path.join(out, c, "chain")))
        cm = json.load(open(os.path.join(out, c, "chain_dec_s98.metrics.json")))
        m["chain_ok"] = int(cm["chain_done"] == 1 and cm["segment"] == 2)
    except Exception as e:
        traceback.print_exc()
        m["chain_ok"], m["chain_error"] = 0, repr(e)[:200]
    m["chain_s"] = round(time.time() - t0, 1)
    ok = ok and bool(m["chain_ok"])
    json.dump(m, open(os.path.join(out, "canary.metrics.json"), "w"), indent=1)
    print(json.dumps(m), flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
