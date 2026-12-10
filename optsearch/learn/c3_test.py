"""C3 phase-1 test job (cluster; replaces the local runs after the 02:25Z no-local-compute order). One job:
  1. golden tests (tests/test_c3_routes.py functions, no pytest needed);
  2. F1 L-del go/no-go: ldel bench at N4 (ii, control) and N16 (ii);
  3. toy KL-PPO + paired baseline: control and ii, N4, 8 iters x 64 episodes, eval 512 keys;
  4. C3a screen determinism: N4 all worlds at scale 0.25 (canary roots) run twice, metrics compared;
     plus the C3a canary shape (N16, world ii, scale 0.1) once for the per-world rate.
  python -m optsearch.learn.c3_test OUT [--parts golden,bench,toy,screen]
"""
import argparse, json, os, sys, time, traceback
from argparse import Namespace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--parts", default="golden,bench,toy,screen")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from .c3a_screen import progress
    parts = a.parts.split(",")
    rep, k = {}, [0]
    tot = len(parts)

    def done(name, val):
        rep[name] = val
        k[0] += 1
        progress(k[0], tot, name)
        json.dump(rep, open(os.path.join(a.out, "c3_test.metrics.json"), "w"), indent=1, default=float)

    progress(0, tot, "start")
    if "golden" in parts:
        import numpy as np, jax
        from optsearch.tests import test_c3_routes as T
        keys = np.asarray(jax.random.split(jax.random.PRNGKey(5), T.B))
        g = {}
        for fn in ("test_default_routecfg_bitwise", "test_fa_scope_identity_and_restore",
                   "test_ldel_rule_and_init_greedy_bitwise", "test_named_cells"):
            try:
                f = getattr(T, fn)
                f() if fn == "test_named_cells" else f(keys)
                g[fn] = "pass"
            except Exception:
                g[fn] = "FAIL " + traceback.format_exc()[-800:]
        done("golden", g)
    from . import ldel as L
    if "bench" in parts:
        b = {}
        for r, N, B in (("ii", 4, 64), ("control", 4, 64), ("ii", 16, 32)):
            L.cmd_bench(Namespace(out=a.out, site="E5b_columbia", route=r, N=N, B=B, rule="sbd:0:s1"))
            b[f"{r}_N{N}"] = json.load(open(os.path.join(a.out, f"bench_E5b_columbia_{r}_N{N}.json")))
        done("bench", b)
    if "toy" in parts:
        t = {}
        for r in ("control", "ii"):
            L.cmd_toy(Namespace(out=a.out, site="E5b_columbia", route=r, N=4, rule="sbd:0:s1", iters=8, B=64,
                                beta=0.05, seed=0, n_eval=512))
            z = json.load(open(os.path.join(a.out, f"E5b_columbia_{r}_N4", "toy.json")))
            t[r] = dict(eval=z["eval"], var_R=[h["var_R"] for h in z["hist"]],
                        var_paired=[h["var_paired"] for h in z["hist"]], n_dec=[h["n_dec"] for h in z["hist"]])
        done("toy", t)
    if "screen" in parts:
        from . import c3a_screen as C
        s = {}
        for rep_i in (1, 2):
            t0 = time.time()
            C.cmd_run(Namespace(out=os.path.join(a.out, f"screen_r{rep_i}"), site="E5b_columbia", N=4,
                                worlds=",".join(C.WORLDS), scale=0.25, canary=True, mobile="fast"))
            s[f"wall_r{rep_i}"] = time.time() - t0
        m = [json.load(open(os.path.join(a.out, f"screen_r{i}", "c3a_E5b_columbia_N4.metrics.json"))) for i in (1, 2)]
        s["deterministic"] = m[0] == m[1]
        s["S_N4_scale0.25"] = m[0]
        t0 = time.time()
        C.cmd_run(Namespace(out=os.path.join(a.out, "screen_canary_N16"), site="E5b_columbia", N=16, worlds="ii",
                            scale=0.1, canary=True, mobile="fast"))
        s["wall_canary_N16_ii"] = time.time() - t0
        s["S_canary_N16_ii"] = json.load(open(os.path.join(a.out, "screen_canary_N16",
                                                           "c3a_E5b_columbia_N16.metrics.json")))
        done("screen", s)


if __name__ == "__main__":
    main()
