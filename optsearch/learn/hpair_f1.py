"""H-pair-F1 (counsel OP-22, D0149): F1 re-check of S_conf, the gate before any RL confirmation work. Mirrors the frozen
H-pair (learn/hpair.py, D0146) at F1.

Named flag `conf_perfect` (F1; default = bitwise no-op, `test` checks it):
  * f1.env Static.cperf = True: a PERFORMED confirmation look (drone at the fix, object within r_track) is positive
    w.p. 1 - 1e-6 for a true object, 1e-6 for a false alarm, INDEPENDENT of canopy visibility at the fix (default F1:
    p_conf x visibility at the fix, and q_conf = 0.05); its LLR uses those rates. t_conf (2 min), track/refix, the
    human imagery check, sweep detection (q, visibility-dependent) are unchanged.
  * consistent negative evidence: the booked per-sweep evidence log(1 - q p_conf vis) loses its confirmation factor,
    i.e. lnq = log(1 - q) (as the F0 H-pair reference books -log(1 - p_hit p_conf) with p_conf -> 1).
  * config draws: BOTH arms draw the identical pool (common random draws, seed 1234), m in {1, 2, 3, 4}: every 4th
    draw per arm has m = 1, the rest m in {2, 3, 4} (rule_space / arm grid). keep_cue ON in all arms (D0149: never
    weaken a baseline; F0 H-pair gave m = 1 to the reference only and ran keep_cue off).

    S_conf = J(best tuned rule) - J(best tuned rule | conf_perfect), static subject, F1 (ITM links, W foliage, realism
    bundle refix/gate/sublink, clearing base, area 75). Both arms: same successive halving as F0 H-pair (60 configs:
    rtr, sbd, proid, chain, decoupled x 12 draws, seed 1234; speeds alternate 7 / 15 m/s by draw), 60x32 -> 15x128 ->
    4x512, winner on 1024 paired eval keys (fresh roots 161 / 162; canary 167 / 168; test 169 / 170).

  python -m optsearch.learn.hpair_f1 run OUT --site E2b_olympic --N 16 [--roots main] [--scale 1]
  python -m optsearch.learn.hpair_f1 test OUT
  python -m optsearch.learn.hpair_f1 jobs CAMP CODE WP F1P OUTDIR [--canary]
"""
import argparse, json, os, time, resource
import numpy as np

from . import hpair as HP

H, RA = 480, 1
RF = (True, True, True, True, False, False)     # refix_canopy, imagery_dispatch, sublink, KEEP_CUE ON (strong
                                                # baseline, learnarm_followup_plan section 2; D0149), verified_id, mast
BASE, AREA = "clearing", 75
ROOTS = {"main": (161, 162), "canary": (167, 168), "test": (169, 170)}
SITES = ("E1a_smokies", "E2a_ncascades", "E2b_olympic", "E5b_columbia")   # canopy / terrain-heavy F1 dev sites
NS = (16, 64)
THR = {16: 30280.0, 64: 3111.0}           # F1 cluster env-min/s (claims_submit S5)
USD_H, OVERRUN = 0.26, 1.8


def world(site, conf_perfect=False):
    import jax.numpy as jnp
    from optsearch.f1.world import build_world
    from optsearch.f1 import env as E
    w = build_world(site, AREA, "static", base=BASE, rf=RF)
    S = E.to_static(w)
    if conf_perfect:
        q = np.asarray(w.q, np.float64)
        lnq = np.log1p(-np.clip(q, 0, 1 - 1e-7))
        S = S._replace(lnq=jnp.asarray(lnq, jnp.float32), cperf=jnp.asarray(True))
    return w, S


def pool(w, N, seed, m1):
    from optsearch.f1.policies import to_f1_flags
    out = []
    for i, (meta, pp, fl) in enumerate(HP.pool(w, N, seed, m1=m1)):
        spd = i % 2
        out.append((dict(meta, spd=spd), pp, to_f1_flags(fl, spd)))
    return out


def rollouts(S, w, N, cfgs, keys):
    from optsearch.f1.rollout import run_batch, stack
    from optsearch.f1.claims import chunk
    B = len(keys)
    o = run_batch(S, N, np.concatenate([keys] * len(cfgs)), stack([c[2] for c in cfgs for _ in range(B)]),
                  stack([c[1] for c in cfgs for _ in range(B)]), H, chunk=chunk(N, w))
    return o["tau"].reshape(len(cfgs), B, -1), o["t_conf"].reshape(len(cfgs), B)


def J_of(tau):
    t = tau[..., RA]
    return np.where(t >= 0, np.minimum(t, H), H).astype(float)


def tune_eval(S, w, N, kt, ke, seed, m1, stages, log, tick):
    cfgs = pool(w, N, seed, m1)
    alive = list(range(len(cfgs)))
    hist = []
    for n_keep, n_ep in stages:
        alive = alive[:n_keep]
        tau, _ = rollouts(S, w, N, [cfgs[i] for i in alive], kt[:n_ep])
        J = J_of(tau).mean(1)
        o = np.argsort(J, kind="stable")
        hist.append(dict(n_cfg=len(alive), n_ep=n_ep, J_best=float(J[o[0]]), J_med=float(np.median(J))))
        log(f"  SH {len(alive)}x{n_ep}: best {J[o[0]]:.2f} median {np.median(J):.2f}")
        alive = [alive[i] for i in o]
        tick()
    best = cfgs[alive[0]]
    tau, tc = rollouts(S, w, N, [best], ke)
    tick()
    return dict(cfg=best[0], sh=hist), tau[0], tc[0]


def cmd_run(a):
    import jax
    from optsearch.f1.claims import keys as ckeys
    from .c3a_screen import progress
    roots = ROOTS[a.roots]
    stages = tuple((c, max(8, int(e * a.scale))) for c, e in HP.STAGES)
    ne = max(32, int(HP.N_EVAL * a.scale))
    log = lambda s: print(f"[F1 conf {a.site} N{a.N}] {s}", flush=True)
    cnt, tot = [0], 2 * (len(stages) + 1)
    tick = lambda: (cnt.__setitem__(0, cnt[0] + 1), progress(cnt[0], tot, "hpair_f1"))
    progress(0, tot, "start")
    t0 = time.time()
    res = dict(effect="conf", fidelity="F1", site=a.site, N=a.N, motion="static", profile=None, roots=roots,
               stages=stages, scale=a.scale, n_eval=ne, arms={})
    out = {}
    for name, cp in (("rule", False), ("ref", True)):
        w, S = world(a.site, conf_perfect=cp)
        kt = ckeys(S, w.area_mass, roots[0], stages[-1][1])     # balanced key blocks (F1 claims practice); identical
        ke = ckeys(S, w.area_mass, roots[1], ne)                # for both arms (lnq does not enter key balancing)
        info, tau, tc = tune_eval(S, w, a.N, kt, ke, a.seed, True, stages, log, tick)   # identical m1 pool, both arms
        res["arms"][name] = dict(flags=dict(conf_perfect=cp, m1=True, keep_cue=bool(RF[3])), **info)
        out[name] = (tau, tc, ke)
    assert np.array_equal(out["rule"][2], out["ref"][2]), "eval keys differ between arms"
    jr, jf = J_of(out["rule"][0]), J_of(out["ref"][0])
    d = jr - jf
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
    res.update(J_rule=float(jr.mean()), J_ref=float(jf.mean()), S=float(d.mean()),
               S_ci_episode=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
               wall_s=time.time() - t0, max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    os.makedirs(a.out, exist_ok=True)
    tag = f"hpair_conf_{a.site}_N{a.N}"
    np.savez_compressed(os.path.join(a.out, tag + ".npz"), tau_rule=out["rule"][0], tau_ref=out["ref"][0],
                        tc_rule=out["rule"][1], tc_ref=out["ref"][1])
    json.dump(res, open(os.path.join(a.out, tag + ".json"), "w"), indent=1, default=float)
    json.dump(dict(S=res["S"]), open(os.path.join(a.out, tag + ".metrics.json"), "w"))
    log(f"S {res['S']:.2f} {res['S_ci_episode']} (rule {res['J_rule']:.1f}, ref {res['J_ref']:.1f})")


def cmd_test(a):
    """Golden (bitwise default incl. an explicit cperf=False trace) + no-op check + tiny e2e; no pytest."""
    import jax, jax.numpy as jnp
    from optsearch.f0.policies import arm_grid, make_config
    from optsearch.f1.policies import to_f1_flags
    from .c3a_screen import progress
    rep = {}
    site = "E2b_olympic"
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(ROOTS["test"][0]), 128))
    w, S = world(site)
    rep["cperf_default_none"] = S.cperf is None
    pp, fl = make_config("rtr", arm_grid("rtr", False)[0], w, 16, False)
    cfg = [(None, pp, to_f1_flags(fl, 1))]
    t0, _ = rollouts(S, w, 16, cfg, keys)
    progress(1, 4, "test")
    t1, _ = rollouts(S._replace(cperf=jnp.asarray(False)), w, 16, cfg, keys)
    rep["cperf_false_bitwise"] = bool(np.array_equal(t0, t1))
    _, Sp = world(site, conf_perfect=True)
    t2, _ = rollouts(Sp, w, 16, cfg, keys)
    progress(2, 4, "test")
    rep["J_rule"], rep["J_conf_perfect"] = float(J_of(t0).mean()), float(J_of(t2).mean())
    rep["conf_effective"] = rep["J_conf_perfect"] < rep["J_rule"]
    rep["only_lnq_cperf_changed"] = [k for k, x, y in zip(S._fields, S, Sp)
                                     if (x is None) != (y is None) or (x is not None and not np.array_equal(np.asarray(x), np.asarray(y)))]
    t_ = time.time()
    cmd_run(argparse.Namespace(out=a.out, site=site, N=16, roots="test", scale=0.02, seed=1234))
    rep["wall_tiny"] = time.time() - t_
    rep["keep_cue_on"] = bool(np.asarray(S.rf)[3])
    pr, pf = pool(w, 16, 1234, True), pool(w, 16, 1234, True)   # same call as the ref arm (world draws identical)
    rep["pools_identical"] = [c[0] for c in pr] == [c[0] for c in pf]
    rep["m_values"] = sorted({int(np.asarray(c[1].m)) for c in pr})
    rep["pass"] = rep["cperf_default_none"] and rep["cperf_false_bitwise"] and rep["conf_effective"] and \
        set(rep["only_lnq_cperf_changed"]) == {"lnq", "cperf"} and rep["keep_cue_on"] and rep["pools_identical"] and \
        rep["m_values"] == [1, 2, 3, 4]
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "hpair_f1_test.metrics.json"), "w"), indent=1, default=float)
    progress(4, 4, "done")
    print(json.dumps(rep, default=float))


def job_seconds(N, scale=1.0):
    ep = 2 * (sum(c * e for c, e in HP.STAGES) + HP.N_EVAL) * scale
    return ep * H / THR[N] + 8 * 60


def cmd_jobs(a):
    from optsearch.f1 import ship as SH
    from .c3a_screen import with_pip
    mk = lambda jid, args, est, canary: with_pip(dict(SH.make_job(
        jid, a.camp, f"optsearch.learn.hpair_f1 {args}", a.code, a.wp, a.f1p, est_s=est, vram_gb=6, canary=canary,
        purpose=f"optsearch H-pair-F1 {args}"), timeout_s=int(max(2400, 2 * est))))
    if a.test:
        js = [mk(f"os.hpf.{a.camp}.test", "test $CRANE_RUN_DIR/artifacts", 1200, True)]
        kind = "test"
    elif a.canary:
        js = [mk(f"os.hpf.{a.camp}.canary", "run $CRANE_RUN_DIR/artifacts --site E2b_olympic --N 64 --roots canary "
                 "--scale 0.1", job_seconds(64, 0.1), True)]
        kind = "canary"
    else:
        js = [mk(f"os.hpf.{a.camp}.{s[:3]}.N{N}", f"run $CRANE_RUN_DIR/artifacts --site {s} --N {N}", job_seconds(N),
                 False) for s in SITES for N in NS]
        kind = "batch"
    for j in js:
        j["spec"]["lineage"] = "os-hpair-f1"
    os.makedirs(a.outdir, exist_ok=True)
    p = os.path.join(a.outdir, f"jobs_{a.camp}_{kind}.json")
    json.dump({"jobs": js}, open(p, "w"), indent=1)
    tot = sum(j["est_seconds"] for j in js)
    print(json.dumps(dict(path=p, n_jobs=len(js), box_h=tot / 3600, usd=tot / 3600 * USD_H,
                          usd_overrun=tot / 3600 * USD_H * OVERRUN)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "test", "jobs"])
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--site", default="E2b_olympic")
    ap.add_argument("--N", type=int, default=16)
    ap.add_argument("--roots", default="main", choices=list(ROOTS))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--canary", action="store_true")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.cmd == "jobs":
        a.camp, a.code, a.wp, a.f1p, a.outdir = a.rest[:5]
        return cmd_jobs(a)
    a.out = a.rest[0]
    {"run": cmd_run, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
