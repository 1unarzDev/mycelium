"""E-ML2: value of perception + calibration sweep at F1 (C4). Prereg: Docs/Research/optsearch/experiments/
E-ML2-perception/prereg.md, FROZEN v2 (sha256 38545747...; refs/optsearch/frozen/e-ml2-prereg). Code gap G6.

World = G0's H-pair-F1 world (learn/hpair_f1: area 75 %, static subject, clearing base, keep_cue ON in the env); rule =
G0's ci3 arm with G0's identical draws and per-arm budget (learn/g0_confirm.tune_eval); RP = G0's perf arm (cperf,
CI-0 pool). 19 arms per (site, N):
  R0/R1/R2.P0..P2  (p_conf, q_conf) in world AND belief (LR, CI-3 table, lnq): (0.85, .05) (0.90, .04) (0.95, .03)
  RP.P0..P2        cperf (lnq = log(1 - q)), G0 perf pool (not budget-matched: stronger ceiling)
  R2c              R2 world / LR / table, lnq from the nominal p_conf (confirm vs negative-evidence split)
  Mp Mm Qp Qm      belief pce x 1.3 (per-vfix clip 0.99) / x 0.7, q_conf x 1.3 / x 0.7; TUNED in the belief-consistent
                   world, EVALUATED in the nominal world with the belief values
  Mpc Mmc          Mp / Mm with lnq from the nominal p_conf
pd levels: P0 nominal tables; P1 / P2 = products variant tables 'pd25' / 'pd35' (code gap G4, built by a cluster CPU
job; HELD until funded). A/A (in the R0.P0 run): the winner on the eval keys via the explicit-nominal Static and via the
default Static (sens None) must be bitwise equal.

  python -m optsearch.learn.e_ml2 run OUT --site E2b_olympic --N 16 --arms R0.P0,R2.P0,RP.P0 [--roots main] [--scale 1]
  python -m optsearch.learn.e_ml2 jobs CAMP CODE WP F1P OUTDIR [--test|--canary]
"""
import argparse, functools, hashlib, json, math, os, resource, time
import numpy as np

from . import g0_confirm as G
from . import hpair as HP
from . import hpair_f1 as HF

SITES = ("E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia",
         "E6a_superstition", "E6b_joshuatree")                 # the 8 dev sites (f1/claims.py ALL_SITES[:8]; OP-337)
G0_SITES = HF.SITES
NS = (16, 64)
ROOTS = {"main": (311, 312), "canary": (317, 318), "test": (319, 320)}
G0_ROOTS = ((171, 172), (177, 178), (179, 180), (161, 162), (163, 164), (165, 166), (167, 168), (169, 170),
            (4101, 4102))                                    # G0, H-pair-F1 (161-170) and C2/KC roots: never reused
PNOM, QNOM = 0.85, 0.05                                      # f0.params.F0Params p_conf / q_conf
ROC = {"R0": (0.85, 0.05), "R1": (0.90, 0.04), "R2": (0.95, 0.03)}
PD = {"P0": None, "P1": "pd25", "P2": "pd35"}
CLIP = 0.99
MIS = {"Mp": (PNOM * 1.3, QNOM, CLIP), "Mm": (PNOM * 0.7, QNOM, math.inf),
       "Qp": (PNOM, QNOM * 1.3, math.inf), "Qm": (PNOM, QNOM * 0.7, math.inf)}
ARMS = tuple(f"{r}.{p}" for p in PD for r in ("R0", "R1", "R2", "RP")) + ("R2c", "Mp", "Mm", "Qp", "Qm", "Mpc", "Mmc")
XLA_DET = "--xla_gpu_deterministic_ops=true"


def spec(arm):
    """-> dict(kind 'ci3' | 'perf', pd, tune=(pw, qw, pb, qb, clip, lnq_p), eval=(...)); lnq_p None = from the belief."""
    assert arm in ARMS, arm
    if arm.startswith("RP."):
        return dict(kind="perf", pd=arm[3:], tune=None, eval=None)
    if arm[:2] in ROC and "." in arm:
        p, q = ROC[arm[:2]]
        s = (p, q, p, q, math.inf, None)
        return dict(kind="ci3", pd=arm[3:], tune=s, eval=s)
    if arm == "R2c":
        p, q = ROC["R2"]
        s = (p, q, p, q, math.inf, PNOM)
        return dict(kind="ci3", pd="P0", tune=s, eval=s)
    pb, qb, clip = MIS[arm[:2]]
    lnq_p = PNOM if arm.endswith("c") else None
    return dict(kind="ci3", pd="P0", tune=(pb, qb, pb, qb, clip, lnq_p), eval=(PNOM, QNOM, pb, qb, clip, lnq_p))


@functools.lru_cache(None)
def table(c, CL, pb, qb, clip):
    return G.bayes_table(c, CL, pconf=pb, qconf=qb, clip=None if math.isinf(clip) else clip)[0]


def ci3_with(belief):
    """with_ci for the ci3 arm with the belief's CI-3 table (same meta / CIParams layout as g0_confirm.with_ci)."""
    pb, qb, clip = belief

    def wc(arm, base_cfg, cm):
        assert arm == "ci3", arm
        meta, pp, fl = base_cfg
        ci = G.ci_default()._replace(mode=np.int32(3), tab=table(float(cm["c"]), float(cm["C_L"]), pb, qb, clip))
        return dict(meta, g0=arm, **{f"ci_{k}": v for k, v in cm.items()}), (pp, ci), fl
    return wc


@functools.lru_cache(None)
def world(site, pd):
    """(w, default Static) of the H-pair-F1 world at pd level pd (P1 / P2 need the G4 variant tables)."""
    from optsearch.f1.world import build_world
    from optsearch.f1 import env as E
    w = build_world(site, HF.AREA, "static", base=HF.BASE, rf=HF.RF, detect=PD[pd])
    return w, E.to_static(w)


def statics(site, sp):
    """-> (S_tune, S_eval) for an arm spec."""
    import jax.numpy as jnp
    from optsearch.f1.sensor import sensor_static
    w, S0 = world(site, sp["pd"])
    if sp["kind"] == "perf":                              # exactly hpair_f1.world(conf_perfect=True) on this pd world
        q = np.asarray(w.q, np.float64)
        S = S0._replace(lnq=jnp.asarray(np.log1p(-np.clip(q, 0, 1 - 1e-7)), jnp.float32), cperf=jnp.asarray(True))
        return S, S
    mk = lambda t: sensor_static(S0, w, *t[:5], lnq_pconf=t[5], asarray=jnp.asarray)
    St = mk(sp["tune"])
    return St, (St if sp["eval"] == sp["tune"] else mk(sp["eval"]))


def keys_sha(k):
    return hashlib.sha256(np.ascontiguousarray(k).tobytes()).hexdigest()[:16]


def cmd_run(a):
    from optsearch.f1.claims import keys as ckeys
    from .c3a_screen import progress
    arms = a.arms.split(",")
    assert all(x in ARMS for x in arms), arms
    assert a.site in SITES, a.site
    roots = ROOTS[a.roots]
    assert not set(roots) & {r for rr in G0_ROOTS for r in rr}
    xla = os.environ.get("XLA_FLAGS", "")
    if a.roots != "test" and XLA_DET not in xla:
        raise SystemExit(f"E-ML2 runs need {XLA_DET} in XLA_FLAGS (prereg VOID (e)); got {xla!r}")
    stages = tuple((c, max(8, int(e * a.scale))) for c, e in HP.STAGES)
    ne = max(32, int(HP.N_EVAL * a.scale))
    log = lambda s: print(f"[E-ML2 {a.site} N{a.N}] {s}", flush=True)
    cnt, tot = [0], len(arms) * (len(stages) + 2) + ("R0.P0" in arms)
    tick = lambda: (cnt.__setitem__(0, cnt[0] + 1), progress(cnt[0], tot, "e_ml2"))
    progress(0, tot, "start")
    os.makedirs(a.out, exist_ok=True)
    w0, S00 = world(a.site, "P0")
    kt = ckeys(S00, w0.area_mass, roots[0], stages[-1][1])
    ke = ckeys(S00, w0.area_mass, roots[1], ne)
    for arm in arms:
        t0 = time.time()
        sp = spec(arm)
        w, S0 = world(a.site, sp["pd"])
        assert np.array_equal(ckeys(S0, w.area_mass, roots[1], ne), ke), "eval keys differ across pd worlds"
        St, Se = statics(a.site, sp)
        if sp["kind"] == "perf":
            info, tau, dg = G.tune_eval(St, w, a.N, "perf", kt, ke, a.seed, stages, log, tick)
        else:
            belief = (sp["eval"][2], sp["eval"][3], sp["eval"][4])
            info, tau, dg, (best, base_b) = G.tune_eval(St, w, a.N, "ci3", kt, ke, a.seed, stages, log, tick,
                                                        S_eval=Se, with_ci_fn=ci3_with(belief), return_best=True)
        J = HF.J_of(tau)
        res = dict(study="E-ML2", campaign=a.campaign, code_ref=a.code, fidelity="F1", site=a.site, N=a.N, arm=arm,
                   spec={k: (list(v) if isinstance(v, tuple) else v) for k, v in sp.items()}, motion="static",
                   roots=roots, stages=stages, scale=a.scale, n_eval=ne, seed=a.seed, keep_cue_env=bool(HF.RF[3]),
                   xla_flags=xla, J=float(J.mean()), **info,
                   diag={k: float(np.mean(v)) for k, v in dg.items() if v.ndim == 1}, keys_sha=keys_sha(ke),
                   wall_s=time.time() - t0, max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
        if "sens_looks" in dg:
            res["clip_bind_share_looks"] = float(dg["sens_bind"].sum() / max(dg["sens_looks"].sum(), 1))
        if arm == "R0.P0":                                    # A/A: explicit-nominal Static vs default Static
            res["aa"] = aa(Se, S0, w, a.N, best, base_b, ke, tau)
            tick()
        tag = f"eml2_{a.site}_N{a.N}_{arm}"
        np.savez_compressed(os.path.join(a.out, tag + ".npz"), tau=tau, **dg)
        json.dump(res, open(os.path.join(a.out, tag + ".json"), "w"), indent=1, default=float)
        json.dump(dict(J=res["J"]), open(os.path.join(a.out, tag + ".metrics.json"), "w"))
        log(f"{arm}: J {res['J']:.2f} cfg {info['cfg']}" + (f" A/A {res['aa']}" if "aa" in res else ""))


def aa(S_exp, S_def, w, N, best, base_b, keys, tau_eval=None):
    """A/A (prereg VOID (a)): the ci3 winner through the explicit-nominal Static + belief table vs the default Static +
    G0's default table (g0_confirm.with_ci); tau, t_conf and nfd must be bitwise equal."""
    cm = dict(c=best[0]["ci_c"], C_L=best[0]["ci_C_L"])
    ta, da = G.rollouts(S_exp, w, N, [best], keys)
    td, dd = G.rollouts(S_def, w, N, [G.with_ci("ci3", base_b, cm)], keys)
    out = dict(bitwise=bool(np.array_equal(ta, td) and all(np.array_equal(da[k], dd[k]) for k in ("t_conf", "nfd"))),
               table_equal=bool(np.array_equal(best[1][1].tab, G.ci_from("ci3", cm).tab)))
    if tau_eval is not None:
        out["rerun_equal_eval"] = bool(np.array_equal(ta[0], tau_eval))
    return out


def cmd_test(a):
    """Test job (cluster; HELD until funded with G7): (1) only-intended-fields + lnq bitwise (numpy), (2) default vs
    explicit-nominal rollouts bitwise on 128 test keys for 4 ci3 configs (A/A), (3) a tiny end-to-end run of the
    P0 arms (P1 / P2 only if the G4 tables exist), under whatever XLA_FLAGS the job sets (det: G7's compile check)."""
    import jax
    from .c3a_screen import progress
    rep = dict(xla_flags=os.environ.get("XLA_FLAGS", ""), det=XLA_DET in os.environ.get("XLA_FLAGS", ""))
    site = "E2b_olympic"
    w, S0 = world(site, "P0")
    St, Se = statics(site, spec("R0.P0"))
    rep["only_sens_lnq_changed"] = sorted(f for f in S0._fields if not _same(getattr(S0, f), getattr(St, f)))
    rep["fields_ok"] = rep["only_sens_lnq_changed"] == ["sens"]       # nominal lnq is bitwise equal, so only sens
    progress(1, 4, "test")
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(ROOTS["test"][0]), 128))
    base = HF.pool(w, 16, 1234, m1=False)
    rep["aa"] = [aa(St, S0, w, 16, ci3_with((PNOM, QNOM, math.inf))("ci3", base[i], cm), base[i], keys)
                 for i, cm in ((0, dict(c=1.0, C_L=50.0)), (1, dict(c=0.25, C_L=5.0)), (2, dict(c=8.0, C_L=500.0)),
                               (3, dict(c=2.0, C_L=150.0)))]
    progress(2, 4, "test")
    have_pd = all(os.path.exists(os.path.join(os.environ.get("OPTSEARCH_F1P_DIR", ""), f"{site}_a75_det_{t}.npz"))
                  for t in ("pd25", "pd35"))
    arms = [x for x in ARMS if spec(x)["pd"] == "P0" or have_pd]
    cmd_run(argparse.Namespace(out=a.out, site=site, N=16, arms=",".join(arms), roots="test", scale=0.02, seed=1234,
                               campaign="test", code="test"))
    progress(3, 4, "test")
    r0 = json.load(open(os.path.join(a.out, f"eml2_{site}_N16_R0.P0.json")))
    rep.update(have_pd_tables=have_pd, arms_run=arms, e2e_aa=r0.get("aa"))
    rep["pass"] = bool(rep["fields_ok"] and all(x["bitwise"] and x["table_equal"] for x in rep["aa"])
                       and r0.get("aa", {}).get("bitwise"))
    json.dump(rep, open(os.path.join(a.out, "eml2_test.metrics.json"), "w"), indent=1, default=str)
    progress(4, 4, "test")
    print(json.dumps(rep, default=str), flush=True)


def _same(x, y):
    if x is None or y is None:
        return x is None and y is None
    x, y = np.asarray(x), np.asarray(y)
    return x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y, equal_nan=True)


# -------------------------------------------------------------------------------------------------------------- jobs
SEC = {16: {"ci3": 487.0, "perf": 589.0}, 64: {"ci3": 3400.0, "perf": 4400.0}}    # prereg cost rates (G0 measured)
GROUPS = {16: (ARMS,),
          64: tuple(tuple(f"{r}.{p}" for r in ("R0", "R1", "R2", "RP")) for p in PD) +
              (("Mp", "Mm", "Qp", "Qm"), ("R2c", "Mpc", "Mmc"))}


def job_seconds(N, arms, scale=1.0):
    s = sum(SEC[N][spec(x)["kind"]] for x in arms) * scale
    return s + (0.1 * SEC[N]["ci3"] * scale if "R0.P0" in arms else 0.0) + 480


def det_line(run):
    old = 'XLA_FLAGS="--xla_cpu_multi_thread_eigen=false --xla_gpu_force_compilation_parallelism=1"'
    assert run.count(old) == 1, "XLA_FLAGS form changed"
    return run.replace(old, old[:-1] + " " + XLA_DET + '"')


def cmd_jobs(a):
    from optsearch.f1 import ship as SH
    from .c3a_screen import with_pip

    def mk(jid, args, est, canary):
        j = with_pip(dict(SH.make_job(jid, a.camp, f"optsearch.learn.e_ml2 {args} --campaign {a.camp} --code {a.code}",
                                      a.code, a.wp, a.f1p, est_s=est, vram_gb=6, canary=canary,
                                      purpose=f"optsearch E-ML2 {args}")))
        j["spec"]["run"] = det_line(j["spec"]["run"])
        j["spec"]["lineage"] = "os-e-ml2"
        j.update(priority=3, max_attempts=2, timeout_s=int(3 * est))
        return j
    if a.test:
        js, kind = [mk(f"os.eml2.{a.camp}.test", "test $CRANE_RUN_DIR/artifacts", 1800, True)], "test"
    elif a.canary:
        arms = ("RP.P2", "R2.P2", "Mp")
        js = [mk(f"os.eml2.{a.camp}.canary", f"run $CRANE_RUN_DIR/artifacts --site E2b_olympic --N 64 --roots canary "
                 f"--scale 0.1 --arms {','.join(arms)}", job_seconds(64, arms, 0.1), True)]
        kind = "canary"
    else:
        js = [mk(f"os.eml2.{a.camp}.{s[:3]}.N{N}.{g}", f"run $CRANE_RUN_DIR/artifacts --site {s} --N {N} "
                 f"--arms {','.join(arms)}", job_seconds(N, arms), False)
              for s in SITES for N in NS for g, arms in enumerate(GROUPS[N])]
        kind = "batch"
    os.makedirs(a.outdir, exist_ok=True)
    p = os.path.join(a.outdir, f"jobs_{a.camp}_{kind}.json")
    json.dump({"jobs": js}, open(p, "w"), indent=1)
    tot = sum(j["est_seconds"] for j in js)
    print(json.dumps(dict(path=p, n_jobs=len(js), slot_h=tot / 3600, usd=tot / 3600 * 0.075)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--site", required=True)
    r.add_argument("--N", type=int, required=True)
    r.add_argument("--arms", default=",".join(ARMS))
    r.add_argument("--roots", default="main", choices=tuple(ROOTS))
    r.add_argument("--scale", type=float, default=1.0)
    r.add_argument("--seed", type=int, default=1234)
    r.add_argument("--campaign", default="dev")
    r.add_argument("--code", default="dev")
    t = sub.add_parser("test")
    t.add_argument("out")
    t.add_argument("--campaign", default="test")              # cmd_jobs appends these to every module command
    t.add_argument("--code", default="test")
    j = sub.add_parser("jobs")
    for x in ("camp", "code", "wp", "f1p", "outdir"):
        j.add_argument(x)
    j.add_argument("--test", action="store_true")
    j.add_argument("--canary", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "test": cmd_test, "jobs": cmd_jobs}[a.cmd](a)


if __name__ == "__main__":
    main()
