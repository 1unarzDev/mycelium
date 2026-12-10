"""H-pair headroom (owner proxy OP-8, D0144): two upper references, each RE-TUNED with the same successive-halving budget
as the rule it is compared with, so neither reference can be a worse-tuned twin. Fidelity F0 (reasons in
Docs/Research/optsearch/experiments/H-pair/prereg.md: F1 confirmation depends on fix visibility, so a perfect-confirm
twin needs a new F1 env feature; F1 products do not exist for the C4 profiles).

Named flags (defaults are bitwise no-ops; `test` checks it):
  conf_perfect  every confirmation look is correct: P(pos | true) = 1 - 1e-6, P(pos | false alarm) = 1e-6; t_conf is
                UNCHANGED (2 min) in the gating reference (D0146 rev 2); the reported-only `conf1` cell also sets
                t_conf = 1. Mechanism: the F0 module constant P (as f1.claims.nofa), scoped, runner caches cleared.
                NOTE (D0149 design fix): this F0 design is superseded as an upper bound: only the reference drew m = 1 and
                keep_cue was off in all arms (rf padded False), so the rule arm was weaker than required. The F1 re-check
                (learn/hpair_f1.py) gives both arms identical draws incl. m = 1 and keep_cue ON.
                The human imagery check at the base is unchanged.
  belief_static the planners' and the base's belief ignore subject motion (P_tab / decay / G from the static world)
                while the subject still moves per its profile; rule configs drawn as for a static subject.
                Mechanism: Static field swap (no new sim code).

    S_conf = J(best tuned rule) - J(best tuned rule | conf_perfect)                      static subject
    S_mob  = J(best tuned rule | belief_static) - J(best tuned rule, motion-aware belief)  profile hiker / dementia

Successive halving (both arms, same pool size and stages): 60 configs (5 arms x 12: rtr, sbd, proid, chain, decoupled;
mve_d.rule_space draws), stages 60 x 32 -> 15 x 128 -> 4 x 512 episodes, best on N_EVAL paired eval keys.

  python -m optsearch.learn.hpair run OUT --site E5b_columbia --N 16 --effect conf|mob [--profile hiker|dementia]
  python -m optsearch.learn.hpair test OUT
"""
import argparse, json, os, time, resource, dataclasses
from contextlib import contextmanager
import numpy as np

H = 480
RA = 1
RF = (True, True, True)                  # refix_canopy, imagery_dispatch, sublink (F0-0.2 realism bundle, as MVE-D)
BASE = "clearing"
AREA = 75
ROOTS = {"main": (151, 152), "canary": (157, 158), "test": (159, 160)}
ARMS = ("rtr", "sbd", "proid", "chain", "decoupled")
PER_ARM = 12
STAGES = ((60, 32), (15, 128), (4, 512))
N_EVAL = 1024
SITES = ("E1a_smokies", "E2b_olympic", "E5b_columbia", "E6b_joshuatree")
NS = (16, 64)


def profile_motion(site, profile):
    """W4's C4 presets: _tm = temperate mountain (E1/E2/E3/E5), _dm = dry mountain (E6)."""
    return f"{profile}_{'dm' if site.startswith('E6') else 'tm'}"


@contextmanager
def conf_scope(on, fast=False):
    """on: confirmation looks are always correct (t_conf unchanged = 2 min; gating reference). fast: also t_conf = 1
    (reported-only variant)."""
    if not on:
        yield
        return
    from optsearch.f0 import env as E0, policies as PO, rollout as RO
    p0 = (E0.P, PO.P)
    kw = dict(p_conf=1 - 1e-6, q_conf=1e-6, **(dict(t_conf=1) if fast else {}))
    E0.P = PO.P = dataclasses.replace(E0.P, **kw)
    RO.make_runner.cache_clear()
    try:
        yield
    finally:
        E0.P, PO.P = p0
        RO.make_runner.cache_clear()


def world(site, motion, belief_static=False):
    """-> (w_for_configs, Static). belief_static: belief fields from the static world, motion from `motion`."""
    from optsearch.f0.world import build_world
    from optsearch.f0 import env as F
    w = build_world(site, AREA, motion, base=BASE, rf=RF)
    S = F.to_static(w)
    if not belief_static:
        return w, S
    ws = build_world(site, AREA, "static", base=BASE, rf=RF)
    Ss = F.to_static(ws)
    assert Ss.P_tab.shape == S.P_tab.shape and Ss.G.shape == S.G.shape
    S = S._replace(P_tab=Ss.P_tab, decay=Ss.decay, G=Ss.G)
    return w, S


def pool(w, N, seed, m1=False, static_fresh=False):
    """Common random draws for both arms of a pair (same seed, same world for the draws). m1 (conf reference): every
    4th draw per arm gets m = 1 (one confirmation look then release/deliver; m_max kept >= m). static_fresh
    (belief_static rule): fresh_lag overridden to the static-subject value (10**6, as make_config for mobile=False)."""
    from .mve_d import rule_space
    rng = np.random.default_rng(seed)
    out = []
    for arm in ARMS:
        cf = rule_space(arm, w, N, rng, n=PER_ARM)
        for i, (meta, pp, fl) in enumerate(cf):
            upd = {}
            if m1 and i % 4 == 0:
                upd["m"] = 1
            if static_fresh:
                upd["fresh_lag"] = 10 ** 6
            if upd:
                pp = pp._replace(**{k: np.asarray(v, dtype=np.asarray(getattr(pp, k)).dtype) for k, v in upd.items()})
                meta = dict(meta, **upd)
            out.append((meta, pp, fl))
    return out


def tune_eval(S, w, N, keys_t, keys_e, seed, log, tick, stages=STAGES, m1=False, static_fresh=False):
    from .mve_d import rollouts, J_of
    cfgs = pool(w, N, seed, m1=m1, static_fresh=static_fresh)
    alive = list(range(len(cfgs)))
    hist = []
    for n_keep, n_ep in stages:
        alive = alive[:n_keep]
        tau, _ = rollouts(S, N, [cfgs[i] for i in alive], keys_t[:n_ep])
        J = J_of(tau).mean(1)
        o = np.argsort(J, kind="stable")
        hist.append(dict(n_cfg=len(alive), n_ep=n_ep, J_best=float(J[o[0]]), J_med=float(np.median(J))))
        log(f"  SH {len(alive)}x{n_ep}: best {J[o[0]]:.2f} median {np.median(J):.2f}")
        alive = [alive[i] for i in o]
        tick()
    best = cfgs[alive[0]]
    tau, tc = rollouts(S, N, [best], keys_e)
    tick()
    return dict(cfg=best[0], sh=hist), tau[0], tc[0]


def cmd_run(a):
    import jax
    from .c3a_screen import progress
    roots = ROOTS[a.roots]
    scale = a.scale
    log = lambda s: print(f"[{a.effect} {a.site} N{a.N}] {s}", flush=True)
    stages = tuple((c, max(8, int(e * scale))) for c, e in STAGES)
    n_t = stages[-1][1]
    ne = max(32, int(N_EVAL * scale))
    kt = np.asarray(jax.random.split(jax.random.PRNGKey(roots[0]), n_t))
    ke = np.asarray(jax.random.split(jax.random.PRNGKey(roots[1]), ne))
    cnt, tot = [0], 2 * (len(stages) + 1)
    tick = lambda: (cnt.__setitem__(0, cnt[0] + 1), progress(cnt[0], tot, "hpair"))
    progress(0, tot, "start")
    t0 = time.time()
    if a.effect in ("conf", "conf1"):
        motion = "static"
        arms = (("rule", dict(conf=False, fast=False, bstat=False, m1=False)),
                ("ref", dict(conf=True, fast=a.effect == "conf1", bstat=False, m1=True)))
    else:
        motion = profile_motion(a.site, a.profile)
        arms = (("rule", dict(conf=False, fast=False, bstat=True, m1=False)),
                ("ref", dict(conf=False, fast=False, bstat=False, m1=False)))
    res = dict(effect=a.effect, site=a.site, N=a.N, motion=motion, profile=a.profile, roots=roots, stages=stages,
               scale=scale,
               n_eval=ne, arms={})
    out = {}
    for name, fl in arms:
        with conf_scope(fl["conf"], fl["fast"]):
            w, S = world(a.site, motion, belief_static=fl["bstat"])
            info, tau, tc = tune_eval(S, w, a.N, kt, ke, a.seed, log, tick, stages, m1=fl["m1"],
                                      static_fresh=fl["bstat"])
        res["arms"][name] = dict(flags=fl, **info)
        out[name] = (tau, tc)
    from .mve_d import J_of
    jr, jf = J_of(out["rule"][0]), J_of(out["ref"][0])
    d = jr - jf
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
    res.update(J_rule=float(jr.mean()), J_ref=float(jf.mean()), S=float(d.mean()),
               S_ci_episode=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
               wall_s=time.time() - t0, max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    os.makedirs(a.out, exist_ok=True)
    tag = f"hpair_{a.effect}{'_' + a.profile if a.effect == 'mob' else ''}_{a.site}_N{a.N}"
    np.savez_compressed(os.path.join(a.out, tag + ".npz"), tau_rule=out["rule"][0], tau_ref=out["ref"][0],
                        tc_rule=out["rule"][1], tc_ref=out["ref"][1])
    json.dump(res, open(os.path.join(a.out, tag + ".json"), "w"), indent=1, default=float)
    json.dump(dict(S=res["S"]), open(os.path.join(a.out, tag + ".metrics.json"), "w"))
    log(f"S {res['S']:.2f} {res['S_ci_episode']} (rule {res['J_rule']:.1f}, ref {res['J_ref']:.1f})")


def cmd_test(a):
    """Golden (bitwise) checks + direction sanity, tiny; no pytest needed (boxes have none)."""
    import jax
    from .mve_d import rollouts
    from optsearch.f0 import env as E0
    from optsearch.f0.policies import arm_grid, make_config
    from .c3a_screen import progress
    rep = {}
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(ROOTS["test"][0]), 128))
    site = "E5b_columbia"
    w, S = world(site, "static")
    cfg = [(None, *make_config("rtr", arm_grid("rtr", False)[0], w, 16, False))]
    t0, _ = rollouts(S, 16, cfg, keys)
    progress(1, 5, "test")
    with conf_scope(False):
        t1, _ = rollouts(S, 16, cfg, keys)
    rep["conf_off_bitwise"] = bool(np.array_equal(t0, t1))
    p_before = E0.P
    with conf_scope(True):                                  # gating reference (t_conf unchanged)
        rep["conf_on_P"] = [E0.P.p_conf, E0.P.q_conf, E0.P.t_conf]
        t2, _ = rollouts(S, 16, cfg, keys)
    rep["conf_restored"] = E0.P is p_before
    t3, _ = rollouts(S, 16, cfg, keys)
    rep["after_scope_bitwise"] = bool(np.array_equal(t0, t3))
    J = lambda t: np.where(t[..., RA] >= 0, np.minimum(t[..., RA], H), H).mean()
    rep["J_static_rule"], rep["J_conf_perfect"] = float(J(t0)), float(J(t2))
    progress(2, 5, "test")
    _, Sb = world(site, "static", belief_static=True)          # static world: swap is an identity
    rep["bstat_static_identity"] = all(np.array_equal(np.asarray(x), np.asarray(y))
                                       for x, y in zip(jax.tree.leaves(S), jax.tree.leaves(Sb)))
    m = profile_motion(site, "hiker")
    wm, Sm = world(site, m)
    wb, Sbm = world(site, m, belief_static=True)
    rep["bstat_changes_only_belief"] = [k for k, x, y in zip(Sm._fields, Sm, Sbm)
                                        if not np.array_equal(np.asarray(x), np.asarray(y))]
    cm = [(None, *make_config("rtr", arm_grid("rtr", True)[0], wm, 16, True))]
    pb, fb = make_config("rtr", arm_grid("rtr", True)[0], wb, 16, True)
    cb = [(None, pb._replace(fresh_lag=np.asarray(10 ** 6, np.asarray(pb.fresh_lag).dtype)), fb)]
    tm, _ = rollouts(Sm, 16, cm, keys)
    tb, _ = rollouts(Sbm, 16, cb, keys)
    rep["J_hiker_aware"], rep["J_hiker_static_belief"] = float(J(tm)), float(J(tb))
    progress(3, 5, "test")
    # tiny end-to-end run of both effects (scale 0.02) at N16 for timing
    for eff, prof in (("conf", "hiker"), ("mob", "dementia")):
        t_ = time.time()
        cmd_run(argparse.Namespace(out=a.out, site=site, N=16, effect=eff, profile=prof, roots="test", scale=0.02,
                                   seed=0))
        rep[f"wall_tiny_{eff}"] = time.time() - t_
    rep["conf_effective"] = rep["J_conf_perfect"] < rep["J_static_rule"]         # a no-op flag fails here
    rep["bstat_effective"] = len(rep["bstat_changes_only_belief"]) > 0
    rep["pass"] = rep["conf_off_bitwise"] and rep["conf_restored"] and rep["after_scope_bitwise"] and \
        rep["bstat_static_identity"] and set(rep["bstat_changes_only_belief"]) <= {"P_tab", "decay", "G"} and \
        rep["conf_effective"] and rep["bstat_effective"]
    os.makedirs(a.out, exist_ok=True)
    json.dump(rep, open(os.path.join(a.out, "hpair_test.metrics.json"), "w"), indent=1, default=float)
    progress(5, 5, "done")
    print(json.dumps(rep, default=float))


THR = {16: 30280.0, 64: 3111.0}          # env-min/s; F1 cluster rates used as a conservative F0 proxy (canary measures)
USD_H, OVERRUN = 0.26, 1.8
WP_HASH = "6928e114953d6aac94db5cdd29b61acd69efec5933ec488aaf688fb9d03a11f0"


def job_seconds(N, scale=1.0):
    ep = 2 * (sum(c * e for c, e in STAGES) + N_EVAL) * scale
    return ep * H / THR[N] + 8 * 45


def cells():
    return [(e, p, s, N) for (e, p) in (("conf", "hiker"), ("mob", "hiker"), ("mob", "dementia"), ("conf1", "hiker"))
            for s in SITES for N in NS]


def cmd_jobs(a):
    """Write (never submit) the batch or canary job file. Canary = largest shape: N64, mob dementia, E5b, scale 0.1."""
    from optsearch.campaign import jobs as J
    mk = lambda jid, args, est, canary: dict(J.make_job(
        jid, a.camp, f"optsearch.learn.hpair run $CRANE_RUN_DIR/artifacts {args}", a.code, a.wp, est_s=est, vram_gb=6,
        canary=canary, pip=("optax",), purpose=f"optsearch H-pair {args}", lineage="os-hpair", wp_hash=WP_HASH),
        timeout_s=int(max(2400, 2 * est)))
    if a.canary:
        est = job_seconds(64, 0.1)
        js = [mk(f"os.hp.{a.camp}.canary", "--site E5b_columbia --N 64 --effect mob --profile dementia --roots canary "
                 "--scale 0.1", est, True)]
    else:
        js = [mk(f"os.hp.{a.camp}.{e}{'.' + p if e == 'mob' else ''}.{s[:3]}.N{N}",
                 f"--site {s} --N {N} --effect {e} --profile {p}", job_seconds(N), False) for e, p, s, N in cells()]
    os.makedirs(a.outdir, exist_ok=True)
    path = os.path.join(a.outdir, f"jobs_{a.camp}_{'canary' if a.canary else 'batch'}.json")
    json.dump({"jobs": js}, open(path, "w"), indent=1)
    tot = sum(j["est_seconds"] for j in js)
    print(json.dumps(dict(path=path, n_jobs=len(js), box_h=tot / 3600, usd=tot / 3600 * USD_H,
                          usd_overrun=tot / 3600 * USD_H * OVERRUN)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "test", "jobs"])
    ap.add_argument("out")
    ap.add_argument("rest", nargs="*")                         # jobs: CODE WP OUTDIR (out = campaign)
    ap.add_argument("--canary", action="store_true")
    ap.add_argument("--site", default="E5b_columbia")
    ap.add_argument("--N", type=int, default=16)
    ap.add_argument("--effect", default="conf", choices=["conf", "conf1", "mob"])
    ap.add_argument("--profile", default="hiker", choices=["hiker", "dementia"])
    ap.add_argument("--roots", default="main", choices=list(ROOTS))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    if a.cmd == "jobs":
        a.camp, (a.code, a.wp, a.outdir) = a.out, a.rest[:3]
        return cmd_jobs(a)
    {"run": cmd_run, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
