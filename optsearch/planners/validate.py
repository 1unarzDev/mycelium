"""W8 validation: non-myopic tour planner vs the F0 greedy search layer.

usage: python -m optsearch.planners.validate explore SITE N B [gammas]        # dev exploration on key 3
       python -m optsearch.planners.validate cell SITE N OUT.json [arm]       # tune (key 1) + eval (key 2)
       python -m optsearch.planners.validate timing N
"""
import json, sys, time
import numpy as np
import jax
import jax.numpy as jnp

from optsearch.f0 import env as E
from optsearch.f0.policies import make_config, arm_grid
from optsearch.f0.rollout import run_batch as run_greedy, stack
from optsearch.f0.world import build_world
from optsearch.planners import rh_tour as RT

H = 480
TUNE_KEY, EVAL_KEY, EXPLORE_KEY = 1, 2, 3
NT, NE = {16: 96, 64: 48}, {16: 384, 64: 192}       # MVE-A frozen budgets


def chunk_for(N, Rp):
    per = (N + 1) * N * Rp * 4 * 8
    return int(max(16, min(512, 1.5e9 // per)))


def J(out):
    tau = out["tau"][:, 1]                                                  # r_a = 50 m
    return np.where(tau < 0, H, np.minimum(tau, H)).astype(np.float64)


def keys(seed, n):
    return np.asarray(jax.random.split(jax.random.PRNGKey(seed), n))


def greedy_cfg(w, N, arm, g):
    return make_config(arm, g, w, N, w.mobile)


def plan_grid(arm):
    """4-point grid (= MVE-A per-arm budget), m = 3, T_dw = 12: altitude mode {60 m, 120 m, per-region best} at
    gamma = 1, plus gamma = 0.5 with per-region best altitude. alt_s = -1 means free altitude."""
    return [dict(gamma=1.0, alt_s=0), dict(gamma=1.0, alt_s=1), dict(gamma=1.0, alt_s=-1), dict(gamma=0.5, alt_s=-1)]


def planner_cfg(w, N, arm, g, cw=0.0):
    base_arm = {"oracle": "oracle", "rtr": "rtr", "sbd": "sbd"}[arm]
    free = g["alt_s"] < 0
    pp, fl = make_config(base_arm, dict(m=3, alt_s=0 if free else g["alt_s"]), w, N, w.mobile)
    return (pp, RT.plan_params(gamma=g["gamma"], cw=g.get("cw", cw), free_alt=free)), fl


def run_cfgs(S, N, w, cfgs, kk, planner, K=3, M=6):
    B = kk.shape[0]
    Kc = np.concatenate([kk] * len(cfgs))
    prms = stack([c[0] for c in cfgs for _ in range(B)])
    fls = stack([c[1] for c in cfgs for _ in range(B)])
    ch = chunk_for(N, w.Rp)
    if planner:
        o = RT.run_batch(S, N, Kc, fls, prms, H, chunk=ch, K=K, M=M)
    else:
        o = run_greedy(S, N, Kc, fls, prms, H, chunk=ch)
    return [{k: v[i * B:(i + 1) * B] for k, v in o.items()} for i in range(len(cfgs))]


def boot(d, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def explore(site, N, B, gammas=(1.0, 0.5, 0.25), alt=None, K=3, M=6, cw=0.0, arm="oracle"):
    w = build_world(site, 75, "hashimoto")
    S = E.to_static(w)
    kk = keys(EXPLORE_KEY, B)
    alts = (0, 1) if alt is None else (alt,)
    res = {}
    t0 = time.time()
    g = run_cfgs(S, N, w, [greedy_cfg(w, N, arm, dict(m=3, alt_s=a)) for a in alts], kk, False)
    for a, o in zip(alts, g):
        res[f"greedy a{a}"] = J(o)
    t1 = time.time()
    cf = [planner_cfg(w, N, arm, dict(gamma=ga, alt_s=a, cw=cw)) for a in alts for ga in gammas]
    p = run_cfgs(S, N, w, cf, kk, True, K, M)
    names = [f"plan a{a} g{ga}" for a in alts for ga in gammas]
    for nm, o in zip(names, p):
        res[nm] = J(o)
    t2 = time.time()
    base = {a: res[f"greedy a{a}"] for a in alts}
    for nm, v in res.items():
        a = int(nm.split(" a")[1][0])
        print(f"{nm:18s} J={v.mean():7.2f}  vs greedy a{a}: {boot(v - base[a])}", flush=True)
    print(f"secs greedy {t1 - t0:.0f} planner {t2 - t1:.0f}", flush=True)


def cell(site, N, out, arm="oracle", cw=0.0, K=3, M=6):
    """Equal-budget tuning (4 configs x NT episodes on TUNE_KEY) for greedy and planner, then evaluation of each
    selected config on NE EVAL_KEY episodes with common random numbers."""
    w = build_world(site, 75, "hashimoto")
    S = E.to_static(w)
    kt, ke = keys(TUNE_KEY, NT[N]), keys(EVAL_KEY, NE[N])
    gg = arm_grid("oracle", w.mobile)                                       # m x alt_s (MVE-A grid)
    pg = plan_grid(arm)
    t0 = time.time()
    gt = [J(o).mean() for o in run_cfgs(S, N, w, [greedy_cfg(w, N, arm, g) for g in gg], kt, False)]
    pt = [J(o).mean() for o in run_cfgs(S, N, w, [planner_cfg(w, N, arm, g, cw) for g in pg], kt, True, K, M)]
    gs, ps_ = int(np.argmin(gt)), int(np.argmin(pt))
    t1 = time.time()
    oge = run_cfgs(S, N, w, [greedy_cfg(w, N, arm, gg[gs])], ke, False)[0]
    ope = run_cfgs(S, N, w, [planner_cfg(w, N, arm, pg[ps_], cw)], ke, True, K, M)[0]
    t2 = time.time()
    jg, jp = J(oge), J(ope)
    p8 = lambda o: float((o["tau"][:, 1] >= 0).mean())
    rec = dict(site=site, N=N, arm=arm, cw=cw, K=K, M=M, n_tune=NT[N], n_eval=NE[N],
               greedy=dict(grid=gg, J_tune=[round(x, 2) for x in gt], sel=gg[gs], J=float(jg.mean()), P8h=p8(oge),
                           conn=float(oge["conn_steps"].sum() / max(oge["fly_steps"].sum(), 1))),
               planner=dict(grid=pg, J_tune=[round(x, 2) for x in pt], sel=pg[ps_], J=float(jp.mean()), P8h=p8(ope),
                            conn=float(ope["conn_steps"].sum() / max(ope["fly_steps"].sum(), 1))),
               diff_planner_minus_greedy=boot(jp - jg), secs_tune=round(t1 - t0), secs_eval=round(t2 - t1))
    print(json.dumps(rec), flush=True)
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")


def timing(N, site="E5b_columbia", reps=20):
    """Wall time of one team decision (single episode, jitted policy, GPU), at a mid-mission state."""
    w = build_world(site, 75, "hashimoto")
    S = E.to_static(w)
    (pp, plp), fl = planner_cfg(w, N, "oracle", dict(gamma=0.5, alt_s=0))
    prm = jax.tree.map(jnp.asarray, (pp, plp))
    fl = jax.tree.map(jnp.asarray, fl)
    pol = jax.jit(RT.make_policy())
    st = E.reset(jax.random.PRNGKey(0), S, N, fl)
    ps = RT.init_plan_state(N)
    step = jax.jit(E.step)
    obsf = jax.jit(lambda st: E.observe(S, E.public_view(st)))
    for _ in range(60):
        obs = obsf(st)
        a, ps = pol(prm, S, obs, ps)
        st, _ = step(S, st, E.Act(*a))
    obs = obsf(st)
    ps_all = ps._replace(dwell=jnp.zeros_like(ps.dwell))                  # force every searcher to replan
    jax.block_until_ready(pol(prm, S, obs, ps_all))
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(pol(prm, S, obs, ps_all))
        ts.append(time.perf_counter() - t0)
    from optsearch.f0.policies import baseline_policy
    bpol = jax.jit(baseline_policy)
    jax.block_until_ready(bpol(pp, S, obs, ps.base))
    tb = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(bpol(pp, S, obs, ps.base))
        tb.append(time.perf_counter() - t0)
    print(json.dumps(dict(N=N, Rp=int(w.Rp), planner_ms_median=1e3 * float(np.median(ts)),
                          planner_ms_max=1e3 * float(np.max(ts)), greedy_ms_median=1e3 * float(np.median(tb)),
                          device=str(jax.devices()[0]))), flush=True)


def stone_bound(w, N, alt=None):
    """Upper bound on P(first true hit by t) for a STATIC subject with the team's full flying time spent searching
    (no transit, duty cycle endurance/(endurance+swap)): Stone's uniformly optimal allocation for exponential
    detection, by water-filling on b_k r_k exp(-r_k phi_k). Returns (H+1,) curve and E[min(T_hit, H)]."""
    from optsearch.f0.env import P as PP
    R = w.R
    b = w.P_tab[0, :R].astype(np.float64)
    rr = w.rate[:, :R].astype(np.float64)
    r = rr.max(0) if alt is None else rr[alt]
    r = np.maximum(r, 1e-12)
    duty = PP.endurance / (PP.endurance + PP.t_swap)
    curve = np.zeros(H + 1)
    for t in range(H + 1):
        Phi = N * t * duty
        if Phi <= 0:
            continue
        lo, hi = 1e-12, (b * r).max()
        for _ in range(80):                                               # lambda: marginal value level
            lam = np.sqrt(lo * hi)
            phi = np.maximum(0.0, np.log(np.maximum(b * r, 1e-300) / lam) / r)
            lo, hi = (lam, hi) if phi.sum() > Phi else (lo, lam)
        phi = np.maximum(0.0, np.log(np.maximum(b * r, 1e-300) / hi) / r)
        curve[t] = (b * (1 - np.exp(-r * phi))).sum()
    return curve, float((1 - curve[:H]).sum())


def ceiling(site, N, cells_path):
    """Detection-time ceiling: RMST of the first true hit under greedy / planner (tuned configs from cells.jsonl,
    eval keys) vs the Stone bound."""
    rec = [json.loads(l) for l in open(cells_path) if json.loads(l)["site"] == site and json.loads(l)["N"] == N
           and json.loads(l)["arm"] == "oracle"][-1]
    w = build_world(site, 75, "hashimoto")
    S = E.to_static(w)
    ke = keys(EVAL_KEY, NE[N])
    og = run_cfgs(S, N, w, [greedy_cfg(w, N, "oracle", rec["greedy"]["sel"])], ke, False)[0]
    op = run_cfgs(S, N, w, [planner_cfg(w, N, "oracle", rec["planner"]["sel"])], ke, True)[0]
    tf = lambda o: np.where(o["t_find"] < 0, H, np.minimum(o["t_find"], H)).astype(float)
    curve, bnd = stone_bound(w, N)
    _, bnd_a = stone_bound(w, N, rec["greedy"]["sel"]["alt_s"])
    tg, tp = tf(og), tf(op)
    out = dict(site=site, N=N, Tfind_greedy=boot(tf(og)), Tfind_planner=boot(tf(op)), Tfind_diff=boot(tf(op) - tf(og)),
               Phit8h_greedy=float((og["t_find"] >= 0).mean()), Phit8h_planner=float((op["t_find"] >= 0).mean()),
               stone_Tfind_bound_bestalt=bnd, stone_Tfind_bound_selalt=bnd_a, stone_Phit8h=float(curve[H]),
               in_area0=float(og["in_area0"].mean()))
    print(json.dumps(out), flush=True)
    with open(cells_path.replace("cells.jsonl", "ceiling.jsonl"), "a") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "explore":
        ga = tuple(float(x) for x in sys.argv[5].split(",")) if len(sys.argv) > 5 else (1.0, 0.5, 0.25)
        kw = {}
        for a in sys.argv[6:]:
            k, v = a.split("=")
            kw[k] = float(v) if k == "cw" else (v if k == "arm" else int(v))
        explore(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), ga, **kw)
    elif cmd == "cell":
        kw = {}
        for a in sys.argv[6:]:
            k, v = a.split("=")
            kw[k] = float(v) if k == "cw" else int(v)
        cell(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else "oracle", **kw)
    elif cmd == "ceiling":
        ceiling(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif cmd == "timing":
        timing(int(sys.argv[2]))
