"""C3 pilot (HANDOFF_6H.md section 4 C3, PLAN D0136): L-del learner vs the DEV-TUNED rule, per route cell, two
independent seed sets (A, B: different learner seed AND different tune/eval key blocks).

One job = (cell, seed set) at N16 over the dev-site mixture (default E5a/E5b/E2a/E2b):
  1. dev-tuned rule: the 40 F1 rule configs on n_tune keys per site; the ONE config with the best mean objective across
     the sites (what a responder would carry to a new incident);
  2. L-del: rule-anchored init (pi_BC = RULE), PPO + KL(pi || pi_BC), lr 3e-5, paired episode baseline (same key,
     rule return), one site per iteration (cycled), `episodes` learner episodes in batches of B;
  3. eval: greedy learned vs the dev-tuned rule on fresh keys per site (CRN): Delta = J(rule) - J(learned), paired
     bootstrap CI pooled over sites + per site. psi cells also report the MIE.
Promote rule (frozen in PLAN): both seed sets Delta >= 5 min (or >= MIE on psi) with LB > 0 in >= 1 route cell, and
|Delta_K0| <= 2 min on the control.

  python -m optsearch.learn.ldel pilot OUT --route ii --N 16 --seed_set A [--episodes 60000] [--B 256]
  python -m optsearch.learn.c3_pilot jobs CAMP CODE WP F1P OUTDIR --cells control,ii,... [--episodes E] [--canary]
"""
import argparse, json, os, time, resource
import numpy as np

from . import c3_routes as CR

SEEDSET = {"A": dict(seed=0, tune=131, eval=132), "B": dict(seed=1, tune=133, eval=134),
           "canary": dict(seed=9, tune=137, eval=138)}
H = 480
RA = 1


def boot(d, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return [float(d.mean())] + [float(np.percentile(bs, q)) for q in (2.5, 97.5, 5, 95)]


def cmd_pilot(a):
    import jax, jax.numpy as jnp
    from optsearch.f1 import claims as CL
    from . import ldel as L
    from .c3a_screen import progress
    ss = SEEDSET[a.seed_set]
    rc = CR.cell_cfg(a.route, mobile=a.mobile)
    sites = a.sites.split(",")
    out = os.path.join(a.out, f"pilot_{a.route}_{a.seed_set}_N{a.N}")
    os.makedirs(out, exist_ok=True)
    log = lambda s: print(f"[{a.route} {a.seed_set}] {s}", flush=True)
    t0 = time.time()
    iters = max(1, a.episodes // a.B)
    n_steps = 2 + iters + 1
    progress(0, n_steps, "start")
    with CR.fa_scope(rc):
        W = [CR.build(s, rc) for s in sites]
        # ---- 1. dev-tuned rule (one config across the dev sites) ----
        Jt = []
        names = None
        for (w, S) in W:
            cf = [c for c in CL.configs(w, a.N) if not c[0].startswith("oracle")]
            names = [c[0] for c in cf]
            kt = CL.keys(S, w.area_mass, ss["tune"], a.n_tune)
            r = CL.run(S, w, a.N, kt, cf)
            Jt.append([CR.J_obj(x["tau"], rc, RA).mean() for x in r])
        Jt = np.asarray(Jt)
        dev = names[int(np.argmin(Jt.mean(0)))]
        per_site = [names[int(i)] for i in np.argmin(Jt, 1)]
        log(f"dev-tuned rule {dev} (mean J {Jt.mean(0).min():.3f}); per-site {per_site}")
        progress(1, n_steps, "tune")
        P = [L.rule_config(w, a.N, dev) for (w, S) in W]
        # ---- 2. learner ----
        Ss = [S for (w, S) in W]
        th, hist = L.train(Ss, a.N, [p[1] for p in P], [p[0] for p in P], rc, seed=ss["seed"], iters=iters, B=a.B,
                           beta=a.beta, log=log, progress=lambda i, n, ph: progress(1 + i, n_steps, ph))
        # ---- 3. eval per site, fresh keys ----
        ev = {}
        for s, (w, S), (prm, fl) in zip(sites, W, P):
            ke = CL.keys(S, w.area_mass, ss["eval"], a.n_eval)
            e = L.evaluate(S, a.N, fl, prm, rc, th, ke)
            ev[s] = e
        progress(n_steps - 1, n_steps, "eval")
    res = dict(route=a.route, route_cfg=rc.as_dict(), seed_set=a.seed_set, seeds=ss, N=a.N, sites=sites,
               dev_rule=dev, per_site_rule=per_site, J_tune=Jt.round(4).tolist(), rule_names=names,
               episodes=iters * a.B, B=a.B, beta=a.beta, lr=0.3 * L.MVE_D_LR, eval=ev,
               delta_mean_sites=float(np.mean([e["delta"] for e in ev.values()])),
               hist_tail=hist[-5:], var_R_mean=float(np.mean([h["var_R"] for h in hist])),
               var_paired_mean=float(np.mean([h["var_paired"] for h in hist])),
               wall_s=time.time() - t0, max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    np.savez_compressed(os.path.join(out, "theta.npz"), **{k: np.asarray(v) for k, v in th.items()})
    json.dump(res, open(os.path.join(out, "pilot.json"), "w"), indent=1, default=float)
    json.dump(dict(delta=res["delta_mean_sites"]), open(os.path.join(a.out, f"pilot_{a.route}_{a.seed_set}.metrics.json"), "w"))
    progress(n_steps, n_steps, "done")


# ------------------------------------------------------------------------------------------------- jobs (no submit)
THR16 = 30280.0 * 0.9            # cluster F1 N16 env-min/s x L-del overhead (local: 19k/20.7k = 0.91)
USD_H = 0.26
OVERRUN = 1.8


def job_seconds(episodes, n_sites=4, n_tune=128, n_eval=512):
    ep = 2 * episodes + 40 * n_tune * n_sites + 2 * n_eval * n_sites      # learner + paired rule, tuning, eval
    return ep * H / THR16 + 60 * n_sites + 120                              # + compiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["jobs", "est"])
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--cells", default="control,ii")
    ap.add_argument("--episodes", type=int, default=60000)
    ap.add_argument("--B", type=int, default=256)
    ap.add_argument("--canary", action="store_true")
    ap.add_argument("--cap", type=float, default=4.0)
    a = ap.parse_args()
    cells = a.cells.split(",")
    if "control" not in cells:
        raise SystemExit("the control (K0) cell is mandatory")
    sets = ["canary"] if a.canary else ["A", "B"]
    eps = max(a.B, a.episodes // 10) if a.canary else a.episodes
    est = job_seconds(eps)
    n = (1 if a.canary else len(cells) * len(sets))
    usd = n * est / 3600 * USD_H
    summ = dict(n_jobs=n, est_s_job=est, est_usd=usd, est_usd_overrun=usd * OVERRUN, cap=a.cap, episodes=eps)
    if a.cmd == "est":
        print(json.dumps(summ))
        return
    camp, code, wp, f1p, outdir = a.rest[:5]
    if not a.canary and usd * OVERRUN > a.cap:
        raise SystemExit(f"over cap: {summ}")
    from optsearch.f1 import ship as SH_
    from .c3a_screen import with_pip
    js = []
    for c in ([cells[-1]] if a.canary else cells):
        for st in sets:
            j = SH_.make_job(f"os.c3p.{camp}.{c}.{st}", camp,
                             f"optsearch.learn.ldel pilot $CRANE_RUN_DIR/artifacts --route {c} --N 16 --seed_set {st} "
                             f"--episodes {eps} --B {a.B} --n_eval 512", code, wp, f1p, est_s=est, vram_gb=8,
                             canary=a.canary, purpose=f"optsearch C3 pilot {c} seed set {st} (L-del vs dev-tuned rule)")
            j["timeout_s"] = int(max(2400, 2 * est))
            j["spec"]["lineage"] = "os-c3-pilot"
            js.append(with_pip(j))
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, f"jobs_{camp}_{'canary' if a.canary else 'batch'}.json")
    json.dump({"jobs": js}, open(p, "w"), indent=1)
    print(json.dumps(dict(path=p, **summ)))


if __name__ == "__main__":
    main()
