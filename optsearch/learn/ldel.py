"""L-del: route-restricted delivery learner (C3; design/learnarm_followup_plan.md section 3, HANDOFF_6H.md section 4 C3).

The classical search planner (f0.policies.baseline_policy, the tuned rule config) stays in charge. A learned
decentralised actor acts ONLY at post-detection decision events (semi-MDP, gamma = 1): a drone holding an active
candidate (and not a dedicated relay) decides at the event onset (new candidate id) and then every K minutes while it
holds; the chosen action is held in between. Actions:
    0 RULE (continue the tuned rule)  1 CONFIRM  2 RELAY (move-to-transmit: best predicted base link, proid rule)
    3 TRACK/hold  4 RETURN
CARRY-to-teammate has no mechanism in F0/F1 (not added: no new sim features this push). Dispatch by elimination
(route iv) does not exist either.

Actor inputs = map-predictable features + the rule's own observations; no site id (one policy serves new terrain):
predicted 120 m / 60 m base link at the drone's region and at the transmit region (static link tables), travel to
base / transmit region, time since fix, candidate llr / confirms, base ack state, energy, observed contact, teammates
heard and their best predicted link, route context (psi horizon remaining, mobile, fa on, shadowed delivery).

Training: anchor pi_BC = the rule (RULE action; the actor is initialised to it and greedy-at-init reproduces the rule
bitwise), PPO clipped objective + beta * KL(pi || pi_BC) at decision events, lr <= 0.3 x MVE-D (1e-4 -> 3e-5), and an
EPISODE-LEVEL PAIRED BASELINE: advantage = R(learned, key) - R(rule, key) with common random numbers (same episode
key; env randomness is st.key-driven and independent of the actor's sampling key), valid as a control variate because
it depends on exogenous randomness only.

  python -m optsearch.learn.ldel toy  OUT --site E5b_columbia --route control --N 4 --iters 3 --B 16
  python -m optsearch.learn.ldel bench OUT --site E5b_columbia --route ii --N 4 --B 32
"""
import argparse, functools, json, os, time, resource
import numpy as np
import jax
import jax.numpy as jnp
import optax

from optsearch.f1 import env as E
from optsearch.f0.policies import baseline_policy, init_pstate
from . import c3_routes as CR

H = 480
NA = 5
RULE, A_CONFIRM, A_RELAY, A_TRACK, A_RETURN = range(NA)
NF = 21
K_HOLD = 5               # minutes an action is held between re-decisions
RULE_BIAS = 2.5          # init logit of RULE: pi_BC(RULE) = e^2.5 / (e^2.5 + 4) = 0.75
MVE_D_LR = 1e-4


def features(S, obs, prm, ctx):
    """(N, NF) actor features. ctx = (psi_T or 0, fa_on) as arrays."""
    N = obs.xy.shape[0]
    t = obs.t.astype(jnp.float32)
    d = jnp.linalg.norm(obs.xy[:, None, :] - S.reg_xy[None], axis=2)
    d = jnp.where(S.valid[None], d, 1e9)
    reg = jnp.argmin(d, axis=1)
    trav = d / E.P.v_cruise
    txc = jnp.where(S.valid[None], trav + 1.0 / jnp.maximum(S.p_rb[1][None], 0.05), 1e9)
    tx = jnp.argmin(txc, axis=1)
    ar = jnp.arange(N)
    home = jnp.linalg.norm(obs.xy - S.base_xy[None], axis=1) / E.P.v_cruise
    act = obs.c_active
    mine = act & (obs.ack_id == obs.c_id)
    fresh = mine & ((obs.t - obs.ack_fix) <= prm.fresh_lag)
    hear = obs.hear & ~jnp.eye(N, dtype=bool)
    tm_link = jnp.max(jnp.where(hear, S.p_rb[1][reg][None, :], 0.0), axis=1)
    psiT, fa_on = ctx
    psi_rem = jnp.where(psiT > 0, jnp.clip((psiT - t) / jnp.maximum(psiT, 1.0), -1.0, 1.0), 1.0)
    f = [jnp.full(N, t / H), jnp.where(act, (obs.t - obs.c_fix_t) / 60.0, 0.0), jnp.clip(obs.c_llr, -10, 20) / 10.0,
         obs.c_nconf / 5.0, mine.astype(jnp.float32), jnp.where(mine, obs.ack_p, 0.0), fresh.astype(jnp.float32),
         obs.energy / E.P.endurance, obs.landed.astype(jnp.float32), obs.conn_base.astype(jnp.float32),
         S.p_rb[1][reg], S.p_rb[0][reg], home / 30.0, trav[ar, tx] / 30.0, S.p_rb[1][tx],
         hear.sum(1) / jnp.maximum(N - 1, 1), tm_link,
         jnp.full(N, psi_rem), jnp.full(N, S.mobile.astype(jnp.float32)), jnp.full(N, fa_on),
         jnp.full(N, S.rf[1].astype(jnp.float32))]
    return jnp.stack([jnp.asarray(x, jnp.float32) for x in f], 1), tx


def init_actor(key, hidden=64):
    k1, k2, k3 = jax.random.split(key, 3)
    g = lambda k, i, o, s: jax.random.normal(k, (i, o)) * s / np.sqrt(i)
    return dict(W1=g(k1, NF, hidden, 1.0), b1=jnp.zeros(hidden), W2=g(k2, hidden, hidden, 1.0), b2=jnp.zeros(hidden),
                W3=g(k3, hidden, NA, 0.01), b3=jnp.zeros(NA).at[RULE].set(RULE_BIAS))


def logits_of(th, x):
    h = jnp.tanh(x @ th["W1"] + th["b1"])
    h = jnp.tanh(h @ th["W2"] + th["b2"])
    return h @ th["W3"] + th["b3"]


LOGP_BC = jax.nn.log_softmax(jnp.zeros(NA).at[RULE].set(RULE_BIAS))   # the KL anchor pi_BC


@functools.lru_cache(maxsize=None)
def make_runner(N, H_, mode):
    """mode: 'rule' (always RULE: reproduces f1.rollout bitwise), 'sample', 'greedy'. Returns jitted
    f(S, keys(B,2), flags, prm, theta, skeys(B,2), ctx) -> dict(tau, t_conf, log: feats/act/logp/decide (B, H, N...))."""
    log = mode == "sample"

    def episode(S, key, flags, prm, th, skey, ctx):
        st = E.reset(key, S, N, flags)
        ps = init_pstate(N)
        c0 = (st, ps, jnp.zeros(N, jnp.int32), jnp.zeros(N, jnp.int32), -jnp.ones(N, jnp.int32))

        def body(c, k):
            st, ps, cur, t_next, last_id = c
            obs = E.observe(S, E.public_view(st))
            (typ, reg, alt), ps = baseline_policy(prm, S, obs, ps)
            if mode == "rule":
                st, info = E.step(S, st, E.Act(typ, reg, alt))
                return (st, ps, cur, t_next, last_id), None
            x, tx = features(S, obs, prm, ctx)
            ev = obs.c_active & (prm.relay_reg < 0)
            decide = ev & ((obs.c_id != last_id) | (obs.t >= t_next))
            lg = logits_of(th, x)
            a = jax.random.categorical(k, lg) if mode == "sample" else jnp.argmax(lg, -1)
            a = a.astype(jnp.int32)
            lp = jnp.take_along_axis(jax.nn.log_softmax(lg), a[:, None], 1)[:, 0]
            cur = jnp.where(decide, a, jnp.where(ev, cur, RULE))
            t_next = jnp.where(decide, obs.t + K_HOLD, t_next)
            last_id = jnp.where(ev, obs.c_id, -1)
            o = ev & (cur != RULE)
            typ = jnp.where(o & (cur == A_CONFIRM), E.CONFIRM, typ)
            typ = jnp.where(o & (cur == A_TRACK), E.TRACK, typ)
            typ = jnp.where(o & (cur == A_RETURN), E.RETURN, typ)
            typ = jnp.where(o & (cur == A_RELAY), E.RELAY, typ)
            reg = jnp.where(o & (cur == A_RELAY), tx, reg)
            alt = jnp.where(o & (cur == A_RELAY), 1, jnp.where(o, prm.alt_hold, alt))
            st, info = E.step(S, st, E.Act(jnp.asarray(typ, jnp.int32), jnp.asarray(reg, jnp.int32),
                                            jnp.asarray(alt, jnp.int32)))
            out = (x, a, lp, decide) if log else (decide,)
            return (st, ps, cur, t_next, last_id), out

        (st, *_), lg = jax.lax.scan(body, c0, jax.random.split(skey, H_))
        res = dict(tau=st.tau, t_conf=st.t_conf)
        if mode != "rule":
            res["n_dec"] = lg[-1].sum()
        if log:
            res.update(feats=lg[0], act=lg[1], logp=lg[2], decide=lg[3])
        return res

    return jax.jit(jax.vmap(episode, in_axes=(None, 0, None, None, None, 0, None)))


CR._RUNNER_CACHES.append(make_runner)


def run(S, N, keys, flags, prm, th, skeys, ctx, mode, chunk=64):
    f = make_runner(N, H, mode)
    outs = []
    for s in range(0, len(keys), chunk):
        o = f(S, jnp.asarray(keys[s:s + chunk]), flags, prm, th, jnp.asarray(skeys[s:s + chunk]), ctx)
        outs.append(jax.tree.map(np.asarray, o))
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def make_update(cfg):
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(cfg["lr"], eps=1e-5))

    def loss(th, feats, act, old_lp, w, adv):
        lg = logits_of(th, feats)                                   # (M, NA)
        ls = jax.nn.log_softmax(lg)
        lp = jnp.take_along_axis(ls, act[:, None], 1)[:, 0]
        r = jnp.exp(lp - old_lp)
        pg = -jnp.minimum(r * adv, jnp.clip(r, 1 - cfg["clip"], 1 + cfg["clip"]) * adv)
        p = jnp.exp(ls)
        kl = (p * (ls - LOGP_BC[None])).sum(-1)
        ent = -(p * ls).sum(-1)
        nd = jnp.maximum(w.sum(), 1.0)
        tot = ((pg + cfg["beta"] * kl - cfg["ent"] * ent) * w).sum() / nd
        return tot, ((pg * w).sum() / nd, (kl * w).sum() / nd, (ent * w).sum() / nd)

    @jax.jit
    def step(th, opt, batch):
        (l, aux), g = jax.value_and_grad(loss, has_aux=True)(th, *batch)
        u, opt = tx.update(g, opt, th)
        return optax.apply_updates(th, u), opt, aux

    return tx, step


def objective_scale(rc):
    return float(H) if rc.psi_T is None else 1.0


def train(S, N, flags, prm, rc, seed=0, iters=10, B=32, lr=0.3 * MVE_D_LR, beta=0.05, ent=0.0, clip=0.2, epochs=4,
          max_dec=None, log=print, progress=None):
    """KL-to-BC PPO with the episode-level paired baseline. Returns (theta, history)."""
    assert lr <= 0.3 * MVE_D_LR + 1e-12, "lr must be <= 0.3 x MVE-D"
    cfg = dict(lr=lr, beta=beta, ent=ent, clip=clip)
    ctx = (jnp.float32(rc.psi_T or 0), jnp.float32(E.P.fa_rate > 0))
    th = init_actor(jax.random.PRNGKey(1000 + seed))
    tx, step = make_update(cfg)
    opt = tx.init(th)
    key = jax.random.PRNGKey(seed)
    hist = []
    for it in range(iters):
        t0 = time.time()
        key, ke, ks = jax.random.split(key, 3)
        keys, skeys = np.asarray(jax.random.split(ke, B)), np.asarray(jax.random.split(ks, B))
        # site mixture (pilot): S / flags / prm may be LISTS (Static is itself a tuple), cycled per iteration (one site per batch)
        S_, fl_, pr_ = ((S[it % len(S)], flags[it % len(S)], prm[it % len(S)]) if isinstance(S, list)
                        else (S, flags, prm))
        ol = run(S_, N, keys, fl_, pr_, th, skeys, ctx, "sample")
        orl = run(S_, N, keys, fl_, pr_, th, skeys, ctx, "rule")      # paired baseline: same keys (CRN)
        Rl, Rr = -CR.J_obj(ol["tau"], rc), -CR.J_obj(orl["tau"], rc)
        A = (Rl - Rr) / objective_scale(rc)
        An = A / (A.std() + 1e-8) if A.std() > 0 else A
        # decisions at t >= tau* (r_a 50 m) cannot change the return (tau frozen at dispatch): dropped from gradients
        # (training-time mask only; provably policy-independent, like the plan's out-of-area masking)
        tau1 = np.where(ol["tau"][:, 1] < 0, H, ol["tau"][:, 1])
        w = (ol["decide"] & (np.arange(H)[None, :, None] < tau1[:, None, None])).astype(np.float32)   # (B, H, N)
        M = int(w.sum())
        if M > 0:
            sel = w.reshape(-1) > 0
            fe = ol["feats"].reshape(-1, NF)[sel]
            ac = ol["act"].reshape(-1)[sel]
            lp0 = ol["logp"].reshape(-1)[sel]
            ad = np.broadcast_to(An[:, None, None], w.shape).reshape(-1)[sel]
            if max_dec and M > max_dec:
                ix = np.random.default_rng(it).choice(M, max_dec, replace=False)
                fe, ac, lp0, ad = fe[ix], ac[ix], lp0[ix], ad[ix]
            batch = tuple(jnp.asarray(x) for x in (fe, ac, lp0, np.ones(len(ac), np.float32), ad))
            for _ in range(epochs):
                th, opt, aux = step(th, opt, batch)
            aux = [float(x) for x in aux]
        else:
            aux = [0.0, 0.0, 0.0]
        h = dict(it=it, J_learn=float(-Rl.mean()), J_rule=float(-Rr.mean()), adv_mean=float(A.mean()),
                 n_dec_all=int(ol["decide"].sum()),
                 var_R=float(Rl.var()), var_paired=float((Rl - Rr).var()), n_dec=M,
                 frac_override=float((ol["act"].reshape(-1)[w.reshape(-1) > 0] != RULE).mean()) if M else 0.0,
                 pg=aux[0], kl=aux[1], ent=aux[2], wall_s=time.time() - t0)
        hist.append(h)
        log(f"it {it}: J learn {h['J_learn']:.2f} rule {h['J_rule']:.2f} n_dec {M} override {h['frac_override']:.2f} "
            f"kl {h['kl']:.4f} var R {h['var_R']:.1f} paired {h['var_paired']:.1f} ({h['wall_s']:.1f} s)")
        if progress:
            progress(it + 1, iters, "ppo")
    return th, hist


def evaluate(S, N, flags, prm, rc, th, keys):
    ctx = (jnp.float32(rc.psi_T or 0), jnp.float32(E.P.fa_rate > 0))
    sk = np.asarray(jax.random.split(jax.random.PRNGKey(7), len(keys)))
    og = run(S, N, keys, flags, prm, th, sk, ctx, "greedy")
    orl = run(S, N, keys, flags, prm, th, sk, ctx, "rule")
    jl, jr = CR.J_obj(og["tau"], rc), CR.J_obj(orl["tau"], rc)
    d = jr - jl
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
    return dict(J_learned=float(jl.mean()), J_rule=float(jr.mean()), delta=float(d.mean()),
                delta_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=len(keys),
                n_dec=float(og["n_dec"].mean()))


def rule_config(w, N, name="sbd:0:s1"):
    """A fixed rule config by claims-style name arm:grid_idx:s{spd} (the C3 jobs pass the tuned best rule)."""
    from optsearch.f0.policies import arm_grid, make_config
    from optsearch.f1.policies import to_f1_flags
    arm, gi, spd = name.split(":")
    pp, fl = make_config(arm, arm_grid(arm, w.mobile)[int(gi)], w, N, w.mobile)
    return jax.tree.map(jnp.asarray, pp), jax.tree.map(jnp.asarray, to_f1_flags(fl, int(spd[1:])))


def cmd_toy(a):
    rc = CR.cell_cfg(a.route)
    out = os.path.join(a.out, f"{a.site}_{a.route}_N{a.N}")
    os.makedirs(out, exist_ok=True)
    with CR.fa_scope(rc):
        w, S = CR.build(a.site, rc)
        prm, fl = rule_config(w, a.N, a.rule)
        t0 = time.time()
        th, hist = train(S, a.N, fl, prm, rc, seed=a.seed, iters=a.iters, B=a.B, beta=a.beta)
        keys = np.asarray(jax.random.split(jax.random.PRNGKey(22), a.n_eval))
        ev = evaluate(S, a.N, fl, prm, rc, th, keys)
    res = dict(site=a.site, route=a.route, route_cfg=rc.as_dict(), N=a.N, rule=a.rule, iters=a.iters, B=a.B,
               beta=a.beta, lr=0.3 * MVE_D_LR, hist=hist, eval=ev, wall_s=time.time() - t0,
               max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, device=str(jax.devices()[0]))
    json.dump(res, open(os.path.join(out, "toy.json"), "w"), indent=1)
    print(json.dumps(ev))


def cmd_bench(a):
    """Env-minutes/s of the L-del wrapper on f1 (sample mode, with logging) vs the plain rule runner."""
    rc = CR.cell_cfg(a.route)
    with CR.fa_scope(rc):
        w, S = CR.build(a.site, rc)
        prm, fl = rule_config(w, a.N, a.rule)
        th = init_actor(jax.random.PRNGKey(0))
        ctx = (jnp.float32(rc.psi_T or 0), jnp.float32(E.P.fa_rate > 0))
        res = dict(site=a.site, route=a.route, N=a.N, B=a.B, device=str(jax.devices()[0]))
        for mode in ("rule", "sample"):
            ks = [np.asarray(jax.random.split(jax.random.PRNGKey(i), a.B)) for i in range(3)]
            t0 = time.time()
            o = run(S, a.N, ks[0], fl, prm, th, ks[1], ctx, mode, chunk=a.B)
            res[f"{mode}_compile_s"] = time.time() - t0
            t0 = time.time()
            o = run(S, a.N, ks[2], fl, prm, th, ks[1], ctx, mode, chunk=a.B)
            dt = time.time() - t0
            res[f"{mode}_env_min_per_s"] = a.B * H / dt
            if mode == "sample":
                res["n_dec_per_ep"] = float(o["n_dec"].mean())
        res["max_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"bench_{a.site}_{a.route}_N{a.N}.json"), "w"), indent=1)
    print(json.dumps(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["toy", "bench", "pilot"])
    ap.add_argument("out")
    ap.add_argument("--site", default="E5b_columbia")
    ap.add_argument("--route", default="control", choices=["control", "i", "ii", "iii", "v", "all"])
    ap.add_argument("--N", type=int, default=4)
    ap.add_argument("--rule", default="sbd:0:s1")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_eval", type=int, default=32)
    ap.add_argument("--sites", default="E5a_newriver,E5b_columbia,E2a_ncascades,E2b_olympic")   # pilot
    ap.add_argument("--seed_set", default="A", choices=["A", "B", "canary"])                   # pilot
    ap.add_argument("--episodes", type=int, default=60000)                                      # pilot: learner eps
    ap.add_argument("--n_tune", type=int, default=128)                                          # pilot: per site
    ap.add_argument("--mobile", default="fast")
    a = ap.parse_args()
    if a.cmd == "pilot":
        from .c3_pilot import cmd_pilot
        return cmd_pilot(a)
    {"toy": cmd_toy, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    main()
