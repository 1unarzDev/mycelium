"""MVE-D jobs (freeze: Docs/Research/optsearch/experiments/freeze/MVE-D.md). One job = one unit of work, resumable.

  python -m optsearch.learn.mve_d base  OUT --cell C            # rule arms: widened tuning (successive halving,
                                                                #   equal env-step budget) + eval of decoupled, best
                                                                #   simple rule, perfect-comm oracle twins
  python -m optsearch.learn.mve_d learn OUT --cell C --arm dec|cen --seed S   # teacher select -> BC -> PPO -> eval
  python -m optsearch.learn.mve_d bench OUT --cell C            # throughput probe (no results)
  python -m optsearch.learn.mve_d cells                         # list cell ids

Cells: E1a_smokies, E5b_columbia x {75 % hashimoto, 95 % fast} x N {16, 64}; r_a 50 m (index 1); F0-0.2 with all
realism flags on (rf = refix_canopy, imagery_dispatch, sublink), base 'clearing'; H = 480 min. No side channel in any
arm (flags.sbd = False) so every arm flies the same hardware.
Checkpoints: $CRANE_CHECKPOINT_DIR (else OUT/ckpt) -- params/opt/update index; env states are re-drawn on resume.
"""
import argparse, json, os, pickle, time, resource, hashlib
import numpy as np
import jax
import jax.numpy as jnp

if os.environ.get("CRANE_RUN_DIR") and not os.environ.get("MVED_ALLOW_CPU"):
    try:
        jax.config.update("jax_platforms", "cuda")   # fewer threads per process on crowded boxes (pthread limits)
    except Exception:
        pass
from optsearch.f0 import env as F
from optsearch.f0 import SIM_RELEASE
from optsearch.f0 import policies as PO
from optsearch.f0.rollout import run_batch, stack
from optsearch.f0.world import build_world
from . import ppo
from .f0_adapter import F0Adapter
from .f0_bc import make_bc_train

H = 480
RA = 1                                    # r_a = 50 m
RF = (True, True, True)
BASE = "clearing"
TUNE_KEY, EVAL_KEY, TEACH_KEY = 21, 22, 23
# design v1 (freeze 2026-12-01 16:45; superseded) and design v2 (amendment 2026-12-01 ~19:00, D0049): (site, area %,
# motion, N, base). v2 = where comms bind (imagery-gated dispatch x canopy base, E2b/E5b, N 16) + a clearing control.
SITES = ("E1a_smokies", "E5b_columbia")
REGIMES = ((75, "hashimoto"), (95, "fast"))
NS = (16, 64)
CELLS = {f"{s[:3]}_{a}{m[0]}_N{n}": (s, a, m, n, "clearing") for s in SITES for (a, m) in REGIMES for n in NS}
CELLS_V2 = {f"{s[:3]}_75{m[0]}_canopy_N16": (s, 75, m, 16, "canopy")
            for s in ("E2b_olympic", "E5b_columbia") for m in ("hashimoto", "fast")}
CELLS_V2["E5b_75h_clearing_N16"] = ("E5b_columbia", 75, "hashimoto", 16, "clearing")   # control (not binding)
CELLS.update(CELLS_V2)
# learner budget per seed (frozen): BC 2M + PPO 40M env steps
BC_STEPS, PPO_STEPS = 2_000_000, 40_000_000
RULE_BUDGET = 40_000_000                  # env steps of tuning rollouts per rule arm per cell (= one learner seed)
SH_STAGES = ((512, 32), (128, 128), (32, 512), (8, 2048), (2, 8192))   # 81 920 episodes x 480 = 39.3M env steps


def n_eval(N):
    return 384 if N <= 16 else 192


def geometry(N, Rp):
    """envs x steps per PPO update, sized for a 24 GB GPU (3090/4090 class)."""
    if N <= 16:
        return (128, 32) if Rp <= 176 else (64, 32)
    return (32, 32) if Rp <= 176 else (16, 32)


def world(cell):
    s, a, m, n, base = CELLS[cell]
    return build_world(s, a, m, rf=RF, base=base), n


def design(cell):
    return "v2" if cell in CELLS_V2 else "v1"


def families(cell):
    """Rule arms tuned per cell. v1: comm-aware decoupled (D) and the best simple rule pool (R); v2: R = {sbd, rtr}."""
    return FAMILIES if design(cell) == "v1" else {"rule": ("sbd", "rtr")}


def teacher_arms(cell):
    return ("decoupled", "rtr", "chain", "proid") if design(cell) == "v1" else ("sbd", "rtr")


def learner_sbd(cell):
    """v2: learned arms fly with the SBD side channel fitted (the hardware of the sbd rule); v1: no side channel."""
    return design(cell) == "v2"


def ckpt_dir(out):
    d = os.environ.get("CRANE_CHECKPOINT_DIR") or os.path.join(out, "ckpt")
    os.makedirs(d, exist_ok=True)
    return d


def summarize(tau, t_conf):
    """Per-episode outcome arrays -> metrics (r_a = 50 m)."""
    t = tau[:, RA].astype(float)
    found = t >= 0
    J = np.where(found, np.minimum(t, H), H)
    out = dict(J8h=float(J.mean()), J2h=float(np.minimum(J, 120).mean()), p_found=float(found.mean()),
               t_found_mean=float(J[found].mean()) if found.any() else None)
    for h in (30, 60, 120):
        out[f"psi{h}"] = float(np.where(found, 2.0 ** (-J / h), 0.0).mean())
    det = t_conf >= 0
    out["lat_det"] = float((J[det] - t_conf[det]).mean()) if det.any() else None
    out["p30_det"] = float((found[det] & (J[det] - t_conf[det] <= 30)).mean()) if det.any() else None
    return out


# ------------------------------------------------------------------------------------------------- rule arms
FAMILIES = {"decoupled": ("decoupled",), "rule": ("rtr", "chain", "proid")}


def rule_space(arm, w, N, rng, grid_first=True, n=64):
    """Widened config space of one F0 rule arm: the MVE-A 4-point grid first, then random draws."""
    mob = w.mobile
    out = []
    if grid_first:
        for g in PO.arm_grid(arm, mob):
            pp, fl = PO.make_config(arm, g, w, N, mob)
            out.append((dict(arm=arm, **g), pp, fl))
    while len(out) < n:
        m = int(rng.choice([2, 3, 4]))
        g = dict(m=m, alt_s=int(rng.integers(2)))
        if arm == "chain":
            g = dict(fr=float(rng.choice([0.125, 0.25, 0.5])), thr=float(rng.choice([0.4, 0.5, 0.6, 0.7])))
        if arm == "decoupled":
            g = dict(fr=float(rng.choice([0.0625, 0.125, 0.25, 0.5])), beta=float(rng.choice([0.25, 0.5, 1.0, 2.0])))
        pp, fl = PO.make_config(arm, g, w, N, mob)
        ext = dict(m=m, m_max=int(rng.choice([m + 1, m + 3, m + 5])), alt_s=int(rng.integers(2)),
                   T_dw=float(rng.choice([6.0, 12.0, 24.0])), hold_W=int(rng.choice([5, 10, 20])))
        if arm == "rtr":
            ext["alt_hold"] = ext["alt_s"]
        else:
            ext["alt_hold"] = int(rng.integers(2))
        if mob:
            ext["fresh_lag"] = int(rng.choice([3, 5, 10]))
        if arm == "decoupled":
            ext["deliver"] = int(rng.choice([1, 2]))
        pp = pp._replace(**{k: np.asarray(v, dtype=np.asarray(getattr(pp, k)).dtype) for k, v in ext.items()})
        out.append(({"arm": arm, **g, **ext}, pp, fl))
    return out[:n]


def chunk_for(N, Rp):
    return int(max(4, min(1024, 1.2e9 // ((N + 1) * N * Rp * 4 * 8))))   # <= ~6 GB peak on a 16 GB card


def rollouts(S, N, cfgs, keys, perfect=False, own_flags=True):
    """Run every config on every key (CRN). Returns tau (C, B, NR), t_conf (C, B). own_flags: each config keeps its
    own Flags (v2: the sbd arm has the side channel fitted); perfect=True forces all links up (oracle twin)."""
    B = len(keys)
    fls = [F.Flags(perfect=np.asarray(perfect or bool(c[2].perfect)), sbd=np.asarray(bool(c[2].sbd)))
           if own_flags else F.Flags(perfect=np.asarray(perfect), sbd=np.asarray(False)) for c in cfgs]
    K = np.concatenate([keys] * len(cfgs))
    o = run_batch(S, N, K, stack([fl for fl in fls for _ in range(B)]), stack([c[1] for c in cfgs for _ in range(B)]), H,
                  chunk=chunk_for(N, S.reg_xy.shape[0]))
    return o["tau"].reshape(len(cfgs), B, -1), o["t_conf"].reshape(len(cfgs), B)


def J_of(tau):
    t = tau[..., RA]
    return np.where(t >= 0, np.minimum(t, H), H).astype(float)


def successive_halving(S, N, cfgs, log):
    keys_all = np.asarray(jax.random.split(jax.random.PRNGKey(TUNE_KEY), SH_STAGES[-1][1]))
    alive = list(range(len(cfgs)))
    steps = 0
    hist = []
    for n_keep, n_ep in SH_STAGES:
        alive = alive[:n_keep] if len(alive) >= n_keep else alive
        tau, _ = rollouts(S, N, [cfgs[i] for i in alive], keys_all[:n_ep])
        steps += len(alive) * n_ep * H
        J = J_of(tau).mean(1)
        order = np.argsort(J)
        hist.append(dict(n_cfg=len(alive), n_ep=n_ep, J_best=float(J[order[0]]), J_med=float(np.median(J))))
        log(f"  SH stage {len(alive)}x{n_ep}: best {J[order[0]]:.1f} median {np.median(J):.1f}")
        alive = [alive[i] for i in order]
    return alive[0], steps, hist


def cmd_base(a):
    w, N = world(a.cell)
    S = F.to_static(w)
    out = os.path.join(a.out, a.cell)
    os.makedirs(out, exist_ok=True)
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    rng = np.random.default_rng(1234)
    global SH_STAGES
    if a.sh_scale != 1.0:
        SH_STAGES = tuple((c, max(4, int(e * a.sh_scale))) for c, e in SH_STAGES)
    sel, tune = {}, {}
    pools = {}
    FAM = families(a.cell)
    for fam, arms in FAM.items():               # configs drawn for BOTH families in a fixed order (same pools
        per = SH_STAGES[0][0] // len(arms)       # whether the job runs one family or both)
        cfgs = [c for arm in arms for c in rule_space(arm, w, N, rng, n=per)]
        # interleave arms so the first SH cut is not ordered by arm
        pools[fam] = [cfgs[i * per + j] for j in range(per) for i in range(len(arms))]
    fams = list(FAM) if a.family == "all" else [a.family]
    for fam in fams:
        cfgs = pools[fam]
        best, steps, hist = successive_halving(S, N, cfgs, log)
        sel[fam] = cfgs[best]
        tune[fam] = dict(steps=steps, sh=hist, cfg=cfgs[best][0])
        log(f"{a.cell} {fam}: selected {cfgs[best][0]} ({steps / 1e6:.1f}M tuning steps)")
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(a.eval_key), a.n_eval or n_eval(N)))
    ev = {}
    for fam in fams:
        tau, tc = rollouts(S, N, [sel[fam]], keys)
        taup, tcp = rollouts(S, N, [sel[fam]], keys, perfect=True)
        ev[fam] = dict(tau=tau[0], t_conf=tc[0])
        ev[f"oracle_{fam}"] = dict(tau=taup[0], t_conf=tcp[0])
    sfx = "" if a.family == "all" else f"_{a.family}"
    np.savez_compressed(os.path.join(out, f"base_eval{sfx}.npz"),
                        **{f"{k}|{f}": v[f] for k, v in ev.items() for f in ("tau", "t_conf")})
    res = dict(cell=a.cell, cell_def=CELLS[a.cell], sim_release=SIM_RELEASE, rf=RF, base=CELLS[a.cell][4], H=H,
               r_a_idx=RA, design=design(a.cell),
               eval_key=a.eval_key, sh_stages=SH_STAGES,
               tune=tune, eval={k: summarize(v["tau"], v["t_conf"]) for k, v in ev.items()},
               n_eval=n_eval(N), wall_s=time.time() - t0)
    json.dump(res, open(os.path.join(out, f"base{sfx}.json"), "w"), indent=1, default=float)
    log(json.dumps(res["eval"]))


# ------------------------------------------------------------------------------------------------- learned arms
def select_teacher(S, w, N, cell=None):
    """BC teacher: the best of the MVE-A grids of decoupled/rtr/chain/proid on a small teacher block (deterministic)."""
    cfgs = [(dict(arm=arm, **g), *PO.make_config(arm, g, w, N, w.mobile))
            for arm in (teacher_arms(cell) if cell else ("decoupled", "rtr", "chain", "proid"))
            for g in PO.arm_grid(arm, w.mobile)]
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(TEACH_KEY), 64))
    tau, _ = rollouts(S, N, cfgs, keys)
    J = J_of(tau).mean(1)
    i = int(np.argmin(J))
    return cfgs[i], float(J[i]), len(cfgs) * 64 * H


def eval_policy(env, S, params, keys, greedy=True):
    """Full-horizon rollouts (F0 freezes tau after dispatch) on the given episode keys; returns tau, t_conf."""
    dims, spec = env.spec.action_dims, env.spec
    from . import nets

    def episode(key, p, S_):
        st, obs = env.reset(key, S_)

        def body(c, k):
            st, obs = c
            logits = nets.actor_apply(p["actor"], obs.actor, spec)
            act = nets.greedy(logits, dims) if greedy else nets.sample(k, logits, dims)
            ns, nobs, *_ = env.step(st, act, k, S_)
            return (ns, nobs), None

        (st, _), _ = jax.lax.scan(body, (st, obs), jax.random.split(key, H))
        return st.f0.tau, st.f0.t_conf

    f = jax.jit(jax.vmap(episode, in_axes=(0, None, None)))      # params and S as arguments, not constants
    outs = []
    for i in range(0, len(keys), 32):
        t0 = time.time()
        outs.append(jax.block_until_ready(f(jnp.asarray(keys[i:i + 32]), params, S)))
        print(f"eval batch {i // 32 + 1}/{(len(keys) + 31) // 32}: {time.time() - t0:.1f} s", flush=True)
        progress(i // 32 + 1, (len(keys) + 31) // 32, "eval")
    return np.concatenate([np.asarray(o[0]) for o in outs]), np.concatenate([np.asarray(o[1]) for o in outs])


PART = 90 * 2 ** 20      # artifact upload limit is 95 MB per file


def progress(done, total, phase=""):
    """Liveness for the cluster guard: $CRANE_RUN_DIR/progress.json ({done, total}) + an RC-PROGRESS log line."""
    _LAST[0] = time.time()
    _arm_native_watchdog()
    d = {"done": int(done), "total": int(total), "phase": phase}
    print("RC-PROGRESS " + json.dumps(d), flush=True)
    rd = os.environ.get("CRANE_RUN_DIR")
    if rd:
        try:
            with open(os.path.join(rd, "progress.json.tmp"), "w") as f:
                json.dump(d, f)
            os.replace(os.path.join(rd, "progress.json.tmp"), os.path.join(rd, "progress.json"))
        except OSError:
            pass


def save_state(state, ck, out, name, export=False):
    """Local checkpoint ($CRANE_CHECKPOINT_DIR, restored on a retry of the same job); with export=True also split into
    <90 MB parts under OUT/chain/ (uploaded as artifacts; the relay turns them into the next segment's dataset)."""
    b = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
    with open(ck + ".tmp", "wb") as f:
        f.write(b)
    os.replace(ck + ".tmp", ck)
    if export:
        d = os.path.join(out, "chain")
        os.makedirs(d, exist_ok=True)
        for i in range(0, len(b), PART):
            with open(os.path.join(d, f"{name}.part{i // PART:03d}"), "wb") as f:
                f.write(b[i:i + PART])


def load_state(ck, resume_from, name):
    if os.path.exists(ck):
        return pickle.load(open(ck, "rb"))
    if resume_from:
        import glob
        parts = sorted(glob.glob(os.path.join(resume_from, "**", f"{name}.part*"), recursive=True))
        if not parts:
            raise SystemExit(f"--resume_from {resume_from}: no {name}.part* found")
        return pickle.loads(b"".join(open(p, "rb").read() for p in parts))
    return {}


_LAST = [time.time()]
STALL_S = float(os.environ.get("MVED_STALL_S", "1500"))


def _arm_native_watchdog():
    """faulthandler's timer runs in a native thread: it dumps all Python stacks and _exits even when a C call holds
    the GIL (os-mve-d-9: the Python-level watchdog never fired). Re-armed on every progress() call."""
    import faulthandler, sys
    faulthandler.dump_traceback_later(STALL_S, repeat=False, file=sys.stderr, exit=True)


def _watchdog():
    """Hang guard (os-mve-d-6/7/8 learner jobs went silent on rented boxes): if no progress() call for STALL_S
    seconds, dump every thread's Python stack to the log and exit 3, so the job ends with evidence instead of
    holding a GPU slot for hours."""
    import faulthandler, sys, threading

    def run():
        while True:
            time.sleep(30)
            if time.time() - _LAST[0] > STALL_S:
                print(f"WATCHDOG: no progress for {STALL_S:.0f} s; stacks follow", file=sys.stderr, flush=True)
                faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                sys.stderr.flush()
                os._exit(3)
    threading.Thread(target=run, daemon=True, name="mved-watchdog").start()
    _arm_native_watchdog()


def cmd_learn(a):
    _watchdog()
    w, N = world(a.cell)
    S = F.to_static(w)
    out = os.path.join(a.out, a.cell)
    os.makedirs(out, exist_ok=True)
    tag = f"{a.arm}_s{a.seed}"
    log = lambda s: print(f"[{a.cell} {tag}] {s}", flush=True)
    obs_mode = {"dec": "local", "cen": "central"}[a.arm]
    envs, T = (a.envs, a.T) if a.envs else geometry(N, w.Rp)
    bc_steps = a.bc_steps if a.bc_steps is not None else BC_STEPS
    ppo_steps = a.steps if a.steps is not None else PPO_STEPS
    env = F0Adapter(N, w.Rp, H=H, obs_mode=obs_mode, macro=False, cand_k=48, sbd=learner_sbd(a.cell))
    cd = ckpt_dir(out)
    ck = os.path.join(cd, f"{a.cell}_{tag}.pkl")
    t0 = time.time()
    res = dict(cell=a.cell, cell_def=CELLS[a.cell], arm=a.arm, seed=a.seed, sim_release=SIM_RELEASE, rf=RF,
               base=CELLS[a.cell][4], design=design(a.cell), sbd=learner_sbd(a.cell), envs=envs, T=T,
               bc_steps=bc_steps, ppo_steps=ppo_steps, eval_key=a.eval_key)
    state = load_state(ck, a.resume_from, f"{a.cell}_{tag}")
    if state:
        log(f"resumed: ppo_done {state.get('ppo_done', 0)}, segment {state.get('segment', 0)}")
    state["segment"] = state.get("segment", 0) + 1
    # ---- teacher + BC ----
    if "bc_params" not in state:
        progress(0, 1, "teacher")
        teacher, Jt, tsteps = select_teacher(S, w, N, a.cell)
        progress(1, 3, "bc")
        log(f"teacher {teacher[0]} J {Jt:.1f}")
        bcfg = ppo.PPOConfig(num_envs=envs, num_steps=T, hidden=a.hidden, reward_scale=0.01, lr=1e-3,
                             epochs=2, minibatches=4)
        nb = max(1, bc_steps // (envs * T))
        envb = F0Adapter(N, w.Rp, H=H, obs_mode=obs_mode, macro=False, cand_k=48, sbd=learner_sbd(a.cell))
        # S and the teacher params are jit ARGUMENTS, never closure constants: closing over the 10 MB link tables made
        # XLA constant-fold for hours on the rented boxes' slow CPUs (os-mve-d-6 / -7 hangs)
        bc = jax.jit(lambda key, S_, pp_: make_bc_train(envb, S_, pp_, bcfg, nb)(key))
        tb = time.time()
        bcp, bm = jax.block_until_ready(bc(jax.random.PRNGKey(100 + a.seed), S, jax.tree.map(jnp.asarray, teacher[1])))
        state.update(bc_params=jax.tree.map(np.asarray, bcp), teacher=teacher[0], teacher_J=Jt, teacher_steps=tsteps,
                     bc=dict(updates=nb, wall_s=time.time() - tb,
                             **{k: np.asarray(v)[[0, -1]].round(4).tolist() for k, v in bm.items()}))
        pickle.dump(state, open(ck, "wb"))
        log(f"BC done {state['bc']}")
    # ---- PPO (chunked, checkpointed) ----
    cfg = ppo.PPOConfig(num_envs=envs, num_steps=T, total_steps=ppo_steps, hidden=a.hidden, reward_scale=0.01,
                        lr=a.lr, gae_lambda=0.99, minibatches=4, epochs=4)
    tr = ppo.make_train(env, S, cfg, warm_start=jax.tree.map(jnp.asarray, state["bc_params"]))
    n_up = tr.n_updates
    run_ = jax.jit(lambda c, idx, S_: ppo.make_train(env, S_, cfg).run(c, idx))   # S as argument (see BC note)
    run = lambda c, idx: run_(c, idx, S)
    i0 = state.get("ppo_done", 0)
    # the full PPO carry (params, opt, env states, obs, episode counters, key) is checkpointed, so a resumed chain
    # is bitwise the same computation as an uninterrupted run (tests/test_learn_chain.py)
    carry = jax.tree.map(jnp.asarray, state["carry"]) if "carry" in state else tr.init(jax.random.PRNGKey(a.seed))
    curve = state.get("curve", [])
    chunk = max(1, min(n_up, a.chunk))
    tp = time.time()
    steps_this, n_this, t_chunk = 0, 0, 0.0
    t_saved = time.time()
    while i0 < n_up:
        if a.max_updates_job and n_this >= a.max_updates_job or \
                a.wall_budget_s and (time.time() - t0) + 1.3 * t_chunk > a.wall_budget_s:
            state.update(params=jax.tree.map(np.asarray, carry[0]), carry=jax.tree.map(np.asarray, carry),
                         ppo_done=i0, curve=curve)
            save_state(state, ck, out, f"{a.cell}_{tag}", export=True)
            json.dump(dict(chain_done=0, ppo_done=i0, n_updates=n_up, segment=state["segment"],
                           env_steps_per_s=steps_this / max(time.time() - tp, 1e-9)),
                      open(os.path.join(out, f"chain_{tag}.metrics.json"), "w"))
            log(f"segment {state['segment']} stops at {i0}/{n_up} updates (budget); checkpoint exported")
            return
        n = min(chunk, n_up - i0, a.max_updates_job - n_this if a.max_updates_job else n_up)
        tc0 = time.time()
        carry, m = run(carry, jnp.arange(i0, i0 + n))
        jax.block_until_ready(carry[0])
        t_chunk = time.time() - tc0
        i0 += n
        n_this += n
        steps_this += n * envs * T
        curve += np.asarray(m["ep_len"]).tolist()
        if time.time() - t_saved > 480 or i0 >= n_up:      # checkpoint at most every 8 min (35 MB at N16)
            state.update(params=jax.tree.map(np.asarray, carry[0]), carry=jax.tree.map(np.asarray, carry),
                         ppo_done=i0, curve=curve)
            save_state(state, ck, out, f"{a.cell}_{tag}")
            t_saved = time.time()
        el = time.time() - tp
        progress(i0 + 2, n_up + 3, "ppo")
        log(f"PPO {i0}/{n_up} updates, {steps_this / max(el, 1e-9):.0f} env-steps/s, "
            f"ep_len(last) {np.nanmean(curve[-n:]):.1f}")
    ppo_wall = time.time() - tp
    # ---- eval on the frozen eval block (CRN with the rule arms) ----
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(a.eval_key), a.n_eval or n_eval(N)))
    params = jax.tree.map(jnp.asarray, state["params"])
    progress(0, 1, "eval-compile")
    tau, tc = eval_policy(env, S, params, keys)
    taub, tcb = eval_policy(env, S, jax.tree.map(jnp.asarray, state["bc_params"]), keys)
    np.savez_compressed(os.path.join(out, f"learn_{tag}.npz"), tau=tau, t_conf=tc, bc_tau=taub, bc_t_conf=tcb,
                        curve=np.asarray(curve, float))
    res.update(teacher=state["teacher"], teacher_J=state["teacher_J"], teacher_steps=state["teacher_steps"],
               bc=state["bc"], n_updates=n_up, ppo_wall_s=ppo_wall, env_steps_per_s=steps_this / max(ppo_wall, 1e-9),
               eval=summarize(tau, tc), eval_bc=summarize(taub, tcb), n_eval=len(keys), wall_s=time.time() - t0,
               max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
               curve_last=float(np.nanmean(curve[-max(1, n_up // 10):])) if curve else None)
    res["segments"] = state["segment"]
    json.dump(res, open(os.path.join(out, f"learn_{tag}.json"), "w"), indent=1, default=float)
    json.dump(dict(chain_done=1, ppo_done=i0, n_updates=n_up, segment=state["segment"]),
              open(os.path.join(out, f"chain_{tag}.metrics.json"), "w"))
    log(json.dumps(res["eval"]))


def cmd_bench(a):
    """Throughput probe: PPO update rate (after compile) and rule-rollout rate for one cell."""
    w, N = world(a.cell)
    S = F.to_static(w)
    envs, T = (a.envs, a.T) if a.envs else geometry(N, w.Rp)
    env = F0Adapter(N, w.Rp, H=H, obs_mode="local", macro=False, cand_k=48, sbd=learner_sbd(a.cell))
    cfg = ppo.PPOConfig(num_envs=envs, num_steps=T, total_steps=envs * T * 4, hidden=a.hidden, reward_scale=0.01)
    tr = ppo.make_train(env, S, cfg)
    run_ = jax.jit(lambda c, idx, S_: ppo.make_train(env, S_, cfg).run(c, idx))
    run = lambda c, idx: run_(c, idx, S)
    carry = tr.init(jax.random.PRNGKey(0))
    t0 = time.time()
    carry, _ = run(carry, jnp.arange(0, 2))
    jax.block_until_ready(carry[0])
    tc = time.time() - t0
    t0 = time.time()
    carry, _ = run(carry, jnp.arange(2, 4))
    jax.block_until_ready(carry[0])
    dt = time.time() - t0
    ppo_rate = 2 * envs * T / dt
    rule_rate = None
    if not a.no_rule:
        arm0 = teacher_arms(a.cell)[0]
        pp, fl = PO.make_config(arm0, PO.arm_grid(arm0, w.mobile)[0], w, N, w.mobile)
        B = max(8, min(256, chunk_for(N, w.Rp)))
        keys = np.asarray(jax.random.split(jax.random.PRNGKey(0), B))
        rollouts(S, N, [(None, pp, fl)], keys)
        t0 = time.time()
        rollouts(S, N, [(None, pp, fl)], keys)
        rule_rate = B * H / (time.time() - t0)
    res = dict(cell=a.cell, N=N, Rp=w.Rp, envs=envs, T=T, compile_s=tc, ppo_env_steps_per_s=ppo_rate,
               rule_env_steps_per_s=rule_rate, max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
               device=str(jax.devices()[0]))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"bench_{a.cell}.json"), "w"), indent=1)
    print(json.dumps(res), flush=True)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["base", "learn", "bench", "cells"])
    ap.add_argument("out", nargs="?", default=".")
    ap.add_argument("--cell")
    ap.add_argument("--arm", default="dec")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bc_steps", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--envs", type=int, default=0)
    ap.add_argument("--T", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--no_rule", action="store_true")
    ap.add_argument("--eval_key", type=int, default=EVAL_KEY)   # canary / tests use a non-frozen block
    ap.add_argument("--n_eval", type=int, default=0)
    ap.add_argument("--sh_scale", type=float, default=1.0)      # canary only: scale SH episode counts
    ap.add_argument("--family", default="all", choices=["all", "decoupled", "rule"])   # base: split per arm
    ap.add_argument("--resume_from", default="")                # chain: dir holding the previous segment's parts
    ap.add_argument("--wall_budget_s", type=float, default=0.0) # chain: stop + export before this job wall time
    ap.add_argument("--max_updates_job", type=int, default=0)   # tests: deterministic segment length
    return ap


def default_args(cmd, out, **kw):
    """argparse.Namespace with every CLI default (for in-process callers: canary, tests), then kw overrides."""
    a = build_parser().parse_args([cmd, out])
    for k, v in kw.items():
        if not hasattr(a, k):
            raise AttributeError(f"unknown option {k}")
        setattr(a, k, v)
    return a


def main():
    a = build_parser().parse_args()
    if a.cmd == "cells":
        print("\n".join(CELLS))
        return
    {"base": cmd_base, "learn": cmd_learn, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    main()
