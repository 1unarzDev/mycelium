"""Expert data for distillation (SYSTEM §5 "Learning (expert iteration)"; W22 12-07, round r0).

Teacher: the rollout planner ro_xcraq (RolloutPlanner with VARIANTS['ro_xcraq']: above-canopy transit, censored
mission-length J, role rollout, abort pricing, review-queue model) over the rule's knobs: the frozen tune's
best_mean_prm (results/tune/frozen/rule_best.json) when present, else tune_rule defaults. It runs as
plan.distill.ExpertRollout, which logs per search decision the candidate features, rollout J per candidate and its
choice (the executed action is unchanged).

Missions = the tuning generator's convention: 3 searchers + 1 relay, 3 h, blank (World(blank=True): obj_rb is the
primary objective), the 6 dev forests by seed % 6, base 1.5 km from the IPP when (seed // 6) % 2, World default
clutter (v1.1, s_p 0.8), conditions drawn per seed. Seeds 50000.. (disjoint from tuning 200000.. and evaluation
600000-900000..). Each mission writes <out>/m_<seed>.npz (rerun skips finished missions); --merge collects them into
<out>/expert_<round>.npz (symlinked at results/learn/expert_<round>.npz).

  python results/scripts/gen_expert_data.py --n 8 --procs 8 [--out /data/optsearch/learn/r0] [--round r0] [--prm f]
  python results/scripts/gen_expert_data.py --merge --out /data/optsearch/learn/r0"""
import argparse, glob, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from _pool import pmap, _site                                       # noqa: E402
import tune_rule as T                                               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = os.path.join(HERE, "..", "tune", "frozen", "rule_best.json")


def knobs(path=None, fam="rule"):
    """tuned knobs of family fam (best_mean_prm of the frozen tune) if present, else the hand-set defaults."""
    f = path or FROZEN.replace("rule_best", f"{fam}_best")
    if os.path.exists(f):
        return json.load(open(f))["best_mean_prm"], os.path.abspath(f)
    return T.defaults(T.space(fam)), "tune_rule.defaults"


def job(a):
    seed, prm, out, tmax, variant, ptrue, jit_k, dag = a[:8]
    tkw = dict(a[8]) if len(a) > 8 else {}                 # extra teacher kwargs (e.g. abort_e_back=True), over the variant
    f = os.path.join(out, f"m_{seed}.npz")
    if os.path.exists(f):
        z = np.load(f, allow_pickle=False)
        return json.loads(str(z["summary"]))
    from optsearch.sim import engine as E
    from optsearch.plan import rollout as RO, distill as DL, respond as RS
    import _pool
    keep = int(os.environ.get("OPTSEARCH_KEEP_SITES", "1"))       # per-worker site caches kept (RAM)
    sid_now = T.SITES[seed % len(T.SITES)]
    for k in [k for k in _pool._SITE if k != sid_now][:max(len(_pool._SITE) - keep + (sid_now not in _pool._SITE), 0)]:
        _pool._SITE.pop(k)
    from optsearch.world import detect as D
    from optsearch.belief import grid as GR
    RS.P_TRUE_MODEL = ptrue if isinstance(ptrue, str) else ptrue[0]    # finals pipeline: v2, LEAD_VALUE on, memory off,
    RS.LEAD_VALUE = bool(ptrue[1]) if not isinstance(ptrue, str) else False   # recheck off (same for every family)
    RS.REV_MEMORY_M = None; GR.RECHECK_REJECTED = False
    D.set_threshold(prm.get("thr", 0.25)); D.FA_SCALE = 1.0
    sid = T.SITES[seed % len(T.SITES)]
    remote = (seed // len(T.SITES)) % 2
    team = [E.DroneSpec() for _ in range(3)] + [E.DroneSpec(role="relay")]
    w = E.World(_site(sid), team, seed=seed, t_max=tmax, blank=True, **({"ipp_offset": (1500.0, 0.0)} if remote else {}))
    kw = {**{k: v for k, v in prm.items() if k != "thr"}, **RO.VARIANTS[variant], **tkw}
    base = tkw.pop("_base", None) if tkw else None
    if base:                                 # role decisions over a base family (RoleOver), roles only
        rdag = tkw.pop("_role_dagger", None)
        if rdag:                             # role DAgger: the learned role scorer acts w.p. 1 - beta, the teacher labels
            P = DL.DaggerRoleOver(DL.make_base(base, prm), rdag["model"], beta=rdag["beta"], dseed=seed,
                                  **{**DL._shared_kw(prm), **tkw})
        else:
            P = DL.ExpertRoleOver(DL.make_base(base, prm), **{**DL._shared_kw(prm), **tkw})
    elif dag:                                # DAgger: the learned policy acts (prob 1 - beta), the teacher labels
        P = DL.DaggerRollout(model=dag["model"], beta=dag["beta"], delta=dag["delta"], dseed=seed, jit_k=jit_k, **kw)
    else:
        P = DL.ExpertRollout(jit_k=jit_k, **kw)
    dec_t = []
    real = P._search

    def spy(w_, i):
        t0 = time.perf_counter()
        real(w_, i)
        dec_t.append(time.perf_counter() - t0)
    P._search = spy
    t0 = time.perf_counter()
    r = w.run(P)
    wall = time.perf_counter() - t0
    L = P.dlog
    K = max([len(d["J"]) for d in L] or [1])
    n = len(L)
    X = np.zeros((n, K, DL.NF), np.float32); J = np.full((n, K), np.nan); mask = np.zeros((n, K), bool)
    Jj = np.full((n, K, max(jit_k, 1)), np.nan)
    for k, d in enumerate(L):
        m = len(d["J"]); X[k, :m] = d["X"]; J[k, :m] = d["J"]; mask[k, :m] = True
        if d.get("Jj") is not None:
            Jj[k, :m] = d["Jj"]
    summ = dict(seed=seed, site=sid, remote=remote, n_dec=n, wall=wall, dec_mean=float(np.mean(dec_t)) if dec_t else 0.0,
                obj_rb=float(r["obj_rb"]), pos_T=float(r["pos_T"]), etd_rb=float(r["etd_rb"]),
                obj_act_rb=float(r.get("obj_act_rb", np.nan)), lost=int(r["lost"]), fd=int(r["false_dispatch"]),
                role_flips=sum(1 for q in getattr(P, "role_log", []) if q.get("chosen") is not None),
                p_base=float(np.mean([d["choice"] == 0 for d in L])) if L else float("nan"),
                p_acted_expert=float(np.mean([d.get("acted", d["choice"]) == d["choice"] for d in L])) if L else float("nan"))
    RL = getattr(P, "rlog", [])                  # role decisions (relay <-> searcher): keep + flips
    KR = max([len(d["J"]) for d in RL] or [1])
    RX = np.zeros((len(RL), KR, DL.NRF), np.float32); RJ = np.full((len(RL), KR), np.nan)
    for k, d in enumerate(RL):
        RX[k, :len(d["J"])] = d["X"]; RJ[k, :len(d["J"])] = d["J"]
    rol = dict(RX=RX, RJ=RJ, Rchoice=np.array([d["choice"] for d in RL], np.int16), Rt=np.array([d["t"] for d in RL]))
    tmp = f + f".{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, X=X, J=J, Jj=Jj, mask=mask, choice=np.array([d["choice"] for d in L], np.int16),
                        t=np.array([d["t"] for d in L]), i=np.array([d["i"] for d in L], np.int8),
                        pos_now=np.array([d["pos_now"] for d in L]), dec_s=np.array(dec_t[:n] if len(dec_t) >= n else
                                                                                     dec_t + [np.nan] * (n - len(dec_t))),
                        cands=json.dumps([d["cands"] for d in L]), summary=json.dumps(summ),
                        knobs=json.dumps(prm), feats=json.dumps(DL.FEATS), rfeats=json.dumps(DL.RFEATS), **rol)
    os.replace(tmp, f)
    return summ


def merge(out, rnd):
    from optsearch.plan import distill as DL
    fs = sorted(glob.glob(os.path.join(out, "m_*.npz")))
    zs = [np.load(f, allow_pickle=False) for f in fs]
    zall = zs
    zs = [z for z in zs if len(z["choice"])]
    K = max([z["X"].shape[1] for z in zs] or [1])
    JK = max((z["Jj"].shape[2] if "Jj" in z.files else 1) for z in zs)
    cat = {k: [] for k in ("X", "J", "Jj", "mask", "choice", "t", "i", "pos_now", "dec_s", "seed", "site", "remote",
                           "obj_rb", "pos_T", "obj_act_rb")}
    summ = []
    for z in zs:
        s = json.loads(str(z["summary"])); summ.append(s)
        n, k = z["X"].shape[:2]
        X = np.zeros((n, K, DL.NF), np.float32); X[:, :k] = z["X"]
        J = np.full((n, K), np.nan); J[:, :k] = z["J"]
        M = np.zeros((n, K), bool); M[:, :k] = z["mask"]
        cat["X"].append(X); cat["J"].append(J); cat["mask"].append(M)
        jj = z["Jj"] if "Jj" in z.files else np.full((n, k, 1), np.nan)
        Jj = np.full((n, K, JK), np.nan); Jj[:, :k, :jj.shape[2]] = jj[:, :, :JK]
        cat["Jj"].append(Jj)
        for c in ("choice", "t", "i", "pos_now", "dec_s"):
            cat[c].append(z[c])
        for c in ("seed", "site", "remote", "obj_rb", "pos_T", "obj_act_rb"):
            cat[c].append(np.full(n, s[c]))
    arr = {k: (np.concatenate(v) if v else np.zeros((0,))) for k, v in cat.items()}
    zr = [z for z in zall if "RX" in z.files and len(z["Rchoice"])]
    if zr:                                       # role decisions
        KR = max(z["RX"].shape[1] for z in zr)
        RX, RJ, RC, RS = [], [], [], []
        for z in zr:
            n, k = z["RX"].shape[:2]
            a = np.zeros((n, KR, DL.NRF), np.float32); a[:, :k] = z["RX"]; RX.append(a)
            b = np.full((n, KR), np.nan); b[:, :k] = z["RJ"]; RJ.append(b)
            RC.append(z["Rchoice"]); RS.append(np.full(n, json.loads(str(z["summary"]))["seed"]))
        arr.update(RX=np.concatenate(RX), RJ=np.concatenate(RJ), Rchoice=np.concatenate(RC), Rseed=np.concatenate(RS),
                   Rsite=np.concatenate([np.full(len(c), json.loads(str(z["summary"]))["site"]) for c, z in zip(RC, zr)]))
    dst = os.path.join(out, f"expert_{rnd}.npz")
    summ = [json.loads(str(z["summary"])) for z in zall]
    np.savez_compressed(dst, **arr, knobs=str(zall[0]["knobs"]), feats=json.dumps(DL.FEATS), summary=json.dumps(summ))
    ln = os.path.join(HERE, "..", "learn", f"expert_{rnd}.npz")
    os.makedirs(os.path.dirname(ln), exist_ok=True)
    if os.path.islink(ln) or os.path.exists(ln):
        os.remove(ln)
    os.symlink(os.path.abspath(dst), ln)
    print(f"merged {len(zall)} missions, {len(arr['choice'])} block decisions, {len(arr.get('Rchoice', []))} role decisions, K {K}, {os.path.getsize(dst) / 1e6:.1f} MB -> {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=50000)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--tmax", type=int, default=10800)
    ap.add_argument("--variant", default="ro_xcraq")
    ap.add_argument("--ptrue", default="v2", help="respond.P_TRUE_MODEL (finals pipeline: v2)")
    ap.add_argument("--lead-value", type=int, default=1, help="respond.LEAD_VALUE (finals pipeline: on)")
    ap.add_argument("--prm", default=None, help="rule_best.json (default results/tune/frozen/rule_best.json if present)")
    ap.add_argument("--out", default="/data/optsearch/learn/r0")
    ap.add_argument("--round", default="r0")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--dagger", default=None, help="scorer .npz: DAgger data (learned policy acts, teacher labels)")
    ap.add_argument("--beta", type=float, default=0.0, help="DAgger: probability the teacher's choice is executed")
    ap.add_argument("--delta", type=float, default=0.0, help="DAgger: the learned policy's deviation margin")
    ap.add_argument("--teacher-kw", default=None, help="JSON kwargs added to the teacher (RolloutPlanner), e.g. "
                    "'{\"abort_e_back\": true}'")
    ap.add_argument("--base", default=None, help="role decisions only, over RoleOver(<tuned base family>): rule, "
                    "connected, returnrule or rendezvous (default: the rollout's block + role decisions)")
    ap.add_argument("--role-dagger", default=None, help="role scorer .npz: role DAgger over --base (acts w.p. 1 - beta)")
    ap.add_argument("--jit", type=int, default=0, help="also log J under this many teammate-timing perturbations")
    a = ap.parse_args()
    if a.merge:
        return merge(a.out, a.round)
    os.makedirs(a.out, exist_ok=True)
    prm, src = knobs(a.prm, a.base or "rule")
    print("knobs from", src, json.dumps(prm), flush=True)
    json.dump(dict(knobs=prm, src=src, base=a.base, teacher_kw=a.teacher_kw, lead_value=a.lead_value, jit=a.jit, dagger=a.dagger, beta=a.beta, delta=a.delta, variant=a.variant, ptrue=a.ptrue, tmax=a.tmax), open(os.path.join(a.out, "meta.json"), "w"))
    t0 = time.time()
    rows = pmap(job, [(a.seed0 + k, prm, a.out, a.tmax, a.variant, [a.ptrue, a.lead_value], a.jit,
                       dict(model=os.path.abspath(a.dagger), beta=a.beta, delta=a.delta) if a.dagger else None)
                      + ({**(json.loads(a.teacher_kw) if a.teacher_kw else {}), **({"_base": a.base} if a.base else {}),
                          **({"_role_dagger": dict(model=os.path.abspath(a.role_dagger), beta=a.beta)} if a.role_dagger
                             else {})},)
                      for k in range(a.n)], procs=a.procs)
    nd = sum(r["n_dec"] for r in rows)
    print(f"{len(rows)} missions, {nd} decisions, wall {time.time() - t0:.0f} s; per mission "
          f"{np.mean([r['wall'] for r in rows]):.0f} s, decision {np.mean([r['dec_mean'] for r in rows]):.3f} s, "
          f"P(expert = rule) {np.nanmean([r['p_base'] for r in rows]):.2f}, POS {np.mean([r['pos_T'] for r in rows]):.4f}")
    merge(a.out, a.round)


if __name__ == "__main__":
    main()
