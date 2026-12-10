"""Second-stage tune: the detection pipeline, per policy family, with the planner knobs frozen (SYSTEM §13; lead 12-07).

After the box-A re-tune (tune_rule.py) the planner knobs of each family are frozen (results/tune/frozen/<fam>_best.json,
key best_mean_prm; the rollout variant uses the rule's). This stage tunes only what turns detections into confirmed
finds, with the same CMA-ES machinery, mission tuple and seed design as tune_rule.py:

  thr             detector operating threshold (0.1 / 0.25 / 0.5, categorical): which frames become chips that are sent
  p_confirm_lead  P(true) a teammate lead needs to be confirmed (log scale; per score model: one run per model)
  rev_mem         reviewer memory radius REV_MEMORY_M (off / 15 m, categorical; respond.py, W16)
  recheck         RECHECK_REJECTED off / on (belief.grid; W15) and recheck_min, the P(person | rejections) a rejected
                  spot needs for a fresh pass (log scale)
  lead_rule       'thr' (P(true) >= p_confirm_lead) or 'value' (respond.LEAD_VALUE: confirm iff benefit > cost, W16;
                  meaningful on v2's calibrated scale), categorical arm
  --score v1|v2   respond.P_TRUE_MODEL (review priority and lead filter), categorical: run separately

Every family with a detection pipeline gets the full, equal budget (8 generations x (12 + mean) candidates x (16 N + 16 C)
seeds): rule, connected, rendezvous, returnrule. The rollout (ro_xcraq) is our method, not a baseline: it is NOT tuned
separately and inherits the rule's tuned pipeline knobs (results/tune/<tag>/rule_<score>_best.json). That is
conservative against it (its pipeline is tuned for the rule's behaviour, every baseline's for its own) and saves ~23
core-h per generation; make() still builds it, for evaluation. The mow baselines get the same ground station (Lawnmower(review_score=True): queue ordered by the responder's P(true), reviewer
memory) and tune thr and rev_mem; they confirm no leads, so p_confirm_lead / recheck do not apply.

World v1.1 (World(clutter_share=0.8): persistent clutter, W20), real-subject missions (blank=False), team N3R1, dev
sites in rotation, remote base (1.5 km) for (seed // n_sites) % 2, conditions drawn per seed. Objective: the engine's
realized mission cost (result()["cost"] = T + V_MISS_S [not found] + c_loss_s lost + C_FD_S false dispatches, T = time
the subject is actionable: confirmed + responder notice, else t_max) with c_loss_s = tune_rule.C_LOSS. Not obj_rb /
obj_act_rb: those integrate over subject positions from the POS curve, so they ignore where the subject actually is,
cannot be conditioned on C and do not see the value of a confirm (W16 / lead 12-07); they are logged for reference.
The objective is stratified (missions without a true chip cannot see the value of confirming): obj = P(C) E[obj | C] + (1 - P(C))
E[obj | N], C = at least one true chip; E[obj | N] from the ordinary seeds' runs without a true chip, E[obj | C] from
W16's conditioned pool (--cond-pool, seeds 700000+ where the untuned rule produces a true chip), the same seeds of both
pools for every candidate (pool entries carry the screened site and base: "missions": [{seed, site, ipp_offset}]);
P(C) fixed with its Wilson CI: --p-c, else the pool screen's n_hit / n_screened, else pooled per generation. Both strata
and P(C) are recorded per candidate.
Seeds 400000 + 10000 x family + S x g + k (disjoint from tune_rule 200000.., b2_team 1000.., eval 900000..); the same
block for v1 and v2 (paired).

  python results/scripts/tune_pipeline.py --pol rule --score v2 [--gens 8] [--pop 12] [--seeds 16] [--seeds-c 16]
      [--cond-pool results/tune/cond_pool.json] [--p-c results/tune/pipeline/p_c.json] [--procs 384] [--tag pipeline]
      [--frozen results/tune/frozen] [--allow-defaults]
  python results/scripts/tune_pipeline.py --pol rule --score v2 --estimate-pc 384     (P(C) with a Wilson CI)
writes results/tune/<tag>/<pol>_<score>.jsonl (one line per generation) and <pol>_<score>_best.json."""
import argparse, json, math, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import tune_rule as TR                                              # noqa: E402
from _pool import pmap, _site                                       # noqa: E402

FAMS = ["rule", "connected", "rendezvous", "returnrule", "mow_under", "mow_above"]     # tuned (ro_xcraq inherits rule's)
FAM_ID = {**TR.FAM_ID, "ro_xcraq": 7}
CLUTTER = 0.8                       # world v1.1 (W20): persistent share of confirmed false alarms
THRS = TR.THRS
# name: (lo, hi, scale, cats). 'cat' maps [0, 1) onto cats; defaults come from the frozen planner knobs / paper-world-v1.
LEAD = {"lead_rule": (0.0, 1.0, "cat", ("thr", "value")), "p_confirm_lead": (0.05, 0.95, "log", None)}
GROUND = {"thr": (0.0, 1.0, "cat", THRS), "rev_mem": (0.0, 1.0, "cat", (None, 15.0))}
RECHECK = {"recheck": (0.0, 1.0, "cat", (False, True)), "recheck_min": (0.05, 0.95, "log", None)}


def space(pol):
    return dict(GROUND) if pol.startswith("mow") else {**LEAD, **GROUND, **RECHECK}


def frozen(pol, path, key="best_mean_prm", allow_defaults=False):
    """planner knobs of the family, frozen after the box-A re-tune (rollout: the rule's)."""
    fam = "rule" if pol.startswith("ro_") else pol
    f = os.path.join(path, f"{fam}_best.json")
    if os.path.exists(f):
        return dict(json.load(open(f))[key])
    if not allow_defaults:
        raise SystemExit(f"{f} missing (box-A re-tune not frozen yet); --allow-defaults for a dry run on hand-set knobs")
    return TR.defaults(TR.space(fam))


def defaults(pol, fz):
    d = {"thr": fz.get("thr", 0.25), "rev_mem": None}
    if not pol.startswith("mow"):
        d.update(lead_rule="thr", p_confirm_lead=fz.get("p_confirm_lead", 0.5), recheck=False,
                 recheck_min=fz.get("p_confirm_lead", 0.5))
    return d


def to_unit(sp, prm):
    out = []
    for k, (lo, hi, sc, cats) in sp.items():
        v = prm[k]
        if sc == "cat":
            out.append((cats.index(v) + 0.5) / len(cats))
        elif sc == "log":
            out.append((math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)))
        else:
            out.append((v - lo) / (hi - lo))
    return np.clip(np.array(out, float), 0.0, 1.0)


def from_unit(sp, x):
    prm = {}
    for (k, (lo, hi, sc, cats)), u in zip(sp.items(), x):
        u = float(min(max(u, 0.0), 1.0))
        if sc == "cat":
            prm[k] = cats[min(int(u * len(cats)), len(cats) - 1)]
        elif sc == "log":
            prm[k] = round(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))), 4)
        else:
            prm[k] = round(lo + u * (hi - lo), 4)
    return prm


def make(pol, fz, prm):
    """the family's policy: frozen planner knobs + the pipeline knobs that live on the policy."""
    if pol.startswith("mow"):
        return TR.make(pol, {**fz, "review_score": True})
    kw = {k: v for k, v in fz.items() if k != "thr"}
    kw["p_confirm_lead"] = prm["p_confirm_lead"]
    kw["recheck_min"] = prm["recheck_min"]
    if pol.startswith("ro_"):
        from optsearch.plan import rollout as RO
        shared = {k: v for k, v in kw.items() if k in TR.SHARED or k == "recheck_min"}
        return RO.RolloutPlanner(**{**shared, **RO.VARIANTS[pol]})
    return TR.make(pol, kw)


_FZ = {}
KEEP_SITES = int(os.environ.get("OPTSEARCH_KEEP_SITES", "1"))      # per-worker site caches kept (RAM; 6 = all)


def _keep_one_site(sid):
    """worker RAM: a pool worker visits every dev site; holding all six site layers + comms link tables costs ~0.25 GB
    more per process (dry run 12-07). Drop the other sites' caches when the site changes (reload ~1 s / 75 s mission).
    Results do not depend on it (caches are pure functions of the site)."""
    import _pool
    if sid in _pool._SITE or len(_pool._SITE) < KEEP_SITES:
        return
    import gc
    from optsearch.plan import comms_baselines as CB
    _pool._SITE.clear()
    CB._TABLES.clear()
    gc.collect()


def mission(a):
    pol, prm, seed, tmax, tm, score, fz_path, fz_key, allow = a
    from optsearch.sim import engine as E
    from optsearch.world import detect as D
    from optsearch.plan import respond as RS
    from optsearch.belief import grid as GB
    k = (pol, fz_path, fz_key)
    if k not in _FZ:
        _FZ[k] = frozen(pol, fz_path, fz_key, allow)
    fz = _FZ[k]
    D.set_threshold(prm["thr"]); D.FA_SCALE = 1.0
    RS.P_TRUE_MODEL = score
    RS.REV_MEMORY_M = prm["rev_mem"]
    GB.RECHECK_REJECTED = bool(prm.get("recheck", False))
    RS.LEAD_VALUE = prm.get("lead_rule", "thr") == "value"
    if isinstance(seed, dict):                       # conditioned-pool mission spec (W16's screen): site + base as screened
        spec = seed
        seed, sid = int(spec["seed"]), spec["site"]
        off = spec.get("ipp_offset")
        kw = {"ipp_offset": tuple(off)} if off is not None else {}
    else:
        sid = TR.SITES[seed % len(TR.SITES)]
        kw = {"ipp_offset": (1500.0, 0.0)} if (seed // len(TR.SITES)) % 2 else {}
    _keep_one_site(sid)
    s = _site(sid)
    ns, nr = (int(x) for x in tm[1:].split("R"))
    team = [E.DroneSpec() for _ in range(ns)] + [E.DroneSpec(role="relay") for _ in range(nr)]
    t0 = time.time()
    w = E.World(s, team, seed=seed, t_max=tmax, blank=False, c_loss_s=TR.C_LOSS, clutter_share=CLUTTER, **kw)
    r = w.run(make(pol, fz, prm))
    return dict(cost=float(r["cost"]), obj_rb=float(r["obj_rb"]), obj_act_rb=float(r["obj_act_rb"]), found=int(r["found"]), T=float(r["T"]), lost=int(r["lost"]),
                fa=int(r["dets_false"]), fd=int(r.get("false_dispatch", 0)), pos_T=float(r["pos_T"]),
                pos_act_T=float(r["pos_act_T"]), etd_act=float(r["etd_act_rb"]), site=sid,
                true_chip=int(r.get("dets_true", 0) > 0),
                wall_s=round(time.time() - t0, 2))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def evaluate(pol, prms, seeds_n, seeds_c, tmax, procs, score, fz_path, fz_key, allow, ckpt=None, team="N3R1",
             p_c=None):
    """stratified objective (lead 12-07): obj = P(C) E[obj | C] + (1 - P(C)) E[obj | N], C = at least one true chip.
    E[obj | N]: the ordinary seeds' runs without a true chip (per candidate); E[obj | C]: the conditioned seed pool
    (seeds where the untuned rule produced a true chip; W16's pre-screen). Every candidate runs the same seeds of both
    pools (common random numbers). P(C): fixed (p_c = (p, lo, hi) from --p-c / p_c.json), else pooled over the
    ordinary runs of all candidates of this generation (Wilson CI)."""
    seeds = list(seeds_n) + list(seeds_c)
    jobs = [(pol, p, s, tmax, team, score, fz_path, fz_key, allow) for p in prms for s in seeds]
    rows = pmap(mission, jobs, procs=procs, ckpt=ckpt)
    nn = len(seeds_n)
    per = [rows[k * len(seeds):(k + 1) * len(seeds)] for k in range(len(prms))]
    if p_c is None:
        kk = sum(r["true_chip"] for rr in per for r in rr[:nn])
        p_c = wilson(kk, nn * len(prms))
        src = "pooled"
    else:
        src = "fixed"
    pc = p_c[0]
    out = []
    for rr in per:
        rn, rc = rr[:nn], rr[nn:]
        rn0 = [r for r in rn if not r["true_chip"]] or rn
        e_n = float(np.mean([r["cost"] for r in rn0]))
        e_c = float(np.mean([r["cost"] for r in rc])) if rc else e_n
        cost = pc * e_c + (1 - pc) * e_n if rc else e_n
        se_n = float(np.std([r["cost"] for r in rn0], ddof=1) / math.sqrt(len(rn0))) if len(rn0) > 1 else float("nan")
        se_c = float(np.std([r["cost"] for r in rc], ddof=1) / math.sqrt(len(rc))) if len(rc) > 1 else float("nan")
        se = math.sqrt(pc * pc * se_c ** 2 + (1 - pc) ** 2 * se_n ** 2) if rc else se_n   # SE of cost, P(C) fixed
        e = dict(cost=cost, se=se, e_n=e_n, e_c=e_c, se_n=se_n, se_c=se_c, n_n=len(rn0), n_c=len(rc), p_c=pc, p_c_lo=p_c[1], p_c_hi=p_c[2],
                 p_c_src=src, chip_rate_c=float(np.mean([r["true_chip"] for r in rc])) if rc else None)
        for m in ("found", "lost", "fa", "fd", "pos_T", "pos_act_T", "etd_act", "obj_rb", "obj_act_rb", "wall_s"):
            e[m] = float(np.mean([r[m] for r in rr]))
            if rc:
                e[m + "_c"] = float(np.mean([r[m] for r in rc]))
        e["wall_max_s"] = float(max(r["wall_s"] for r in rr))
        out.append(e)
    return out


def cond_seeds(pool, g, k):
    """generation g's block of k conditioned seeds (the pool in order, cycling)."""
    if not pool or k <= 0:
        return []
    return [pool[(g * k + j) % len(pool)] for j in range(k)]


if __name__ == "__main__":
    from optsearch.plan.cmaes import CMAES
    ap = argparse.ArgumentParser()
    ap.add_argument("--pol", required=True, choices=FAMS)
    ap.add_argument("--score", default="v1", choices=["v1", "v2"])
    ap.add_argument("--gens", type=int, default=8)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=16, help="ordinary seeds per generation (E[obj | N] stratum)")
    ap.add_argument("--seeds-c", type=int, default=16, help="conditioned seeds per generation (E[obj | C] stratum)")
    ap.add_argument("--cond-pool", default=os.path.join(os.path.dirname(__file__), "..", "tune", "cond_pool.json"),
                    help="W16's pre-screened seeds (700000+) where the untuned rule produces a true chip (json list or "
                         "dict with 'seeds')")
    ap.add_argument("--p-c", default=None, help="P(C): a number, or a json file with p, lo, hi (else pooled per gen)")
    ap.add_argument("--estimate-pc", type=int, default=0, help="only estimate P(C) on N ordinary seeds with the frozen "
                    "pipeline and write results/tune/<tag>/p_c.json")
    ap.add_argument("--sigma", type=float, default=0.2)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--tmax", type=int, default=3 * 3600)
    ap.add_argument("--team", default="N3R1")
    ap.add_argument("--tag", default="pipeline")
    ap.add_argument("--frozen", default=os.path.join(os.path.dirname(__file__), "..", "tune", "frozen"))
    ap.add_argument("--frozen-key", default="best_mean_prm")
    ap.add_argument("--allow-defaults", action="store_true", help="dry run only: hand-set planner knobs if not frozen")
    a = ap.parse_args()
    fz_path = os.path.abspath(a.frozen)
    fz = frozen(a.pol, fz_path, a.frozen_key, a.allow_defaults)
    sp = space(a.pol)
    d0 = defaults(a.pol, fz)
    out_dir = os.path.join(os.path.dirname(__file__), "..", "tune", a.tag)
    os.makedirs(out_dir, exist_ok=True)
    name = f"{a.pol}_{a.score}"
    log = os.path.join(out_dir, f"{name}.jsonl")
    ck = os.path.join(out_dir, f"{name}.ckpt.jsonl")
    if a.estimate_pc:
        seeds = [490000 + 1000 * FAM_ID[a.pol] + k for k in range(a.estimate_pc)]
        jobs = [(a.pol, d0, sd, a.tmax, a.team, a.score, fz_path, a.frozen_key, a.allow_defaults) for sd in seeds]
        rows = pmap(mission, jobs, procs=a.procs, ckpt=os.path.join(out_dir, f"p_c_{name}.ckpt.jsonl"))
        k = sum(r["true_chip"] for r in rows)
        p, lo, hi = wilson(k, len(rows))
        json.dump(dict(p=p, lo=lo, hi=hi, k=k, n=len(rows), pol=a.pol, score=a.score, clutter_share=CLUTTER),
                  open(os.path.join(out_dir, "p_c.json"), "w"), indent=1)
        print(f"P(C) = {p:.3f} [{lo:.3f}, {hi:.3f}] ({k}/{len(rows)})")
        raise SystemExit(0)
    p_c = None
    if a.p_c:
        if os.path.exists(a.p_c):
            j = json.load(open(a.p_c)); p_c = (j["p"], j["lo"], j["hi"])
        else:
            p_c = (float(a.p_c), float(a.p_c), float(a.p_c))
    pool = []
    if a.seeds_c > 0:
        if not os.path.exists(a.cond_pool):
            raise SystemExit(f"{a.cond_pool} missing (W16's conditioned seed pool); --seeds-c 0 for an unconditioned run")
        j = json.load(open(a.cond_pool))
        if isinstance(j, dict) and "missions" in j:      # explicit specs (seed, site, ipp_offset): the screened missions
            pool = [dict(seed=int(m["seed"]), site=m["site"], ipp_offset=m.get("ipp_offset")) for m in j["missions"]]
        elif isinstance(j, dict) and "seed0" in j:
            raise SystemExit("cond_pool.json maps seeds to sites by seed - seed0 (w16_diag); it needs 'missions' "
                             "(seed, site, ipp_offset) entries")
        else:
            pool = [int(x) for x in (j["seeds"] if isinstance(j, dict) else j)]
        if p_c is None and isinstance(j, dict) and j.get("n_screened"):
            p_c = wilson(int(j["n_hit"]), int(j["n_screened"]))       # P(C) of the screen, with its Wilson CI
    es = CMAES(to_unit(sp, d0), a.sigma, popsize=a.pop, seed=100 + FAM_ID[a.pol])
    hist = [json.loads(l) for l in open(log)] if os.path.exists(log) else []
    for h in hist:                                          # resume: replay told generations
        es.ask(); es._x = np.array(h["x_raw"]); es._y = (es._x - es.m) / es.sigma; es.tell(h["f"])
    best = min(hist, key=lambda h: h["mean_eval"]["cost"]) if hist else None
    for g in range(len(hist), a.gens):
        t0 = time.time()
        X = es.ask()
        prms = [from_unit(sp, x) for x in X] + [from_unit(sp, es.mean)]
        if g == 0:
            prms.append(d0)                                 # frozen pipeline (paper-world-v1 ground side) for reference
        seeds = [400000 + 10000 * FAM_ID[a.pol] + a.seeds * g + k for k in range(a.seeds)]
        sc_ = cond_seeds(pool, g, a.seeds_c)
        ev = evaluate(a.pol, prms, seeds, sc_, a.tmax, a.procs, a.score, fz_path, a.frozen_key, a.allow_defaults,
                      ckpt=ck, team=a.team, p_c=p_c)
        f = [e["cost"] for e in ev[:es.lam]]
        rec = dict(gen=g, score=a.score, sigma=es.sigma, f=f, x_raw=es._x.tolist(), cands=prms[:es.lam],
                   evals=ev[:es.lam], mean_prm=prms[es.lam], mean_eval=ev[es.lam],
                   default_eval=ev[-1] if g == 0 else None, wall_s=round(time.time() - t0),
                   cpu_s=round(sum(e["wall_s"] for e in ev) * (len(seeds) + len(sc_))), frozen=fz, seeds_n=seeds,
                   seeds_c=sc_)
        es.tell(f)
        open(log, "a").write(json.dumps(rec, default=str) + "\n")
        if best is None or rec["mean_eval"]["cost"] < best["mean_eval"]["cost"]:
            best = rec
        print(f"[{name}] gen {g} sigma {rec['sigma']:.3f} best-cand {min(f):.0f} mean {rec['mean_eval']['cost']:.0f} "
              f"+- {rec['mean_eval']['se']:.0f} (E|N {rec['mean_eval']['e_n']:.0f} +- {rec['mean_eval']['se_n']:.0f}, "
              f"E|C {rec['mean_eval']['e_c']:.0f} +- {rec['mean_eval']['se_c']:.0f}, cand SE median "
              f"{float(np.nanmedian([e['se'] for e in ev[:es.lam]])):.0f}; P(C) {rec['mean_eval']['p_c']:.3f} "
              f"[{rec['mean_eval']['p_c_lo']:.3f}, {rec['mean_eval']['p_c_hi']:.3f}] {rec['mean_eval']['p_c_src']}; "
              f"POS_act {rec['mean_eval']['pos_act_T']:.3f} fd {rec['mean_eval']['fd']:.1f}) {rec['wall_s']} s wall, "
              f"{rec['cpu_s']} s mission-cpu", flush=True)
    json.dump(dict(pol=a.pol, score=a.score, final_mean=from_unit(sp, es.mean), best_gen=best["gen"],
                   best_mean_prm=best["mean_prm"], best_mean_eval=best["mean_eval"], frozen=fz, clutter_share=CLUTTER,
                   budget=dict(gens=a.gens, pop=a.pop, seeds=a.seeds, seeds_c=a.seeds_c), team=a.team,
                   obj="P(C) E[cost | C] + (1 - P(C)) E[cost | N] (engine result cost)", p_c=p_c, tmax=a.tmax),
              open(os.path.join(out_dir, f"{name}_best.json"), "w"), indent=1, default=str)
