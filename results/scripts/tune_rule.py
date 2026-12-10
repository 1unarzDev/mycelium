"""Equal-budget CMA-ES tuning of the rule policy and every baseline (redirect step 4: tuned ruleset before distillation).

Every policy family gets the same budget: G generations x (lambda + 1) candidates x S seeds, one CMA-ES on the unit box
over its knobs (start = its hand-set defaults, so the tuner can only improve on what we ran before). The shared
GreedyRate knobs (speeds, spacings, band weight, switch penalty, claim discount, time exponent, return margin, lead
rules, relay radius) apply to the rule and to the comms baselines, which inherit GreedyRate; each family adds its own
knobs. The detector operating threshold is a knob for everyone.

Objective (--obj etd, default since the 12-06 night redirect): blank missions (World(blank=True): the true subject is
undetectable, so every mission runs to t_max) scored by the engine's obj_rb = etd_rb + V_MISS x (1 - POS_T) + C_LOSS x
lost + C_FD x false dispatches, where etd_rb = integral of (1 - POS(t)) dt censored at t_max under the true prior
(expected detection time of a stationary subject, Rao-Blackwellised over subject positions; paired SE ~10x lower than
found/T). V_MISS 24 h, C_LOSS 600 s, C_FD 60 s are the engine's defaults (engine.V_MISS_S, c_loss_s, engine.C_FD_S).
--obj act (W27, lead 12-07): the same on obj_act_rb (POS of actionable detections: the paper's primary metric).
--obj cost: the real-subject version (T + V_MISS x not found + C_LOSS x lost + C_FD x false dispatches). Missions: --team (default N3R1 = 3 searchers + 1 relay), dev forest sites in rotation, base at the IPP for even seeds and 1.5 km away for odd seeds,
conditions drawn per seed (time of day, contrast, wind, temperature). All candidates of a generation share one seed
block (common random numbers); each generation draws a new block (seeds 200000 + 10000 x family + ...), disjoint from
b2_team (1000..) and the evaluation seeds (eval_rule.py: 900000..). The mean of the search distribution is evaluated
each generation too (the extra candidate) to track progress.

  python results/scripts/tune_rule.py --pol rule [--gens 20] [--seeds 48] [--procs 180] [--tmax 10800] [--team N3R1]
      [--obj etd] [--tag frozen] [--pipe final] [--seed-off 0] [--warm <jsonl | frozen <fam>_best.json>]
writes results/tune/<tag>/<pol>.jsonl (one line per generation) and results/tune/<tag>/<pol>_best.json.

--pipe final (W27, one world for tune and finals): every mission applies eval_final.PIPE_FINAL exactly as eval_final's
_job does (respond.P_TRUE_MODEL v2, respond.LEAD_VALUE on, respond.REV_MEMORY_M None, grid.RECHECK_REJECTED off, mow with
Lawnmower(review_score=True), detector threshold 0.25 for every family). The knobs that are not live or not visible on
blank missions are fixed, equal for every family (FIXED_FINAL), and removed from the search space: thr (0.25, the
measured operating point), p_confirm_lead (dead under LEAD_VALUE: greedy._lead_for reads it only on the threshold rule
and the re-check path, both off), lead_r and confirm_v (live, but blank missions have no true chip, so the objective
sees only the cost of confirming: see FIXED_FINAL). Without --pipe the old behaviour (module defaults, thr tuned) is
unchanged, job keys included.
  python results/scripts/tune_rule.py --select --tag frozen_v11b --pipe final --sel-seeds 48 --sel-seed0 670000
re-evaluates each family's best 3 generation means (by in-sample mean cost) on one common fresh block, paired, and writes
<pol>_best.json from the winner on that block (select_<pol>.json: per-seed rows)."""
import argparse, json, math, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from _pool import pmap, _site                                       # noqa: E402

SITES = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia"]
THRS = (0.1, 0.25, 0.5)

# name: (lo, hi, scale, default). scale 'log' searches log-space; 'cat' maps [0,1) onto THRS.
SHARED = {
    "v_under": (1.0, 3.0, "lin", 2.0), "v_above": (4.0, 12.0, "lin", 8.0),
    "spacing_under": (15.0, 50.0, "lin", 30.0), "spacing_above": (15.0, 60.0, "lin", 40.0),
    "w_under": (0.25, 4.0, "log", 1.0), "switch_s": (0.0, 300.0, "lin", 30.0),
    "claim_disc": (0.0, 0.5, "lin", 0.1), "t_exp": (0.5, 1.5, "lin", 1.0),
    "rtb_margin": (1.1, 1.8, "lin", 1.3), "p_confirm_lead": (0.1, 0.9, "lin", 0.5),
    "lead_r": (300.0, 2000.0, "log", 1500.0), "confirm_v": (0.5, 2.0, "lin", 1.0),
    "relay_r": (200.0, 1500.0, "log", 600.0), "thr": (0.0, 1.0, "cat", 0.5),
    "c_haz": (0.0, 3.0, "lin", 0.0), "lam": (0.0, 2.0, "lin", 0.0),   # hazard price, swap/transit overhead share (W15)
}
FAMILY = {
    "rule": {},
    "connected": {"eps": (0.02, 0.5, "log", 0.1), "replace_s": (60.0, 900.0, "log", 300.0),
                  "w_claim": (0.0, 4.0, "lin", 2.0)},
    "rendezvous": {"T": (120.0, 1200.0, "log", 600.0), "window": (20.0, 180.0, "lin", 60.0),
                   "p_r": (0.2, 1.0, "lin", 1.0)},
    "returnrule": {"alpha": (0.25, 8.0, "log", 2.0), "w_det": (0.0, 1.0, "lin", 1.0)},
}
MOW = {"half": (300.0, 2000.0, "log", 1000.0), "spacing": (15.0, 80.0, "lin", 40.0),
       "rtb_margin": (1.1, 1.8, "lin", 1.3), "thr": (0.0, 1.0, "cat", 0.5)}
MOW_SPEED = {"mow_under": (1.0, 3.0, "lin", 2.5), "mow_above": (4.0, 12.0, "lin", 8.0)}
# --pipe final: knobs fixed for every family (W27 12-07). thr 0.25: the measured thermal track FA model and calib_pod
# exist only there (eval_final.PIPE_FINAL). p_confirm_lead: dead under LEAD_VALUE (value only for the record). lead_r:
# the value rule prices each detour (benefit = P(person) x dP(accepted), cost = POS rate x detour s), so a distance cap
# can only veto confirms the rule values positively; 2000 m (top of the stage-1 range) leaves the decision to it.
# confirm_v 1.0 m/s: the speed the value rule's benefit model assumes (respond.CONFIRM_LOOKS: 12 m orbit at 1 m/s) and
# the pass-model calibration speed under canopy; stage-1 values (0.8-1.43) were picked blind (no true chips).
FIXED_FINAL = {"thr": 0.25, "p_confirm_lead": 0.5, "lead_r": 2000.0, "confirm_v": 1.0}
FAM_ID = {"rule": 1, "connected": 2, "rendezvous": 3, "returnrule": 4, "mow_under": 5, "mow_above": 6}


def space(pol, pipe=None):
    if pol.startswith("mow"):
        sp = dict(MOW); sp["speed"] = MOW_SPEED[pol]
        if pol == "mow_above":
            sp["half"] = (300.0, 2000.0, "log", 1500.0); sp["spacing"] = (15.0, 80.0, "lin", 50.0)
    else:
        sp = {**SHARED, **FAMILY[pol]}
    if pipe is not None:
        sp = {k: v for k, v in sp.items() if k not in FIXED_FINAL}
    return sp


def fixed(pol, pipe=None):
    """knobs held fixed under --pipe (FIXED_FINAL; the mow families have only thr)."""
    if pipe is None:
        return {}
    return {"thr": float(pipe["thr"])} if pol.startswith("mow") else {**FIXED_FINAL, "thr": float(pipe["thr"])}


def to_unit(sp, prm):
    out = []
    for k, (lo, hi, sc, _) in sp.items():
        v = prm[k]
        if sc == "cat":
            out.append((THRS.index(v) + 0.5) / len(THRS))
        elif sc == "log":
            out.append((math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)))
        else:
            out.append((v - lo) / (hi - lo))
    return np.array(out)


def from_unit(sp, x):
    prm = {}
    for (k, (lo, hi, sc, _)), u in zip(sp.items(), x):
        u = float(min(max(u, 0.0), 1.0))
        if sc == "cat":
            prm[k] = THRS[min(int(u * len(THRS)), len(THRS) - 1)]
        elif sc == "log":
            prm[k] = round(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))), 4)
        else:
            prm[k] = round(lo + u * (hi - lo), 4)
    return prm


def defaults(sp):
    d = {k: v[3] for k, v in sp.items()}
    if "thr" in d:
        d["thr"] = 0.25
    return d


def make(pol, prm):
    from optsearch.plan import greedy as G, comms_baselines as CB, baselines as B
    prm = {k: v for k, v in prm.items() if k != "thr"}
    if pol.startswith("mow"):
        return B.Lawnmower(pol.split("_")[1], **prm)    # eval_final passes review_score=True under PIPE_FINAL
    # above_transit=True for every GreedyRate family: the executor bug fix (W16 diagnosis, W15 flag), applied equally,
    # fixed (not tuned); rollout uses the same GreedyRate(above_transit=True) as its base policy and executor (W16)
    if pol == "rule":
        return G.GreedyRate(responder=True, above_transit=AT, **prm)
    if pol == "rendezvous" and prm.get("p_r", 1.0) >= 0.95:
        prm["p_r"] = None
    return {"connected": CB.Connected, "rendezvous": CB.Rendezvous, "returnrule": CB.ReturnRule}[pol](above_transit=AT, **prm)


C_LOSS = 600.0
AT = True          # GreedyRate-family executor: above-canopy transit to far blocks (bug fix, LOG 12-06 23:1xZ)


def apply_pipe(pipe):
    """the detection pipeline of eval_final._job (module flags, set in every job)."""
    from optsearch.plan import respond as RS
    from optsearch.belief import grid as GB
    RS.P_TRUE_MODEL = pipe["score"]; RS.LEAD_VALUE = bool(pipe["lead_value"])
    RS.REV_MEMORY_M = pipe["rev_mem"]; GB.RECHECK_REJECTED = bool(pipe["recheck"])
    RS.REPORT_SCHED = bool(pipe.get("report_sched", False))   # W30 (eval_final._job)


def mission(a):
    pol, prm, seed, tmax, tm, obj = a[:6]
    pipe = a[6] if len(a) > 6 else None                 # --pipe: appended only then, so old job keys are unchanged
    from optsearch.sim import engine as E
    from optsearch.world import detect as D
    D.FA_SCALE = 1.0
    if pipe is not None:
        apply_pipe(pipe)
        prm = {**prm, **fixed(pol, pipe)}
        if pol.startswith("mow") and pipe.get("mow_review_score"):
            prm["review_score"] = True
    D.set_threshold(prm.get("thr", 0.25))
    sid = SITES[seed % len(SITES)]
    s = _site(sid)
    ns, nr = (int(x) for x in tm[1:].split("R"))
    team = [E.DroneSpec() for _ in range(ns)] + [E.DroneSpec(role="relay") for _ in range(nr)]
    kw = {"ipp_offset": (1500.0, 0.0)} if (seed // len(SITES)) % 2 else {}   # not seed % 2: that ties remote to site
    w = E.World(s, team, seed=seed, t_max=tmax, blank=(obj in ("etd", "act")), c_loss_s=C_LOSS, **kw)
    r = w.run(make(pol, prm))
    fd = int(r.get("false_dispatch", 0))
    cost = {"etd": lambda: float(r["obj_rb"]), "act": lambda: float(r["obj_act_rb"]), "cost": lambda: float(r["cost"])}[obj]()
    return dict(cost=cost, found=int(r["found"]), T=float(r["T"]), lost=int(r["lost"]), fa=int(r["dets_false"]),
                fd=fd, pos_T=float(r["pos_T"]), etd=float(r["etd_rb"]), site=sid,
                obj_rb=float(r["obj_rb"]), obj_act_rb=(float(r["obj_act_rb"]) if r.get("obj_act_rb") is not None else None),
                pos_act_T=(float(r["pos_act_T"]) if r.get("pos_act_T") is not None else None))


def evaluate(pol, prms, seeds, tmax, procs, ckpt=None, team="N3R1", obj="etd", pipe=None, rows_out=None):
    tail = (pipe,) if pipe is not None else ()
    jobs = [(pol, p, s, tmax, team, obj) + tail for p in prms for s in seeds]
    rows = pmap(mission, jobs, procs=procs, ckpt=ckpt)
    if rows_out is not None:
        rows_out.extend(rows)
    out = []
    for k in range(len(prms)):
        rr = rows[k * len(seeds):(k + 1) * len(seeds)]
        out.append(dict(cost=float(np.mean([r["cost"] for r in rr])), found=float(np.mean([r["found"] for r in rr])),
                        lost=float(np.mean([r["lost"] for r in rr])), fa=float(np.mean([r["fa"] for r in rr])),
                        fd=float(np.mean([r["fd"] for r in rr])), pos_T=float(np.mean([r["pos_T"] for r in rr])),
                        etd=float(np.mean([r["etd"] for r in rr]))))
        if pipe is not None:
            out[-1].update(obj_act_rb=float(np.mean([r["obj_act_rb"] for r in rr])),
                           obj_rb=float(np.mean([r["obj_rb"] for r in rr])),
                           pos_act_T=float(np.mean([r["pos_act_T"] for r in rr])))
    return out


def select(tag, pipe, n_seeds, seed0, procs, tmax, team, obj, top=3, frozen=None, pols=None):
    """paired re-evaluation of each family's best `top` generation means on ONE common block (same seeds, every family)."""
    d = os.path.join(os.path.dirname(__file__), "..", "tune", tag)
    seeds = list(range(seed0, seed0 + n_seeds))
    for pol in (pols or list(FAM_ID)):
        log = os.path.join(d, f"{pol}.jsonl")
        if frozen is not None:                          # no CMA: stage-1 knobs vs hand-set defaults (gen -1 / -2)
            sp = space(pol, pipe)
            s1 = json.load(open(os.path.join(frozen, f"{pol}_best.json")))["best_mean_prm"]
            cand = [dict(gen=-1, mean_prm={k: s1[k] for k in sp}, mean_eval=None),
                    dict(gen=-2, mean_prm=defaults(sp), mean_eval=None)]
        elif not os.path.exists(log):
            print(f"[select] {pol}: no {log}", flush=True); continue
        else:
            hist = [json.loads(l) for l in open(log)]
            cand = sorted(hist, key=lambda h: h["mean_eval"]["cost"])[:top]
        prms = [h["mean_prm"] for h in cand]
        rows = []
        evaluate(pol, prms, seeds, tmax, procs, ckpt=os.path.join(d, f"select_{pol}.ckpt.jsonl"), team=team, obj=obj,
                 pipe=pipe, rows_out=rows)
        res = []
        for k, h in enumerate(cand):
            rr = rows[k * len(seeds):(k + 1) * len(seeds)]
            res.append(dict(gen=h["gen"], prm=h["mean_prm"], gen_mean_eval=h["mean_eval"],
                            per_seed={m: [r[m] for r in rr] for m in ("cost", "obj_rb", "obj_act_rb", "pos_T",
                                                                      "pos_act_T", "lost", "fd", "found")}))
        win = min(range(len(res)), key=lambda k: np.mean(res[k]["per_seed"]["cost"]))
        json.dump(dict(seeds=seeds, cands=res, winner=win), open(os.path.join(d, f"select_{pol}.json"), "w"))
        bj = os.path.join(d, f"{pol}_best.json")
        prev = json.load(open(bj)) if os.path.exists(bj) else {}
        w = res[win]
        prev.update(pol=pol, best_gen=w["gen"], best_mean_prm={**w["prm"], **fixed(pol, pipe)},
                    best_mean_eval={m: float(np.mean(v)) for m, v in w["per_seed"].items()},
                    best_mean_eval_insample=w["gen_mean_eval"],
                    selection=dict(block=[seed0, seed0 + n_seeds - 1], top=top, gens=[r["gen"] for r in res], frozen=frozen,
                                   key=f"mean cost ({obj}: etd obj_rb, act obj_act_rb) on the common block"), pipe=pipe)
        json.dump(prev, open(bj, "w"), indent=1)
        print(f"[select] {pol}: gens {[r['gen'] for r in res]} block means "
              f"{[round(float(np.mean(r['per_seed']['cost']))) for r in res]} -> gen {w['gen']}", flush=True)


if __name__ == "__main__":
    from optsearch.plan.cmaes import CMAES
    ap = argparse.ArgumentParser()
    ap.add_argument("--pol", default=None, help=f"one of {list(FAM_ID)} (--select: comma list, default all)")
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=48)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--sigma", type=float, default=0.2)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--tmax", type=int, default=3 * 3600)
    ap.add_argument("--team", default="N3R1")
    ap.add_argument("--obj", default="etd", choices=["etd", "act", "cost"],
                    help="etd: blank obj_rb; act: blank obj_act_rb (the paper's primary metric: actionable POS, W27); cost: real")
    ap.add_argument("--tag", default="frozen", help="results/tune/<tag>/ (keeps runs on different worlds apart)")
    ap.add_argument("--warm", default=None, help="jsonl log of an earlier run of this family: start from its last mean; "
                    "or a <fam>_best.json: start from its best_mean_prm")
    ap.add_argument("--pipe", default=None, choices=("final",), help="final: eval_final.PIPE_FINAL in every mission, "
                    "FIXED_FINAL knobs out of the search space")
    ap.add_argument("--seed-off", type=int, default=0, help="offset inside the family's seed block (fresh blocks for a re-tune)")
    ap.add_argument("--select", action="store_true", help="paired re-evaluation of every family's best 3 gen means")
    ap.add_argument("--sel-seeds", type=int, default=48)
    ap.add_argument("--sel-seed0", type=int, default=670000)
    ap.add_argument("--sel-top", type=int, default=3)
    ap.add_argument("--sel-frozen", default=None, help="select between this dir's <fam>_best.json knobs (gen -1) and the "
                    "hand-set defaults (gen -2) instead of the tune's gen means")
    a = ap.parse_args()
    PIPE = None
    if a.pipe == "final":
        import eval_final as EF
        PIPE = dict(EF.PIPE_FINAL)
    if a.select:
        select(a.tag, PIPE, a.sel_seeds, a.sel_seed0, a.procs, a.tmax, a.team, a.obj, top=a.sel_top, frozen=a.sel_frozen,
               pols=(a.pol.split(",") if a.pol else None))
        sys.exit(0)
    if a.pol not in FAM_ID:
        ap.error(f"--pol: one of {list(FAM_ID)} (except with --select)")
    sp = space(a.pol, PIPE)
    out_dir = os.path.join(os.path.dirname(__file__), "..", "tune", a.tag)
    os.makedirs(out_dir, exist_ok=True)
    log = os.path.join(out_dir, f"{a.pol}.jsonl")
    ck = os.path.join(out_dir, f"{a.pol}.ckpt.jsonl")
    x0 = to_unit(sp, defaults(sp))
    warm_prm = None
    if a.warm and os.path.exists(a.warm):                  # warm start (same treatment for every family)
        if a.warm.endswith(".json"):
            warm_prm = json.load(open(a.warm))["best_mean_prm"]
        else:
            prev = [json.loads(l) for l in open(a.warm)]
            if prev:
                warm_prm = prev[-1]["mean_prm"]
        if warm_prm is not None:
            x0 = to_unit(sp, warm_prm)
            clip = [k for k, u in zip(sp, x0) if not 0.0 <= u <= 1.0]
            if clip:
                print(f"[{a.pol}] warm start outside the box (clipped): {clip}", flush=True)
    es = CMAES(x0, a.sigma, popsize=a.pop, seed=FAM_ID[a.pol])
    hist = [json.loads(l) for l in open(log)] if os.path.exists(log) else []
    for h in hist:                                          # resume: replay told generations
        es.ask(); es._x = np.array(h["x_raw"]); es._y = (es._x - es.m) / es.sigma; es.tell(h["f"])
    best = min(hist, key=lambda h: h["mean_eval"]["cost"]) if hist else None
    for g in range(len(hist), a.gens):
        t0 = time.time()
        X = es.ask()
        prms = [from_unit(sp, x) for x in X] + [from_unit(sp, es.mean)]
        if g == 0:
            prms.append(defaults(sp))                       # hand-set rule on the first block, for reference
        seeds = [200000 + 10000 * FAM_ID[a.pol] + a.seed_off + a.seeds * g + k for k in range(a.seeds)]
        ev = evaluate(a.pol, prms, seeds, a.tmax, a.procs, ckpt=ck, team=a.team, obj=a.obj, pipe=PIPE)
        f = [e["cost"] for e in ev[:es.lam]]
        rec = dict(gen=g, sigma=es.sigma, f=f, x_raw=es._x.tolist(), cands=prms[:es.lam], evals=ev[:es.lam],
                   mean_prm=prms[es.lam], mean_eval=ev[es.lam], default_eval=ev[-1] if g == 0 else None,
                   wall_s=round(time.time() - t0))
        es.tell(f)
        open(log, "a").write(json.dumps(rec) + "\n")
        if best is None or rec["mean_eval"]["cost"] < best["mean_eval"]["cost"]:
            best = rec
        print(f"[{a.pol}] gen {g} sigma {rec['sigma']:.3f} best-cand {min(f):.0f} mean {rec['mean_eval']['cost']:.0f} "
              f"(POS {rec['mean_eval']['pos_T']:.3f} lost {rec['mean_eval']['lost']:.2f} fd {rec['mean_eval']['fd']:.1f}) {rec['wall_s']} s", flush=True)
    final = from_unit(sp, es.mean)
    json.dump(dict(pol=a.pol, final_mean=final, best_gen=best["gen"], best_mean_prm={**best["mean_prm"], **fixed(a.pol, PIPE)},
                   best_mean_eval=best["mean_eval"], budget=dict(gens=a.gens, pop=a.pop, seeds=a.seeds), team=a.team, obj=a.obj, tmax=a.tmax,
                   **({} if PIPE is None else dict(pipe=PIPE, fixed=fixed(a.pol, PIPE), warm=a.warm, sigma=a.sigma,
                                                   seed_off=a.seed_off))),
              open(os.path.join(out_dir, f"{a.pol}_best.json"), "w"), indent=1)
