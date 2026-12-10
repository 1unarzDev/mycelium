"""Stress suite (W23, 12-07): run the named stress scenarios of optsearch/eval/stress.py on real missions.

  python results/scripts/stress_suite.py --tag smoke --seeds 2 --pols rule_x,ro_xcraq,mow_under --procs 3
  python results/scripts/stress_suite.py --list                 # scenario table (name, family, mechanism, sources)
  python results/scripts/stress_suite.py --tag smoke --merge-only
  # box (results/scripts/remote_stress.sh wraps this): frozen stage-1 knobs, one shard of n
  python results/scripts/stress_suite.py --tag full --seeds 24 --frozen results/tune/frozen --shard 0/1 --procs 90

Seeds: 800000 + 7 k (W23 block 800000-809999); site = SITES[seed % n] (--sites dev: the 6 dev forests; heldout:
eval_final's 12 finals sites), base 'alt' = (seed // n) % 2 remote, as eval_final. --pipe final (default with --frozen)
sets eval_final.PIPE_FINAL in every job, as the finals.
Policies: rule_x (RuleAbove), rule (eval_final's GreedyRate rule), ro_<variant> (rollout.VARIANTS: a kwargs dict for
RolloutPlanner, optionally with "cls", or a constructor callable(knobs); e.g. ro_xcraq, ro_xcraqe = + abort_e_back,
ro_roles), other names from the extra-policy registry (env STRESS_EXTRA, default optsearch.plan.distill:FINAL_POLS,
as eval_final --extra-pols), mow_under / mow_above (Lawnmower); 'base+knob[=v]' adds planner knobs (e.g.
ro_xcraq+abort_e_back). Knobs: --frozen DIR (<fam>_best.json [--frozen-key], as eval_final --frozen; ro_* / rule_* take
the rule family's), else results/tune/<fam>_best.json, else tune_rule hand-set defaults. A scenario's `pols` field
restricts it (the claims scenarios are for planners with block claims).
Output: <out>/<tag>/ckpt_<i>of<n>.jsonl (resume; merge reads every ckpt*.jsonl), rows.jsonl, summary.json.
Summary: REALIZED metrics first (found, T_act = human-confirmed find + notice, engine `cost` = T + V_MISS [not found] +
C_LOSS lost + C_FD FD, lost, FD, true chips lost with drones), each also paired vs the scenario's reference on common
seeds (nominal; *_op -> nominal_op; claims_*fixed -> claims_*leak); planner-model metrics (obj_rb, etd_rb, pos_T) are
secondary: they are blind to truth-only shifts (passlog = planner's own sensing model, believed frame, stationary
prior). A job that raises becomes an error row with its traceback."""
import argparse, glob, json, math, os, sys, traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from _pool import pmap, _key                                          # noqa: E402

OUT = os.environ.get("STRESS_OUT", os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/scratch/w23"))
SEED0 = 800000
REALIZED = ["found", "T_act", "cost", "lost", "fd", "true_chips_lost", "t_first_true_det", "t_first_true_deliver",
            "aborts", "weather_recalls"]
MODEL = ["obj_rb", "obj_act_rb", "etd_rb", "pos_T"]
CLAIMS = ["dup_s", "blocks_both", "blocks_flown", "leak_reads", "leak_decisions"]
FROZEN = None          # (dir, key, allow_defaults)


def tuned_knobs(pol):
    import eval_final as EF
    if FROZEN is not None:
        EF.FROZEN = FROZEN
    base = pol.split("+")[0]
    return EF.tuned_knobs(base if not base.startswith("rule_x") else "rule")


def policy_factory(pol, rule_best=None):
    import eval_final as EF
    if rule_best:
        EF.RULE_BEST = tuple(rule_best)
    prm, src = tuned_knobs(pol)
    from optsearch.world import detect as D
    D.set_threshold(prm.get("thr", 0.25))
    p2 = {k: v for k, v in prm.items() if k != "thr"}
    base, *flags = pol.split("+")
    extra = {}
    for f in flags:
        k, _, v = f.partition("=")
        extra[k] = True if not v else json.loads(v)

    def make():
        from optsearch.plan import rollout as RO
        if base == "rule_x":
            return RO.RuleAbove(**{**p2, **extra})
        if base.startswith("ro_") and base in RO.VARIANTS:
            v = RO.VARIANTS[base]
            if callable(v):                              # a variant registered as a constructor: v(knobs) -> policy
                return v({**p2, **extra})
            v = dict(v)
            cls = v.pop("cls", None)                     # a variant naming its class (e.g. RolloutRelay); default planner
            cls = getattr(RO, cls) if isinstance(cls, str) else (cls or RO.RolloutPlanner)
            return cls(**{**p2, **v, **extra})
        if base.startswith("ro_") or base not in ("rule", "rule_role", "rule_nc", "connected", "rendezvous",
                                                  "returnrule") and not base.startswith(("mow", "rollout")):
            try:                                         # registered extra policy (eval_final --extra-pols registry)
                return EF._extra(os.environ.get("STRESS_EXTRA", "optsearch.plan.distill:FINAL_POLS"), base)(
                    {**prm, **extra})
            except (KeyError, ImportError, AttributeError) as e:
                raise ValueError(f"policy {base!r}: not in rollout.VARIANTS nor the extra registry ({e})") from None
        if extra:
            raise ValueError(f"knob flags only for rule_x / ro_*: {pol}")
        pipe = PIPE or (json.loads(os.environ["STRESS_PIPE"]) if os.environ.get("STRESS_PIPE") else None)
        return EF.make_policy(base, prm, pipe)
    return make, src


PIPE = None            # detection pipeline set in every job (--pipe final = eval_final.PIPE_FINAL, as the finals)


def job(a):
    scn, seed, pol, rule_best = a
    try:
        from optsearch.eval import stress as ST
        from optsearch.world import detect as D
        D.FA_SCALE = 1.0
        pipe = PIPE or (json.loads(os.environ["STRESS_PIPE"]) if os.environ.get("STRESS_PIPE") else None)
        if pipe is not None:                             # eval_final._job, identical
            from optsearch.plan import respond as RS
            from optsearch.belief import grid as GB
            RS.P_TRUE_MODEL = pipe["score"]; RS.LEAD_VALUE = bool(pipe["lead_value"])
            RS.REV_MEMORY_M = pipe["rev_mem"]; GB.RECHECK_REJECTED = bool(pipe["recheck"])
            RS.REPORT_SCHED = bool(pipe.get("report_sched", False))   # W30 (eval_final._job)
        make, src = policy_factory(pol, rule_best)
        row = ST.run_mission(scn, seed, make, pol)
        row["knobs"] = src
        return row
    except Exception:
        return dict(scenario=scn, seed=seed, pol=pol, error=traceback.format_exc()[-3000:])


def ref_of(scn):
    if scn.startswith("claims_") and scn.endswith("_fixed"):
        return scn[:-len("fixed")] + "leak"
    if scn.endswith("_op") and scn != "nominal_op":
        return "nominal_op"
    return None if scn in ("nominal", "nominal_op") or scn.startswith("claims_") else "nominal"


def _ms(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return None, None, 0
    a = np.asarray(v, float)
    return round(float(a.mean()), 4), (round(float(a.std(ddof=1) / math.sqrt(len(a))), 4) if len(a) > 1 else None), len(a)


def summarise(rows):
    ok = [r for r in rows if "error" not in r]
    for r in ok:                                         # rows from before T_act was recorded
        if "T_act" not in r:
            r["T_act"] = r["T"] if r.get("found") else None
    idx = {(r["scenario"], r["pol"], r["seed"]): r for r in ok}
    out = {}
    for scn in sorted({r["scenario"] for r in ok}):
        out[scn] = {}
        ref = ref_of(scn)
        for pol in sorted({r["pol"] for r in ok if r["scenario"] == scn}):
            R = [r for r in ok if r["scenario"] == scn and r["pol"] == pol]
            m = dict(n=len(R), ref=ref, realized={}, model={})
            for k in REALIZED:
                m["realized"][k] = _ms([r.get(k) for r in R])[:2]
            Ts = [r["T_act"] for r in R if r.get("T_act") is not None]
            m["realized"]["T_act_median"] = float(np.median(Ts)) if Ts else None
            for k in MODEL:
                m["model"][k] = _ms([r.get(k) for r in R])[:2]
            if scn.startswith("claims_"):
                m["claims"] = {k: _ms([r.get(k) for r in R])[:2] for k in CLAIMS}
            if ref:
                pr = [(r, idx.get((ref, pol, r["seed"]))) for r in R]
                pr = [(a, b) for a, b in pr if b is not None]
                m["paired_vs_ref"] = dict(
                    n=len(pr),
                    d_found=_ms([a["found"] - b["found"] for a, b in pr])[:2],
                    d_cost=_ms([a["cost"] - b["cost"] for a, b in pr])[:2],
                    d_T_act_both_found=_ms([a["T_act"] - b["T_act"] for a, b in pr
                                            if a.get("T_act") is not None and b.get("T_act") is not None])[:2],
                    d_lost=_ms([a["lost"] - b["lost"] for a, b in pr])[:2],
                    d_fd=_ms([a["fd"] - b["fd"] for a, b in pr])[:2],
                    d_obj_rb=_ms([a["obj_rb"] - b["obj_rb"] for a, b in pr])[:2])
            m["flags"] = dict(nonfinite=sum(1 for r in R if r.get("nonfinite")),
                              pos_nonmono=sum(1 for r in R if r.get("pos_nonmono")),
                              neg_energy=sum(1 for r in R for e in (r.get("e_min_frac") or []) if e is not None and e < 0),
                              battery_losses=sum(r.get("lost_causes", {}).get("battery", 0) for r in R))
            out[scn][pol] = m
    return out


def jobs_for(scen, seeds, pols, rule_best):
    from optsearch.eval import stress as ST

    def cost(j):
        s = ST.SCENARIOS[j[0]]
        c = 3.0 if j[2].startswith("ro_") else (0.15 if j[2].startswith("mow") else 1.0)
        return c * (1.4 if (s.glimpse or s.onpath) else 1.0) * s.tmax / 10800.0
    def applies(s, p):                                  # scenario `pols`: names, or prefixes ending in '*'
        ok = ST.SCENARIOS[s].pols
        b = p.split("+")[0]
        return ok is None or any(b == q or (q.endswith("*") and b.startswith(q[:-1])) for q in ok)
    jobs = [(s, sd, p, rule_best) for s in scen for sd in seeds for p in pols if applies(s, p)]
    # most expensive first (no straggler at the end of a box run); ties grouped by seed (site) per worker
    return sorted(jobs, key=lambda j: (-cost(j), j[1], j[0], j[2]))


def main():
    global FROZEN
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="smoke")
    ap.add_argument("--scen", default="all")
    ap.add_argument("--pols", default="rule_x,ro_xcraq,mow_under")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed-step", type=int, default=7)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--frozen", default=None, help="dir of stage-1 frozen <fam>_best.json (box: results/tune/frozen)")
    ap.add_argument("--frozen-key", default="best_mean_prm")
    ap.add_argument("--allow-defaults", action="store_true", help="hand-set knobs when a frozen file is missing")
    ap.add_argument("--rule-best", nargs=2, default=None, metavar=("FILE", "KEY"))
    ap.add_argument("--pipe", default=None, choices=["final", "none"],
                    help="detection pipeline: final = eval_final.PIPE_FINAL (default with --frozen), none = module defaults")
    ap.add_argument("--sites", default="dev", choices=["dev", "heldout"],
                    help="dev forests (default) or eval_final's 12 held-out finals sites (paper numbers)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--count", action="store_true", help="print the job count (and shard size) and exit")
    ap.add_argument("--merge-only", action="store_true")
    a = ap.parse_args()
    if a.sites == "heldout":                             # before stress is imported (module-level SITES; workers inherit)
        import eval_final as EF
        os.environ["STRESS_SITES"] = ",".join(EF.heldout_ab())
    if (a.pipe or ("final" if a.frozen else "none")) == "final":
        import eval_final as EF
        os.environ["STRESS_PIPE"] = json.dumps(EF.PIPE_FINAL)
    from optsearch.eval import stress as ST
    if a.list:
        for s in ST.SCENARIOS.values():
            print(json.dumps(dict(name=s.name, family=s.family, tmax=s.tmax, team=s.team, pols=s.pols,
                                  mechanism=s.mechanism, failure=s.failure, sources=s.sources)))
        return
    if a.frozen:
        FROZEN = (os.path.abspath(a.frozen), a.frozen_key, a.allow_defaults)
        for p in a.pols.split(","):                     # fail now, not in every worker
            print(p, tuned_knobs(p)[1], file=sys.stderr)
    scen = list(ST.SCENARIOS) if a.scen == "all" else a.scen.split(",")
    seeds = [SEED0 + a.seed_step * k for k in range(a.seeds)]
    assert all(SEED0 <= s <= 809999 for s in seeds)
    d = os.path.join(OUT, a.tag)
    os.makedirs(d, exist_ok=True)
    jobs = jobs_for(scen, seeds, a.pols.split(","), a.rule_best)
    i, n = (int(x) for x in a.shard.split("/"))
    mine = jobs[i::n]
    if a.count:
        print(json.dumps(dict(jobs=len(jobs), shard=a.shard, mine=len(mine))))
        return
    if not a.merge_only:
        if FROZEN is not None:
            os.environ["STRESS_FROZEN"] = json.dumps(FROZEN)
        ck = os.path.join(d, f"ckpt_{i}of{n}.jsonl" if n > 1 else "ckpt.jsonl")
        pmap(job_env, mine, procs=a.procs, ckpt=ck)
    done = {}
    for f in sorted(glob.glob(os.path.join(d, "ckpt*.jsonl"))):
        for line in open(f):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:                 # a shard killed mid-write leaves a partial last line
                continue
            done[rec["k"]] = rec["r"]
    rows = [done[_key(j)] for j in jobs if _key(j) in done]
    with open(os.path.join(d, "rows.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + "\n")
    summ = summarise(rows)
    errs = [dict(scenario=r["scenario"], seed=r["seed"], pol=r["pol"], error=r["error"][-600:]) for r in rows if "error" in r]
    json.dump(dict(summary=summ, errors=errs, n_rows=len(rows), n_jobs=len(jobs)), open(os.path.join(d, "summary.json"), "w"),
              indent=1, default=float)
    json.dump(dict(argv=sys.argv, sites=ST.SITES, pipe=os.environ.get("STRESS_PIPE"), frozen=FROZEN),
              open(os.path.join(d, "config.json"), "w"), indent=1)
    print(json.dumps(dict(n=len(rows), of=len(jobs), errors=len(errs)), indent=1))


def job_env(a):
    """worker entry: frozen-knob setting travels by environment (spawned workers do not share module globals)."""
    global FROZEN
    if FROZEN is None and os.environ.get("STRESS_FROZEN"):
        FROZEN = tuple(json.loads(os.environ["STRESS_FROZEN"]))
    return job(a)


if __name__ == "__main__":
    main()
