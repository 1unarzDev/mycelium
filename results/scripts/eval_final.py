"""Final paired-seed evaluation harness (paper runs on fresh held-out seeds; W17, 12-06).

Per (regime, policy, seed) two missions on the same world draw:
  blank  World(blank=True): the true subject is undetectable, the mission runs the full horizon; POS(t) of the flown
         passes against the true in-grid prior under the calibrated pass model (w.pos_curve), pos_T, etd_rb.
  real   the truth mission: found, T, time to actionable (base review confirms a true chip), drones lost, false
         dispatches, cost (= T + c_loss lost + c_fd false dispatches, World.result).
Per (regime, seed, detector threshold) one bound job: optsearch.bound.coverage.CoverageBound curve on the same world
(upper bound on POS(t) for the team's airtime under the same pass model; see its docstring).

Policies (knobs from results/tune/<pol>_best.json 'final_mean' when present, else the hand-set defaults of
tune_rule.space; rollout uses the rule's shared knobs): rule (GreedyRate + responder), rollout (RolloutPlanner),
rollout_relay, mow_under, mow_above (Lawnmower), connected, rendezvous, returnrule (comms_baselines).

Regimes are config entries (REGIMES below, or --regimes-json FILE with {name: {...}} to add/override):
  team     legacy "N3R1" = 3 searchers + 1 relay; "N4R0A1" adds 1 perching anchor (role relay, perch=True); fleet
           grammar (optsearch/eval/fleet.py): groups <count><class A-F>[r|p][:cams|=cams] joined by '+', e.g. "4C",
           "3A+1F", "2A+2C", "6A:t320" (':' swaps the same-modality camera for a tier key, '=' gives the exact tuple)
  tmax     horizon (s)                    base   "alt" (IPP for even seeds, base_dx m east for odd), "ipp", or [dx, dy]
  radio    "halow" | "lora"               sites  list of site ids (dev forests default; HELDOUT names load the
  packs, slots, charge_w  logistics overrides       held-out worldpacks)
  comm     "real" (diagnostic oracles: "perfect" | "none")        c_fd_s  false-dispatch charge (s)

Usage
  python results/scripts/eval_final.py --tag dev_check --regimes core3 --pols rule,mow_under --seed0 650000 --seeds 8
  python results/scripts/eval_final.py --tag final --seeds 240 --shard 3/8 --procs 4     # one machine of eight
  python results/scripts/eval_final.py --tag final --seeds 240 --merge-only               # after copying ckpts
Run every shard with identical arguments except --shard, and the same results/tune/*_best.json and code on every box
(the job key includes the regime config and the knobs, so a mismatch shows up as missing rows at merge, never as mixed
rows). Preflight (existence checks, no data opened) runs first; --check-sites runs only that. A job that raises becomes
an error row (listed at merge, rerun with --retry-errors).
Each shard checkpoints to results/final/<tag>/ckpt_<i>of<n>.jsonl (rerun resumes); --merge-only (or the end of any
run) reads every ckpt_*.jsonl in the tag directory and writes, in results/final/<tag>/:
  missions.csv  one row per mission (mode blank|real), bound.csv one row per (regime, seed, thr). Fleet columns
                (SYSTEM §13): blank: dup_share / dup_self / dup_other (duplicate coverage, optsearch/eval/
                coverage_metrics.py), missed_mass / reach_mass / missed_share (reachable prior left at POD < 0.1),
                pos_share_<class>; real: lat_deliver_s = first true detection -> base delivery, split lat_hold_s (holder
                has no route to the base) + lat_route_s (route up, bytes moving), lat_review_s, link_share =
                delivery / (detection -> actionable); both: n_drones, fleet_usd (price table of fleet.py; empty until
                W19's results/fleet/prices.json exists). Time courses (every 30 min) go to curves.json.
  summary.json  per regime x policy: means ± SE, paired differences vs --ref, POS / bound, strata (subject distance
                from the IPP, base placement), unconditional P(found) = P(found | in grid) x (1 - p_out)
  curves.json   per regime: t grid, mean POS(t) ± SE per policy (blank), mean bound(t), P(found by t) and
                unconditional P(found by t) per policy (real)
  table.csv     flat (regime, policy, metric, mean, se, n, ref_diff, ref_diff_se, n_pairs) for the paper tables
Seeds and guards (W28): --block NAME declares the run's seed block (SEED_BLOCKS: dev blocks 50000 / 200000 / 400000 /
600000-679999 / glimpse_dev 680000-699999 / 700000 / 760000 / 800000 / 900000; fresh blocks finals_v1 1000000-1009999, fleet_fresh 1010000-1019999, glimpse_fresh 1020000-1029999).
guard_run (main, before any job) and guard_job (every worker job, before the world is built) raise GuardError when a
seed lies outside the declared block, a fresh block receives a dev site (incl. --dev-sites), a dev block receives a
held-out site, an undeclared run touches a held-out site, or any run's seeds fall in a fresh block it did not declare.
Every launch appends its block, seed range and sites to results/final/<tag>/guard_log.jsonl. Default seeds 900000+ (a
spent dev block); dev tests 650000+ with --block dev_eval; finals: --block finals_v1 --seed0 1000000.
Arms (W28): LADDER (L0 parallel sweep tuned + default, L1 fleet greedy, L2 + return, L3 + confirm/responder = rule_def,
L4 tuned rule, L5 rule_r, L6 ro_xcraq), '<fam>_def' = any family at its default knobs, hover (trivial, never launches).
rule_r is an alias of ro_roles (POL_ALIASES; the role rollout over the rule), not the extra registry's Distilled entry.
Extra mission columns: swept_km2_pod10/50/80, link_up_share / link_gap_max_s, returns_rtb / returns_report, lost_<cause>,
aborts, v_miss_s, c_fd_s, block. Analysis: results/scripts/analyse_final.py.

Finals (lead 12-07; --preset final): regimes fin_N3R1 / fin_N4R0 (3 h, world v1.1 defaults: clutter_share 0.8,
c_loss_s 600) on the 12 held-out forest sites (set A = worldpack HELDOUT classes E1/E2/E5, set B = HELDOUT_B), site =
sites[seed % 12], remote base = (seed // 12) % 2; policies FINAL_POLS with the stage-1 frozen planner knobs
(results/tune/frozen/<fam>_best.json best_mean_prm; ro_*, rule_* and registered extra policies take the rule's) and the
fixed detection pipeline PIPE_FINAL for every family (the second-stage pipeline tune was cancelled: knobs within noise,
W16): v2 P(true) score, LEAD_VALUE on, reviewer memory off, recheck off, mow with the responder's review-score queue.
Extra policies (W22's distilled planners) come from --extra-pols MODULE:DICT ({name: callable(prm) -> policy};
optsearch.plan.distill:FINAL_POLS); rule_r is ro_roles (POL_ALIASES) and never taken from the registry. Per mission also: obj_act_rb, repeat
reviews (rev_repeat: reviews of an object already reviewed; rev_repeat_rej: of one already rejected), and the summary
re-scores cost / obj_rb / obj_act_rb at c_loss 0 / 600 / 1800 (C_LOSS_RESCORE). Summaries per regime, per regime@A and
regime@B, with paired differences (seed-matched) vs every --ref (comma list; final: rule,ro_xcraq).
  python results/scripts/eval_final.py --preset final --tag final --shard 0/4 --procs 96
  python results/scripts/eval_final.py --preset final --tag final_dry --dev-sites --seeds 6 --allow-defaults  # dry run
Before the held-out sets may be run, only --check-sites (file existence, no data opened) touches them.
"""
import argparse, csv, glob, json, math, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pool import pmap                                                # noqa: E402
import tune_rule as T                                                 # noqa: E402

DEV_FOREST = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia"]
SEED0 = 900000
POS_DT = 300
DIST_BINS = [0, 250, 500, 1000, 2000, 5000, 1e9]
DEFAULT_POLS = "rule,rollout,mow_under,mow_above,connected,rendezvous,returnrule"
REGIMES = {
    # name: config; the lead fills these from the difficulty sweep (sweep_regime.py)
    "core3": dict(team="N3R1", tmax=10800, base="alt", radio="halow"),
    "N2R0": dict(team="N2R0", tmax=10800, base="alt", radio="halow"),
    "N4R0": dict(team="N4R0", tmax=10800, base="alt", radio="halow"),
    "N8R0": dict(team="N8R0", tmax=10800, base="alt", radio="halow"),
    "N3R1_far": dict(team="N3R1", tmax=10800, base=[1500.0, 0.0], radio="halow"),
    "N3R1_lora": dict(team="N3R1", tmax=10800, base="alt", radio="lora"),
}
# fleet regimes (SYSTEM §13; classes other than A need W20's per-drone DroneSpec). Remote base = (seed // n_sites) % 2
# with base_dx, as for the core regimes.
for _tm in ("4A", "4B", "4C", "2A+2C", "3A+1F", "2D+4A", "1E+4A", "8A", "8C", "4A+4C", "16A", "16C"):
    REGIMES["F_" + _tm.replace("+", "_")] = dict(team=_tm, tmax=10800, base="alt", radio="halow")
REGIMES["F_4C_far3k"] = dict(team="4C", tmax=10800, base=[3000.0, 0.0], radio="halow")
REGIMES["F_4A_far3k"] = dict(team="4A", tmax=10800, base=[3000.0, 0.0], radio="halow")
# finals (lead 12-07): see the docstring
FINAL_SITES = "heldout_ab"
REGIMES["fin_N3R1"] = dict(team="N3R1", tmax=10800, base="alt", radio="halow", sites=FINAL_SITES)
REGIMES["fin_N4R0"] = dict(team="N4R0", tmax=10800, base="alt", radio="halow", sites=FINAL_SITES)
# prior-mismatch robustness cell (W32, plan audit item 6; REALITY §1: the ISRID 50 % ring held 17 % of Yosemite
# subjects): truth="flat" | "far" (engine.true_prior; m / stretch = engine.TRUTH_FLAT_M / TRUTH_FAR_STRETCH, ASSUMED)
REGIMES["fin_N3R1_far"] = dict(REGIMES["fin_N3R1"], truth="far")   # O8 (W32 dev: "flat" only scales POS)
REGIMES["fin_N4R0_far"] = dict(REGIMES["fin_N4R0"], truth="far")
FAR_REGIME_POLS = "fin_N3R1_far=rule_r,rule,connected,rendezvous,returnrule,mow_under,mow_above;fin_N4R0_far=rule,connected,rendezvous,returnrule,mow_under,mow_above"
for _tm in ("N3R1", "N4R0"):      # O4 (lead 12-07): where links bind, LoRa 0.5 W, real vs perfect radio
    REGIMES[f"fin_lora_{_tm}"] = dict(team=_tm, tmax=10800, base="alt", radio="lora", sites=FINAL_SITES)
    REGIMES[f"fin_lora_{_tm}_p"] = dict(team=_tm, tmax=10800, base="alt", radio="lora", sites=FINAL_SITES, comm="perfect")
# measurement plan (docs/BENCHMARKS.md, lead 12-07): every arm in fin_N3R1; fin_N4R0 carries only the static no-relay
# control rule@4+0; the distilled arms (O7) are ongoing work and not in the finals
# fleet study on the cells where links bind after the report fix (lead 12-07: class C at a 3 km base; W26/W30 screen):
# team x radio (real / perfect), rule_r and rule, held-out sets A and B, block fleet_fresh
for _tm in ("4C", "3C+1Cr", "8C", "6C+2Cr"):
    _k = _tm.replace("+", "_")
    REGIMES[f"fs_{_k}_3k"] = dict(team=_tm, tmax=10800, base=[3000.0, 0.0], radio="halow", sites=FINAL_SITES)
    REGIMES[f"fs_{_k}_3k_p"] = dict(team=_tm, tmax=10800, base=[3000.0, 0.0], radio="halow", sites=FINAL_SITES,
                                    comm="perfect")
FLEET_REGIMES = ",".join(f"fs_{t.replace('+', '_')}_3k{p}" for t in ("4C", "3C+1Cr", "8C", "6C+2Cr") for p in ("", "_p"))
FLEET_POLS = "rule_r,rule"
FINAL_ARMS = ("rule_r,rule,connected,rendezvous,returnrule,mow_under,mow_above,ro_xcraq,rule_role,"
              "mow_under_def,mow_above_def,greedy_fleet,greedy_ret,rule_def,connected_def,rendezvous_def,returnrule_def,hover")
FINAL_REAL_ARMS = "rule_r,rule,connected,rendezvous,returnrule,mow_under,mow_above"   # real-mission cross-check arms
FINAL_REGIME_POLS = "fin_N4R0=rule,connected,rendezvous,returnrule,mow_under,mow_above"   # plan audit 12-07: every
                        # family also flies without a relay (the method can drop its relay; baselines must be able to too)
_LORA3 = "rule_r,rule,connected,rendezvous,returnrule,mow_under"
_LORA4 = "rule,rendezvous,returnrule"
FINAL_LORA_POLS = f"fin_lora_N3R1={_LORA3};fin_lora_N3R1_p={_LORA3};fin_lora_N4R0={_LORA4};fin_lora_N4R0_p={_LORA4}"
FINAL_POLS = "rule,connected,rendezvous,returnrule,mow_under,mow_above,ro_xcraq,rule_role,rule_r"   # ro_roles dropped
                        # (W28): rule_r is the same constructor (POL_ALIASES), so running both doubles that arm's cost
# Rule ladder (data brief O3; W28). Each rung is built from existing components; tuned rungs use the frozen / tuned
# knobs of their family, '_def' rungs the hand-set defaults of tune_rule.space (no tuning), all with PIPE when set.
LADDER = [
    ("L0", "mow_under", "field-practice parallel-track sweep under the canopy (Lawnmower 'under'), tuned knobs"),
    ("L0", "mow_above", "field-practice parallel-track sweep above the canopy (Lawnmower 'above'), tuned knobs"),
    ("L0d", "mow_under_def", "parallel-track sweep under the canopy at default knobs (tune_rule.space defaults)"),
    ("L0d", "mow_above_def", "parallel-track sweep above the canopy at default knobs"),
    ("L1", "greedy_fleet", "fleet greedy: GreedyRate at default knobs, teammates' claims discounted (claim_disc default "
                           "0.1), report=False confirm=False responder=False (energy RTB on: rtb_margin default)"),
    ("L2", "greedy_ret", "L1 + return (= return-to-report, report=True; energy RTB is on in every rung, GreedyRate has no "
                         "switch for it): a searcher holding a confident detection without a route "
                         "to the base flies back into link range)"),
    ("L3", "rule_def", "L2 + confirm + responder: report=True confirm=True responder=True = the rule at default knobs"),
    ("L4", "rule", "tuned rule (L3 at the frozen / tuned knobs)"),
    ("L5", "rule_r", "L4 + role rollout (relay <-> searcher); alias of ro_roles"),
    ("L6", "ro_xcraq", "full rollout (blocks and roles)"),
]
DEFAULT_ARMS = "connected_def,rendezvous_def,returnrule_def"   # comms baselines at default knobs (default rungs)
TRIVIAL_POLS = "hover"          # D2 metric check: the team never launches (Hover below)
LADDER_POLS = ",".join(p for _, p, _ in LADDER)
POL_ALIASES = {"rule_r": "ro_roles"}   # rule_r IS ro_roles (rollout over roles, rule blocks: VARIANTS['ro_roles'])
FINAL_REFS = "rule,ro_xcraq"
PIPE_FINAL = dict(score="v2", lead_value=True, rev_mem=None, recheck=False, mow_review_score=True,
                  thr=0.25, report_sched=True)   # report_sched: link-aware report timing for every family (W30, plan audit)   # detector operating point for EVERY family (W25 12-07): the measured thermal track FA
                              # model (detect.fa_confirmed_per_look) and calib_pod exist only at 0.25; --thr sweeps it
C_LOSS_RESCORE = (0.0, 600.0, 1800.0)
ORDER, ORDER_BLOCK = "cost", 12   # job order: "cost" (longest first) or "paired" (seed blocks of ORDER_BLOCK first; lead 12-07)
PIPE = None             # detection pipeline applied in every mission job (None: leave the module defaults; --preset final)
FROZEN = None           # (dir, key, allow_defaults): frozen planner knobs per family (--frozen)
EXTRA_POLS = {}         # name -> "module:DICT" (--extra-pols); resolved in the worker
BLOCK = None            # --block NAME (SEED_BLOCKS): declared seed block of the run, checked by guard_run / guard_job
DEV_SITES = False       # --dev-sites: FINAL_SITES regimes on the dev forests (dry runs before the held-out sets open)
REG_DEFAULTS = dict(team="N3R1", tmax=10800, base="alt", base_dx=1500.0, radio="halow", sites=None, packs=None,
                    slots=None, charge_w=None, comm="real", c_fd_s=None)

# Declared seed blocks (W28; --block NAME). kind 'dev': dev forests only (a held-out site raises); kind 'fresh': paper
# numbers, held-out forests only (a dev site raises, incl. --dev-sites). Every seed of a run must lie in its declared
# block, and seeds inside a fresh block need that block declared (dev runs cannot burn fresh seeds). A run that declares
# no block may not touch a held-out site at all. Ranges are inclusive. New blocks: add a row here, in the method tag.
SEED_BLOCKS = {
    "expert": dict(lo=50000, hi=59999, kind="dev", note="W22 expert / distillation data (gen_expert_data, 50000 / 51000)"),
    "tune": dict(lo=200000, hi=299999, kind="dev", note="tune_rule stage-1 (200000 + per-family offsets)"),
    "tune_pipe": dict(lo=400000, hi=499999, kind="dev", note="tune_pipeline (400000 / 490000 + family offsets)"),
    "dev_eval": dict(lo=600000, hi=679999, kind="dev", note="dev evaluations and dry runs (600000-670xxx)"),
    "glimpse_dev": dict(lo=680000, hi=699999, kind="dev", note="W29 glimpse-start battery on dev forests (glimpse_battery.py)"),
    "diag": dict(lo=700000, hi=759999, kind="dev", note="diag_value / conditioned pool 700000+, regime sweep 750000+"),
    "fleet_dev": dict(lo=760000, hi=799999, kind="dev", note="fleet study stage A/B on dev forests (760000+)"),
    "w23": dict(lo=800000, hi=809999, kind="dev", note="W23 stress suite"),
    "legacy_900k": dict(lo=900000, hi=999999, kind="dev",
                        note="the old default 'held-out' block (SEED0); spent by earlier loops, dev only"),
    "finals_v1": dict(lo=1000000, hi=1009999, kind="fresh", note="v1 finals (O1-O3, O6, O7) on held-out sets A + B"),
    "fleet_fresh": dict(lo=1010000, hi=1019999, kind="fresh", note="fresh fleet study (held-out forests)"),
    "glimpse_fresh": dict(lo=1020000, hi=1029999, kind="fresh",
                          note="O5 glimpse-start battery on held-out sets A + B (glimpse_battery.py, W29)"),
    "fresh_spare": dict(lo=1030000, hi=1099999, kind="fresh", note="reserved: replication blocks"),
}


class GuardError(RuntimeError):
    """a run or job outside its declared seed block / site split (raised, never warned)."""


def guard_run(block, seeds, cfgs, dev_sites=False, blocks=None):
    """refuse (GuardError) before any job runs or any site data is opened. Uses site ids only (no file is read):
    (a) a declared block: every seed inside it; (b) a fresh block: no dev site (a finals regime run with --dev-sites, or
    any regime on dev forests); (c) a dev block: no held-out site; (d) no block: no held-out site, and no seed inside a
    fresh block. Also: a seed inside some fresh block needs that block declared."""
    B = SEED_BLOCKS if blocks is None else blocks
    seeds = [int(x) for x in seeds]
    ho = heldout_ids()
    sites = {sid for c in cfgs for sid in c["sites"]}
    for name, b in B.items():
        if b["kind"] == "fresh" and name != block and any(b["lo"] <= x <= b["hi"] for x in seeds):
            raise GuardError(f"seeds in fresh block {name} [{b['lo']}, {b['hi']}] need --block {name} (run declares "
                             f"{block!r})")
    if block is None:
        bad = sorted(sites & ho)
        if bad:
            raise GuardError(f"no --block declared and the run touches held-out sites {bad}")
        return None
    if block not in B:
        raise GuardError(f"unknown block {block!r}; declared blocks: {sorted(B)}")
    b = B[block]
    out = [x for x in seeds if not b["lo"] <= x <= b["hi"]]
    if out:
        raise GuardError(f"block {block} is [{b['lo']}, {b['hi']}]; seeds outside it: {out[:5]}{' ...' if len(out) > 5 else ''}")
    if b["kind"] == "fresh":
        if dev_sites:
            raise GuardError(f"fresh block {block}: --dev-sites (a finals regime on dev forests) is a dry run; use a dev block")
        bad = sorted(sites - ho)
        if bad:
            raise GuardError(f"fresh block {block} receives dev sites {bad}")
    elif b["kind"] == "dev":
        bad = sorted(sites & ho)
        if bad:
            raise GuardError(f"dev block {block} receives held-out sites {bad}")
    else:
        raise GuardError(f"block {block}: unknown kind {b['kind']!r}")
    return b


def guard_job(job, blocks=None):
    """the same rules per job, in the worker, before the world is built (job['block'] is set only by a declared run).
    The job's site is cfg['sites'][seed % n], exactly as make_world picks it."""
    cfg, seed = job["cfg"], int(job["seed"])
    sid = cfg["sites"][seed % len(cfg["sites"])]
    guard_run(job.get("block"), [seed], [dict(cfg, sites=[sid])], blocks=blocks)


# ---------------------------------------------------------------------------------------------------------------------
def heldout_ids():
    from optsearch.worldpack import sites as WS
    return {s["id"] for s in WS.HELDOUT + getattr(WS, "HELDOUT_B", [])}     # set A + set B (worldpacks_heldout/)


def heldout_ab():
    """the finals' 12 sites: set A (held-out forest classes E1 / E2 / E5, as the dev forests) then set B."""
    from optsearch.worldpack import sites as WS
    return ([s["id"] for s in WS.HELDOUT if s["cls"] in ("E1", "E2", "E5")]
            + [s["id"] for s in getattr(WS, "HELDOUT_B", [])])


def set_of(sid):
    from optsearch.worldpack import sites as WS
    if sid in {s["id"] for s in WS.HELDOUT}:
        return "A"
    if sid in {s["id"] for s in getattr(WS, "HELDOUT_B", [])}:
        return "B"
    return "dev"


_SITES = {}


def load_site(sid):
    """dev or held-out site by name (held-out worldpacks live in worldpacks_heldout/). OPTSEARCH_KEEP_SITES=k (k > 0)
    keeps at most k sites (and the comms baselines' link tables) per worker: RAM on big pools; results unchanged (the
    caches are pure functions of the site)."""
    from optsearch.world import site as S
    if sid not in _SITES:
        keep = int(os.environ.get("OPTSEARCH_KEEP_SITES", "0") or 0)
        if keep > 0 and len(_SITES) >= keep:
            import gc
            from optsearch.plan import comms_baselines as CB
            _SITES.clear(); CB._TABLES.clear(); _BOUNDS.clear()
            gc.collect()
        _SITES[sid] = S.load(sid, split="heldout" if sid in heldout_ids() else "dev")
    return _SITES[sid]


def parse_team(tm):
    """team string (legacy 'N3R1' / 'N4R0A1' or fleet grammar '2A+2C') -> (searchers, relays, anchors)."""
    from optsearch.eval import fleet as FL
    return FL.team_counts(tm)


def regime_cfg(name, regs):
    cfg = dict(REG_DEFAULTS); cfg.update(regs[name]); cfg["name"] = name
    if cfg["sites"] == FINAL_SITES:
        cfg["sites"] = list(DEV_FOREST) if DEV_SITES else heldout_ab()
    cfg["sites"] = list(cfg["sites"] or DEV_FOREST)
    return cfg


_RADIO0 = {}


def _radio_set(cfg):
    """optional regime key radio_kw {Radio field: value} (e.g. the burst chain p_gb / p_bg, W20 12-07): replaces the
    team radio's fields in optsearch.world.radio.RADIOS for this job. The world and the planners look radios up there by
    name, so both see the same channel. Restored to the module values in every job without the key."""
    from optsearch.world import radio as R
    import dataclasses
    if not _RADIO0:
        _RADIO0.update(R.RADIOS)
    R.RADIOS.update(_RADIO0)
    if cfg.get("radio_kw"):
        R.RADIOS[cfg["radio"]] = dataclasses.replace(_RADIO0[cfg["radio"]], **cfg["radio_kw"])


def make_world(cfg, seed, blank):
    """the world of (regime, seed); identical draws for blank / real / bound."""
    from optsearch.sim import engine as E
    import dataclasses
    from optsearch.eval import fleet as FL
    _radio_set(cfg)
    team = FL.make_team(cfg["team"], radio=cfg["radio"])     # legacy teams: identical specs to the frozen harness
    sid = cfg["sites"][seed % len(cfg["sites"])]
    b = cfg["base"]
    if b == "alt":
        off = (float(cfg["base_dx"]), 0.0) if (seed // len(cfg["sites"])) % 2 else None   # not seed % 2 (ties remote to site)
    elif b == "ipp":
        off = None
    else:
        off = (float(b[0]), float(b[1]))
    kw = dict(t_max=int(cfg["tmax"]), blank=blank, comm=cfg["comm"])
    if off is not None:
        kw["ipp_offset"] = off
    if cfg.get("c_fd_s") is not None:
        kw["c_fd_s"] = float(cfg["c_fd_s"])
    if cfg.get("truth") is not None:              # prior mismatch (W32, plan audit item 6): engine.TRUTH_*; planners
        kw["truth"] = cfg["truth"]                  # keep the ISRID / category prior, subject + POS use the truth
    site = load_site(sid)
    lg_over = {k2: cfg[k1] for k1, k2 in (("packs", "packs_per_drone"), ("slots", "charge_slots"),
                                          ("charge_w", "charge_w")) if cfg.get(k1) is not None}
    if lg_over:                                    # same draw, logistics replaced (diag_value.py pattern)
        w0 = E.World(site, team, seed=seed, **kw)
        w0.cond.logistics = dataclasses.replace(w0.cond.logistics, **lg_over)
        kw["cond"] = w0.cond
    w = E.World(site, team, seed=seed, **kw)
    return w, sid, off


def preflight(cfgs):
    """existence checks only (no held-out data is opened): worldpack, 1 m CHM / 10 m DTM, ERA5 climate hours."""
    from optsearch.world import site as S, climate as CL
    have_clim = set(CL.sites())
    probs = []
    for cfg in cfgs:
        for sid in cfg["sites"]:
            split = "heldout" if sid in heldout_ids() else "dev"
            for f in (f"{S.WP_DIRS[split]}/{sid}.npz", f"{S.F1_RAW}/{sid}/chm_1m_hw6.4.npy",
                      f"{S.F1_RAW}/{sid}/dtm_10m_hw6.4.npy"):
                if not os.path.exists(f):
                    probs.append(f"{cfg['name']}: {sid}: missing {f}")
            if sid not in have_clim:
                probs.append(f"{cfg['name']}: {sid}: no ERA5 hours in {CL.HOURS_NPZ} (World() would fail)")
    return sorted(set(probs))


# ---------------------------------------------------------------------------------------------------------------------
RULE_BEST = None        # (path, key): frozen rule knobs for the rule family (rule, rollout*, ro_*), --rule-best


def tuned_knobs(pol, use_tuned=True):
    """(knobs, source) for a policy: --rule-best FILE[key] for the rule family when given, else
    results/tune/<fam>_best.json final_mean, else hand-set defaults."""
    if pol == "hover":                                  # trivial arm: no knobs (thr only, for the job's threshold)
        return dict(thr=0.25), "default"
    if pol in ("greedy_fleet", "greedy_ret"):          # ladder L1 / L2: always the rule's hand-set defaults
        return T.defaults(T.space("rule")), "default"
    if pol.endswith("_def"):                           # default rung of any family (rule_def, mow_*_def, connected_def..)
        return T.defaults(T.space(pol[:-4])), "default"
    fam = pol.split("@")[1] if "@" in pol else \
        "rule" if pol.startswith(("rollout", "ro_", "rule_")) or pol in EXTRA_POLS else pol   # ro_roles@<base>: base knobs
    if use_tuned and FROZEN is not None:              # finals: stage-1 frozen knobs for every family
        fdir, key, allow = FROZEN
        f = os.path.join(fdir, f"{fam}_best.json")
        if os.path.exists(f):
            return dict(json.load(open(f))[key]), f"frozen:{fam}:{key}"
        if not allow:
            raise SystemExit(f"{f} missing (stage-1 frozen knobs); --allow-defaults only for dry runs")
        return T.defaults(T.space(fam)), "default"
    if fam == "rule" and use_tuned and RULE_BEST is not None:
        path, key = RULE_BEST
        return dict(json.load(open(path))[key]), f"frozen:{os.path.basename(path)}:{key}"
    d = os.path.join(HERE, "..", "tune")
    f = os.path.join(d, f"{fam}_best.json")
    if use_tuned and os.path.exists(f):
        return dict(json.load(open(f))["final_mean"]), "tuned"
    return T.defaults(T.space(fam)), "default"


def _extra(spec, pol):
    import importlib
    mod, name = spec.split(":")
    m = importlib.import_module(mod)
    reg = getattr(m, name)
    if pol not in reg and pol.startswith("rl@") and hasattr(m, "_rl_over"):   # learned roles over any base family
        return m._rl_over(pol.split("@", 1)[1])                               # (W22's constructor; role_all_<fam>.npz)
    if pol not in reg:
        raise KeyError(f"{pol} not registered in {spec} (has {sorted(reg)})")
    return reg[pol]


def _extra_models(spec):
    import importlib
    md = getattr(importlib.import_module(spec.split(":")[0]), "FINAL_MODELS", None)
    return os.path.realpath(md) if md else md          # the target, not a symlink's name (W22 repoints it)


class Hover:
    """trivial arm for the D2 metric check (W28): the team never launches (no plan is ever issued, every drone stays on
    the ground at the base). POS stays 0, so obj_act_rb = t_max + V_MISS: any metric that does not rank this far below
    the parallel sweep is broken. Not a planner."""

    def reset(self, w):
        pass

    def decide(self, w):
        pass


def make_policy(pol, prm, pipe=None, extra=None):
    """policy object of arm `pol` with knobs prm. Aliases (POL_ALIASES) resolve first: rule_r is ro_roles (RolloutPlanner
    with VARIANTS['ro_roles']: the rule's block choice, role rollout relay <-> searcher), never the extra registry's entry.
    Ladder rungs (LADDER): greedy_fleet / greedy_ret = GreedyRate at default knobs with report / confirm / responder
    switched as listed there; '<fam>_def' = family fam at its hand-set default knobs; hover = Hover."""
    if pol in POL_ALIASES:                              # an alias never comes from the extra registry
        pol, extra = POL_ALIASES[pol], None
    if pol == "hover":
        return Hover()
    if pol in ("greedy_fleet", "greedy_ret"):           # L1 / L2 (no responder: FIFO base review queue, as the rule
        from optsearch.plan import greedy as G          # without its responder)
        kw = {k: v for k, v in prm.items() if k != "thr"}
        return G.GreedyRate(responder=False, report=(pol == "greedy_ret"), confirm=False, above_transit=T.AT, **kw)
    if pol.endswith("_def"):                            # default rung: the family's constructor at default knobs
        pol = pol[:-4]
    if extra is not None:                               # registered policy (W22: distill.FINAL_POLS), rule's knobs
        return _extra(extra, pol)(dict(prm))
    if pol == "rule_role":                              # the rule with its role choice (relay <-> searcher by rate)
        return T.make("rule", {**prm, "role_choice": True})
    if pol.startswith("mow") and pipe and pipe.get("mow_review_score"):
        return T.make(pol, {**prm, "review_score": True})   # base review queue by the responder's P(true)
    if pol == "rule_nc":                                # coordination ablation: teammates' block claims ignored
        return T.make("rule", {**prm, "claim_disc": 1.0})   # (looks still shared over the links)
    if pol.startswith("ro_roles@"):                     # W16: rollout over roles around base <fam> (RO.RoleOver)
        from optsearch.plan import rollout as RO
        return RO.role_over(pol.split("@")[1], prm)
    if pol.startswith("ro_"):                           # W16's named rollout variants: rule knobs < variant (w16_diag)
        from optsearch.plan import rollout as RO
        return RO.RolloutPlanner(**{**{k: v for k, v in prm.items() if k != "thr"}, **RO.VARIANTS[pol]})
    if pol.startswith("rollout"):
        from optsearch.plan import rollout as RO
        shared = {k: v for k, v in prm.items() if k in T.SHARED and k != "thr"}
        return RO.RolloutRelay(**shared) if pol == "rollout_relay" else RO.RolloutPlanner(**shared)
    return T.make(pol, prm)


def _curve(w, tmax):
    """POS at t = 0, POS_DT, ..., tmax (held flat after the last record; a real mission stops at the find)."""
    grid = np.arange(0, int(tmax) + 1, POS_DT)
    if not w.pos_curve:
        return [0.0] * len(grid)
    ts = np.array([a for a, _ in w.pos_curve], float); ps = np.array([b for _, b in w.pos_curve], float)
    idx = np.searchsorted(ts, grid, side="right") - 1
    return [round(float(ps[i]), 5) if i >= 0 else 0.0 for i in idx]


_BOUNDS = {}


def _bound_for(cfg, seed, thr):
    """per-worker cache of the coverage bound of (regime, seed, threshold) for the blank-mission diagnostics."""
    from optsearch.bound import coverage as CB
    from optsearch.world import detect as D
    k = (json.dumps(cfg, sort_keys=True), seed, thr)
    if k not in _BOUNDS:
        if len(_BOUNDS) > 4:
            _BOUNDS.clear()
        D.set_threshold(thr)
        w, _, _ = make_world(cfg, seed, blank=True)
        _BOUNDS[k] = CB.CoverageBound(w)
    return _BOUNDS[k]


def review_counts(w):
    """base reviews in order; an object is the subject (true chips), a persistent clutter object (engine clutter_obj), or
    a single random false alarm. rev_repeat: reviews of an object reviewed before; rev_repeat_rej: of one rejected
    before (the reviewer's time spent again on a known false object, or on the subject after a miss)."""
    rv = w.know[w.N].reviewed
    cobj = getattr(w, "clutter_obj", {}) or {}
    truep = getattr(w, "_chip_p", {}) or {}
    seen, rej, n_rep, n_rej = set(), set(), 0, 0
    for pid, ok in rv.items():
        o = ("s",) if pid in truep else (("c", cobj[pid]) if pid in cobj else ("f", pid))
        n_rep += o in seen
        n_rej += o in rej
        seen.add(o)
        if not ok:
            rej.add(o)
    return dict(rev_n=len(rv), rev_repeat=n_rep, rev_repeat_rej=n_rej, rev_objects=len(seen))


SWEPT_POD = (0.1, 0.5, 0.8)     # swept area (km^2) at POD >= x: the lawnmower's home metric (evaluation only)


def swept_km2(w):
    """area (km^2) of grid cells whose cumulative POD 1 - exp(M_c) at the end of the mission is >= x, x in SWEPT_POD, from
    the engine's look log (the credits the POS record uses; coverage_metrics.entries_from_chunks). Pure read of w."""
    from optsearch.eval import coverage_metrics as CM
    from optsearch.world import site as S
    _, _, c, v = CM.entries_from_chunks(w.chunks, extra=[dr.miss for dr in w.drones], t_extra=float(w.t))
    M = np.bincount(c, v, minlength=S.N * S.N) if len(c) else np.zeros(S.N * S.N)
    pod = -np.expm1(M)
    a = S.RES * S.RES / 1e6
    return {f"swept_km2_pod{int(round(x * 100))}": round(float((pod >= x).sum() * a), 4) for x in SWEPT_POD}


class UptimeProbe:
    """link uptime (Connected / Rendezvous home metric; evaluation only, pure observation, no RNG): at every link update,
    each alive airborne drone whose current role is searcher counts as up when the base heard it in this update (base
    knowledge last_contact == t, i.e. it is in the base's comms component). up_share = up / (up + down) over the mission;
    gap = longest stretch (s) any one such searcher went without a base contact while airborne."""

    def __init__(self, w):
        self.w, self.up, self.n = w, 0, 0
        self._orig = w._exchange
        self._gap = {}
        self.max_gap = 0.0
        w._exchange = self._exchange

    def _exchange(self):
        self._orig()
        w = self.w
        roles = getattr(w, "role_now", None)
        lc = w.know[w.N].last_contact
        for j, d in enumerate(w.drones):
            role = roles[j] if roles is not None else w.team[j].role
            if not d.alive or d.band == "ground" or role != "searcher":
                self._gap.pop(j, None)
                continue
            self.n += 1
            if lc[j] >= w.t:
                self.up += 1
                self._gap.pop(j, None)
            else:
                t0 = self._gap.setdefault(j, float(w.t))
                self.max_gap = max(self.max_gap, float(w.t) - t0)

    def result(self):
        return dict(link_up_share=(round(self.up / self.n, 4) if self.n else None), link_gap_max_s=round(self.max_gap))


def job_fn(job):
    """one job; an exception becomes an error row (checkpointed, excluded from the summary, retried with
    --retry-errors) so one bad mission cannot stop a shard."""
    guard_job(job)                                    # outside the try: a guard violation stops the shard (raises)
    try:
        return _job(job)
    except Exception:
        import traceback
        return dict(kind=job["kind"], regime=job["cfg"]["name"], seed=job["seed"], pol=job.get("pol"),
                    error=traceback.format_exc()[-2000:])


def _job(job):
    kind, cfg, seed = job["kind"], job["cfg"], job["seed"]
    from optsearch.world import detect as D, behavior as BH
    D.FA_SCALE = 1.0
    pipe = job.get("pipe")
    if pipe is not None:                              # fixed detection pipeline (finals), set in every job
        from optsearch.plan import respond as RS
        from optsearch.belief import grid as GB
        RS.P_TRUE_MODEL = pipe["score"]; RS.LEAD_VALUE = bool(pipe["lead_value"])
        RS.REV_MEMORY_M = pipe["rev_mem"]; GB.RECHECK_REJECTED = bool(pipe["recheck"])
        RS.REPORT_SCHED = bool(pipe.get("report_sched", False))   # W30 (key absent: off; old job keys unchanged)
    t0 = time.time()
    if kind == "bound":
        from optsearch.bound import coverage as CB
        D.set_threshold(job["thr"])
        w, sid, off = make_world(cfg, seed, blank=True)
        b = CB.CoverageBound(w)
        grid = np.arange(0, int(cfg["tmax"]) + 1, POS_DT)
        det = [b.detail(float(t)) for t in grid]
        bc = [round(d["bound"], 5) for d in det]
        inf = {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v) for k, v in b.info.items()
               if k not in ("states", "classes")}
        return dict(kind=kind, regime=cfg["name"], seed=seed, thr=job["thr"], site=sid, set=set_of(sid),
                    remote=int(off is not None),
                    bound_T=bc[-1], etd_lb=round(CB.etd_bound(grid, bc, cfg["tmax"]), 1), bound_curve=bc,
                    binding_T=("time" if det[-1]["time"] <= det[-1]["energy"] else "energy"),
                    gap_T=round(abs(det[-1]["time"] - det[-1]["time_primal"]), 8), n_states=len(b.states),
                    wall_s=round(time.time() - t0, 1), classes=b.info.get("classes"), **inf)
    pol, prm = job["pol"], job["prm"]
    D.set_threshold(prm.get("thr", 0.25))
    w, sid, off = make_world(cfg, seed, blank=(kind == "blank"))
    sx0, sy0 = w.subject.x, w.subject.y
    from optsearch.eval import coverage_metrics as CM, fleet as FL
    probe = CM.LatencyProbe(w) if kind == "real" else None          # evaluation only: observes the link updates
    upt = UptimeProbe(w)                                            # evaluation only: base contact per link update
    r = w.run(make_policy(pol, prm, pipe, job.get("extra")))
    c = r["cond"]
    p_out = float(BH.p_out(BH.CATS[w.category], w.ipp)) if w.category else 0.0
    base = dict(kind=kind, regime=cfg["name"], pol=pol, knobs=job["src"], thr=prm.get("thr", 0.25), seed=seed,
                site=sid, set=set_of(sid), remote=int(off is not None), base_ipp_m=round(math.hypot(*w.ipp)), lost=int(r["lost"]),
                dets_false=int(r["dets_false"]), false_dispatch=int(r.get("false_dispatch", 0)),
                pack_wait_s=round(float(r.get("pack_wait_s", 0.0))), dist_under=round(float(r["dist_under"])),
                dist_above=round(float(r["dist_above"])), pos_T=round(float(r["pos_T"]), 5),
                etd_rb=round(float(r["etd_rb"]), 1), obj_rb=round(float(r["obj_rb"]), 1), category=w.category, p_out=round(p_out, 5),
                tod=c["tod"], th_under=c["th_under"], th_above=c["th_above"], u100=c["u100"], tmax=int(cfg["tmax"]),
                pos_curve=_curve(w, cfg["tmax"]), wall_s=None, n_drones=len(w.team),
                fleet_usd=FL.fleet_usd(w.team, w.cond.logistics.packs_per_drone),
                clamps=int(r.get("clamps", 0) or 0), team=cfg["team"], c_loss_s=float(w.c_loss_s),
                obj_act_rb=(round(float(r["obj_act_rb"]), 1) if r.get("obj_act_rb") is not None else None),
                etd_act_rb=(round(float(r["etd_act_rb"]), 1) if r.get("etd_act_rb") is not None else None),
                pos_act_T=(round(float(r["pos_act_T"]), 5) if r.get("pos_act_T") is not None else None),
                **review_counts(w))
    base.update(block=job.get("block"), v_miss_s=float(w.v_miss_s), c_fd_s=float(w.c_fd_s), **upt.result(),
                returns_rtb=sum(1 for e in w.events if e[1] == "plan" and e[3] == "rtb"),
                returns_report=sum(1 for e in w.events if e[1] == "plan" and e[3] == "report"),
                aborts=int(w.stats.get("aborts", 0)))
    for e in w.events:                                # drone losses by cause
        if e[1] == "lost":
            kk = f"lost_{e[3]}"
            base[kk] = base.get(kk, 0) + 1
    try:
        base.update(swept_km2(w))
    except Exception as e:                           # a diagnostic never costs the mission row
        base.update(swept_error=repr(e)[:200])
    for k_ in ("dlv_lat_mean_s", "dlv_lat_p90_s", "delivered"):    # every chip: detection -> base delivery (engine)
        if r.get(k_) is not None:
            base[k_] = round(float(r[k_]), 1)
    for e in w.events:                                # illegal plans the engine clamped, per drone class and kind
        if e[1] == "clamp":
            kk = f"clamps_{FL.drone_class(w.team[e[2]])}"
            base[kk] = base.get(kk, 0) + 1
    if kind == "blank" and job.get("cov", True):      # duplicate / missed coverage (evaluation only)
        try:
            cm = CM.from_world(w)
            base.update(dup_share=round(cm["dup_share"], 5), dup_self=round(cm["dup_self"], 5),
                        dup_other=round(cm["dup_other"], 5), missed_mass=round(cm.get("missed_mass", 0.0), 5),
                        reach_mass=round(cm.get("reach_mass", 0.0), 5), missed_share=round(cm.get("missed_share", 0.0), 5),
                        **{f"pos_share_{k}": round(v["pos_share"], 5) for k, v in cm["per_class"].items()},
                        **{f"dup_share_{k}": round(v["dup_share"], 5) for k, v in cm["per_class"].items()},
                        reach_m=cm["reach_m"], cov_course=dict(t=cm["course"]["t"],
                                                               dup_share=[round(x, 5) for x in cm["course"]["dup_share"]],
                                                               missed_mass=[round(x, 5) for x in cm["course"]["missed_mass"]],
                                                               class_pos_share={k: [round(x, 5) for x in v] for k, v in
                                                                                cm["course"]["class_pos_share"].items()}),
                        per_drone=[{k: (round(v, 5) if isinstance(v, float) else v) for k, v in d.items()}
                                   for d in cm["per_drone"]])
        except Exception as e:                       # a diagnostic never costs the mission row
            base.update(dup_share=None, cov_error=repr(e)[:200])
    if kind == "blank" and job.get("util", True):     # credit in the bound's resource units (see coverage.py)
        try:
            ru = _bound_for(cfg, seed, prm.get("thr", 0.25)).resource_used(w)
            base.update(util_T=round(ru["used_T"] / max(ru["cap_T"], 1e-9), 4),
                        util_E=round(ru["used_E"] / max(ru["cap_E"], 1e-9), 4), used_T_s=round(ru["used_T"]))
        except Exception as e:                       # a diagnostic never costs the mission row
            base.update(util_T=None, util_E=None, util_error=repr(e)[:200])
    if kind == "real":
        tdet = min([e[0] for e in w.events if e[1] == "det" and e[3]], default=None)
        tdel = min([e[0] for e in w.events if e[1] == "deliver" and e[3]], default=None)
        base.update(found=int(r["found"]), T=float(r["T"]), t_actionable=(float(w.t_found) if w.t_found is not None
                                                                          else None),
                    t_first_true_det=tdet, t_first_true_deliver=tdel, cost=float(r["cost"]),
                    t_responder=round(float(r["t_responder"])), dets_true=int(r["dets_true"]),
                    subj_r_ipp=round(math.hypot(sx0 - w.ipp[0], sy0 - w.ipp[1])),
                    subj_r_base=round(math.hypot(sx0, sy0)), delay_h=r.get("delay_h"))
        lat = probe.result()
        base.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in lat.items()
                     if k not in ("t_first_true_det", "t_first_true_deliver")})
    base["wall_s"] = round(time.time() - t0, 1)
    import resource
    base["rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)   # worker's peak so far
    return base


# ---------------------------------------------------------------------------------------------------------------------
def build_jobs(regs, regimes, pols, seeds, use_tuned, modes, with_bound=True):
    jobs = []
    for rn in regimes:
        cfg_full = regime_cfg(rn, regs)
        # a regime may name its own policies and modes (fleet_study.py); kept out of the job's cfg so job keys (and
        # checkpoints) do not depend on which policy list a stage ran
        cfg = {k: v for k, v in cfg_full.items() if k not in ("pols", "modes")}
        thrs = set()
        for pol in (cfg_full.get("pols") or pols):
            prm, src = tuned_knobs(pol, use_tuned)
            if PIPE is not None and PIPE.get("thr") is not None:     # pipeline's operating point over the tuned thr
                prm, src = {**prm, "thr": float(PIPE["thr"])}, f"{src}+thr{float(PIPE['thr']):g}"
            thrs.add(float(prm.get("thr", 0.25)))
            for s in seeds:
                for m in modes:
                    if cfg_full.get("modes") is not None and m not in cfg_full["modes"]:
                        continue
                    j = dict(kind=m, cfg=cfg, seed=s, pol=pol, prm=prm, src=src)
                    if BLOCK is not None:                # declared block in the key and in the row (guard_job)
                        j["block"] = BLOCK
                    if PIPE is not None:
                        j["pipe"] = PIPE
                    if pol in EXTRA_POLS:                # model set in the key: a new model set never mixes rows
                        j["extra"], j["extra_models"] = EXTRA_POLS[pol], _extra_models(EXTRA_POLS[pol])
                    jobs.append(j)
        if with_bound:
            for th in sorted(thrs):
                for s in seeds:
                    jobs.append(dict(kind="bound", cfg=cfg, seed=s, thr=th, **({"block": BLOCK} if BLOCK else {})))
    # long jobs first (balanced tail): big teams, long horizons, rollout; then interleave by seed
    def cost(j):
        c = sum(parse_team(j["cfg"]["team"])) * j["cfg"]["tmax"]
        if j["kind"] == "bound":
            return 0.3 * j["cfg"]["tmax"]
        if j["pol"].startswith("ro_"):
            return c * 3.0 * (0.5 if j["kind"] == "real" else 1.0)
        if j["pol"].endswith("_r"):                      # role rollout every 300 s (rule_r, distilled_r)
            return c * 2.0 * (0.5 if j["kind"] == "real" else 1.0)
        return c * (3.0 if j["pol"].startswith("rollout") else 1.0) * (0.5 if j["kind"] == "real" else 1.0)
    if ORDER == "paired":                                # finals: whole seed blocks first, so a stopped or partial run
        rank = {sd: k for k, sd in enumerate(sorted({j["seed"] for j in jobs}))}   # still leaves complete paired blocks
        return sorted(jobs, key=lambda j: (rank[j["seed"]] // ORDER_BLOCK, -cost(j), j["seed"], j["kind"], j.get("pol", "")))
    return sorted(jobs, key=lambda j: (-cost(j), j["seed"], j["kind"], j.get("pol", "")))


def shard(jobs, spec):
    i, n = (int(x) for x in spec.split("/"))
    assert 0 <= i < n
    return jobs[i::n]


def read_ckpts(d):
    from _pool import _key
    done = {}
    for f in sorted(glob.glob(os.path.join(d, "ckpt_*.jsonl"))):
        for line in open(f):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:            # a shard killed mid-write leaves a partial last line
                continue
            done[rec["k"]] = rec["r"]
    return done


# ---------------------------------------------------------------------------------------------------------------------
def _ms(x):
    x = np.asarray([v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))], float)
    if len(x) == 0:
        return None, None, 0
    return float(x.mean()), (float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None), int(len(x))


def _paired(a, b):
    """mean and paired SE of a - b over common seeds (dicts seed -> value)."""
    ks = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in ks if a[k] is not None and b[k] is not None], float)
    if len(d) == 0:
        return None, None, 0
    return float(d.mean()), (float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else None), int(len(d))


def _refs(ref):
    return [x for x in (ref.split(",") if isinstance(ref, str) else list(ref)) if x]


def with_sets(rows):
    """rows plus a copy per row under regime '<regime>@<set>' (held-out sets A / B reported separately) when the rows
    span more than one site set."""
    if len({r.get("set") for r in rows}) < 2:
        return rows
    return rows + [dict(r, regime=f"{r['regime']}@{r['set']}") for r in rows if r.get("set")]


def _resc(v, r, c):
    """a cost-type metric re-scored at drone-loss charge c (the mission was charged r['c_loss_s'] per loss)."""
    if v is None:
        return None
    return v + (c - r.get("c_loss_s", 600.0)) * r["lost"]


def summarise(rows, ref):
    refs = _refs(ref)
    ref = refs[0] if refs else None
    real = [r for r in rows if r["kind"] == "real"]
    blank = [r for r in rows if r["kind"] == "blank"]
    bnd = [r for r in rows if r["kind"] == "bound"]
    regimes = sorted({r["regime"] for r in rows})
    S, C, table = {}, {}, []
    for rn in regimes:
        bd = {(r["seed"], r["thr"]): r for r in bnd if r["regime"] == rn}
        bmax = {}
        for (s, th), r in bd.items():
            bmax[s] = max(bmax.get(s, 0.0), r["bound_T"])
        pols = sorted({r["pol"] for r in real + blank if r["regime"] == rn})
        S[rn] = {}
        tgrid = None
        C[rn] = dict(policies={})
        bcs = {}
        for r in bnd:
            if r["regime"] == rn:
                bcs.setdefault(r["seed"], []).append(np.asarray(r["bound_curve"]))
        if bcs:                                       # per seed: max over the thresholds the policies use
            L = min(len(c) for cs in bcs.values() for c in cs)
            arr = np.array([np.max([c[:L] for c in cs], axis=0) for cs in bcs.values()])
            C[rn]["bound_mean"] = arr.mean(0).round(5).tolist()
            C[rn]["bound_se"] = (arr.std(0, ddof=1) / math.sqrt(len(arr))).round(5).tolist() if len(arr) > 1 else None
            C[rn]["bound_mean_by_thr"] = {}
            for th in sorted({r["thr"] for r in bnd if r["regime"] == rn}):
                cs = [np.asarray(r["bound_curve"][:L]) for r in bnd if r["regime"] == rn and r["thr"] == th]
                C[rn]["bound_mean_by_thr"][str(th)] = np.mean(cs, axis=0).round(5).tolist()
        per_pol = {}
        for pol in pols:
            R = {r["seed"]: r for r in real if r["regime"] == rn and r["pol"] == pol}
            B = {r["seed"]: r for r in blank if r["regime"] == rn and r["pol"] == pol}
            per_pol[pol] = (R, B)
        cls_keys = sorted({k for r in blank if r["regime"] == rn for k in r if k.startswith("pos_share_")})
        for pol in pols:
            R, B = per_pol[pol]
            m = {}
            fleet_metrics = [
                ("dup_share", B, lambda r: r.get("dup_share")), ("dup_self", B, lambda r: r.get("dup_self")),
                ("dup_other", B, lambda r: r.get("dup_other")), ("missed_mass", B, lambda r: r.get("missed_mass")),
                ("missed_share", B, lambda r: r.get("missed_share")), ("reach_mass", B, lambda r: r.get("reach_mass")),
                ("fleet_usd", B, lambda r: r.get("fleet_usd")),
                ("lat_deliver_min", R, lambda r: r["lat_deliver_s"] / 60 if r.get("lat_deliver_s") is not None else None),
                ("lat_hold_min", R, lambda r: r["lat_hold_s"] / 60 if r.get("lat_hold_s") is not None else None),
                ("lat_route_min", R, lambda r: r["lat_route_s"] / 60 if r.get("lat_route_s") is not None else None),
                ("lat_review_min", R, lambda r: r["lat_review_s"] / 60 if r.get("lat_review_s") is not None else None),
                ("lat_actionable_min", R, lambda r: r["lat_actionable_s"] / 60 if r.get("lat_actionable_s") is not None
                 else None),
                ("link_share", R, lambda r: r.get("link_share")), ("hold_share", R, lambda r: r.get("hold_share"))]
            fleet_metrics += [(k, B, (lambda kk: (lambda r: r.get(kk, 0.0)))(k)) for k in cls_keys]
            # finals: actionable-time objective, repeat reviews, costs re-scored at other drone-loss charges
            fin = [("obj_act_rb_min", B, lambda r: r["obj_act_rb"] / 60 if r.get("obj_act_rb") is not None else None),
                   ("pos_act_T", B, lambda r: r.get("pos_act_T")),
                   ("rev_n", R, lambda r: r.get("rev_n")), ("rev_repeat", R, lambda r: r.get("rev_repeat")),
                   ("rev_repeat_rej", R, lambda r: r.get("rev_repeat_rej")),
                   ("rev_n_blank", B, lambda r: r.get("rev_n")), ("rev_repeat_blank", B, lambda r: r.get("rev_repeat")),
                   ("rev_repeat_rej_blank", B, lambda r: r.get("rev_repeat_rej"))]
            for c in C_LOSS_RESCORE:
                fin += [(f"cost_min_cl{int(c)}", R, (lambda cc: lambda r: _resc(r["cost"], r, cc) / 60)(c)),
                        (f"obj_rb_min_cl{int(c)}", B, (lambda cc: lambda r: _resc(r.get("obj_rb"), r, cc) / 60
                                                       if r.get("obj_rb") is not None else None)(c)),
                        (f"obj_act_rb_min_cl{int(c)}", B, (lambda cc: lambda r: _resc(r.get("obj_act_rb"), r, cc) / 60
                                                           if r.get("obj_act_rb") is not None else None)(c))]
            fleet_metrics += fin
            for key, src, f in [
                    ("found", R, lambda r: r["found"]),
                    ("found_uncond", R, lambda r: r["found"] * (1 - r["p_out"])),
                    ("T_min", R, lambda r: r["T"] / 60), ("cost_min", R, lambda r: r["cost"] / 60),
                    ("t_actionable_min_given_found", R, lambda r: r["t_actionable"] / 60 if r["found"] else None),
                    ("lost_real", R, lambda r: r["lost"]), ("false_dispatch", R, lambda r: r["false_dispatch"]),
                    ("dets_false_real", R, lambda r: r["dets_false"]),
                    ("pos_T", B, lambda r: r["pos_T"]), ("etd_rb_min", B, lambda r: r["etd_rb"] / 60),
                    ("obj_rb_min", B, lambda r: r.get("obj_rb", float("nan")) / 60),
                    ("lost_blank", B, lambda r: r["lost"]),
                    ("util_T", B, lambda r: r.get("util_T")), ("util_E", B, lambda r: r.get("util_E")), ("pack_wait_h_blank", B, lambda r: r["pack_wait_s"] / 3600),
                    ("pos_over_bound", B, lambda r: (r["pos_T"] / bd[(r["seed"], r["thr"])]["bound_T"])
                     if (r["seed"], r["thr"]) in bd and bd[(r["seed"], r["thr"])]["bound_T"] > 0 else None),
                    ("bound_T", B, lambda r: bd[(r["seed"], r["thr"])]["bound_T"] if (r["seed"], r["thr"]) in bd
                     else None),
                    ("etd_lb_min", B, lambda r: bd[(r["seed"], r["thr"])]["etd_lb"] / 60 if (r["seed"], r["thr"]) in bd
                     else None),
                    ("pos_exceeds_bound", B, lambda r: (float(r["pos_T"] > bd[(r["seed"], r["thr"])]["bound_T"] + 1e-6))
                     if (r["seed"], r["thr"]) in bd else None)] + fleet_metrics:
                vals = {s: f(r) for s, r in src.items()}
                mean, se, n = _ms(vals.values())
                ent = dict(mean=mean, se=se, n=n)
                trow = dict(regime=rn, policy=pol, metric=key, mean=mean, se=se, n=n)
                for k_, rf in enumerate(refs):            # paired (seed-matched) difference pol - ref, its SE
                    dm = dse = dn = None
                    if pol != rf and rf in per_pol:
                        Rr, Br = per_pol[rf]
                        srcr = Rr if src is R else Br
                        vr = {s: f(r) for s, r in srcr.items()}
                        dm, dse, dn = _paired(vals, vr)
                        ent[f"vs_{rf}"] = dict(diff=dm, se=dse, n=dn)
                        if k_ == 0:
                            ent.update(ref_diff=dm, ref_diff_se=dse, n_pairs=dn)
                    if k_ == 0:
                        trow.update(ref_diff=dm, ref_diff_se=dse, n_pairs=dn)
                    else:
                        trow.update({f"d_vs_{rf}": dm, f"d_vs_{rf}_se": dse, f"n_vs_{rf}": dn})
                m[key] = ent
                table.append(trow)
            # ratio of means (POS / bound) with the bound of the policy's threshold
            if B:
                pb = [(r["pos_T"], bd[(r["seed"], r["thr"])]["bound_T"]) for r in B.values() if (r["seed"], r["thr"]) in bd]
                if pb:
                    m["pos_over_bound_ratio_of_means"] = float(np.mean([a for a, _ in pb]) / max(np.mean([b for _, b in pb]), 1e-12))
            # strata
            strata = {}
            for lo, hi in zip(DIST_BINS[:-1], DIST_BINS[1:]):
                rr = [r for r in R.values() if lo <= r["subj_r_ipp"] < hi]
                strata[f"subj_{int(lo)}-{int(hi) if hi < 1e8 else 'inf'}m"] = dict(zip(("found", "se", "n"),
                                                                                _ms([r["found"] for r in rr])))
            for rem in (0, 1):
                rr = [r for r in R.values() if r["remote"] == rem]
                bb = [r for r in B.values() if r["remote"] == rem]
                strata["base_remote" if rem else "base_ipp"] = dict(
                    found=_ms([r["found"] for r in rr]), pos_T=_ms([r["pos_T"] for r in bb]),
                    etd_rb_min=_ms([r["etd_rb"] / 60 for r in bb]))
            m["strata"] = strata
            S[rn][pol] = m
            # curves
            cp = {}
            if B:
                L = min(len(r["pos_curve"]) for r in B.values())
                arr = np.array([r["pos_curve"][:L] for r in B.values()])
                cp["pos_mean"] = arr.mean(0).round(5).tolist()
                cp["pos_se"] = (arr.std(0, ddof=1) / math.sqrt(len(arr))).round(5).tolist() if len(arr) > 1 else None
                tgrid = (np.arange(L) * POS_DT).tolist()
                cc = [r["cov_course"] for r in B.values() if r.get("cov_course")]
                if cc:                                    # coverage time course (30 min), mean over seeds
                    Lc = min(len(c["t"]) for c in cc)
                    cp["cov_t"] = cc[0]["t"][:Lc]
                    for kk in ("dup_share", "missed_mass"):
                        a_ = np.array([c[kk][:Lc] for c in cc if len(c[kk]) >= Lc])
                        if len(a_):
                            cp[kk + "_mean"] = a_.mean(0).round(5).tolist()
                    cls_all = sorted({k for c in cc for k in c["class_pos_share"]})
                    cp["class_pos_share_mean"] = {k: np.mean([c["class_pos_share"].get(k, [0.0] * Lc)[:Lc] for c in cc],
                                                             axis=0).round(5).tolist() for k in cls_all}
            if R:
                tm = max(r["tmax"] for r in R.values())
                tg = np.arange(0, tm + 1, POS_DT)
                F_ = np.array([[1.0 if (r["found"] and r["t_actionable"] is not None and r["t_actionable"] <= t) else 0.0
                                for t in tg] for r in R.values()])
                q = np.array([1 - r["p_out"] for r in R.values()])
                cp["pfound_by_t"] = F_.mean(0).round(5).tolist()
                cp["pfound_by_t_se"] = (F_.std(0, ddof=1) / math.sqrt(len(F_))).round(5).tolist() if len(F_) > 1 else None
                cp["pfound_uncond_by_t"] = (F_ * q[:, None]).mean(0).round(5).tolist()
                cp["t_real"] = tg.tolist()
            C[rn]["policies"][pol] = cp
        C[rn]["t"] = tgrid
    return S, C, table


NON_CSV = ("pos_curve", "bound_curve", "cov_course", "per_drone", "reach_m", "classes")


def write_outputs(d, rows, ref):
    os.makedirs(d, exist_ok=True)
    for kind, fname in (("mission", "missions.csv"), ("bound", "bound.csv")):
        rr = [r for r in rows if (r["kind"] == "bound") == (kind == "bound")]
        if not rr:
            continue
        keys = []
        for r in rr:
            for k in r:
                if k not in keys and k not in NON_CSV:
                    keys.append(k)
        with open(os.path.join(d, fname), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); wr.writeheader(); wr.writerows(rr)
    S, C, table = summarise(with_sets(rows), ref)
    json.dump(dict(ref=ref, pos_dt=POS_DT, summary=S), open(os.path.join(d, "summary.json"), "w"), indent=1, default=float)
    json.dump(C, open(os.path.join(d, "curves.json"), "w"), default=float)
    if table:
        with open(os.path.join(d, "table.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(table[0])); wr.writeheader(); wr.writerows(table)
    return S


def print_summary(S, ref):
    refs = _refs(ref)
    ref = refs[0] if refs else None
    for rn, pols in S.items():
        print(f"== {rn} (ref {ref})")
        print(f"{'policy':14} {'n':>4} {'found':>13} {'uncond':>7} {'pos_T':>13} {'pos/bnd':>8} {'etd min':>8} "
              f"{'cost min':>9} {'lost':>5} {'FD':>5} {'d pos_T vs ref':>17} {'d cost vs ref':>15}")
        for pol, m in pols.items():
            g = lambda k, f="{:.3f}": (f.format(m[k]["mean"]) if m.get(k, {}).get("mean") is not None else "-")
            se = lambda k: (f"±{m[k]['se']:.3f}" if m.get(k, {}).get("se") is not None else "")
            dd = lambda k, f: (f"{m[k]['ref_diff']:+{f}}±{m[k]['ref_diff_se']:{f}}"
                               if m.get(k, {}).get("ref_diff_se") is not None else "")
            n = max(m.get("found", {}).get("n", 0), m.get("pos_T", {}).get("n", 0))
            print(f"{pol:14} {n:4d} {g('found') + se('found'):>13} {g('found_uncond'):>7} {g('pos_T') + se('pos_T'):>13} "
                  f"{g('pos_over_bound', '{:.2f}'):>8} {g('etd_rb_min', '{:.1f}'):>8} {g('cost_min', '{:.1f}'):>9} "
                  f"{g('lost_real', '{:.2f}'):>5} {g('false_dispatch', '{:.1f}'):>5} {dd('pos_T', '.3f'):>17} "
                  f"{dd('cost_min', '.1f'):>15}")
        if any(m.get("dup_share", {}).get("n") or m.get("link_share", {}).get("n") for m in pols.values()):
            print(f"   {'fleet':11} {'dup':>6} {'self':>6} {'other':>6} {'missed':>7} {'miss/reach':>10} {'link sh':>8} "
                  f"{'hold sh':>8} {'deliv min':>9} {'fleet $':>9}")
            for pol, m in pols.items():
                g = lambda k, f="{:.3f}": (f.format(m[k]["mean"]) if m.get(k, {}).get("mean") is not None else "-")
                print(f"   {pol:11} {g('dup_share'):>6} {g('dup_self'):>6} {g('dup_other'):>6} {g('missed_mass'):>7} "
                      f"{g('missed_share'):>10} {g('link_share'):>8} {g('hold_share'):>8} {g('lat_deliver_min', '{:.1f}'):>9} "
                      f"{g('fleet_usd', '{:.0f}'):>9}")
        for rf in refs:                               # paired differences (pol - ref, seed-matched) with their SE
            rows_ = [(pol, m) for pol, m in pols.items() if any(f"vs_{rf}" in v for v in m.values() if isinstance(v, dict))]
            if not rows_:
                continue
            ks = [("cost_min", "d cost min", ".1f"), ("found", "d found", ".3f"), ("obj_rb_min", "d obj_rb min", ".1f"),
                  ("obj_act_rb_min", "d obj_act min", ".1f"), ("pos_T", "d pos_T", ".3f"), ("lost_real", "d lost", ".2f"),
                  ("false_dispatch", "d FD", ".2f"), ("rev_repeat", "d rev rep", ".1f")]
            print(f"   paired vs {rf}: " + " ".join(f"{h:>17}" for _, h, _ in ks))
            for pol, m in rows_:
                cells = []
                for k, _, f in ks:
                    v = m.get(k, {}).get(f"vs_{rf}")
                    cells.append(f"{v['diff']:+{f}}±{v['se']:{f}}" if v and v["diff"] is not None and v["se"] is not None
                                 else "-")
                print(f"   {pol:>{len(rf) + 11}}: " + " ".join(f"{c:>17}" for c in cells))
        ex = [(pol, m["pos_exceeds_bound"]["mean"], m["pos_exceeds_bound"]["n"]) for pol, m in pols.items()
              if m.get("pos_exceeds_bound", {}).get("n")]
        if ex:
            print("   POS above the coverage bound (share of blank missions; must be 0): "
                  + ", ".join(f"{p} {v:.3f}/{n}" for p, v, n in ex))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preset", default=None, choices=("final",),
                    help="final: fin_N3R1,fin_N4R0 x FINAL_POLS, refs rule,ro_xcraq, frozen knobs, PIPE_FINAL")
    ap.add_argument("--frozen", default=None, help="dir of frozen <fam>_best.json (final: results/tune/frozen_v11sel, the one-world selection)")
    ap.add_argument("--frozen-key", default="best_mean_prm")
    ap.add_argument("--allow-defaults", action="store_true", help="dry runs: hand-set knobs when a frozen file is missing")
    ap.add_argument("--dev-sites", action="store_true", help="dry runs: held-out regimes on the dev forests")
    ap.add_argument("--extra-pols", default=None, help="MODULE:DICT of {name: callable(prm) -> policy} "
                    "(final: optsearch.plan.distill:FINAL_POLS)")
    ap.add_argument("--keep-sites", type=int, default=None, help="per-worker site cache size (RAM; final: 2)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--regimes", default="core3")
    ap.add_argument("--regimes-json", default=None, help="JSON {name: config} added to / overriding REGIMES")
    ap.add_argument("--pols", default=DEFAULT_POLS)
    ap.add_argument("--ref", default="rule")
    ap.add_argument("--seed0", type=int, default=SEED0)
    ap.add_argument("--seeds", type=int, default=240)
    ap.add_argument("--modes", default="blank,real", help="blank,real | blank | real | none (bound only)")
    ap.add_argument("--no-bound", action="store_true")
    ap.add_argument("--knobs", default="tuned", choices=("tuned", "default"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--retry-errors", action="store_true", help="rerun jobs that ended in an error row")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "final"))
    ap.add_argument("--check-sites", action="store_true", help="only run the existence preflight and exit")
    ap.add_argument("--rule-best", default=None, help="frozen rule knobs JSON for the rule family (rule, ro_*)")
    ap.add_argument("--rule-key", default="best_mean_prm")
    ap.add_argument("--order", default=None, choices=("cost", "paired"), help="job order; paired = complete seed blocks of 12 first (finals default)")
    ap.add_argument("--pipe", default=None, choices=("final",), help="final: PIPE_FINAL detection pipeline without the rest of --preset final (fleet study)")
    ap.add_argument("--thr", default=None, choices=("0.1", "0.25", "0.5", "tuned"),
                    help="detector threshold with --preset final / --pipe final (default PIPE_FINAL's 0.25, the measured "
                         "operating point); 0.1 = sensitivity run (use its own --tag); tuned = each family's tuned thr")
    ap.add_argument("--no-report-sched", action="store_true", help="ablation: PIPE key report_sched=False (default on in PIPE_FINAL)")
    ap.add_argument("--report-sched", action="store_true", help="W30: PIPE key report_sched=True (respond.REPORT_SCHED, "
                    "every family) with --preset final / --pipe final; absent = off and the old job keys")
    ap.add_argument("--regime-pols", default=None,
                    help="per-regime policy subset, e.g. fin_N4R0=rule,ro_roles;fin_N3R1=... (others: --pols); job keys "
                         "do not depend on it (trimmed finals)")
    ap.add_argument("--tmax-override", type=int, default=None, help="dry runs: every regime's horizon (s)")
    ap.add_argument("--block", default=None, help="declared seed block (SEED_BLOCKS: " + ", ".join(
        f"{k} {v['lo']}-{v['hi']} {v['kind']}" for k, v in SEED_BLOCKS.items()) + "); required for held-out sites")
    pre, _ = ap.parse_known_args()
    if pre.preset == "final":
        ap.set_defaults(regimes="fin_N3R1,fin_N4R0", pols=FINAL_ARMS, regime_pols=FINAL_REGIME_POLS,
                        ref=FINAL_REFS, frozen=os.path.join(HERE, "..", "tune", "frozen_v11sel"),
                        extra_pols="optsearch.plan.distill:FINAL_POLS", keep_sites=2)
    a = ap.parse_args()
    ORDER = a.order or ("paired" if a.preset == "final" else "cost")
    if a.preset == "final" or a.pipe == "final":
        PIPE = dict(PIPE_FINAL)
        if a.thr is not None:
            PIPE["thr"] = None if a.thr == "tuned" else float(a.thr)
        if a.report_sched:
            PIPE["report_sched"] = True
        if a.no_report_sched:
            PIPE["report_sched"] = False
    elif a.thr is not None:
        raise SystemExit("--thr needs --preset final or --pipe final")
    elif a.report_sched:
        raise SystemExit("--report-sched needs --preset final or --pipe final")
    if a.frozen:
        FROZEN = (os.path.abspath(a.frozen), a.frozen_key, a.allow_defaults)
    DEV_SITES = a.dev_sites
    if a.keep_sites:
        os.environ["OPTSEARCH_KEEP_SITES"] = str(a.keep_sites)       # inherited by the pool workers
    if a.extra_pols:
        import importlib
        _reg = getattr(importlib.import_module(a.extra_pols.split(":")[0]), a.extra_pols.split(":")[1])
        EXTRA_POLS = {p: a.extra_pols for p in _reg if p not in POL_ALIASES}   # rule_r: alias, never the registry's
        for p in (a.pols or "").split(","):              # rl@<fam> for a base the registry does not list
            if p.startswith("rl@") and p not in EXTRA_POLS:
                EXTRA_POLS[p] = a.extra_pols
    regs = dict(REGIMES)
    if a.regimes_json:
        regs.update(json.load(open(a.regimes_json)))
    a.regime_pols = {"LORA": FINAL_LORA_POLS, "FINAL": FINAL_REGIME_POLS, "FAR": FAR_REGIME_POLS}.get(a.regime_pols, a.regime_pols)
    a.pols = {"FINAL_REAL_ARMS": FINAL_REAL_ARMS, "FINAL_ARMS": FINAL_ARMS}.get(a.pols, a.pols)
    for item in (a.regime_pols or "").split(";"):
        if item.strip():
            rn_, ps_ = item.split("=", 1)
            regs[rn_.strip()] = dict(regs[rn_.strip()], pols=[p for p in ps_.split(",") if p])
            for p in regs[rn_.strip()]["pols"]:      # rl@<fam> named only here still resolves through the registry
                if a.extra_pols and p.startswith("rl@") and p not in EXTRA_POLS:
                    EXTRA_POLS[p] = a.extra_pols
    if a.rule_best:
        RULE_BEST = (a.rule_best, a.rule_key)
    if a.tmax_override:
        regs = {k: dict(v, tmax=a.tmax_override) for k, v in regs.items()}
    regimes = [r for r in a.regimes.split(",") if r]
    for rn in regimes:
        if rn not in regs:
            sys.exit(f"unknown regime {rn}; known: {sorted(regs)}")
    pols = [p for p in a.pols.split(",") if p]
    seeds = [a.seed0 + k for k in range(a.seeds)]
    d = os.path.join(a.out, a.tag)
    os.makedirs(d, exist_ok=True)
    modes = [m for m in a.modes.split(",") if m in ("blank", "real")]       # --modes none: bound jobs only
    probs = preflight([regime_cfg(rn, regs) for rn in regimes])
    if a.check_sites:                                  # existence only; no frozen knobs needed
        for rn in regimes:
            c_ = regime_cfg(rn, regs)
            print(f"{rn}: team {c_['team']} tmax {c_['tmax']} sites {c_['sites']} "
                  f"sets {sorted({set_of(x) for x in c_['sites']})}")
        print("\n".join(probs) or "preflight ok")
        sys.exit(1 if probs else 0)
    BLOCK = a.block
    cfgs_ = [regime_cfg(rn, regs) for rn in regimes]
    blk = guard_run(BLOCK, seeds, cfgs_, dev_sites=DEV_SITES)       # raises before any job or site load
    if not a.merge_only:                               # the guard's log (D6 integrity check traces seeds to it)
        import subprocess
        try:
            head = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        except Exception:
            head = None
        with open(os.path.join(d, "guard_log.jsonl"), "a") as f:
            f.write(json.dumps(dict(t=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), argv=sys.argv, git=head,
                                    block=BLOCK, block_range=(blk and [blk["lo"], blk["hi"]]), seeds=[seeds[0], seeds[-1]],
                                    n_seeds=len(seeds), dev_sites=DEV_SITES, shard=a.shard,
                                    sites={c["name"]: c["sites"] for c in cfgs_},
                                    sets={c["name"]: sorted({set_of(x) for x in c["sites"]}) for c in cfgs_})) + "\n")
    jobs = build_jobs(regs, regimes, pols, seeds, a.knobs == "tuned", modes, not a.no_bound)
    if probs and not a.merge_only:
        sys.exit("preflight failed:\n" + "\n".join(probs))
    if a.retry_errors:                                 # drop error rows from the checkpoints so they rerun
        for f in glob.glob(os.path.join(d, "ckpt_*.jsonl")):
            lines = open(f).readlines()
            keep = [l for l in lines if '"error"' not in l]
            with open(os.path.join(d, "retried.jsonl"), "a") as fr:   # analyse_final: an error row whose key is
                for l in lines:                                      # listed here failed its one rerun (W31)
                    if '"error"' in l:
                        try:
                            fr.write(json.dumps(dict(k=json.loads(l)["k"], t=time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                         time.gmtime()))) + "\n")
                        except (json.JSONDecodeError, KeyError):
                            pass
            open(f, "w").writelines(keep)
    if not a.merge_only:
        mine = shard(jobs, a.shard)
        i, n = a.shard.split("/")
        print(f"[eval_final] {a.tag}: {len(jobs)} jobs, shard {a.shard}: {len(mine)}", file=sys.stderr, flush=True)
        from optsearch import compat as _compat
        json.dump(dict(argv=sys.argv, flags=_compat.state(), pipe=PIPE, frozen=FROZEN, extra=EXTRA_POLS, regimes={rn: regime_cfg(rn, regs) for rn in regimes}, pols=pols,
                       seeds=[seeds[0], seeds[-1]], knobs={p: tuned_knobs(p, a.knobs == "tuned") for p in pols}),
                  open(os.path.join(d, f"config_{i}of{n}.json"), "w"), indent=1, default=str)
        pmap(job_fn, mine, procs=a.procs, ckpt=os.path.join(d, f"ckpt_{i}of{n}.jsonl"))
    from _pool import _key
    done = read_ckpts(d)
    rows = [done[_key(j)] for j in jobs if _key(j) in done]
    errs = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    print(f"[eval_final] merged {len(rows)} / {len(jobs)} jobs, {len(errs)} errors", file=sys.stderr, flush=True)
    for r in errs[:5]:
        print(f"  error {r['kind']} {r['regime']} {r.get('pol')} {r['seed']}:\n{r['error'][-600:]}", file=sys.stderr)
    if rows:
        S = write_outputs(d, rows, a.ref)
        print_summary(S, a.ref)
