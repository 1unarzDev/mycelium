"""Analysis of a finals run (W28, W31): results/final/<tag>/missions.csv (eval_final.py output; one or more tag
directories = batches) -> <out>/analysis.json (RESULTS-ready numbers) + tables.md (markdown tables).

Primary metric (lead, 12-07): obj_act_rb in minutes = expected actionable time to find on blank missions from the POS
curve (etd_act_rb) + V_MISS x (1 - pos_act_T) + c_loss x lost + c_fd x false dispatches (engine World.result; the
mission's own c_loss_s / v_miss_s / c_fd_s). Lower is better. Its parts (etd_act_rb, pos_act_T, lost, FD) and obj_rb are
reported beside it; real-mission find rate and realized cost (World.result 'cost') are the outcome cross-check.

Measurement-plan contrasts (W31; FINAL_CONTRASTS below, edit there): specs 'arm@regime - arm@regime', paired by seed
(a seed gives the same site, subject and conditions in every regime; site mismatches are counted). 'arm@{r1|r2}' takes
the arm's better team (lower mean primary over the seeds paired with the other side, chosen on the analysed data: a
conservative choice for the method). A spec without '@' is within each regime (old form 'a-b').
  O1  rule_r@fin_N3R1 vs each baseline family at fin_N3R1, at fin_N4R0, and at its better team; Holm-adjusted seed
      bootstrap p across the O1 family; equivalence verdict vs the comms rules at DELTA_MIN on obj_act:
      'better' (upper 95 % bound < 0), 'not worse' (< +DELTA_MIN), otherwise 'not distinguishable'
  O2  rule_r vs rule@N3R1, rule@N4R0, rule_role@N3R1; ro_xcraq vs rule_r
  O4  real - perfect radio for each LoRa cell and arm
  The primary contrast (PRIMARY_CONTRAST) gets a forest-level cluster bootstrap CI (resample the forests, then seeds
  within each forest) next to the seed CI; every plan contrast carries both on the primary.

Failure handling (W31): seeds are analysed in complete blocks of BLOCK_SIZE (eval_final's paired order: block k =
seeds seed0 + 12k ... + 12k + 11 of the batch's config). A block counts for a mission kind only when every planned
(arm, regime) job of that kind in it has a row: a mission row, or an error row that also failed its one rerun
(eval_final --retry-errors logs the retried keys in retried.jsonl; --errors-final treats every error row so). Only
those failed-rerun rows get the arm's worst observed score (--no-impute drops them); NaN primaries are dropped from
pairs and counted. Planned vs analysed seeds are reported per batch.

Produces, per regime and per site group (set A, set B, pooled; dev rows form group 'dev'):
  contrasts   paired differences arm1 - arm2 over common seeds, mean, SE, a seed-level bootstrap 95 % CI (percentile,
              --boot resamples, default 10k; fixed --boot-seed) and two-sided bootstrap p, per metric; seed win / tie /
              loss counts
  site_wins   per-site mean paired difference and the number of sites (forests) the first arm wins
  felt        minutes earlier (= -diff of the primary, with CI) and forests won out of n
  ladder      eval_final.LADDER rungs: primary mean + CI, find rate, and the paired step vs the previous rung present
  home        each baseline's home metric for every arm (swept area, duplicate / missed coverage, link uptime and gap,
              delivery delay, returns, losses by cause); columns absent from older runs show as None
  failures    failed-rerun errors (imputed), pending errors, missing jobs, NaN primaries, real not found, clamps
  rescore     the contrasts re-scored at c_loss 0 / 600 / 1800 s x V_MISS 6 / 24 / 72 h, and at c_fd 0 / 60 / 300 s
              (the objective is additive in each charge, so the one-way c_fd column composes with any c_loss x V_MISS
              cell: shift = (c_fd - row c_fd) x FD difference)
  estimand    per arm: blank POS (pos_T, pos_act_T) and the primary vs the real find rate; Spearman rank correlation of
              the arm orderings (the 06 lesson: a model-based estimand must order arms as the real outcome does)
  delivery    real missions per arm: delivery latency (lat_deliver_s: first true detection -> base), detection ->
              actionable (lat_actionable_s), t_actionable (found; and censored at the horizon), beside the blank primary;
              per-mission values in analysis.json

Usage
  python results/scripts/analyse_final.py --tag final_v1                       # results/final/final_v1/missions.csv
  python results/scripts/analyse_final.py --dir results/final/lead_r0 --dir results/final/lead_r1 \\
      --contrasts "rule_r%returnrule@core3M - rule%returnrule@N4R0L"
Reads ckpt_*.jsonl when missions.csv is absent (dry runs that were never merged). Opens nothing but the tag directories.
"""
import argparse, csv, glob, json, math, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ---- constants the lead edits ---------------------------------------------------------------------------------------
DELTA_MIN = 5.0                 # O1 equivalence margin vs the comms rules on obj_act (minutes)
BLOCK_SIZE = 12                 # eval_final.ORDER_BLOCK: one seed per forest per block
V_MISS_DEFAULT = 86400.0        # optsearch.sim.engine.V_MISS_S (rows from before W28 do not carry v_miss_s)
C_LOSS_DEFAULT = 600.0
C_FD_DEFAULT = 60.0             # optsearch.sim.engine.C_FD_S
C_LOSS_GRID = (0.0, 600.0, 1800.0)
V_MISS_GRID_H = (6.0, 24.0, 72.0)
C_FD_GRID = (0.0, 60.0, 300.0)
ALIASES = {"ro_roles": "rule_r"}   # eval_final.POL_ALIASES (inverse): rule_r IS ro_roles; applied before any '%' suffix

METHOD_AT = "rule_r@fin_N3R1"
TEAMS = "{fin_N3R1|fin_N4R0}"   # 'better team' selector
O1_FAMILIES = ("connected", "rendezvous", "returnrule", "mow_under", "mow_above")
O1_COMMS = ("connected", "rendezvous", "returnrule")      # equivalence verdict at DELTA_MIN
LORA_CELLS = {"fin_lora_N3R1": ("rule_r", "rule", "connected", "rendezvous", "returnrule", "mow_under"),
              "fin_lora_N4R0": ("rule", "rendezvous", "returnrule")}   # eval_final._LORA3 / _LORA4
FLEET_CELLS = ("fs_4C_3k", "fs_3C_1Cr_3k", "fs_8C_3k", "fs_6C_2Cr_3k")
PRIMARY_CONTRAST = f"{METHOD_AT} - mow_under@{TEAMS}"
FINAL_CONTRASTS = (
    [("O1", f"{METHOD_AT} - {b}@fin_N3R1") for b in O1_FAMILIES]
    + [("O1", f"{METHOD_AT} - {b}@fin_N4R0") for b in O1_FAMILIES]
    + [("O1", f"{METHOD_AT} - {b}@{TEAMS}") for b in O1_FAMILIES]
    + [("O2", f"{METHOD_AT} - rule@fin_N3R1"), ("O2", f"{METHOD_AT} - rule@fin_N4R0"),
       ("O2", f"{METHOD_AT} - rule_role@fin_N3R1"), ("O2", f"ro_xcraq@fin_N3R1 - {METHOD_AT}")]
    + [("O4", f"{a}@{c} - {a}@{c}_p") for c, arms in LORA_CELLS.items() for a in arms]
    + [("O8", f"rule_r@fin_N3R1_far - {b}@fin_N3R1_far") for b in O1_FAMILIES]          # prior mismatch (truth far)
    + [("O8", f"rule_r@fin_N3R1_far - {b}@fin_N4R0_far") for b in O1_FAMILIES]
    + [("O8", "rule_r@fin_N3R1_far - rule@fin_N4R0_far")]
    + [("O4b", f"{a}@{c} - {a}@{c}_p") for c in FLEET_CELLS for a in ("rule_r", "rule")]   # fleet study, 3 km base
    + [("O4b", f"rule_r@{c} - rule@{c}") for c in FLEET_CELLS]
    + [("O4b", f"rule@fs_3C_1Cr_3k - rule@fs_4C_3k"), ("O4b", "rule@fs_6C_2Cr_3k - rule@fs_8C_3k"),
       ("O4b", "rule@fs_8C_3k - rule@fs_4C_3k")]
)

BASELINES = ("rule", "mow_under", "mow_above", "connected", "rendezvous", "returnrule")
LADDER_FALLBACK = [("L0", "mow_under"), ("L0", "mow_above"), ("L0d", "mow_under_def"), ("L0d", "mow_above_def"),
                   ("L1", "greedy_fleet"), ("L2", "greedy_ret"), ("L3", "rule_def"), ("L4", "rule"), ("L5", "rule_r"),
                   ("L6", "ro_xcraq")]


def _ladder():
    try:
        import eval_final as EF                    # the harness's definitions (one source)
        return [(r, p, d) for r, p, d in EF.LADDER]
    except Exception:
        return [(r, p, "") for r, p in LADDER_FALLBACK]


def alias(pol):
    if pol is None:
        return pol
    head, sep, tail = str(pol).partition("%")
    return ALIASES.get(head, head) + sep + tail


# ---- metrics: name -> (mission kind, value(row), direction (-1 lower is better, +1 higher), unit) -------------------
def _f(r, k):
    v = r.get(k)
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else v


def _div(v, s):
    return None if v is None else v / s


def obj_act(r, c_loss=None, v_miss_h=None, c_fd=None):
    """obj_act_rb (s) re-scored at drone-loss charge c_loss (s), miss charge v_miss_h (h) and false-dispatch charge
    c_fd (s per dispatch); None keeps the row's."""
    v = _f(r, "obj_act_rb")
    if v is None:
        return None
    if c_loss is not None:
        v += (c_loss - (_f(r, "c_loss_s") if _f(r, "c_loss_s") is not None else C_LOSS_DEFAULT)) * (_f(r, "lost") or 0)
    if v_miss_h is not None:
        p = _f(r, "pos_act_T")
        if p is None:
            return None
        v += (v_miss_h * 3600.0 - (_f(r, "v_miss_s") or V_MISS_DEFAULT)) * (1.0 - p)
    if c_fd is not None:
        v += (c_fd - (_f(r, "c_fd_s") if _f(r, "c_fd_s") is not None else C_FD_DEFAULT)) * (_f(r, "false_dispatch") or 0)
    return v


def _t_cens(r):
    """real t_actionable, censored at the horizon when not found (s)."""
    if _f(r, "found") is None:
        return None
    if r.get("found"):
        return _f(r, "t_actionable")
    return _f(r, "tmax") or _f(r, "T")


METRICS = {
    "obj_act_rb_min": ("blank", lambda r: _div(obj_act(r), 60), -1, "min"),
    "etd_act_rb_min": ("blank", lambda r: _div(_f(r, "etd_act_rb"), 60), -1, "min"),
    "pos_act_T": ("blank", lambda r: _f(r, "pos_act_T"), +1, "P"),
    "lost_blank": ("blank", lambda r: _f(r, "lost"), -1, "drones"),
    "fd_blank": ("blank", lambda r: _f(r, "false_dispatch"), -1, "count"),
    "obj_rb_min": ("blank", lambda r: _div(_f(r, "obj_rb"), 60), -1, "min"),
    "pos_T": ("blank", lambda r: _f(r, "pos_T"), +1, "P"),
    "found": ("real", lambda r: _f(r, "found"), +1, "P"),
    "cost_min": ("real", lambda r: _div(_f(r, "cost"), 60), -1, "min"),
    "t_act_min_found": ("real", lambda r: _div(_f(r, "t_actionable"), 60) if _f(r, "found") else None, -1, "min"),
    "t_act_cens_min": ("real", lambda r: _div(_t_cens(r), 60), -1, "min"),
    "lat_deliver_min": ("real", lambda r: _div(_f(r, "lat_deliver_s"), 60), -1, "min"),
    "lost_real": ("real", lambda r: _f(r, "lost"), -1, "drones"),
    "fd_real": ("real", lambda r: _f(r, "false_dispatch"), -1, "count"),
}
PRIMARY = "obj_act_rb_min"
CONTRAST_METRICS = ("obj_act_rb_min", "etd_act_rb_min", "pos_act_T", "lost_blank", "fd_blank", "obj_rb_min", "pos_T",
                    "found", "cost_min", "t_act_min_found", "t_act_cens_min", "lat_deliver_min", "lost_real", "fd_real")
HOME = [  # (column, kind, label)
    ("swept_km2_pod10", "blank", "swept km2 POD>=0.1"), ("swept_km2_pod50", "blank", "swept km2 POD>=0.5"),
    ("swept_km2_pod80", "blank", "swept km2 POD>=0.8"), ("dup_share", "blank", "duplicate share"),
    ("missed_share", "blank", "missed reachable share"),
    ("link_up_share", "blank", "link uptime (searchers)"), ("link_gap_max_s", "blank", "longest link gap s"),
    ("dlv_lat_mean_s", "blank", "chip delivery delay mean s"), ("dlv_lat_p90_s", "blank", "chip delivery delay p90 s"),
    ("lat_deliver_s", "real", "first true chip -> base s"), ("link_share", "real", "delivery share of actionable lat"),
    ("returns_rtb", "blank", "energy returns"), ("returns_report", "blank", "report returns"),
    ("lost", "blank", "drones lost (blank)"), ("lost", "real", "drones lost (real)"),
    ("lost_battery", "blank", "lost: battery"), ("lost_collision", "blank", "lost: collision"),
    ("lost_climb", "blank", "lost: climb"),
]
HOME_OF = {"mow_under": "swept km2 POD>=0.5", "mow_above": "swept km2 POD>=0.5", "connected": "link uptime (searchers)",
           "rendezvous": "chip delivery delay mean s", "returnrule": "drones lost (blank)"}
FAIL = "FAIL"                   # value of a job whose error row failed its rerun (imputed with the arm's worst)


# ---- input ---------------------------------------------------------------------------------------------------------
def _num(v):
    if v is None or v == "":
        return None
    if v in ("True", "False"):
        return float(v == "True")
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def _jt(r):
    """job tuple (regime, pol, kind, seed)."""
    return (r.get("regime"), alias(r.get("pol")), r.get("kind"), int(r["seed"]))


def load_batch(d, errors_final=False):
    """one tag directory -> dict(name, rows, errs (final ones flagged 'failed_rerun'), plan, seeds, src, warn)."""
    ck_last = {}
    for f in sorted(glob.glob(os.path.join(d, "ckpt_*.jsonl"))):
        for line in open(f):
            try:
                rec = json.loads(line)
                ck_last[rec["k"]] = rec["r"]
            except (json.JSONDecodeError, KeyError):
                continue
    retried = set()
    rf = os.path.join(d, "retried.jsonl")
    if os.path.exists(rf):
        for line in open(rf):
            try:
                retried.add(json.loads(line)["k"])
            except (json.JSONDecodeError, KeyError):
                continue
    warn = []
    ck_ok = {}
    for k, r in ck_last.items():
        if "error" not in r and r.get("kind") in ("blank", "real"):
            ck_ok[_jt(r)] = r
    mc = os.path.join(d, "missions.csv")
    if os.path.exists(mc):
        with open(mc) as fh:
            rows = [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(fh)]
        src = "missions.csv"
        if len(ck_ok) > len(rows):
            warn.append(f"ckpt has {len(ck_ok)} mission rows, missions.csv {len(rows)} (stale? rerun --merge-only)")
    else:
        rows = list(ck_ok.values())
        src = "ckpt_*.jsonl (missions.csv absent)"
    for r in rows:
        r["seed"] = int(r["seed"]); r["pol"] = alias(r.get("pol"))
    ok = {_jt(r) for r in rows}
    errs = []
    for k, r in ck_last.items():
        if "error" in r and r.get("kind") in ("blank", "real"):
            e = dict(r, pol=alias(r.get("pol")), seed=int(r["seed"]), failed_rerun=bool(errors_final or k in retried))
            if _jt(e) not in ok:
                errs.append(e)
    plan, seeds = None, None
    for f in sorted(glob.glob(os.path.join(d, "config_*.json"))):
        try:
            c = json.load(open(f))
        except Exception:
            continue
        argv = c.get("argv") or []
        modes = "blank,real"
        if "--modes" in argv:
            modes = argv[argv.index("--modes") + 1]
        modes = [m for m in modes.split(",") if m in ("blank", "real")]
        plan = plan or set()
        for rn, cfg in (c.get("regimes") or {}).items():
            for pol in (cfg.get("pols") or c.get("pols") or []):
                for m in modes:
                    if cfg.get("modes") is None or m in cfg["modes"]:
                        plan.add((rn, alias(pol), m))
        if c.get("seeds"):
            s0, s1 = int(c["seeds"][0]), int(c["seeds"][1])
            seeds = sorted(set(seeds or []) | set(range(s0, s1 + 1)))
    return dict(name=os.path.basename(os.path.normpath(d)), path=os.path.abspath(d), rows=rows, errs=errs, plan=plan,
                seeds=seeds, src=src, warn=warn)


def groups_of(rows):
    sets = sorted({r.get("set") or "dev" for r in rows})
    return sets + (["pooled"] if len(sets) > 1 else [])


def in_group(r, g):
    return g == "pooled" or (r.get("set") or "dev") == g


# ---- statistics ----------------------------------------------------------------------------------------------------
def boot_means(d, B, rng):
    d = np.asarray(d, float)
    n = len(d)
    m = np.empty(B)
    step = max(1, 2_000_000 // n)                      # chunks keep memory small at large n
    for a in range(0, B, step):
        b = min(B, a + step)
        m[a:b] = d[rng.integers(0, n, (b - a, n))].mean(1)
    return m


def boot_p(m):
    """two-sided bootstrap p for mean 0: 2 x the smaller tail share of the resampled means, +1 smoothed."""
    m = np.asarray(m)
    t = min(int((m <= 0).sum()), int((m >= 0).sum()))
    return float(min(1.0, 2.0 * (t + 1) / (len(m) + 1)))


def boot_ci(d, B, rng):
    d = np.asarray(d, float)
    if len(d) == 0:
        return None, None
    if len(d) == 1:
        return float(d[0]), float(d[0])
    lo, hi = np.percentile(boot_means(d, B, rng), [2.5, 97.5])
    return float(lo), float(hi)


def cluster_boot_means(d, sites, B, rng):
    """forest-level bootstrap: resample the K sites with replacement, then the seeds within each drawn site; the
    replicate is the mean over all drawn seeds. None with fewer than 2 sites."""
    d = np.asarray(d, float)
    sites = np.asarray([str(s) for s in sites])
    labs = sorted(set(sites))
    K = len(labs)
    if K < 2:
        return None
    grp = [d[sites == s] for s in labs]
    cnt = np.array([len(g) for g in grp], float)
    sums = np.empty((K, B, K))
    for i, g in enumerate(grp):
        n = len(g)
        step = max(1, 4_000_000 // (K * n))
        for a in range(0, B, step):
            b = min(B, a + step)
            sums[i, a:b] = g[rng.integers(0, n, (b - a, K, n))].sum(-1)
    pick = rng.integers(0, K, (B, K))
    tot = sums[pick, np.arange(B)[:, None], np.arange(K)[None, :]].sum(1)
    return tot / cnt[pick].sum(1)


def holm(ps):
    """Holm step-down adjusted p-values (None stays None)."""
    idx = [i for i, p in enumerate(ps) if p is not None]
    order = sorted(idx, key=lambda i: ps[i])
    m, out, run = len(order), list(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        out[i] = run
    return out


def verdict(hi, delta=DELTA_MIN):
    """O1 vs a comms rule on obj_act (rule_r - baseline, minutes): upper 95 % bound."""
    if hi is None:
        return None
    return "better" if hi < 0 else ("not worse" if hi < delta else "not distinguishable")


def mean_ci(x, B, rng):
    x = [v for v in x if v is not None and v != FAIL]
    if not x:
        return dict(mean=None, lo=None, hi=None, n=0)
    lo, hi = boot_ci(x, B, rng)
    return dict(mean=float(np.mean(x)), lo=lo, hi=hi, n=len(x))


def rankdata(a):
    a = np.asarray(a, float)
    o = np.argsort(a, kind="mergesort")
    r = np.empty(len(a)); r[o] = np.arange(len(a), dtype=float)
    for v in np.unique(a):                              # average ties
        m = a == v
        r[m] = r[m].mean()
    return r


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


# ---- complete seed blocks ------------------------------------------------------------------------------------------
def block_status(batch, block=BLOCK_SIZE):
    """per kind: the seeds of complete blocks, and per-batch counts. A planned job is present when it has a mission row
    or an error row that failed its rerun; a pending error (not yet rerun) or a missing row leaves its block out."""
    rows, errs = batch["rows"], batch["errs"]
    plan = batch.get("plan")
    if not plan:                                        # no config: the combinations that ran are the plan
        plan = {(r["regime"], r["pol"], r["kind"]) for r in rows} | {(e["regime"], e["pol"], e["kind"]) for e in errs}
    seeds = batch.get("seeds") or sorted({r["seed"] for r in rows} | {e["seed"] for e in errs})
    s0 = seeds[0] if seeds else 0
    ok = {_jt(r) for r in rows}
    fail = {_jt(e) for e in errs if e.get("failed_rerun")}
    pend = {_jt(e) for e in errs if not e.get("failed_rerun")}
    out = dict(planned_seeds=len(seeds), kinds={})
    for kind in sorted({k for _, _, k in plan}):
        jobs = [(rn, p) for rn, p, k in plan if k == kind]
        blocks = {}
        for s in seeds:
            blocks.setdefault((s - s0) // block, []).append(s)
        good, n_missing, n_pend, n_fail = [], 0, 0, 0
        for b, ss in sorted(blocks.items()):
            st = [((rn, p, kind, s) in ok) or ((rn, p, kind, s) in fail) for s in ss for rn, p in jobs]
            n_missing += sum(1 for s in ss for rn, p in jobs if (rn, p, kind, s) not in ok
                             and (rn, p, kind, s) not in fail and (rn, p, kind, s) not in pend)
            n_pend += sum(1 for s in ss for rn, p in jobs if (rn, p, kind, s) in pend)
            n_fail += sum(1 for s in ss for rn, p in jobs if (rn, p, kind, s) in fail)
            if all(st):
                good += ss
        out["kinds"][kind] = dict(planned_jobs=len(jobs) * len(seeds), blocks=len(blocks),
                                  blocks_complete=sum(1 for ss in blocks.values() if set(ss) <= set(good)),
                                  analysed_seeds=len(good), missing_jobs=n_missing, pending_errors=n_pend,
                                  failed_rerun=n_fail, seeds=good)
    return out


# ---- analysis ------------------------------------------------------------------------------------------------------
class Data:
    def __init__(self, batches, impute=True):
        self.impute = impute
        self.idx, self.site, self.set, self.status, self.conflicts = {}, {}, {}, {}, 0
        self.tmax = {}
        self.rows = []
        for bt in batches:
            st = self.status[bt["name"]] = block_status(bt)
            keep = {k: set(v["seeds"]) for k, v in st["kinds"].items()}
            for r in bt["rows"]:
                self.site.setdefault((r["regime"], r["seed"]), r.get("site"))
                self.set.setdefault((r["regime"], r["seed"]), r.get("set") or "dev")
                if r["seed"] not in keep.get(r["kind"], ()):
                    continue
                m = self.idx.setdefault((r["regime"], r["kind"], r["pol"]), {})
                if r["seed"] in m:
                    self.conflicts += 1
                    continue
                m[r["seed"]] = r
                self.rows.append(r)
            for e in bt["errs"]:
                if e.get("failed_rerun") and e["seed"] in keep.get(e["kind"], ()):
                    self.idx.setdefault((e["regime"], e["kind"], e["pol"]), {}).setdefault(e["seed"], FAIL)
        self.regimes = sorted({rn for rn, _, _ in self.idx})
        self.pols = sorted({p for _, _, p in self.idx})

    def has(self, rn, pol):
        return any((rn, k, pol) in self.idx for k in ("blank", "real"))

    def grp(self, rn, s):
        return self.set.get((rn, s), "dev")

    def values(self, rn, g, pol, metric, fn=None):
        """seed -> float | None (NaN / not defined) | FAIL, over the analysed seeds of (rn, kind, pol) in group g."""
        kind, f, _, _ = METRICS[metric]
        f = fn or f
        out = {}
        for s, r in self.idx.get((rn, kind, pol), {}).items():
            if not (g == "pooled" or self.grp(rn, s) == g):
                continue
            if r is FAIL:
                out[s] = FAIL
                continue
            v = f(r)
            out[s] = None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
        return out

    def paired(self, rn, g, a, b, metric, B, rng, fn=None, rb=None, cluster=False):
        """paired a@rn - b@(rb or rn) over common analysed seeds (seed-matched)."""
        rb = rb or rn
        _, _, sgn, _ = METRICS[metric]
        va, vb = self.values(rn, g, a, metric, fn), self.values(rb, g, b, metric, fn)
        imp = {f"{a}@{rn}" if rb != rn else a: 0, f"{b}@{rb}" if rb != rn else b: 0}
        for (lab, v) in zip(imp, (va, vb)):
            obs = [x for x in v.values() if x is not None and x != FAIL]
            worst = (max(obs) if sgn < 0 else min(obs)) if obs else None
            for s in v:
                if v[s] == FAIL:
                    if self.impute and worst is not None:
                        v[s] = worst; imp[lab] += 1
                    else:
                        v[s] = None
        ks = sorted(s for s in va if va[s] is not None and vb.get(s) is not None)
        if not ks:
            return None
        d = np.array([va[s] - vb[s] for s in ks])
        if len(d) > 1:
            m = boot_means(d, B, rng)
            lo, hi = (float(x) for x in np.percentile(m, [2.5, 97.5]))
            p = boot_p(m)
        else:
            lo = hi = float(d[0]); p = None
        better, worse = (d * sgn > 0), (d * sgn < 0)
        site_of = [self.site.get((rn, s)) for s in ks]
        sites = {}
        for s, x in zip(site_of, d):
            sites.setdefault(s, []).append(x)
        site_mean = {str(k): float(np.mean(v)) for k, v in sites.items()}
        out = dict(diff=float(d.mean()), se=(float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else None),
                   lo=lo, hi=hi, p=p, n=len(d), mean_a=float(np.mean([va[s] for s in ks])),
                   mean_b=float(np.mean([vb[s] for s in ks])), seeds_won=int(better.sum()), seeds_lost=int(worse.sum()),
                   seeds_tied=int(len(d) - better.sum() - worse.sum()), imputed=imp,
                   nan_dropped=sum(1 for s in va if va[s] is None) + sum(1 for s in vb if vb[s] is None),
                   sites_won=int(sum(1 for v in site_mean.values() if v * sgn > 0)), n_sites=len(site_mean),
                   site_mean_diff=site_mean, ci_excludes_0=bool(lo is not None and (lo > 0 or hi < 0)))
        if rb != rn:
            out["site_mismatch"] = sum(1 for s in ks if self.site.get((rn, s)) != self.site.get((rb, s)))
        if cluster:
            cm = cluster_boot_means(d, site_of, B, rng)
            if cm is not None:
                out.update(cl_lo=float(np.percentile(cm, 2.5)), cl_hi=float(np.percentile(cm, 97.5)), cl_p=boot_p(cm))
        return out

    def team_mean(self, rn, g, pol, other):
        """mean primary of pol@rn over the seeds paired with the other side (rn_o, pol_o) (failed reruns: worst)."""
        va = self.values(rn, g, pol, PRIMARY)
        vo = self.values(other[0], g, other[1], PRIMARY)
        obs = [x for x in va.values() if x is not None and x != FAIL]
        if not obs:
            return None
        xs = [(max(obs) if va[s] == FAIL else va[s]) for s in va if va[s] is not None and vo.get(s) is not None]
        return float(np.mean(xs)) if xs else None


def parse_term(t, regimes):
    t = t.strip()
    if "@" in t:
        arm, rg = t.rsplit("@", 1)
        if rg.startswith("{") and rg.endswith("}"):
            return arm.strip(), tuple(x.strip() for x in rg[1:-1].split("|"))
        if rg in regimes or rg.startswith("fin_"):
            return arm.strip(), (rg,)
    return t, None


def parse_spec(c, regimes):
    """'a@r1 - b@r2' | 'a@{r1|r2} - b' | legacy 'a-b' -> ((a, regs_a), (b, regs_b)); a side without '@' takes the
    other's regime (None, None: within each regime)."""
    a, b = (c.split(" - ", 1) if " - " in c else c.split("-", 1))
    (pa, ra), (pb, rb) = parse_term(a, regimes), parse_term(b, regimes)
    return (alias(pa), ra or rb), (alias(pb), rb or ra)


def is_cross(c, regimes):
    (_, ra), _ = parse_spec(c, regimes)
    return ra is not None


def default_contrasts(pols, method):
    c = []
    if method in pols:
        c += [f"{method}-{b}" for b in BASELINES + ("ro_xcraq", "hover") if b in pols and b != method]
    if "ro_xcraq" in pols and method != "ro_xcraq":
        c += [f"ro_xcraq-{b}" for b in ("rule",) if b in pols]
    lad = [p for _, p, _ in _ladder() if p in pols]
    for a, b in zip(lad[1:], lad[:-1]):                 # adjacent rungs, upper - lower
        if f"{b}-{a}" not in c and f"{a}-{b}" not in c:
            c.append(f"{a}-{b}")
    for p in ("mow_under", "mow_above"):                # D2: the trivial arm must lose clearly to the parallel sweep
        if p in pols and "hover" in pols:
            c.append(f"hover-{p}")
    return list(dict.fromkeys(c))


def _rescore_fns():
    fns = {}
    for cl in C_LOSS_GRID:
        for vh in V_MISS_GRID_H:
            fns[f"cl{int(cl)}_vm{int(vh)}h"] = (lambda r, cl=cl, vh=vh: _div(obj_act(r, cl, vh), 60))
    for fd in C_FD_GRID:
        fns[f"fd{int(fd)}"] = (lambda r, fd=fd: _div(obj_act(r, c_fd=fd), 60))
    return fns


def plan_section(D, specs, B, rng):
    """measurement-plan contrasts (cross-regime, seed-paired) per site group; Holm over O1; verdicts; both CIs."""
    out = {}
    fns = _rescore_fns()
    for g in groups_of(D.rows):
        G = out[g] = {}
        for fam, spec in specs:
            (a, ras), (b, rbs) = parse_spec(spec, D.regimes)
            if ras is None:
                continue
            e = dict(family=fam, spec=spec, primary=(spec == PRIMARY_CONTRAST))
            ra = ras[0] if len(ras) == 1 else None
            if ra is None:                              # 'better team' on the method side: the method's best (rare)
                ms = {r: D.team_mean(r, g, a, (rbs[0], b)) for r in ras if D.has(r, a)}
                ms = {r: m for r, m in ms.items() if m is not None}
                ra = min(ms, key=ms.get) if ms else None
            if ra is None or not D.has(ra, a):
                G[spec] = dict(e, missing=f"{a}@{'|'.join(ras)}"); continue
            if len(rbs) > 1:
                ms = {r: D.team_mean(r, g, b, (ra, a)) for r in rbs if D.has(r, b)}
                ms = {r: m for r, m in ms.items() if m is not None}
                e["team_means"] = ms
                rb = min(ms, key=ms.get) if ms else None
            else:
                rb = rbs[0]
            if rb is None or not D.has(rb, b):
                G[spec] = dict(e, missing=f"{b}@{'|'.join(rbs)}"); continue
            e["resolved"] = f"{a}@{ra} - {b}@{rb}"
            e["metrics"] = {m: D.paired(ra, g, a, b, m, B, rng, rb=rb, cluster=(m == PRIMARY))
                            for m in CONTRAST_METRICS}
            e["rescore"] = {}
            for k, fn in fns.items():
                p = D.paired(ra, g, a, b, PRIMARY, min(B, 2000), rng, fn, rb=rb)
                e["rescore"][k] = ({x: p[x] for x in ("diff", "lo", "hi", "n")} if p else None)
            pm = e["metrics"][PRIMARY]
            if fam == "O1" and b.split("%")[0] in O1_COMMS and pm:
                e["verdict"] = verdict(pm["hi"])
                e["verdict_forest"] = verdict(pm.get("cl_hi"))
            G[spec] = e
        o1 = [s for s, e in G.items() if e.get("family") == "O1" and e.get("metrics")]
        adj = holm([(G[s]["metrics"][PRIMARY] or {}).get("p") for s in o1])
        for s, p in zip(o1, adj):
            G[s]["p_holm"] = p
    return out


def delivery_section(D, g, rn, B, rng):
    """real missions per arm: delivery latency, detection -> actionable, t_actionable, beside the blank primary."""
    out = {}
    for pol in D.pols:
        m = {s: r for s, r in D.idx.get((rn, "real", pol), {}).items()
             if r is not FAIL and (g == "pooled" or D.grp(rn, s) == g)}
        if not m:
            continue

        def col(k, cond=None):
            xs = [_f(r, k) for r in m.values() if (cond is None or cond(r))]
            xs = [float(x) for x in xs if isinstance(x, (int, float))]
            return dict(mean=(float(np.mean(xs)) if xs else None), median=(float(np.median(xs)) if xs else None),
                        n=len(xs))
        tc = [_t_cens(r) for r in m.values()]
        tc = [float(x) for x in tc if x is not None]
        out[pol] = dict(
            n_real=len(m), found=float(np.mean([bool(r.get("found")) for r in m.values()])),
            lat_deliver_s=col("lat_deliver_s"), lat_actionable_s=col("lat_actionable_s"),
            t_actionable_found_s=col("t_actionable", lambda r: bool(r.get("found"))),
            t_actionable_cens_s=dict(mean=(float(np.mean(tc)) if tc else None), n=len(tc)),
            link_share=col("link_share"),
            blank_primary=mean_ci(list(D.values(rn, g, pol, PRIMARY).values()), min(B, 2000), rng),
            missions=[dict(seed=s, site=r.get("site"), found=r.get("found"), lat_deliver_s=_f(r, "lat_deliver_s"),
                           lat_actionable_s=_f(r, "lat_actionable_s"), t_actionable=_f(r, "t_actionable"),
                           t_first_true_det=_f(r, "t_first_true_det")) for s, r in sorted(m.items())])
    return out


def analyse(rows, errs, planned, contrasts, method, B=10000, boot_seed=0, impute=True, batches=None):
    """rows / errs / planned: one batch (old call form; planned = (seed0, seed1) or None); batches: load_batch dicts
    (overrides rows). contrasts: list of specs or (family, spec) pairs; None: FINAL_CONTRASTS when the finals regimes
    are present, plus the within-regime defaults."""
    if batches is None:
        for r in rows:
            r["pol"] = alias(r.get("pol")); r["seed"] = int(r["seed"])
        batches = [dict(name="batch", rows=rows, errs=[dict(e, pol=alias(e.get("pol")), seed=int(e["seed"]))
                                                       for e in errs], plan=None,
                        seeds=(list(range(planned[0], planned[1] + 1)) if planned else None))]
    D = Data(batches, impute)
    rng = np.random.default_rng(boot_seed)
    specs = [(c if isinstance(c, tuple) else ("user", c)) for c in (contrasts or [])]
    if not contrasts:
        specs = (list(FINAL_CONTRASTS) if any(r.startswith(("fin_", "fs_")) for r in D.regimes) else []) + \
                [("within", c) for c in default_contrasts(D.pols, method)]
    cross = [(f, c) for f, c in specs if is_cross(c, D.regimes)]
    within = [c for f, c in specs if not is_cross(c, D.regimes)]
    out = dict(primary=PRIMARY, primary_def="obj_act_rb / 60: etd_act_rb + V_MISS (1 - pos_act_T) + c_loss lost + c_fd FD "
               "(blank missions, simulator-truth POS curve); minutes, lower is better", method=method,
               boot=dict(B=B, seed=boot_seed, level=0.95, unit="seed", cluster="forest then seed"), impute_worst=impute,
               delta_min=DELTA_MIN, block_size=BLOCK_SIZE, primary_contrast=PRIMARY_CONTRAST,
               batches={k: dict(planned_seeds=v["planned_seeds"],
                                kinds={kk: {x: y for x, y in vv.items() if x != "seeds"} for kk, vv in v["kinds"].items()})
                        for k, v in D.status.items()},
               row_conflicts=D.conflicts, regimes={}, contrasts=within, plan_contrasts=[c for _, c in cross])
    out["plan"] = plan_section(D, cross, B, rng) if cross else {}
    fns = _rescore_fns()
    for rn in D.regimes:
        R = out["regimes"][rn] = {}
        for g in groups_of([r for r in D.rows if r["regime"] == rn]):
            G = R[g] = dict(arms={}, contrasts={}, felt={}, ladder=[], home={}, rescore={}, estimand={}, failures={},
                            delivery={})
            pols = [p for p in D.pols if D.has(rn, p)]
            for pol in pols:
                G["arms"][pol] = {m: mean_ci([v for v in D.values(rn, g, pol, m).values()], B, rng)
                                  for m in CONTRAST_METRICS}
            for c in within:
                a, b = (alias(x) for x in c.split("-", 1))
                if a not in pols or b not in pols:
                    continue
                G["contrasts"][c] = {m: D.paired(rn, g, a, b, m, B, rng) for m in CONTRAST_METRICS}
                p = G["contrasts"][c][PRIMARY]
                if p:
                    e = G["contrasts"][c]["etd_act_rb_min"] or {}
                    G["felt"][c] = dict(minutes_earlier=-p["diff"], ci=[-p["hi"], -p["lo"]], forests_won=p["sites_won"],
                                        forests=p["n_sites"], seeds_won=p["seeds_won"], n=p["n"],
                                        etd_minutes_earlier=(-e["diff"] if e.get("diff") is not None else None),
                                        etd_ci=([-e["hi"], -e["lo"]] if e.get("lo") is not None else None))
                    q = G["contrasts"][c]["pos_act_T"] or {}      # extra people found (actionable) per 1000 searches
                    G["felt"][c].update(per1000=(1000 * q["diff"] if q.get("diff") is not None else None),
                                        per1000_ci=([1000 * q["lo"], 1000 * q["hi"]] if q.get("lo") is not None else None))
            prev = None
            for rung, pol, desc in _ladder():
                if pol not in pols:
                    continue
                e = dict(rung=rung, pol=pol, desc=desc, primary=G["arms"][pol][PRIMARY], found=G["arms"][pol]["found"],
                         pos_act_T=G["arms"][pol]["pos_act_T"])
                if prev is not None:
                    e["step_vs"] = prev
                    e["step"] = D.paired(rn, g, pol, prev, PRIMARY, B, rng)
                    if e["step"]:
                        e["step"].pop("site_mean_diff", None)
                if "rule" in pols and pol != "rule":
                    st = D.paired(rn, g, pol, "rule", PRIMARY, B, rng)
                    if st:
                        st.pop("site_mean_diff", None)
                    e["vs_rule"] = st
                G["ladder"].append(e)
                prev = pol
            for pol in pols:
                h = {}
                for col, kind, lab in HOME:
                    xs = []
                    for s, r in D.idx.get((rn, kind, pol), {}).items():
                        if r is FAIL or not (g == "pooled" or D.grp(rn, s) == g):
                            continue
                        x = r.get(col)
                        if x is None and col.startswith("lost_") and r.get("returns_rtb") is not None:
                            x = 0.0                     # W28 rows: a cause column is written only when nonzero
                        if isinstance(x, (int, float)) and not math.isnan(x):
                            xs.append(float(x))
                    h[lab] = (float(np.mean(xs)) if xs else None)
                G["home"][pol] = h
            for pol in pols:                            # failures (all batches; per analysed group where it applies)
                f = {}
                for kind in ("blank", "real"):
                    m = {s: r for s, r in D.idx.get((rn, kind, pol), {}).items() if g == "pooled" or D.grp(rn, s) == g}
                    f[f"failed_rerun_{kind}"] = sum(1 for r in m.values() if r is FAIL)
                    f[f"clamps_{kind}"] = int(sum((r.get("clamps") or 0) for r in m.values() if r is not FAIL))
                    allerr = [e for bt in batches for e in bt["errs"] if e["regime"] == rn and e["pol"] == pol
                              and e["kind"] == kind]
                    f[f"errors_pending_{kind}"] = sum(1 for e in allerr if not e.get("failed_rerun"))
                f["nan_primary"] = sum(1 for v in D.values(rn, g, pol, PRIMARY).values() if v is None)
                mr = D.idx.get((rn, "real", pol), {})
                f["real_not_found"] = sum(1 for s, r in mr.items() if r is not FAIL and (g == "pooled" or D.grp(rn, s) == g)
                                          and not r.get("found"))
                G["failures"][pol] = f
            for key, fn in fns.items():
                G["rescore"][key] = dict(
                    arms={pol: mean_ci(list(D.values(rn, g, pol, PRIMARY, fn).values()), min(B, 2000), rng)["mean"]
                          for pol in pols},
                    contrasts={})
                for c in within:
                    a, b = (alias(x) for x in c.split("-", 1))
                    if a in pols and b in pols:
                        p = D.paired(rn, g, a, b, PRIMARY, B, rng, fn)
                        if p:
                            p.pop("site_mean_diff", None)
                        G["rescore"][key]["contrasts"][c] = p
            arms = [p for p in pols if G["arms"][p]["found"]["n"] and G["arms"][p]["pos_act_T"]["n"]]
            if arms:
                pos = [G["arms"][p]["pos_act_T"]["mean"] for p in arms]
                post = [G["arms"][p]["pos_T"]["mean"] for p in arms]
                obj = [G["arms"][p][PRIMARY]["mean"] for p in arms]
                fnd = [G["arms"][p]["found"]["mean"] for p in arms]
                G["estimand"] = dict(
                    arms={p: dict(pos_act_T=a_, pos_T=b_, primary=c_, found=d_, n_real=G["arms"][p]["found"]["n"])
                          for p, a_, b_, c_, d_ in zip(arms, pos, post, obj, fnd)},
                    order_pos_act_T=[p for _, p in sorted(zip(pos, arms), reverse=True)],
                    order_found=[p for _, p in sorted(zip(fnd, arms), reverse=True)],
                    order_primary=[p for _, p in sorted(zip(obj, arms))],
                    spearman_pos_act_vs_found=spearman(pos, fnd), spearman_pos_vs_found=spearman(post, fnd),
                    spearman_neg_primary_vs_found=spearman([-x for x in obj], fnd))
            G["delivery"] = delivery_section(D, g, rn, B, rng)
    return out


# ---- markdown ------------------------------------------------------------------------------------------------------
def _fmt(v, f=".2f"):
    return "–" if v is None else (f"{v:{f}}" if isinstance(v, (int, float)) else str(v))


def _ci(p, f=".1f"):
    if not p or p.get("lo") is None:
        return "–"
    return f"{p['diff']:+{f}} [{p['lo']:+{f}}, {p['hi']:+{f}}]"


def _cl(p, f=".1f"):
    if not p or p.get("cl_lo") is None:
        return "–"
    return f"[{p['cl_lo']:+{f}}, {p['cl_hi']:+{f}}]"


def _p(v):
    return "–" if v is None else (f"{v:.4f}" if v >= 1e-4 else f"{v:.1e}")


def markdown(A, tag):
    L = [f"# Finals analysis: {tag}", "",
         f"Primary: **{A['primary']}** = {A['primary_def']}. Paired differences are arm1 − arm2 over seed-matched missions "
         f"(across regimes too: a seed is the same site, subject and conditions), 95 % seed-level bootstrap CIs "
         f"({A['boot']['B']} resamples); forest CI = cluster bootstrap (forests, then seeds within). Complete seed blocks "
         f"of {A['block_size']} only; failed-rerun errors imputed with the arm's worst value: {A['impute_worst']}. "
         f"Method arm: {A['method']}. O1 equivalence margin δ = {A['delta_min']:g} min.", "",
         "## Batches (planned vs analysed seeds, complete blocks)", "",
         "| batch | kind | planned seeds | analysed seeds | blocks complete / all | planned jobs | missing jobs | "
         "pending errors | failed rerun (worst score) |", "|---|---|---|---|---|---|---|---|---|"]
    for bn, b in A["batches"].items():
        for k, v in b["kinds"].items():
            L.append(f"| {bn} | {k} | {b['planned_seeds']} | {v['analysed_seeds']} | {v['blocks_complete']} / {v['blocks']} "
                     f"| {v['planned_jobs']} | {v['missing_jobs']} | {v['pending_errors']} | {v['failed_rerun']} |")
    if A.get("row_conflicts"):
        L.append(f"\n{A['row_conflicts']} duplicate (regime, arm, kind, seed) rows across batches: first batch kept.")
    L.append("")
    for g, G in (A.get("plan") or {}).items():
        L += [f"## Measurement-plan contrasts · {g}", "",
              "| family | contrast (resolved) | obj_act min [seed 95 % CI] | forest 95 % CI | p (seed) | p Holm (O1) | "
              "verdict (δ, seed CI / forest CI) | etd_act min | pos_act_T | found (real) | real t_act min (found) | "
              "real t_act min (censored) | n | imputed | NaN dropped | site mismatch |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for spec, e in G.items():
            if e.get("missing"):
                L.append(f"| {e['family']} | {spec} (no data: {e['missing']}) |" + " – |" * 14)
                continue
            M = e["metrics"]
            p = M.get(PRIMARY) or {}
            res = e["resolved"] + (" **primary**" if e["primary"] else "")
            if e.get("team_means"):
                res += " (better of " + ", ".join(f"{r} {m:.1f}" for r, m in e["team_means"].items()) + ")"
            vd = (f"{e['verdict']} / {e.get('verdict_forest') or '–'}" if e.get("verdict") else "–")
            L.append(f"| {e['family']} | {res} | {_ci(p)} | {_cl(p)} | {_p(p.get('p'))} | {_p(e.get('p_holm'))} | "
                     f"{vd} | {_ci(M.get('etd_act_rb_min'))} | {_ci(M.get('pos_act_T'), '.4f')} | "
                     f"{_ci(M.get('found'), '.3f')} | {_ci(M.get('t_act_min_found'))} | {_ci(M.get('t_act_cens_min'))} | "
                     f"{p.get('n', '–')} | {'/'.join(str(v) for v in p.get('imputed', {}).values()) or '–'} | "
                     f"{p.get('nan_dropped', '–')} | {p.get('site_mismatch', '–')} |")
        keys = list(next((e["rescore"] for e in G.values() if e.get("rescore")), {}))
        if keys:
            L += ["", f"### Re-scored primary · {g} (paired diff, min; c_loss s × V_MISS h; fdX = c_fd X s at the rows' "
                  "c_loss / V_MISS; additive, so it shifts any cell by the same amount)", "",
                  "| contrast | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
            for spec, e in G.items():
                if e.get("rescore"):
                    L.append(f"| {e['resolved']} | " + " | ".join(_ci(e["rescore"][k]) for k in keys) + " |")
        L.append("")
    for rn, R in A["regimes"].items():
        for g, G in R.items():
            L += [f"## {rn} · {g}", ""]
            if G["felt"]:
                L += ["### Headline (felt units)", "", "| contrast | minutes earlier, primary [95 % CI] | minutes earlier "
                      "within the horizon (etd_act) [95 % CI] | extra people found per 1000 searches (pos_act_T) [95 % CI] "
                      "| forests won | seeds won / n |", "|---|---|---|---|---|---|"]
                for c, f in G["felt"].items():
                    et = (f"{f['etd_minutes_earlier']:+.1f} [{f['etd_ci'][0]:+.1f}, {f['etd_ci'][1]:+.1f}]"
                          if f.get("etd_ci") else "–")
                    pk = (f"{f['per1000']:+.1f} [{f['per1000_ci'][0]:+.1f}, {f['per1000_ci'][1]:+.1f}]"
                          if f.get("per1000_ci") else "–")
                    L.append(f"| {c} | {f['minutes_earlier']:+.1f} [{f['ci'][0]:+.1f}, {f['ci'][1]:+.1f}] | {et} | {pk} | "
                             f"{f['forests_won']} / {f['forests']} | {f['seeds_won']} / {f['n']} |")
                L += ["", "### Paired contrasts (arm1 − arm2, mean [95 % CI]; n pairs; imputed a/b)", "",
                      "| contrast | obj_act min | etd_act min | pos_act_T | lost (blank) | FD (blank) | obj_rb min | "
                      "found (real) | cost min (real) | real t_act min (found) | n | imputed |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
                for c, M in G["contrasts"].items():
                    p = M.get(PRIMARY) or {}
                    L.append(f"| {c} | {_ci(M.get('obj_act_rb_min'))} | {_ci(M.get('etd_act_rb_min'))} | "
                             f"{_ci(M.get('pos_act_T'), '.4f')} | {_ci(M.get('lost_blank'), '.2f')} | "
                             f"{_ci(M.get('fd_blank'), '.2f')} | {_ci(M.get('obj_rb_min'))} | {_ci(M.get('found'), '.3f')} | "
                             f"{_ci(M.get('cost_min'))} | {_ci(M.get('t_act_min_found'))} | {p.get('n', '–')} | "
                             f"{'/'.join(str(v) for v in p.get('imputed', {}).values()) or '–'} |")
                L += ["", "### Per-site wins on the primary (mean paired diff per site, min; negative = arm1 earlier)", ""]
                sites = sorted({s for M in G["contrasts"].values() if M.get(PRIMARY)
                                for s in M[PRIMARY]["site_mean_diff"]}, key=str)
                if sites:
                    L += ["| contrast | " + " | ".join(str(s) for s in sites) + " | won |",
                          "|---|" + "---|" * (len(sites) + 1)]
                    for c, M in G["contrasts"].items():
                        p = M.get(PRIMARY)
                        if p:
                            L.append(f"| {c} | " + " | ".join(_fmt(p["site_mean_diff"].get(s), "+.1f") for s in sites)
                                     + f" | {p['sites_won']}/{p['n_sites']} |")
            L += ["", "### Arms (primary mean [95 % CI])", "", "| arm | obj_act min | pos_act_T | n |", "|---|---|---|---|"]
            for pol, M in G["arms"].items():
                pm = M[PRIMARY]
                L.append(f"| {pol} | {_fmt(pm['mean'], '.1f')} [{_fmt(pm['lo'], '.1f')}, {_fmt(pm['hi'], '.1f')}] | "
                         f"{_fmt(M['pos_act_T']['mean'], '.4f')} | {pm['n']} |")
            if G["ladder"]:
                L += ["", "### Ladder", "", "| rung | arm | obj_act min [95 % CI] | found | pos_act_T | step vs previous | "
                      "vs rule | definition |", "|---|---|---|---|---|---|---|---|"]
                for e in G["ladder"]:
                    pm = e["primary"]
                    L.append(f"| {e['rung']} | {e['pol']} | {_fmt(pm['mean'], '.1f')} [{_fmt(pm['lo'], '.1f')}, "
                             f"{_fmt(pm['hi'], '.1f')}] | {_fmt(e['found']['mean'], '.3f')} | "
                             f"{_fmt(e['pos_act_T']['mean'], '.4f')} | "
                             f"{(e.get('step_vs', '') + ': ' + _ci(e.get('step'))) if e.get('step_vs') else '–'} | "
                             f"{_ci(e.get('vs_rule'))} | {e['desc']} |")
            labs = [lab for _, _, lab in HOME]
            L += ["", "### Baselines' home metrics (means over missions; * = that arm's home metric)", "",
                  "| arm | " + " | ".join(labs) + " |", "|---|" + "---|" * len(labs)]
            for pol, h in G["home"].items():
                L.append(f"| {pol} | " + " | ".join((_fmt(h.get(lab), ".3g") + ("*" if HOME_OF.get(pol) == lab else ""))
                                                    for lab in labs) + " |")
            L += ["", "### Failures (analysed blocks; pending errors over all seeds)", "",
                  "| arm | failed rerun blank (worst) | failed rerun real (worst) | pending errors blank | pending errors "
                  "real | NaN primary | real not found | clamps blank | clamps real |", "|---|---|---|---|---|---|---|---|---|"]
            for pol, f in G["failures"].items():
                L.append(f"| {pol} | {f['failed_rerun_blank']} | {f['failed_rerun_real']} | {f['errors_pending_blank']} | "
                         f"{f['errors_pending_real']} | {f['nan_primary']} | {f['real_not_found']} | {f['clamps_blank']} | "
                         f"{f['clamps_real']} |")
            keys = list(G["rescore"])
            if G["contrasts"]:
                L += ["", "### Re-scored primary (paired diff, min; c_loss s × V_MISS h; fdX = c_fd X s)", "",
                      "| contrast | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
                for c in G["contrasts"]:
                    L.append(f"| {c} | " + " | ".join(_ci(G["rescore"][k]["contrasts"].get(c)) for k in keys) + " |")
            L += ["", "| arm (mean, min) | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
            for pol in G["arms"]:
                L.append(f"| {pol} | " + " | ".join(_fmt(G["rescore"][k]["arms"].get(pol), ".1f") for k in keys) + " |")
            if G["delivery"]:
                L += ["", "### Delivery cross-check (real missions; s; per-mission values in analysis.json)", "",
                      "| arm | n real | found | delivery lat (det → base) mean / median | det → actionable mean / median | "
                      "t_actionable (found) mean / median | t_actionable censored mean | link share | blank obj_act min |",
                      "|---|---|---|---|---|---|---|---|---|"]
                for pol, v in G["delivery"].items():
                    mm = lambda x: f"{_fmt(x['mean'], '.0f')} / {_fmt(x.get('median'), '.0f')} (n {x['n']})"
                    L.append(f"| {pol} | {v['n_real']} | {v['found']:.3f} | {mm(v['lat_deliver_s'])} | "
                             f"{mm(v['lat_actionable_s'])} | {mm(v['t_actionable_found_s'])} | "
                             f"{_fmt(v['t_actionable_cens_s']['mean'], '.0f')} | {_fmt(v['link_share']['mean'], '.3f')} | "
                             f"{_fmt(v['blank_primary']['mean'], '.1f')} |")
            E = G["estimand"]
            if E:
                L += ["", "### Estimand cross-check (blank POS vs real find rate)", "",
                      "| arm | pos_act_T | pos_T | obj_act min | real found | n real |", "|---|---|---|---|---|---|"]
                for pol, e in E["arms"].items():
                    L.append(f"| {pol} | {_fmt(e['pos_act_T'], '.4f')} | {_fmt(e['pos_T'], '.4f')} | "
                             f"{_fmt(e['primary'], '.1f')} | {_fmt(e['found'], '.3f')} | {e['n_real']} |")
                L += ["", f"Order by pos_act_T: {' > '.join(E['order_pos_act_T'])}",
                      f"Order by real found: {' > '.join(E['order_found'])}",
                      f"Spearman(pos_act_T, found) = {_fmt(E['spearman_pos_act_vs_found'], '.2f')}; "
                      f"Spearman(pos_T, found) = {_fmt(E['spearman_pos_vs_found'], '.2f')}; "
                      f"Spearman(−obj_act, found) = {_fmt(E['spearman_neg_primary_vs_found'], '.2f')}"]
            L.append("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", action="append", default=[], help="results/final/<tag> (repeatable: batches)")
    ap.add_argument("--dir", action="append", default=[], help="tag directory (repeatable: batches; with --tag)")
    ap.add_argument("--out", default=None, help="output dir (default <first dir>/analysis)")
    ap.add_argument("--method", default="rule_r", help="the method arm for the within-regime default contrasts")
    ap.add_argument("--contrasts", default=None,
                    help="comma list of specs 'arm@regime - arm@regime' (arm@{r1|r2}: better team) or within-regime "
                         "'a-b' (default: FINAL_CONTRASTS when fin_* regimes are present, plus method vs every baseline, "
                         "ro_xcraq-rule, adjacent ladder rungs, hover vs the sweeps, within each regime)")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--no-impute", action="store_true", help="drop failed-rerun jobs instead of the worst score")
    ap.add_argument("--errors-final", action="store_true",
                    help="treat every error row as having failed its rerun (when retried.jsonl predates the run)")
    a = ap.parse_args(argv)
    dirs = list(a.dir) + [os.path.join(HERE, "..", "final", t) for t in a.tag]
    if not dirs:
        sys.exit("--tag or --dir")
    batches = [load_batch(d, a.errors_final) for d in dirs]
    if not any(b["rows"] for b in batches):
        sys.exit(f"no mission rows in {dirs}")
    for b in batches:
        for w in b["warn"]:
            print(f"[analyse_final] {b['name']}: {w}", file=sys.stderr)
    con = [c.strip() for c in (a.contrasts or "").split(",") if c.strip()] or None
    A = analyse(None, None, None, con, a.method, a.boot, a.boot_seed, not a.no_impute, batches=batches)
    A.update(source=[b["path"] for b in batches], input={b["name"]: b["src"] for b in batches},
             n_rows=sum(len(b["rows"]) for b in batches), n_error_rows=sum(len(b["errs"]) for b in batches),
             blocks=sorted({str(r.get("block")) for b in batches for r in b["rows"]}),
             sets=sorted({str(r.get("set")) for b in batches for r in b["rows"]}))
    od = a.out or os.path.join(dirs[0], "analysis")
    os.makedirs(od, exist_ok=True)
    json.dump(A, open(os.path.join(od, "analysis.json"), "w"), indent=1, default=float)
    md = markdown(A, " + ".join(b["name"] for b in batches))
    open(os.path.join(od, "tables.md"), "w").write(md)
    print(f"[analyse_final] {A['n_rows']} rows, {A['n_error_rows']} error rows -> {od}/analysis.json, tables.md",
          file=sys.stderr)
    return A


if __name__ == "__main__":
    main()
