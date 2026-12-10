"""Fleet study launcher (SYSTEM §13 H1-H5; W21 design accepted by the lead 12-06). Runs on results/scripts/eval_final.py
(sharded, checkpointed, paired seeds, coverage bound, fleet columns); this file only defines the cells, the stages and
the order, and drives eval_final.

Cells (regime configs; team grammar in optsearch/eval/fleet.py; every cell 3 h unless named 6h; base "alt" = IPP for
even (seed // n_sites), base_dx m east for odd, never seed % 2):
  H3 coordination x size   N in {2, 4, 8, 16} x class {A, C}, real radio; coordination ablation = policy rule_nc
                            (tuned rule, teammates' block claims ignored; looks still shared). Not comm 'none': the
                            dry run showed it removes the command / look link (rollout POS 0.0002 vs 0.02), not just
                            coordination                                                        blank
  H1 endurance              {4A, 4B, 4C, 4C2} x base_dx {1500, 3000}; 4A / 4C at 6 h;          blank, + lawnmower floors
                            equal-cost cells (n A matching 4C, n C matching 4A) when prices exist
  H2 links                  {8A, 6A+2Ar, 8C, 6C+2Cr} x comm {real, perfect}                    blank + real (latency)
  H5 mixed                  6A, 2D+4A, 1E+4A, 2C2+4A, 3A+1F, 4A+2C                              blank (+ mow_above floor)
  H4 sensors                4C / 4A with thermal_320 / _640, 4C tiled thermal_1280t vs 640 on orin_agx_opt,
                            8A:thermal_320 (cheap-many vs reliable-few)                         blank + real
Policies per cell: the tuned rule (tune_rule.make: GreedyRate(responder=True, above_transit=True, **knobs)) and the
rollout variant (W16: ro_xcraq if its eval confirms it, else ro_xcra; RolloutPlanner(**knobs, **VARIANTS[v])), both
from the same frozen knob file (--rule-best, key best_mean_prm), paired on seeds; lawnmowers only as floors (H1, H5).

Stages (run in this order; one eval_final tag per group, so each group's results land as soon as it finishes):
  smoke   every cell, 2 seeds, horizon 3600 s (crashes, clamps, POS <= bound)          tag fleet_smoke
  s1      H3 + H1                                                                      tag fleet_s1
  s2      H2 + H5                                                                      tag fleet_s2
  s3      H4                                                                           tag fleet_s3
  seeds: stage A = 96 seeds from 760000 (dev forests, dev seed block; finals stay 900000+), stage B extends every
  group to 192 (same tags: the checkpoints resume, only the new seeds run).

Usage
  python results/scripts/fleet_study.py cells                     # list cells and job counts
  python results/scripts/fleet_study.py prebuild                  # one process: per-site disk caches (link / relay tables)
  python results/scripts/fleet_study.py run --stage s1 --seeds 96 [--procs auto] [--shard 0/1] --rule-best F --ro ro_xcraq
  python results/scripts/fleet_study.py dryrun --procs 8          # 2 seeds per cell, short horizon, local
  bash results/scripts/fleet_study.sh                              # the box: prebuild, smoke, A (96), B (192)
Outputs: results/fleet/study/runs/<tag>/ (eval_final outputs); fleet_analyse.py writes the H1-H5 tables.
"""
import argparse, json, math, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
OUT = os.environ.get("FLEET_OUT") or os.path.join(ROOT, "results", "fleet", "study")   # FLEET_OUT: keep a snapshot clean
RUNS = os.path.join(OUT, "runs")
SEED0 = 760000
GB_PER_PROC = float(os.environ.get("FLEET_GB_PER_PROC", "2.0"))     # dry run peak RSS 1.5 GB per worker + margin
FLOOR_H1 = ["mow_under", "mow_above"]


def _cell(team, hyp, tmax=10800, base_dx=1500.0, comm="real", modes=("blank",), floors=()):
    return dict(team=team, tmax=tmax, base="alt", base_dx=float(base_dx), radio="halow", comm=comm, hyp=hyp,
                modes=list(modes), floors=list(floors))


def _prices_af():
    from optsearch.world import flight as F
    return {k: getattr(a, "price_usd", None) for k, a in getattr(F, "CLASSES", {}).items()}


def cells():
    """name -> cell config, in run order within each group."""
    C = {}
    for n in (16, 8, 4, 2):                                   # H3 (largest first: balanced tail)
        for cls in ("A", "C"):
            if f"H3_{n}{cls}_real" not in ALIAS:
                C[f"H3_{n}{cls}_real"] = _cell(f"{n}{cls}", "H3", floors=["rule_nc"])
    for cls in ("A", "B", "C", "C2"):                         # H1
        under = cls != "C2"
        fl = (FLOOR_H1 if under else ["mow_above"]) + (["rule_nc"] if cls in ("A", "C") else [])
        C[f"H1_4{cls}_b15"] = _cell(f"4{cls}", "H1", floors=fl)
        C[f"H1_4{cls}_b30"] = _cell(f"4{cls}", "H1", base_dx=3000.0, floors=fl)
    C["H1_4A_6h"] = _cell("4A", "H1", tmax=21600)
    C["H1_4C_6h"] = _cell("4C", "H1", tmax=21600)
    pr = _prices_af()
    if pr.get("A") and pr.get("C"):                           # equal cost (published kit prices, flight.CLASSES)
        nA = max(1, round(4 * pr["C"] / pr["A"]))
        nC = max(1, round(4 * pr["A"] / pr["C"]))
        if nA != 4:
            C[f"H1_eq_{nA}A"] = _cell(f"{nA}A", "H1")
        if nC != 4:
            C[f"H1_eq_{nC}C"] = _cell(f"{nC}C", "H1")
    for tm in ("8A", "6A+2Ar", "8C", "6C+2Cr"):               # H2
        for comm in ("real", "perfect"):
            nm = f"H2_{tm.replace('+', '_')}_{comm}"
            C[nm] = _cell(tm, "H2", comm=comm, modes=("real",) if nm in BLANK_FROM else ("blank", "real"))
    for tm in ("6A", "2D+4A", "1E+4A", "2C2+4A", "3A+1F", "4A+2C"):   # H5 (4A reference: alias H5_4A)
        C[f"H5_{tm.replace('+', '_')}"] = _cell(tm, "H5", floors=["mow_above"] if tm in ("6A", "2C2+4A") else ())
    for nm, tm in (("4C_t320", "4C:thermal_320"), ("4C_t640", "4C:thermal_640"),          # H4
                   ("4C_t1280t", "4C:thermal_1280t@orin_agx_opt"),                         # tiled 1280: only AGX-opt fits
                   ("4C_t640_agx", "4C:thermal_640@orin_agx_opt"),                         # same computer, 640
                   ("4A_t320", "4A:thermal_320"), ("4A_t640", "4A:thermal_640"), ("8A_t320", "8A:thermal_320")):
        C["H4_" + nm] = _cell(tm, "H4", modes=("blank", "real"))
    return C


GROUPS = {"s1": ("H3", "H1"), "s2": ("H2", "H5"), "s3": ("H4",)}
# reduced design (lead 02:45Z: ~1.5 box-hours, H1 endurance x size and H3 coordination first): classes A / C x N 2 / 4 / 8
# (rule + rule_nc), 3 km base for 4A / 4C (rule), rollout only at N = 4. Stage r1; cells keep their full-design names.
REDUCED = {"H3_2A_real": None, "H3_2C_real": None, "H1_4A_b15": ["rule_nc"], "H1_4C_b15": ["rule_nc"],
           "H3_8A_real": None, "H3_8C_real": None, "H1_4A_b30": [], "H1_4C_b30": []}
RO_REDUCED = ("H1_4A_b15", "H1_4C_b15")


def _rc(team, pols, base_dx=1500.0, comm="real", modes=("blank",)):
    return dict(team=team, tmax=10800, base="alt", base_dx=float(base_dx), radio="halow", comm=comm, modes=list(modes),
                pols=list(pols))


# r2 (lead 03:2xZ, ~1.0 box-h on the full box), priority order. 'RO' = the --ro variant (ro_roles: rule blocks + rollout
# role decision). Stage r2 runs the blocks in priority order, one eval_final tag each (fleet_r2_b1, _b2, ...), so a
# budget stop leaves complete higher-priority blocks; --r2-blocks selects.
R2 = {
    1: {  # r1 with the rollout arm = RO: endurance x size, coordination value (rule - rule_nc), base distance
        "H3_2A_real": _rc("2A", ["rule", "rule_nc"]), "H3_2C_real": _rc("2C", ["rule", "rule_nc"]),
        "H1_4A_b15": _rc("4A", ["rule", "rule_nc", "RO"]), "H1_4C_b15": _rc("4C", ["rule", "rule_nc", "RO"]),
        "H3_8A_real": _rc("8A", ["rule", "rule_nc"]), "H3_8C_real": _rc("8C", ["rule", "rule_nc"]),
        "H1_4A_b30": _rc("4A", ["rule"], base_dx=3000.0), "H1_4C_b30": _rc("4C", ["rule"], base_dx=3000.0)},
    2: {  # H5 mixed fleets vs 4A / 4C (block 1 cells H1_4A_b15 / H1_4C_b15 carry rule and RO)
        "H5_1E_3A": _rc("1E+3A", ["rule", "RO"]), "H5_1D_3A": _rc("1D+3A", ["rule", "RO"])},
    3: {  # H2 links: relays vs searchers (blank + real for latency), perfect vs real radio for 4C at 3 km
        "H2_6A_2Ar_real": _rc("6A+2Ar", ["rule", "RO"], modes=("blank", "real")),
        "H2_8A_real": _rc("8A", ["rule", "RO"], modes=("blank", "real")),
        "H2_4C_b30_real": _rc("4C", ["rule", "RO"], base_dx=3000.0, modes=("blank", "real")),
        "H2_4C_b30_perfect": _rc("4C", ["rule", "RO"], base_dx=3000.0, comm="perfect", modes=("blank", "real"))},
    4: {  # H4 tiers only if budget remains
        "H4_4C_t320": _rc("4C:thermal_320", ["rule"], modes=("blank", "real")),
        "H4_4C_t640": _rc("4C:thermal_640", ["rule"], modes=("blank", "real"))},
}


def r2_regimes(ro, blocks=(1, 2, 3), tmax=None):
    out = {}
    for b in blocks:
        for nm, c in R2[b].items():
            r = dict(c, pols=[ro if p == "RO" else p for p in c["pols"]])
            if tmax:
                r["tmax"] = int(tmax)
            out[nm] = r
    return out


def r2_cost(blocks=(1, 2, 3), rate=None):
    """core-min per seed at per-drone 3 h rates (box A dry run, loaded: rule 0.93, rule_nc 0.70, RO set by --ro-rate)."""
    from optsearch.eval import fleet as FL
    rate = {**dict(rule=0.93, rule_nc=0.70, RO=1.4), **(rate or {})}       # RO: ro_roles ~1.5x rule (local timing)
    tot = {}
    for b in blocks:
        t = 0.0
        for nm, c in R2[b].items():
            n = FL.team_size(c["team"])
            for p in c["pols"]:
                t += n * rate[p] * ((1.0 if "blank" in c["modes"] else 0) + (0.5 if "real" in c["modes"] else 0))
            t += 0.2                                    # bound job (10.5 s)
        tot[b] = t
    return tot
DRY_EXTRA = ("2E", "2DN+2A", "1F100+3A", "2D", "1C2+1E+1F+1A")       # dry run only: classes not otherwise searched alone
# identical configurations are run once: the analysis reads these names from the cell they alias (same team, base,
# horizon, comm, seeds; the aliased cell may run more policies). BLANK_FROM: the cell's blank missions come from there.
ALIAS = {"H3_4A_real": "H1_4A_b15", "H3_4C_real": "H1_4C_b15", "H5_4A": "H1_4A_b15"}   # H1 4A / 4C carry rule_nc
BLANK_FROM = {"H2_8A_real": "H3_8A_real", "H2_8C_real": "H3_8C_real"}


def regimes_json(pols, path, tmax=None, only=None, ro_hyps=None):
    """write the eval_final regimes file: each cell names its own policies and modes."""
    out = {}
    for name, c in cells().items():
        if only and c["hyp"] not in only:
            continue
        r = {k: v for k, v in c.items() if k not in ("hyp", "floors")}
        r["pols"] = (list(pols) if (ro_hyps is None or c["hyp"] in ro_hyps) else pols[:1]) + list(c["floors"])
        if tmax:
            r["tmax"] = int(tmax)
        out[name] = r
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)
    return out


def auto_procs(cap=None):
    """worker count: usable cores (affinity, cgroup cpu.max quota) - 2, capped by available RAM / GB_PER_PROC."""
    ncpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
    try:                                              # rented boxes: the cgroup quota, not nproc (memory: vast.ai)
        q, per = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if q != "max":
            ncpu = min(ncpu, max(1, int(int(q) / int(per))))
    except Exception:
        pass
    try:
        mem_gb = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) / 2 ** 20
    except Exception:
        mem_gb = 8.0
    p = max(1, min(ncpu - 2, int(mem_gb / GB_PER_PROC)))
    return min(p, cap) if cap else p


def eval_cmd(tag, regs_path, regimes, seeds, procs, shard, rule_best, extra=()):
    cmd = [sys.executable, os.path.join(HERE, "eval_final.py"), "--tag", tag, "--regimes", ",".join(regimes),
           "--regimes-json", regs_path, "--seed0", str(SEED0), "--seeds", str(seeds), "--procs", str(procs),
           "--shard", shard, "--out", RUNS, "--ref", "rule", "--pipe", "final"]   # same detection pipeline as the finals (W25 item 8)
    if rule_best:
        cmd += ["--rule-best", rule_best, "--rule-key", "best_mean_prm"]
    else:
        cmd += ["--knobs", "default"]
    return cmd + list(extra)


def prebuild(pols):
    """one process: build every per-site disk cache (cells, comms link tables, rollout relay tables) so parallel workers
    never race on first use; a short blank mission per site and policy."""
    import eval_final as EF
    bad = []
    for name, c in cells().items():                 # every cell's team must build a World (cameras, compute, roles)
        try:
            EF.make_world(EF.regime_cfg(name, {name: dict(team=c["team"], tmax=60, base="ipp")}), SEED0, blank=True)
        except Exception as e:
            bad.append(f"{name}: {e}")
    for b in bad:
        print(f"prebuild ERROR cell {b}", flush=True)
    regs = {"_pre": dict(team="3A+1Ar", tmax=120, base="ipp", radio="halow")}
    cfg = EF.regime_cfg("_pre", regs)
    for k, sid in enumerate(EF.DEV_FOREST):
        for pol in pols:
            prm, src = EF.tuned_knobs(pol, EF.RULE_BEST is not None)
            r = EF.job_fn(dict(kind="blank", cfg=cfg, seed=SEED0 + k, pol=pol, prm=prm, src=src, cov=False, util=False))
            print(f"prebuild {sid} {pol}: {'ERROR ' + r['error'][-300:] if 'error' in r else 'ok'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("cells", "prebuild", "run", "dryrun"))
    ap.add_argument("--stage", default="s1", help="smoke | r1 | r2 (reduced designs) | s1 | s2 | s3 | all (s1,s2,s3)")
    ap.add_argument("--r2-blocks", default="1,2,3", help="r2 priority blocks to run (4 = H4 tiers)")
    ap.add_argument("--r2-seeds", default=None, help="seeds per listed block, e.g. 96,96,48 (default --seeds each)")
    ap.add_argument("--seeds", type=int, default=96)
    ap.add_argument("--procs", default="auto")
    ap.add_argument("--procs-cap", type=int, default=120, help="upper cap for --procs auto")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--rule-best", default=None, help="frozen rule knobs (results/tune/frozen/rule_best.json)")
    ap.add_argument("--ro", default="ro_xcraq", help="rollout variant (W16): ro_xcraq if confirmed, else ro_xcra")
    ap.add_argument("--no-rollout", action="store_true")
    ap.add_argument("--ro-hyps", default=None, help="run the rollout only in these hypotheses, e.g. H3,H1 (default all)")
    ap.add_argument("--tmax", type=int, default=None, help="horizon override (dry run)")
    ap.add_argument("--tag-prefix", default="fleet")
    ap.add_argument("--merge", action="store_true", help="only merge the checkpoints in runs/<tag>/ (multi-box)")
    a = ap.parse_args()
    pols = ["rule"] + ([] if a.no_rollout else [a.ro])
    procs = auto_procs(a.procs_cap) if a.procs == "auto" else int(a.procs)
    if a.what == "cells" and a.stage == "r2":
        tot = r2_cost(tuple(int(x) for x in a.r2_blocks.split(",")))
        for b, v in tot.items():
            print(f"r2 block {b}: {len(R2[b])} cells, {v:.0f} core-min per seed")
        sys.exit(0)
    if a.what == "cells":
        cs = cells()
        for name, c in cs.items():
            print(f"{name:22} {c['hyp']} team={c['team']:16} tmax={c['tmax']} base_dx={c['base_dx']:.0f} comm={c['comm']:7} "
                  f"modes={'+'.join(c['modes'])} pols={'+'.join(pols + c['floors'])}")
        from optsearch.eval import fleet as FL

        def cost(c):                                # core-min per seed: 0.75 per drone per 3 h blank, real x0.5, rollout x3
            per_pol = FL.team_size(c["team"]) * c["tmax"] / 10800 * 0.75 * (1 + 0.5 * ("real" in c["modes"]))
            return per_pol * (1 + 3 * (not a.no_rollout) + len(c["floors"]))
        dmin = {k: sum(cost(c) for c in cs.values() if c["hyp"] in g) for k, g in GROUPS.items()}
        print(f"{len(cs)} cells; core-min per seed: " + ", ".join(f"{k} {v:.0f}" for k, v in dmin.items())
              + f" (x96 seeds: {sum(dmin.values()) * 96:.0f}); procs here (auto) {auto_procs()}")
        sys.exit(0)
    if a.rule_best:
        import eval_final as EF
        EF.RULE_BEST = (a.rule_best, "best_mean_prm")
    if a.what == "prebuild":
        prebuild(pols)
        sys.exit(0)
    if a.what == "dryrun":                          # 2 seeds per cell, short horizon, local; tag <prefix>_dry
        path = os.path.join(OUT, "regimes_dry.json")
        regs = regimes_json(pols, path, tmax=a.tmax or 1200)
        for tm in DRY_EXTRA:                        # every airframe class in the clamp / crash check
            regs["X_" + tm.replace("+", "_")] = dict(team=tm, tmax=a.tmax or 1200, base="alt", base_dx=1500.0,
                                                     radio="halow", comm="real", modes=["blank", "real"], pols=list(pols))
        json.dump(regs, open(path, "w"), indent=1)
        cmd = eval_cmd(f"{a.tag_prefix}_dry", path, list(regs), 2, procs, "0/1", a.rule_best)
        print(" ".join(cmd), flush=True)
        sys.exit(subprocess.call(cmd))
    stages = ["s1", "s2", "s3"] if a.stage == "all" else [a.stage]
    rc = 0
    for st in stages:
        if st == "r2":                              # blocks in priority order, one tag each (fleet_r2_b<k>)
            bl = [int(x) for x in a.r2_blocks.split(",")]
            sd = [int(x) for x in a.r2_seeds.split(",")] if a.r2_seeds else [a.seeds] * len(bl)
            for b, nseed in zip(bl, sd):
                path = os.path.join(OUT, f"regimes_r2_b{b}.json")
                regs = r2_regimes(a.ro, (b,), a.tmax)
                os.makedirs(OUT, exist_ok=True)
                json.dump(regs, open(path, "w"), indent=1)
                cmd = eval_cmd(f"{a.tag_prefix}_r2_b{b}", path, list(regs), nseed, procs, a.shard, a.rule_best,
                               ("--merge-only",) if a.merge else ())
                print(" ".join(cmd), flush=True)
                rc |= subprocess.call(cmd)
            continue
        if st == "r1":
            path = os.path.join(OUT, "regimes_r1.json")
            allc = regimes_json(pols, path + ".all", tmax=a.tmax)
            regs = {}
            for nm, fl in REDUCED.items():
                r = dict(allc[nm])
                base_p = pols if nm in RO_REDUCED else pols[:1]
                r["pols"] = base_p + (["rule_nc"] if fl is None else fl)
                regs[nm] = r
            json.dump(regs, open(path, "w"), indent=1)
            cmd = eval_cmd(f"{a.tag_prefix}_r1", path, list(regs), a.seeds, procs, a.shard, a.rule_best,
                           ("--merge-only",) if a.merge else ())
            print(" ".join(cmd), flush=True)
            rc |= subprocess.call(cmd)
            continue
        if st == "smoke":
            path = os.path.join(OUT, "regimes_smoke.json")
            regs = regimes_json(pols, path, tmax=a.tmax or 3600)
            cmd = eval_cmd(f"{a.tag_prefix}_smoke", path, list(regs), 2, procs, a.shard, a.rule_best)
        else:
            path = os.path.join(OUT, f"regimes_{st}.json")
            regs = regimes_json(pols, path, tmax=a.tmax, only=GROUPS[st],
                                ro_hyps=a.ro_hyps.split(",") if a.ro_hyps else None)
            cmd = eval_cmd(f"{a.tag_prefix}_{st}", path, list(regs), a.seeds, procs, a.shard, a.rule_best,
                           ("--merge-only",) if a.merge else ())
        print(" ".join(cmd), flush=True)
        rc |= subprocess.call(cmd)
    sys.exit(rc)
