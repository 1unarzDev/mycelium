"""SIM-F1-claims runner (experiments/SIM-F1-claims/prereg.md). One job = one (site, block). EXPLORATORY numbers.

  python -m optsearch.f1.claims OUT --site S --block {iii,n64,i_adv,ii,arm,tip,dose,hum,abl,hw,canary,f0} [--heldout] [--dry]

Cells are tuned at equal budget: F0's 20 rule configs and their 20 perfect-comm oracle twins, each x search speed
{7, 15} m/s (Flags.spd), on tuning keys; the per-r_a selections are evaluated on evaluation keys (BLOCK_ROOTS).
Per cell, rows hold all-subject AND in-area RMST_8h, P(found | in area), dlat (latency given detection, rule - oracle),
Hc (rule - oracle RMST), contact (best rule), with paired bootstrap CIs (B = 1000), at r_a 50 and 200.
Claim 'canopy' base = d200 (antenna 200 m inside a stand of the local canopy height, prereg 1); 'ipp' = real CHM at
the trailhead. Subject motion is F1's terrain agent in every cell except the 'no_motion' ablation (F0 isotropic walk).
"""
import argparse, dataclasses, json, os, time
import numpy as np

H = 480
RIS = (1, 3)                                   # r_a 50, 200
RA = (25, 50, 100, 200)
# key roots (prereg 1): fresh, outside 71-86 (MVE-A2 A3 / G3b use 71/72); block A = (91, 92), block B = (93, 94);
# the canary uses (97, 98) with claim metrics suppressed
BLOCK_ROOTS = {"A": (91, 92), "B": (93, 94), "canary": (97, 98)}
POOL, NBLOCK = 16384, 2048
GATING = {4: (64, 1024), 16: (64, 1024), 64: (32, 512)}          # (n_t per config, n_e) in verdict-deciding cells
REPORT = {4: (32, 512), 16: (32, 512), 64: (16, 256)}            # report-only cells
DRY_BUDGET = {4: (2, 8), 16: (2, 8), 64: (2, 4)}
FIXED_CFG = "rtr:0:s1"                                           # fixed config for contact-vs-N (prereg (i))
FIELDS = ("tau", "t_find", "t_conf", "nfd", "in_area0", "conn_steps", "fly_steps", "n_sweep", "n_true_hit")
TIP_SITES = ("E2b_olympic", "E5b_columbia")
ABL_SITES = ("E2b_olympic", "E5b_columbia")          # prereg 5 (review item 10)


def heartbeat(msg):
    print(f'RC-PROGRESS {{"f1claims": "{msg}"}}', flush=True)


def keys(S, area_mass, root, n):
    from optsearch.f1.checks import balanced_keys, stratified_prefix
    b = balanced_keys(S, area_mass, root, NBLOCK, pool=POOL)
    return b if n >= NBLOCK else stratified_prefix(S, area_mass, b, n)


def configs(w, N):
    """(name, PolicyParams, F1 Flags): 20 rules + 20 oracle twins, x speed {0: 7 m/s, 1: 15 m/s}."""
    from optsearch.f0.policies import arm_grid, make_config
    from optsearch.f1.policies import to_f1_flags
    from optsearch.scripts.mve_a2 import RULES
    out = []
    for arm in RULES:
        for gi, g in enumerate(arm_grid(arm, w.mobile)):
            pp, fl = make_config(arm, g, w, N, w.mobile)
            for spd in (0, 1):
                out.append((f"{arm}:{gi}:s{spd}", pp, to_f1_flags(fl, spd)))
                out.append((f"oracle:{arm}{gi}:s{spd}", pp, to_f1_flags(fl._replace(perfect=np.asarray(True), sbd=np.asarray(False)), spd)))
    return out


def chunk(N, w):
    per_env = 3.0 * (N + 1) * N * w.Bp * 2 * 2 + 2e6
    return int(max(2, min(512, 3e9 // per_env)))


def J(tau):
    return np.where(tau < 0, H, np.minimum(tau, H)).astype(float)


def run(S, w, N, ks, cf):
    from optsearch.f1.rollout import run_batch, stack
    n = len(ks)
    o = run_batch(S, N, np.concatenate([ks] * len(cf)), stack([c[2] for c in cf for _ in range(n)]),
                  stack([c[1] for c in cf for _ in range(n)]), H, chunk=chunk(N, w))
    return [{f: o[f][i * n:(i + 1) * n] for f in FIELDS if f in o} for i in range(len(cf))]


def tune_select(S, w, N, kt, cf, rule_only=False):
    use = [c for c in cf if not (rule_only and c[0].startswith("oracle"))]
    res = run(S, w, N, kt, use)
    Jt = np.array([J(r["tau"]).mean(0) for r in res])                         # (C, 4)
    sel = {}
    for kind in ("rule",) + (() if rule_only else ("oracle",)):
        idx = [i for i, c in enumerate(use) if c[0].startswith("oracle") == (kind == "oracle")]
        sel[kind] = [use[idx[int(np.argmin(Jt[idx, r]))]][0] for r in range(4)]
    return sel, {use[i][0]: Jt[i].round(2).tolist() for i in range(len(use))}


def boot(fn, n, B=1000, seed=0):
    """[point, 2.5 %, 97.5 %, 5 %, 95 %] of a paired episode bootstrap (one-sided 95 % bounds = 5 % / 95 %)."""
    rng = np.random.default_rng(seed)
    pt = fn(np.arange(n))
    bs = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return [float(pt)] + [float(np.nanpercentile(bs, q)) for q in (2.5, 97.5, 5, 95)]


def found_curve_band(tau, B=500, seed=1):
    """P(found by t), t = 0..H, and its simultaneous one-sided 95 % LOWER band (sup-t bootstrap): L = P - c,
    c = 95 % quantile of sup_t (P* - P). I16 violation iff L(t) > U(t) for some t."""
    tt = np.arange(H + 1)
    f = lambda x: (np.where(x < 0, H + 1, x)[None, :] <= tt[:, None]).mean(1)
    P_ = f(tau)
    rng = np.random.default_rng(seed)
    sup = [np.max(f(tau[rng.integers(0, len(tau), len(tau))]) - P_) for _ in range(B)]
    return P_, P_ - float(np.quantile(sup, 0.95))


def metrics(rule, orc, ri):
    jr, jo = J(rule["tau"][:, ri]), J(orc["tau"][:, ri]) if orc is not None else None
    ia = rule["in_area0"].astype(bool)
    n = len(jr)
    out = dict(J_rule=boot(lambda i: jr[i].mean(), n), J_rule_in=boot(lambda i: jr[i][ia[i]].mean(), n),
               Pfound_in_rule=float((rule["tau"][ia, ri] >= 0).mean()) if ia.any() else None,
               contact_rule=float(rule["conn_steps"].sum() / max(rule["fly_steps"].sum(), 1)),      # ratio of sums
               n_e=n, n_in=int(ia.sum()))
    if orc is not None:
        def cond_lat(tau, tc, idx):
            d = tc[idx] >= 0
            return float((J(tau[idx]) - tc[idx])[d].mean()) if d.any() else np.nan
        out.update(J_oracle=boot(lambda i: jo[i].mean(), n), J_oracle_in=boot(lambda i: jo[i][ia[i]].mean(), n),
                   Pfound_in_oracle=float((orc["tau"][ia, ri] >= 0).mean()) if ia.any() else None,
                   Hc=boot(lambda i: jr[i].mean() - jo[i].mean(), n),
                   Hc_in=boot(lambda i: jr[i][ia[i]].mean() - jo[i][ia[i]].mean(), n),
                   dlat=boot(lambda i: cond_lat(rule["tau"][:, ri], rule["t_conf"], i) - cond_lat(orc["tau"][:, ri], orc["t_conf"], i), n))
    return out


class Cell:
    def __init__(self, out, site, block, dry):
        self.out, self.site, self.block, self.dry = out, site, block, dry
        os.makedirs(out, exist_ok=True)
        self.rows_f = os.path.join(out, f"rows_{site}_{block}.jsonl")
        os.makedirs(os.path.join(out, "cells"), exist_ok=True)
        self.done = {json.loads(l)["cell_id"] for l in open(self.rows_f)} if os.path.exists(self.rows_f) else set()
        self.oracle_store = {}
        self.oracle_dir = os.path.join(out, "oracles")
        os.makedirs(self.oracle_dir, exist_ok=True)

    def _ofile(self, key):
        return os.path.join(self.oracle_dir, f"{self.site}__" + "_".join(str(k) for k in key) + ".npz")

    def put_oracle(self, key, sel, ev):
        """Persist a cell's oracle selection + evaluations so a resumed job reuses the SAME oracle (review rev3 MF5)."""
        self.oracle_store[key] = (sel, ev)
        np.savez_compressed(self._ofile(key), sel=json.dumps(sel),
                            **{f"{k}|{f}": np.asarray(v[f]) for k, v in ev.items() for f in v})

    def get_oracle(self, key):
        if key in self.oracle_store:
            return self.oracle_store[key]
        f = self._ofile(key)
        if not os.path.exists(f):
            return None
        z = np.load(f)
        ev = {}
        for k in z.files:
            if k != "sel":
                cfg, fld = k.rsplit("|", 1)
                ev.setdefault(cfg, {})[fld] = z[k]
        self.oracle_store[key] = (json.loads(str(z["sel"])), ev)
        return self.oracle_store[key]

    def budget(self, N, gating):
        if self.dry:
            return DRY_BUDGET[N]
        return (GATING if gating else REPORT)[N]

    def run_cell(self, cid, N, motion, base, rf, oracle_key=None, reuse_oracle=None, extra=None, gating=False,
                 blocks=("A",), p1=None, need_oracle=False, check_oracle=False, **wkw):
        """need_oracle: the cell's estimand is defined against a reused oracle (mast: the no-mast N-drone oracle; dose:
        the Delta = 0 oracle); if that oracle is unavailable the cell is NOT run (missing -> 'not tested'), never
        re-tuned in its own world. check_oracle: re-evaluate the reused oracle on 8 eval keys and record whether it
        reproduces bitwise (the perfect-link oracle is Delta-invariant)."""
        if need_oracle and reuse_oracle is None:
            if not all(f"{cid}#{b}" in self.done for b in blocks):
                print(f"SKIP {cid}: reused oracle unavailable (cell not run)", flush=True)
            return None
        self._check_oracle = check_oracle
        for blk in blocks:
            r = self._run_block(f"{cid}#{blk}", blk, N, motion, base, rf, oracle_key if blk == "A" else None,
                                reuse_oracle if blk == "A" else None, extra, gating, p1, **wkw)
        return r

    def _run_block(self, cid, blk, N, motion, base, rf, oracle_key, reuse_oracle, extra, gating, p1, **wkw):
        from optsearch.f1 import env as E
        from optsearch.f1.world import build_world
        if cid in self.done:
            return
        t0 = time.time()
        if p1 is not None:
            wkw = dict(wkw, p1=p1)
        w = build_world(self.site, 75, motion, base=base, rf=rf, **wkw)
        S = E.to_static(w)
        n_t, n_e = self.budget(N, gating)
        rt, re_ = BLOCK_ROOTS[blk]
        kt, ke = keys(S, w.area_mass, rt, n_t), keys(S, w.area_mass, re_, n_e)
        cf = configs(w, N)
        byname = {c[0]: c for c in cf}
        rule_only = reuse_oracle is not None
        sel, Jt = tune_select(S, w, N, kt, cf, rule_only=rule_only)
        if rule_only:
            sel["oracle"], oev = reuse_oracle
            n_o = {len(np.asarray(v["tau"])) for v in oev.values()}
            if n_o != {len(ke)}:                   # the reused oracle must be paired episode-by-episode (same keys)
                print(f"SKIP {cid}: reused oracle has n_e {n_o} != {len(ke)} (cell not run)", flush=True)
                return None
        # twin = the selected rule's own perfect-comm twin; s15 = best 15 m/s-only rule (tier vs grid confound)
        twin = [("oracle:" + r.split(":")[0] + r.split(":")[1] + ":" + r.split(":")[2]) for r in sel["rule"]]
        s15 = []
        for r in range(4):
            cand = {k: v for k, v in Jt.items() if not k.startswith("oracle") and k.endswith(":s1")}
            s15.append(min(cand, key=lambda k: cand[k][r]))
        need = sorted(set(sel["rule"]) | set(twin) | set(s15) | {FIXED_CFG} | (set() if rule_only else set(sel["oracle"])))
        need = [k for k in need if k in byname]
        ev = dict(zip(need, run(S, w, N, ke, [byname[k] for k in need])))
        if rule_only:
            ev.update(oev)
        if oracle_key is not None and not rule_only:
            self.put_oracle(oracle_key, sel["oracle"], {k: ev[k] for k in set(sel["oracle"])})
        ocheck = None
        if rule_only and getattr(self, "_check_oracle", False):
            names = sorted(set(sel["oracle"]))
            chk = dict(zip(names, run(S, w, N, ke[:8], [byname[k] for k in names])))
            ocheck = all(np.array_equal(np.asarray(chk[k]["tau"]), np.asarray(oev[k]["tau"])[:8]) for k in names)
        rows = []
        # per-episode arrays of the evaluated configs (paired contrasts in the analysis)
        np.savez_compressed(os.path.join(self.out, "cells", cid.replace("|", "_").replace("#", "_") + ".npz"),
                            **{f"{k}|{f}": np.asarray(v[f]) for k, v in ev.items() for f in ("tau", "t_conf", "in_area0",
                                                                                          "conn_steps", "fly_steps")
                               if f in v}, sel=json.dumps(dict(sel, twin=twin, s15=s15)))
        for ri in RIS:
            m = metrics(ev[sel["rule"][ri]], ev[sel["oracle"][ri]], ri)
            if "nofa" in cid and ri == 1:                                         # (ii): curve-level I16 inputs
                for nm, key in (("rule", sel["rule"][ri]), ("oracle", sel["oracle"][ri]), ("twin", twin[ri])):
                    if key in ev:
                        P_, L_ = found_curve_band(ev[key]["tau"][:, ri])
                        m[f"curve_{nm}"] = P_.round(5).tolist()
                        m[f"curve_lb_{nm}"] = L_.round(5).tolist()
            tw = ev.get(twin[ri])
            if tw is not None:
                jr, jt = J(ev[sel["rule"][ri]]["tau"][:, ri]), J(tw["tau"][:, ri])
                m["Hc_twin"] = boot(lambda i: jr[i].mean() - jt[i].mean(), len(jr))
            j15 = J(ev[s15[ri]]["tau"][:, ri])
            m["J_rule_s15"] = boot(lambda i: j15[i].mean(), len(j15))
            if FIXED_CFG in ev:
                fx = ev[FIXED_CFG]
                m["contact_fixed"] = float(fx["conn_steps"].sum() / max(fx["fly_steps"].sum(), 1))
            rows.append(dict(r_a=RA[ri], rule=sel["rule"][ri], oracle=sel["oracle"][ri], twin=twin[ri], rule_s15=s15[ri], **m))
        wk = {k: v for k, v in wkw.items() if k != "p1"}
        rec = dict(cell_id=cid, key_block=blk, site=self.site, block=self.block, N=N, motion=motion, base=base,
                   rf=[bool(x) for x in rf], world=wk, gating=gating, area_mass=float(w.area_mass), h_bands=list(w.h_bands),
                   n_t=len(kt), n_e=len(ke), rows=rows, secs=round(time.time() - t0, 1), extra=extra or {},
                   label="exploratory" if blk != "canary" else "canary (no claim metrics)", oracle_check=ocheck)
        if blk == "canary":
            rec["rows"] = [dict(r_a=r["r_a"], n_e=r["n_e"]) for r in rows]
        with open(self.rows_f, "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        self.done.add(cid)
        heartbeat(cid)
        return rec, sel, ev


# tipping axis: obstructed-only link offset (dB, > 0 pessimistic); plausible-range edges written in the prereg (sec. 4)
EDGE_PESS, EDGE_OPT = 11.0, -17.0          # FROZEN from the 15-site ITM-vs-Bullington P10/P90 (freeze_numbers/freeze.json:
                                           # P10 -10.5, P90 +16.5 dB, 38,326 pairs); the analysis asserts freeze.json agrees
IN_SCOPE = ("E1a_smokies", "E1b_shenandoah", "E2b_olympic", "E5a_newriver", "E5b_columbia", "E2c_rainier", "E2d_trinity",
            "E5d_redriver")                # FROZEN (iii) in-scope sites (prereg 1; freeze.json in_scope)
ALL_SITES = ("E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia",
             "E6a_superstition", "E6b_joshuatree", "E1d_whitemtns", "E2c_rainier", "E2d_trinity", "E3b_sierra",
             "E5c_hellscanyon", "E5d_redriver", "E6c_organ")
HELDOUT = ALL_SITES[8:]
TIP_GRID = tuple(sorted({-20.0, -10.0, -5.0, 5.0, 10.0, EDGE_PESS, EDGE_OPT}))   # always contains both edges
RF_ON = (True, True, True, False, False, False)
# 'canopy' base: F0's canopy base had the antenna under a uniform canopy with no stand edge (Weissberger slant depth
# up to 400 m, ~280 m at 1 km) -> the F0-matched F1 geometry is the unbounded stand, d200 (prereg 2 (iii)); the
# dose-response d25 / d50 / d100 runs on the tipping sites, d50 at N = 4 on every site (report)
CAN, CANS = "d200", "d200"
RF_OFF = (False, False, False, False, False, False)


def block_iii(c, Ns=(4, 16)):
    """(iii) binding map + (i) primary cells at N 4/16 (clearing, rf on, hashimoto)."""
    for N in Ns:
        for motion in ("hashimoto", "fast"):
            # gating: d200 (canopy) under the realism bundle; N = 4 with two key blocks (selection variance)
            c.run_cell(f"{c.site}|{CANS}|0|{N}|{motion}|1", N, motion, CAN, RF_ON, oracle_key=(N, motion, 1), gating=True,
                       blocks=("A", "B") if (N == 4 and c.site in IN_SCOPE) else ("A",))   # block B: in-scope only
            c.run_cell(f"{c.site}|{CANS}|1|{N}|{motion}|1", N, motion, CAN, RF_ON[:5] + (True,), gating=True,
                       reuse_oracle=c.get_oracle((N, motion, 1)), need_oracle=True)   # no-mast N-drone oracle
            c.run_cell(f"{c.site}|{CANS}|0|{N}|{motion}|0", N, motion, CAN, RF_OFF)
            # (i) primary = clearing, rf on, hashimoto (gating); the rest of the base map is report-only
            c.run_cell(f"{c.site}|clearing|0|{N}|{motion}|1", N, motion, "clearing", RF_ON, gating=(motion == "hashimoto"))
            c.run_cell(f"{c.site}|clearing|0|{N}|{motion}|0", N, motion, "clearing", RF_OFF)
            c.run_cell(f"{c.site}|forward|0|{N}|{motion}|1", N, motion, "forward", RF_ON)
        for base in ("ipp", "pole"):
            c.run_cell(f"{c.site}|{base}|0|{N}|fast|1", N, "fast", base, RF_ON)
        if N == 4:
            c.run_cell(f"{c.site}|d50|0|4|fast|1", 4, "fast", "d50", RF_ON)


def block_n64(c):
    c.run_cell(f"{c.site}|clearing|0|64|hashimoto|1", 64, "hashimoto", "clearing", RF_ON, gating=True)      # (i)
    for base in (CAN, "clearing"):
        c.run_cell(f"{c.site}|{base}|0|64|fast|1", 64, "fast", base, RF_ON)                                   # (iii) report


def block_i_adv(c):
    """(i) at the pessimistic plausible-range edge, claim configuration, all N (all 15 sites)."""
    for N in (4, 16, 64):
        c.run_cell(f"{c.site}|clearing|0|{N}|hashimoto|1|obs{EDGE_PESS:+g}", N, "hashimoto", "clearing", RF_ON,
                   gating=True, offset_obs_db=EDGE_PESS)


def nofa():
    from optsearch.f1 import env as E1
    from optsearch.f0 import env as E0, policies as PO
    from optsearch.f0.params import F0Params
    from optsearch.f1 import rollout as RO1
    p0 = (E1.P, E0.P, PO.P)
    E1.P = E0.P = PO.P = dataclasses.replace(F0Params(), fa_rate=0.0)
    RO1.make_runner.cache_clear()              # compiled runners captured P at trace time: force a retrace
    return p0


def restore(p0):
    from optsearch.f1 import env as E1
    from optsearch.f0 import env as E0, policies as PO
    from optsearch.f1 import rollout as RO1
    E1.P, E0.P, PO.P = p0
    RO1.make_runner.cache_clear()


def block_ii(c):
    """(ii) bound scope: static, no false alarms, realism bundle, r_a 50. Bounds are computed separately
    (f1/bound.py, local CPU) and joined in the analysis by cell id."""
    p0 = nofa()
    try:
        for N in (16, 64):
            for base in ("clearing", CAN):                                     # prereg 2 (ii): {clearing, d200}
                c.run_cell(f"{c.site}|{base}|0|{N}|static|1|nofa", N, "static", base, RF_ON, gating=True)
    finally:
        restore(p0)


def block_arm(c):
    """D0099 dense-canopy detection arm ('dense2'), in each claim's own configuration."""
    for N in (4, 16):
        c.run_cell(f"{c.site}|clearing|0|{N}|hashimoto|1|dense2", N, "hashimoto", "clearing", RF_ON, gating=True,
                   detect="dense2")                                                                            # (i)
        c.run_cell(f"{c.site}|{CANS}|0|{N}|fast|1|dense2", N, "fast", CAN, RF_ON, detect="dense2",
                   gating=(N == 4 and c.site in IN_SCOPE))                                                    # (iii)
    p0 = nofa()
    try:
        for base in ("clearing", CAN):
            c.run_cell(f"{c.site}|{base}|0|16|static|1|nofa|dense2", 16, "static", base, RF_ON, gating=True,
                       detect="dense2")                                                                        # (ii)
    finally:
        restore(p0)


def block_tip(c):
    """Tipping sweep (2 sites): obstructed-only offset grid; foliage axis for (iii) only (degenerate for (i): drones
    above canopy, clearing base); base depth d25/d100; (ii) at both plausible edges."""
    for N in (4, 16):
        for off in TIP_GRID:
            if off != EDGE_PESS:                   # the pessimistic-edge clearing cell runs in block i_adv (all sites)
                c.run_cell(f"{c.site}|clearing|0|{N}|hashimoto|1|obs{off:+g}", N, "hashimoto", "clearing", RF_ON,
                           offset_obs_db=off)                       # report: (i)'s adverse end is i_adv on 15 sites
            for fol in ("W", "low", "nom"):
                adv = N == 4 and off == EDGE_OPT and fol == "low"   # (iii) adverse-end cell (prereg 2 (iii))
                c.run_cell(f"{c.site}|{CANS}|0|{N}|fast|1|obs{off:+g}|{fol}", N, "fast", CAN, RF_ON, gating=adv,
                           offset_obs_db=off, foliage=fol)
        for fol in ("low", "nom"):
            c.run_cell(f"{c.site}|{CANS}|0|{N}|fast|1|obs+0|{fol}", N, "fast", CAN, RF_ON, foliage=fol)
        for base in ("d25", "d50", "d100"):
            if base == "d50" and N == 4:           # runs in block iii (all sites)
                continue
            c.run_cell(f"{c.site}|{base}|0|{N}|fast|1", N, "fast", base, RF_ON)
    p0 = nofa()
    try:
        for edge in (EDGE_OPT, EDGE_PESS):
            c.run_cell(f"{c.site}|clearing|0|16|static|1|nofa|obs{edge:+g}", 16, "static", "clearing", RF_ON,
                       gating=True, offset_obs_db=edge)
    finally:
        restore(p0)


# D0113 item 1: link-offset dose-response (exploratory, reported curve; the tipping rule of prereg 4 is unchanged)
DOSE_GRID = (0.0, 10.0, 20.0, 30.0)            # Delta_obs dB on obstructed links (Delta = 0 re-run at the report budget)
# D0113 item 2: human imagery check delay, U{2..15} min per candidate (pre-registered secondary arm)
HUM_DELAY = (2, 15)
HUM_SUF = f"|hum{HUM_DELAY[0]}-{HUM_DELAY[1]}"


def block_dose(c):
    """Link-offset dose-response on every site: claim configuration (d200, realism bundle) and the clearing-base
    control, both fast motion (the (iii) adverse-end motion), N 4/16, block A, report budget, all four points at the
    same budget. The rule is re-tuned at every Delta (prereg 4). The perfect-link oracle does not depend on Delta
    (all links up, nominal planner tables), so it is tuned at Delta = 0 and reused at +10/+20/+30, with a bitwise
    re-evaluation check on 8 keys recorded per cell (oracle_check)."""
    for N in (4, 16):
        for base in (CAN, "clearing"):
            ok = (base, N, "dose")
            for i, off in enumerate(DOSE_GRID):
                c.run_cell(f"{c.site}|{base}|0|{N}|fast|1|dose{off:+g}", N, "fast", base, RF_ON,
                           oracle_key=ok if i == 0 else None, reuse_oracle=c.get_oracle(ok) if i else None,
                           need_oracle=i > 0, check_oracle=i > 0, offset_obs_db=off)


def block_hum(c):
    """Secondary arm (D0113): hum_delay = U{2..15} min on the (iii) primary cells (d200, realism bundle, N = 4, both
    motions, blocks A and B, gating budget; rule and oracle both carry the delay) and on the (ii) cells at N = 16
    (static, no false alarms, both bases; the bound is unchanged and stays valid). Submitted on in-scope sites."""
    for motion in ("hashimoto", "fast"):
        c.run_cell(f"{c.site}|{CANS}|0|4|{motion}|1{HUM_SUF}", 4, motion, CAN, RF_ON, gating=True, blocks=("A", "B"),
                   hum_delay=HUM_DELAY)
    p0 = nofa()
    try:
        for base in ("clearing", CAN):
            c.run_cell(f"{c.site}|{base}|0|16|static|1|nofa{HUM_SUF}", 16, "static", base, RF_ON, gating=True,
                       hum_delay=HUM_DELAY)
    finally:
        restore(p0)


def block_abl(c):
    """One-factor-at-a-time reversion to F0, in each claim's configuration (2 sites: E2b, E5b)."""
    from optsearch.f1.world import FACTORS
    for fac in FACTORS:
        c.run_cell(f"{c.site}|{CANS}|0|4|fast|1|no_{fac}", 4, "fast", CAN, RF_ON, factors={fac: False})            # (iii)
        c.run_cell(f"{c.site}|clearing|0|16|hashimoto|1|no_{fac}", 16, "hashimoto", "clearing", RF_ON,
                   factors={fac: False})                                                                         # (i)
    p0 = nofa()
    try:
        for fac in FACTORS:
            c.run_cell(f"{c.site}|clearing|0|16|static|1|nofa|no_{fac}", 16, "static", "clearing", RF_ON,
                       factors={fac: False})                                                                     # (ii)
    finally:
        restore(p0)


def block_hw(c):
    """915 MHz hardware arm at the optimistic end of the unresolved MAPL (130 dB); motion fast."""
    from optsearch.f1.params import P1
    p1 = dataclasses.replace(P1, mapl_hw_db=130.0)
    for N in (4, 16):
        for base in (CAN, "clearing"):
            c.run_cell(f"{c.site}|{base}|0|{N}|fast|1|hw915m130", N, "fast", base, RF_ON, arm="hw", p1=p1,
                       gating=(base == CAN and N == 4))


def block_canary(c):
    """Largest shapes on reserved keys (97/98); claim metrics suppressed."""
    c.run_cell(f"{c.site}|{CANS}|0|64|fast|1|canary", 64, "fast", CAN, RF_ON, oracle_key=(64, "fast", 1), gating=True,
               blocks=("canary",))
    c.run_cell(f"{c.site}|{CANS}|0|16|fast|1|canary", 16, "fast", CAN, RF_ON, gating=True, blocks=("canary",))


F0_CELLS = [(N, m, "canopy", RF_ON[:3]) for N in (4, 16) for m in ("hashimoto", "fast")] + \
           [(N, "hashimoto", "clearing", RF_ON[:3]) for N in (4, 16, 64)]


def f0_cell_id(site, base, N, motion):
    return f"{site}|f0|{base}|{N}|{motion}|1"


def block_f0(c):
    """Paired F0-0.2 baseline on the same keys (block A) for the gating cells: F0's 40-config grid (no speed option),
    F0 bases canopy (mapped) / clearing."""
    from optsearch.f0 import env as E0
    from optsearch.f0.world import build_world as bw0
    from optsearch.scripts import mve_a2 as A2
    for N, motion, base, rf in F0_CELLS:
        cid = f0_cell_id(c.site, base, N, motion)
        if cid in c.done:
            continue
        t0 = time.time()
        w = bw0(c.site, 75, motion, base=base, rf=rf)
        S = E0.to_static(w)
        n_t, n_e = c.budget(N, True)
        kt, ke = keys(S, w.area_mass, *BLOCK_ROOTS["A"][:1], n_t), keys(S, w.area_mass, BLOCK_ROOTS["A"][1], n_e)
        tune, best, ev, _ = A2.run_cell(w, N, len(kt), len(ke), keys_t=kt, keys_e=ke, fields=FIELDS)
        rows = []
        for ri in RIS:
            r_ = ev[tune["sel"][best[ri]][ri]]
            o_ = ev[tune["sel"]["oracle"][ri]]
            rows.append(dict(r_a=RA[ri], **metrics(r_, o_, ri)))
        rec = dict(cell_id=cid, key_block="A", site=c.site, block="f0", N=N, motion=motion, base=base, tier="F0-0.2",
                   rows=rows, n_t=len(kt), n_e=len(ke), secs=round(time.time() - t0, 1), label="exploratory")
        with open(c.rows_f, "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        c.done.add(cid)
        heartbeat(cid)


# Job manifest (prereg 6 order; frozen with the code): (block, sites)
ORDER = ("canary", "iii", "n64", "i_adv", "ii", "tip", "f0", "arm", "hw", "hum", "dose", "abl")


def job_manifest():
    sites = dict(canary=("E2b_olympic",), tip=TIP_SITES, abl=ABL_SITES, hw=IN_SCOPE, hum=IN_SCOPE)
    return [(b, s) for b in ORDER for s in sites.get(b, ALL_SITES)]


BLOCKS = dict(iii=block_iii, n64=block_n64, i_adv=block_i_adv, ii=block_ii, arm=block_arm, tip=block_tip, abl=block_abl,
              hw=block_hw, canary=block_canary, f0=block_f0, dose=block_dose, hum=block_hum)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--site", required=True)
    ap.add_argument("--block", required=True, choices=sorted(BLOCKS))
    ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--Ns", default=None)
    a = ap.parse_args()
    if a.heldout:
        os.environ.setdefault("OPTSEARCH_EVAL_TOKEN", "D0096")
    c = Cell(a.out, a.site, a.block, a.dry)
    if a.block == "iii" and a.Ns:
        block_iii(c, tuple(int(x) for x in a.Ns.split(",")))
    else:
        BLOCKS[a.block](c)
    json.dump(dict(cells=len(c.done), site=a.site, block=a.block), open(os.path.join(a.out, f"claims_{a.site}_{a.block}.metrics.json"), "w"))
