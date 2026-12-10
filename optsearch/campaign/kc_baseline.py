"""KC-baseline (counsel OP-187(2) / OP-191): does the C2 planner-vs-IAMSAR gap survive keep_cue ON on both sides? DEV only.

  run   OUT --cells SITE:AREA:MOTION:N[,...]        F0, C2's own worlds (RF['on'] + keep_cue), grids, budgets, dev keys
  score FETCH OUT DEV_DOTS_CSV CAMPAIGN CODE_REF     r = gap_on / gap_off, pooled and per N, site-bootstrap CIs; verdict

Prereg: Docs/Research/optsearch/experiments/KC-baseline/prereg.md. Frozen code = c2-dev 4b30eb77 (R0-sweep-002); this
file is the only addition. Arms per cell, all on C2's dev keys (tune 4101 x n_t, eval 4102 x n_e, X4 BUDGET[N]):
  R0_on  IAMSAR sweep, re-tuned in the keep_cue-ON world over R0's own C2 grid: 12-point SW.GRID x confirm count
         m in {3, 2} (24 configs, = R0-sweep-002 + its m2 re-tune), argmin J_tune at r_a 50 m, evaluated on n_e keys;
  R7_on  planner, re-tuned in the keep_cue-ON world over R7's own C2 grid: the 20 rule configs (5 arms x 4) of
         scripts.mve_a2.configs, argmin J_tune at r_a 50 m (= X4's best-rule selection), evaluated on n_e keys;
  NV     non-vacuity: R0_on's selected config ALSO run in the keep_cue-OFF world (RF['on']) on the same n_e keys;
         a key counts as changed if its tau (any r_a) or t_conf differs between the two worlds.
Same budget rule for both arms: every config gets n_t tuning episodes; the selection is evaluated on n_e. The OFF arms
are the frozen R0-sweep-002 dev values (same worlds, keys, code; experiments/R0-sweep-002/fig_dev_dots.csv).
"""
import argparse, json, os, sys, time
import numpy as np


def cells_of(s):
    out = []
    for c in s.split(","):
        site, area, motion, N = c.split(":")
        out.append((site, int(area), motion, int(N)))
    return out


def cond(site, area, motion, N):
    return f"{site}_{area}_{motion}_N{N}"


def progress(done, total):
    print("RC-PROGRESS " + json.dumps({"done": done, "total": total}), flush=True)


def run(out, cells, campaign="local", code="local", nv_twice=False):
    import jax
    from optsearch.f0 import env as E, sweep as SW, SIM_RELEASE
    from optsearch.f0.env import rf_flags
    from optsearch.f0.world import build_world
    from optsearch.f0.rollout import stack
    import optsearch.f0.rollout as RO
    from optsearch.scripts.mve_a2 import configs, chunk_for, block_keys, J_of
    from optsearch.campaign.x4_regime import RF, BUDGET, TUNE_KEY, EVAL_KEY, H, RI
    from optsearch.campaign.sweep_r0 import use_wp
    assert TUNE_KEY == 4101 and EVAL_KEY == 4102, (TUNE_KEY, EVAL_KEY)          # dev roots only (review item 3)
    assert all(c[0] in SITES for c in cells), cells                              # dev sites only
    wp_hash = use_wp("dev")
    os.makedirs(out, exist_ok=True)
    RF_KC = rf_flags(gate=1, refix=1, sublink=1, keep_cue=1)
    assert tuple(RF["on"]) == tuple(rf_flags(gate=1, refix=1, sublink=1)) and RF_KC[3] and not RF["on"][3]
    progress(0, len(cells))
    tot = dict(cells=0, episodes=0, secs=0.0)
    for ci, (site, area, motion, N) in enumerate(cells):
        nm = "kc_" + cond(site, area, motion, N)
        if os.path.exists(os.path.join(out, nm + ".json")):
            progress(ci + 1, len(cells))
            continue
        t0 = time.time()
        w_on = build_world(site, area, motion, base="clearing", rf=RF_KC)
        w_off = build_world(site, area, motion, base="clearing", rf=RF["on"])
        S_on, S_off = E.to_static(w_on), E.to_static(w_off)
        assert bool(np.asarray(S_on.rf)[3]) and not bool(np.asarray(S_off.rf)[3])
        ch = chunk_for(N, w_on.Rp)
        n_t, n_e = BUDGET[N]
        kt, ke = block_keys(TUNE_KEY, n_t), block_keys(EVAL_KEY, n_e)
        A = SW.cell_area_km2(w_on)
        base = [SW.make_sweep_config(g, w_on, N, A) for g in SW.GRID]
        sw, grid = [], []
        for m in (3, 2):                                     # R0-sweep-002 grid (m 3) + its m2 re-tune grid
            for g, (pp, fl) in zip(SW.GRID, base):
                sw.append((pp._replace(base=pp.base._replace(m=np.asarray(m, np.int32))), fl))
                grid.append(dict(g, m=m))
        o = SW.run_sweep_batch(S_on, N, np.concatenate([kt] * len(sw)), stack([c[1] for c in sw for _ in range(n_t)]),
                               stack([c[0] for c in sw for _ in range(n_t)]), H, chunk=ch)
        Jt0 = J_of(o["tau"]).reshape(len(sw), n_t, 4).mean(1)
        g0 = int(np.argmin(Jt0[:, RI]))
        e0 = SW.run_sweep_batch(S_on, N, ke, stack([sw[g0][1]] * n_e), stack([sw[g0][0]] * n_e), H, chunk=ch)
        nv = SW.run_sweep_batch(S_off, N, ke, stack([sw[g0][1]] * n_e), stack([sw[g0][0]] * n_e), H, chunk=ch)
        cf = [c for c in configs(w_on, N) if c[0] != "oracle"]
        assert len(cf) == 20
        o = RO.run_batch(S_on, N, np.concatenate([kt] * len(cf)), stack([c[3] for c in cf for _ in range(n_t)]),
                         stack([c[2] for c in cf for _ in range(n_t)]), H, chunk=ch)
        Jt7 = J_of(o["tau"]).reshape(len(cf), n_t, 4).mean(1)
        g7 = int(np.argmin(Jt7[:, RI]))
        e7 = RO.run_batch(S_on, N, ke, stack([cf[g7][3]] * n_e), stack([cf[g7][2]] * n_e), H, chunk=ch)
        J0 = J_of(e0["tau"])[:, RI]
        J7 = J_of(e7["tau"])[:, RI]
        chg = np.any(e0["tau"] != nv["tau"], axis=1) | (e0["t_conf"] != nv["t_conf"])
        nv_noise = None
        if nv_twice:                                         # review item 2: OFF-world batch twice, must be identical
            nv2 = SW.run_sweep_batch(S_off, N, ke, stack([sw[g0][1]] * n_e), stack([sw[g0][0]] * n_e), H, chunk=ch)
            nv_noise = int((np.any(nv2["tau"] != nv["tau"], axis=1) | (nv2["t_conf"] != nv["t_conf"])).sum())
        secs = time.time() - t0
        n_eps = (len(sw) + len(cf)) * n_t + (4 if nv_twice else 3) * n_e
        rec = dict(experiment="KC-baseline", campaign=campaign, code_ref=code, wp="dev", wp_manifest_hash=wp_hash, site=site, area=area, motion=motion,
                   N=N, cond=cond(site, area, motion, N), rf_on=list(map(bool, RF_KC)), sim_release=SIM_RELEASE,
                   seeds=dict(tune=TUNE_KEY, eval=EVAL_KEY), n_tune=n_t, n_eval=n_e, device=str(jax.devices()[0]),
                   R0_grid=grid, R0_sel=g0, R0_sel_pattern=g0 % len(SW.GRID), R0_sel_m=grid[g0]["m"], R0_J_tune=Jt0[:, RI].round(3).tolist(),
                   R7_grid=[f"{c[0]}:{c[1]}" for c in cf], R7_sel=f"{cf[g7][0]}:{cf[g7][1]}",
                   R7_J_tune=Jt7[:, RI].round(3).tolist(),
                   J8h_R0_on=float(J0.mean()), J8h_R7_on=float(J7.mean()), gap_on=float(J0.mean() - J7.mean()),
                   J8h_R0sel_off_world=float(J_of(nv["tau"])[:, RI].mean()),
                   nv_changed=int(chg.sum()), nv_n=int(n_e), nv_noise=nv_noise, episodes=n_eps, secs=round(secs, 1))
        json.dump(rec, open(os.path.join(out, nm + ".json"), "w"), default=float)
        np.savez_compressed(os.path.join(out, nm + ".npz"), R0_on=e0["tau"], R7_on=e7["tau"], R0sel_off=nv["tau"],
                            tc_R0_on=e0["t_conf"], tc_R0sel_off=nv["t_conf"])
        print(f"{nm}: {n_eps} eps {secs:.0f}s R0_on {J0.mean():.1f} R7_on {J7.mean():.1f} gap_on "
              f"{rec['gap_on']:.1f} nv {chg.mean():.2f}", flush=True)
        tot["cells"] += 1
        tot["episodes"] += n_eps
        tot["secs"] += secs
        progress(ci + 1, len(cells))
    json.dump({"kc_cells": tot["cells"], "kc_episodes": tot["episodes"], "kc_secs": round(tot["secs"], 1)},
              open(os.path.join(out, "kc.metrics.json"), "w"))


# ------------------------------------------------------------------------------------------------------------ score
SITES = ("E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia",
         "E6a_superstition", "E6b_joshuatree")
AREAS, MOTIONS, NS = (50, 75, 95), ("fast", "hashimoto", "static"), (4, 16, 64)
B = 10000
NV_MIN = 0.20


DRIFT_TOL = 1.6          # min: J8h_R0sel_off_world vs frozen J8h_R0 where the selections agree (review item 1a)
EDGE = 0.05              # band-edge margin around 0.5 and 0.8 (review item 1b)
GAP_MIN = 10.0           # per-N r undefined if mean gap_off < 10 min (review item 5)


def score(fetch, out, dots, camp, code, merged):
    """merged = the frozen R0-sweep-002 dev records dir (r0_dev_merged: sweep_sel + r0_source give the OFF selection)."""
    import csv, glob
    logs = []
    log = lambda m: (logs.append(m), print(m, flush=True))
    off = {r["cond"]: r for r in csv.DictReader(open(dots))}
    offsel = {}
    for f in glob.glob(os.path.join(merged, "r0_*_rfon.json")):
        r = json.load(open(f))
        offsel[cond(r["site"], r["area"], r["motion"], r["N"])] = (int(r["sweep_sel"]), 2 if r["r0_source"] == "m2" else 3)
    on = {}
    for f in sorted(glob.glob(os.path.join(fetch, "**", "kc_*.json"), recursive=True)):
        r = json.load(open(f))
        if r.get("experiment") != "KC-baseline":
            continue
        if r.get("campaign") not in set(camp.split(",")) or r.get("code_ref") != code:
            continue
        if r["cond"] in on:                                   # review item 4: keep the first, log any difference
            if on[r["cond"]]["gap_on"] != r["gap_on"]:
                log(f"duplicate {r['cond']} differs (kept first): {on[r['cond']]['gap_on']} vs {r['gap_on']}")
            continue
        on[r["cond"]] = r
    need = [cond(s, a, m, N) for s in SITES for a in AREAS for m in MOTIONS for N in NS]
    miss = [c for c in need if c not in on or c not in off]
    res = dict(campaign=camp, code_ref=code, n_cells=len(need), missing=miss)
    if miss:
        res["verdict"] = "INCOMPLETE"
    else:
        rows = [dict(cond=c, site=on[c]["site"], N=on[c]["N"], gap_on=on[c]["gap_on"],
                     gap_off=float(off[c]["J8h_R0"]) - float(off[c]["J8h_R7"]),
                     nv=on[c]["nv_changed"], nn=on[c]["nv_n"]) for c in need]
        nv = sum(x["nv"] for x in rows) / sum(x["nn"] for x in rows)
        noise = {c: on[c]["nv_noise"] for c in need if on[c].get("nv_noise") is not None}
        drift = []
        for c in need:
            if (on[c]["R0_sel_pattern"], on[c]["R0_sel_m"]) == offsel.get(c):
                drift.append(on[c]["J8h_R0sel_off_world"] - float(off[c]["J8h_R0"]))
        drift = np.asarray(drift)
        drift_ok = bool(len(drift) == 0 or np.abs(drift).max() <= DRIFT_TOL)
        rng = np.random.default_rng(0)

        def ratio(sub, defined=True):
            bysite = {s: [x for x in sub if x["site"] == s] for s in SITES}
            go = np.mean([x["gap_off"] for x in sub])
            pt = np.mean([x["gap_on"] for x in sub]) / go
            bs = []
            for _ in range(B):
                rs = [x for s in rng.choice(SITES, len(SITES)) for x in bysite[s]]
                bs.append(np.mean([x["gap_on"] for x in rs]) / np.mean([x["gap_off"] for x in rs]))
            return dict(r=float(pt) if go >= GAP_MIN else None,
                        ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if go >= GAP_MIN else None,
                        gap_on=float(np.mean([x["gap_on"] for x in sub])), gap_off=float(go))
        res["pooled"] = ratio(rows)
        res["by_N_descriptive"] = {N: ratio([x for x in rows if x["N"] == N]) for N in NS}
        res["nonvacuity"] = dict(frac_changed=nv, min=NV_MIN, noise_changed=noise)
        res["drift"] = dict(n_matched=int(len(drift)), tol=DRIFT_TOL, ok=drift_ok,
                            abs_max=float(np.abs(drift).max()) if len(drift) else None,
                            quantiles=np.percentile(drift, [0, 5, 25, 50, 75, 95, 100]).round(3).tolist() if len(drift) else None)
        nvN = {N: sum(x["nv"] for x in rows if x["N"] == N) / sum(x["nn"] for x in rows if x["N"] == N) for N in NS}
        res["nonvacuity"]["by_N"] = nvN

        def band(rr):
            if rr is None:
                return "UNDEFINED (mean gap_off < 10 min)"
            if (not drift_ok) or abs(rr - 0.5) < EDGE or abs(rr - 0.8) < EDGE:
                return (f"PENDING (r={rr:.3f}, drift_ok={drift_ok}): re-run both OFF arms in-job before the decision "
                        "applies; needs its own costed raise")
            if rr >= 0.8:
                return "r >= 0.8: headline stands + one body caveat"
            if rr >= 0.5:
                return "0.5 <= r < 0.8: abstract headline carries the caveat; body reports both gaps"
            return "r < 0.5: headline changes (counsel rules on wording)"
        r = res["pooled"]["r"]
        noise_bad = (not noise) or any(v != 0 for v in noise.values())
        if noise_bad:                                        # review item 2 (noise guard), unchanged
            res["outcome"] = dict(overall="VOID (OFF-world noise guard missing or non-zero)", by_N={})
        elif nv < NV_MIN:                                    # Addendum 2 (OP-215)
            res["outcome"] = dict(overall="VOID: keep-cue is not material for the IAMSAR baseline in this simulator",
                                  changed_share=nv, r_if_computable=r, by_N={N: "descriptive" for N in NS})
        elif all(nvN[N] >= NV_MIN for N in NS):
            res["outcome"] = dict(overall=band(r), by_N={N: "descriptive" for N in NS})
        else:
            res["outcome"] = dict(overall="per-N (Addendum 2: non-vacuity passes overall, fails at some N)",
                                  by_N={N: (band(res["by_N_descriptive"][N]["r"]) if nvN[N] >= NV_MIN else "descriptive")
                                        for N in NS})
        res["verdict"] = res["outcome"]["overall"]
        res["rows"] = rows
    res["log"] = logs
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "kc_result.json"), "w"), indent=1, default=float)
    print(json.dumps({k: res[k] for k in res if k not in ("rows",)}, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--cells", required=True)
    r.add_argument("--nv-twice", action="store_true", help="canary: run the OFF-world nv batch twice (noise guard)")
    r.add_argument("--campaign", default="local")
    r.add_argument("--code", default="local")
    s = sub.add_parser("score")
    s.add_argument("fetch")
    s.add_argument("out")
    s.add_argument("dots")
    s.add_argument("campaign")
    s.add_argument("code")
    s.add_argument("merged", help="frozen R0-sweep-002 dev records dir (r0_dev_merged)")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.out, cells_of(a.cells), a.campaign, a.code, a.nv_twice)
    else:
        score(a.fetch, a.out, a.dots, a.campaign, a.code, a.merged)
