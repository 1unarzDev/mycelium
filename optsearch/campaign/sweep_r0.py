"""R0-sweep: the IAMSAR parallel-track sweep (f0/sweep.py) on the X4-regime-001 cells, paired with the X4 rules.

  run OUT --cells SITE:AREA:MOTION:N:RF:CFG[:CFG...][,...] [--ladder] [--wp dev|heldout] [--exp NAME]
  mved OUT [--cells ...]

CFG are X4's selected rule configs for the cell (e.g. rtr:1 decoupled:3 oracle:rtr1), re-evaluated here on the same
evaluation keys so that every comparison is paired within the job (and X4's recorded J8h doubles as a reproducibility
check). CFG 'auto' (held-out sites, no X4 record) instead runs X4's own tuning (scripts.mve_a2.run_cell: 5 arms x 4
configs + 20 perfect-link twins on the tuning block) and evaluates its selections (best rule, every arm, the tuned twin).
Worlds, seeds (tune 4101, eval 4102) and budgets are X4's. The sweep is tuned over its 12-point grid
(pattern parallel/sector x coverage 0.5/1/2 x altitude 60/120 m) on the tuning block, i.e. three times the
tuning budget of each X4 rule arm.
--ladder adds the rule ladder rungs of f0/ladder.py (R0o, R1, R1s, R2..R6; each tuned on the same tuning block and
evaluated on the same evaluation keys); R7 and the twin are the CFG arms.
--wp heldout: the 7 G3 held-out sites. Locally it points the WorldPacks / staged bases at worldpacks_heldout /
f0_bases_heldout; on a box (OPTSEARCH_WP_DIR set by campaign.run) it checks that the shipped manifest is the held-out set.
"""
import argparse, json, os, sys, time
import numpy as np


def parse(s):
    out = []
    for c in s.split(","):
        f = c.split(":")
        site, area, motion, N, rf = f[:5]
        cfgs = ["auto"] if f[5:] == ["auto"] else [f"{f[i]}:{f[i + 1]}" for i in range(5, len(f), 2)]
        out.append((site, int(area), motion, int(N), rf, cfgs))
    return out


HO_SITES = ("E1d_whitemtns", "E2c_rainier", "E2d_trinity", "E3b_sierra", "E5c_hellscanyon", "E5d_redriver", "E6c_organ")
RAW = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch")


def use_wp(wp):
    """Select the WorldPack set. Returns the manifest hash in use."""
    from optsearch.f0 import world as W
    if wp == "heldout":
        if not os.environ.get("OPTSEARCH_WP_DIR"):
            W.WP_DIR = os.path.join(RAW, "worldpacks_heldout")
            d = list(W.staged_base_links.__defaults__)
            d[-1] = os.path.join(RAW, "f0_bases_heldout")
            W.staged_base_links.__defaults__ = tuple(d)
        man = json.load(open(os.path.join(W.WP_DIR, "manifest.json")))
        if man.get("set") != "heldout-G3":
            raise SystemExit(f"--wp heldout but {W.WP_DIR} holds set {man.get('set')!r}")
    elif wp != "dev":
        raise SystemExit(f"--wp {wp}: dev or heldout")
    return W.manifest_hash()


def _J(o, n_cfg, n):
    from optsearch.scripts.mve_a2 import J_of
    return J_of(o["tau"]).reshape(n_cfg, n, 4).mean(1)


def ladder(w, N, S, Skc, kt, ke, ch, H, RI, sweep_sel):
    """Tune each rung on kt (argmin J at r_a 50), evaluate the selections on ke. -> (ev, info, episodes)."""
    from optsearch.f0 import ladder as LD, sweep as SW
    from optsearch.f0.rollout import stack
    import optsearch.f0.rollout as RO
    n_t, n_e = len(kt), len(ke)
    cf = LD.rung_configs(w, N)
    Sw = {"base": S, "kc": Skc}
    fn = {"rule": lambda *a, **k: RO.run_batch(*a, **k), "sector": lambda *a, **k: LD.run_sector_batch(*a, **k)}
    groups = {}
    for c in cf:
        groups.setdefault((c[4], c[5]), []).append(c)
    Jt = {}
    for (wk, rk), cs in groups.items():
        o = fn[rk](Sw[wk], N, np.concatenate([kt] * len(cs)), stack([c[3] for c in cs for _ in range(n_t)]),
                   stack([c[2] for c in cs for _ in range(n_t)]), H, chunk=ch)
        for c, j in zip(cs, _J(o, len(cs), n_t)):
            Jt[(c[0], c[1])] = j
    sel = {}
    for c in cf:
        if c[0] not in sel or Jt[(c[0], c[1])][RI] < Jt[(c[0], sel[c[0]][1])][RI]:
            sel[c[0]] = c
    ev, eg = {}, {}
    for c in sel.values():
        eg.setdefault((c[4], c[5]), []).append(c)
    for (wk, rk), cs in eg.items():
        o = fn[rk](Sw[wk], N, np.concatenate([ke] * len(cs)), stack([c[3] for c in cs for _ in range(n_e)]),
                   stack([c[2] for c in cs for _ in range(n_e)]), H, chunk=ch)
        for i, c in enumerate(cs):
            ev[f"{c[0]}:{c[1]}"] = {k: v[i * n_e:(i + 1) * n_e] for k, v in o.items()}
    sp, sf = sweep_sel
    ev[f"R0o:{0}"] = SW.run_sweep_batch(S, N, ke, stack([sf] * n_e), stack([sp._replace(base=LD.floor_delivery(sp.base))] * n_e),
                                        H, chunk=ch)
    info = {"sel": {r: f"{c[0]}:{c[1]}" for r, c in sel.items()},
            "J8h_tune": {f"{k[0]}:{k[1]}": float(v[RI]) for k, v in Jt.items()}}
    return ev, info, n_t * len(cf) + n_e * (len(sel) + 1)


def run(out, cells, do_ladder=False, wp="dev", exp="R0-sweep-002", budget=None, keys=None, r0_m=(3,)):
    import jax
    from optsearch.f0 import env as E, SIM_RELEASE
    from optsearch.f0.world import build_world
    from optsearch.f0.rollout import run_batch, stack
    from optsearch.f0 import sweep as SW
    from optsearch.scripts.mve_a2 import configs, chunk_for, block_keys, J_of, run_cell
    from optsearch.campaign.x4_regime import RF, BUDGET, TUNE_KEY, EVAL_KEY, H, RI, _stats, cell_name
    if keys:                                  # held-out prereg: fresh roots (5101/5102); dev keeps X4's 4101/4102
        TUNE_KEY, EVAL_KEY = keys
    import optsearch.f0.rollout as RO
    import optsearch.scripts.mve_a2 as A2
    A2.run_batch = RO.run_batch            # heartbeat: campaign.run may have patched run_batch after mve_a2 bound it
    wp_hash = use_wp(wp)
    os.makedirs(out, exist_ok=True)
    tot = {"cells": 0, "episodes": 0, "secs": 0.0}
    for (site, area, motion, N, rf, cfgs) in cells:
        nm = "r0_" + cell_name(site, area, motion, N, rf)[3:]
        if os.path.exists(os.path.join(out, nm + ".json")):
            continue
        t0 = time.time()
        w = build_world(site, area, motion, base="clearing", rf=RF[rf])
        S = E.to_static(w)
        ch = chunk_for(N, w.Rp)
        n_t, n_e = budget or BUDGET[N]
        A = SW.cell_area_km2(w)
        sw = [SW.make_sweep_config(g, w, N, A) for g in SW.GRID]
        if tuple(r0_m) != (3,):               # R0 grid x confirm count m (sweep.py's default is m = 3 only)
            sw = [(pp._replace(base=pp.base._replace(m=np.asarray(m, np.int32))), fl) for m in r0_m for pp, fl in sw]
        grid = [dict(g, m=m) for m in r0_m for g in SW.GRID]
        kt = block_keys(TUNE_KEY, n_t)
        o = SW.run_sweep_batch(S, N, np.concatenate([kt] * len(sw)), stack([c[1] for c in sw for _ in range(n_t)]),
                               stack([c[0] for c in sw for _ in range(n_t)]), H, chunk=ch)
        Jt = J_of(o["tau"]).reshape(len(sw), n_t, 4).mean(1)
        gi = int(np.argmin(Jt[:, RI]))
        ke = block_keys(EVAL_KEY, n_e)
        ev = {}
        oe = SW.run_sweep_batch(S, N, ke, stack([sw[gi][1]] * n_e), stack([sw[gi][0]] * n_e), H, chunk=ch)
        ev[f"sweep:{gi}"] = oe
        n_eps = n_t * len(sw) + n_e
        auto = None
        if cfgs == ["auto"]:
            tune, best, evx, n_x = run_cell(w, N, n_t, n_e, TUNE_KEY, EVAL_KEY, "greedy")
            selx = {a: tune["sel"][a][RI] for a in tune["sel"]}
            cfgs = list(dict.fromkeys([selx[best[RI]]] + [v for a, v in sorted(selx.items()) if a != best[RI]]))
            for name in cfgs:
                ev[name] = evx[name]
            auto = {"best_rule": best[RI], "sel": selx, "J8h_tune": {k: float(v[RI]) for k, v in tune["J_tune"].items()
                                                                       if k in cfgs}}
            n_eps += n_x
        else:
            cf = {f"{c[0]}:{c[1]}": c for c in configs(w, N)}
            for name in cfgs:
                c = cf[name]
                ev[name] = run_batch(S, N, ke, stack([c[3]] * n_e), stack([c[2]] * n_e), H, chunk=ch)
            n_eps += n_e * len(cfgs)
        lad = None
        if do_ladder:
            from optsearch.f0.env import rf_flags
            assert rf == "on", "ladder rungs R4-R6 add keep cue to the rf-on bundle"
            Skc = E.to_static(build_world(site, area, motion, base="clearing",
                                          rf=rf_flags(gate=1, refix=1, sublink=1, keep_cue=1)))
            evl, lad, n_l = ladder(w, N, S, Skc, kt, ke, ch, H, RI, sw[gi])
            ev.update(evl)
            n_eps += n_l
        secs = time.time() - t0
        arms = {}
        for k, e in ev.items():
            s = {kk: float(v) for kk, v in _stats(e, np.arange(n_e)).items()}
            s["conn_frac"] = float((e["conn_steps"] / np.maximum(e["fly_steps"], 1)).mean())
            s["P8h_in_area"] = float((e["tau"][:, RI] >= 0)[e["in_area0"].astype(bool)].mean())
            arms[k] = s
        rec = dict(experiment=exp, wp=wp, wp_manifest_hash=wp_hash, site=site, cls=site[:2], area=area, motion=motion,
                   N=N, rf=rf, base="clearing", sim_release=SIM_RELEASE, R=w.R, Rp=w.Rp, n_tune=n_t, n_eval=n_e,
                   episodes=n_eps, secs=round(secs, 1), seeds={"tune": TUNE_KEY, "eval": EVAL_KEY},
                   device=str(jax.devices()[0]), sweep_grid=grid, sweep_sel=gi,
                   sweep_J_tune=Jt[:, RI].round(2).tolist(), cfgs=cfgs, auto=auto, ladder=lad, arms=arms)
        json.dump(rec, open(os.path.join(out, nm + ".json"), "w"), default=float)
        np.savez_compressed(os.path.join(out, nm + ".npz"),
                            **{f"{k}|{f}": ev[k][f] for k in ev for f in ("tau", "t_conf", "in_area0")})
        print(f"{nm}: {n_eps} eps {secs:.0f}s sweep J8h={arms[f'sweep:{gi}']['J8h']:.1f} "
              + " ".join(f"{k}={arms[k]['J8h']:.1f}" for k in arms if not k.startswith("sweep")), flush=True)
        tot["cells"] += 1
        tot["episodes"] += n_eps
        tot["secs"] += secs
    json.dump({"r0_cells": tot["cells"], "r0_episodes": tot["episodes"], "r0_secs": round(tot["secs"], 1)},
              open(os.path.join(out, "r0.metrics.json"), "w"))


# MVE-D cells (learn/mve_d.py CELLS_V2, copied so the box needs no optax): imagery gate + canopy base, N 16, plus the
# clearing control. Tuning block PRNGKey(21) (64 episodes per config), frozen evaluation block PRNGKey(22) (384).
MVED_CELLS = {f"{s[:3]}_75{m[0]}_canopy_N16": (s, 75, m, 16, "canopy")
              for s in ("E2b_olympic", "E5b_columbia") for m in ("hashimoto", "fast")}
MVED_CELLS["E5b_75h_clearing_N16"] = ("E5b_columbia", 75, "hashimoto", 16, "clearing")


def run_mved(out, cells):
    import jax
    from optsearch.f0 import env as E, SIM_RELEASE
    from optsearch.f0.world import build_world
    from optsearch.f0.rollout import stack
    from optsearch.f0 import sweep as SW
    from optsearch.scripts.mve_a2 import chunk_for, J_of
    from optsearch.campaign.x4_regime import H, RI, _stats
    os.makedirs(out, exist_ok=True)
    tot = {"cells": 0, "episodes": 0, "secs": 0.0}
    for cell in cells:
        nm = f"r0_mved_{cell}"
        if os.path.exists(os.path.join(out, nm + ".json")):
            continue
        t0 = time.time()
        site, area, motion, N, base = MVED_CELLS[cell]
        w = build_world(site, area, motion, rf=(True, True, True), base=base)
        S = E.to_static(w)
        ch = chunk_for(N, w.Rp)
        A = SW.cell_area_km2(w)
        sw = [SW.make_sweep_config(g, w, N, A) for g in SW.GRID]
        n_t, n_e = 64, 384
        kt = np.asarray(jax.random.split(jax.random.PRNGKey(21), n_t))
        o = SW.run_sweep_batch(S, N, np.concatenate([kt] * len(sw)), stack([c[1] for c in sw for _ in range(n_t)]),
                               stack([c[0] for c in sw for _ in range(n_t)]), H, chunk=ch)
        Jt = J_of(o["tau"]).reshape(len(sw), n_t, 4).mean(1)
        gi = int(np.argmin(Jt[:, RI]))
        ke = np.asarray(jax.random.split(jax.random.PRNGKey(22), n_e))
        e = SW.run_sweep_batch(S, N, ke, stack([sw[gi][1]] * n_e), stack([sw[gi][0]] * n_e), H, chunk=ch)
        st = {k: float(v) for k, v in _stats(e, np.arange(n_e)).items()}
        tau, tc = e["tau"][:, RI].astype(float), e["t_conf"].astype(float)
        det = tc >= 0
        st["pdel30"] = float(((tau[det] >= 0) & (tau[det] - tc[det] <= 30)).mean()) if det.any() else float("nan")
        rec = dict(experiment="R0-sweep-001/mved", cell=cell, cell_def=MVED_CELLS[cell], sim_release=SIM_RELEASE,
                   n_tune=n_t, n_eval=n_e, seeds={"tune": 21, "eval": 22}, sweep_grid=SW.GRID, sweep_sel=gi,
                   sweep_J_tune=Jt[:, RI].round(2).tolist(), sweep=st, secs=round(time.time() - t0, 1),
                   device=str(jax.devices()[0]))
        json.dump(rec, open(os.path.join(out, nm + ".json"), "w"), default=float)
        np.savez_compressed(os.path.join(out, nm + ".npz"), tau=e["tau"], t_conf=e["t_conf"], in_area0=e["in_area0"])
        print(f"{nm}: sweep J8h={st['J8h']:.1f} P8h={st['P8h']:.3f} lat={st['lat_det']:.1f}", flush=True)
        tot["cells"] += 1
        tot["episodes"] += n_t * len(sw) + n_e
        tot["secs"] += time.time() - t0
    json.dump({"r0m_cells": tot["cells"], "r0m_episodes": tot["episodes"], "r0m_secs": round(tot["secs"], 1)},
              open(os.path.join(out, "r0m.metrics.json"), "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--cells", required=True)
    r.add_argument("--ladder", action="store_true")
    r.add_argument("--wp", default="dev", choices=("dev", "heldout"))
    r.add_argument("--exp", default="R0-sweep-002")
    r.add_argument("--budget", default=None, help="n_tune/n_eval override (local checks only; default X4's BUDGET[N])")
    r.add_argument("--keys", default=None, help="TUNE/EVAL key roots (default X4's 4101/4102; held-out 5101/5102)")
    r.add_argument("--r0-m", default="3", help="R0 confirm counts to tune over, e.g. 2,3 (default 3 = dev)")
    m = sub.add_parser("mved")
    m.add_argument("out")
    m.add_argument("--cells", default=",".join(MVED_CELLS))
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.out, parse(a.cells), a.ladder, a.wp, a.exp, tuple(map(int, a.budget.split("/"))) if a.budget else None,
            tuple(map(int, a.keys.split("/"))) if a.keys else None, tuple(int(m) for m in a.r0_m.split(",")))
    else:
        run_mved(a.out, a.cells.split(","))
