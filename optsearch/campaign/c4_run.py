"""C4 (HANDOFF_6H §4 C4): behaviour profiles x N 4-256, and universal / terrain-conditioned / site-specific rule configs.

  dev  OUT --cells SITE:MOTION:N[,...] [--budget N=nt/ne,...]
       per cell (area 75, base clearing, realism on, X4 seeds tune 4101 / eval 4102, X4 budgets):
         X4 arms via scripts.mve_a2.run_cell (5 rule arms x 4 configs + 20 perfect-comm twins; best rule, chain, oracle),
         the perfect-link twin of the best rule's selected config, R0 = tuned IAMSAR sweep (f0/sweep.py, 12-point grid),
         R1 = fleet greedy with floor delivery (f0/ladder.py, tuned over altitude). Saves J_tune of all 40 configs
         (input of the universal / conditioned selection) and per-episode tau / t_conf / in_area0 per arm.
  ho   OUT --cells SITE:MOTION:N[,...]   (held-out data repo; rule-layer RQ5 answer, label it so)
       per cell: all 20 rule configs on the tuning block AND the evaluation block, so universal (one config per (N,
       motion) chosen on the dev tuning blocks), terrain-conditioned (per dev class; E3 -> the temperate group) and
       site-specific (chosen on the held-out cell's own tuning block) are all scored offline on the same episodes.
Motion names are f0.params.MOTION keys (C4 presets: dementia_tm/_dm, hiker_tm/_dm, hunter_tm/_dm, ...).
"""
import argparse, json, os, time
import numpy as np

AREA = 75


def _arm_stats(e, n_e):
    from optsearch.campaign.x4_regime import _stats
    s = {k: float(v) for k, v in _stats(e, np.arange(n_e)).items()}
    s["conn_frac"] = float((e["conn_steps"] / np.maximum(e["fly_steps"], 1)).mean())
    return s


def _save(out, nm, rec, ev):
    json.dump(rec, open(os.path.join(out, nm + ".json"), "w"), default=float)
    np.savez_compressed(os.path.join(out, nm + ".npz"),
                        **{f"{k}|{f}": ev[k][f] for k in ev for f in ("tau", "t_conf", "in_area0") if f in ev[k]})


def _heartbeat_rebind():
    """campaign.run patches f0.rollout.run_batch after scripts.mve_a2 imported the unpatched name (see campaign/g3.py
    setup): rebind so run_cell's batches print RC-PROGRESS too."""
    from optsearch.f0 import rollout as RO
    from optsearch.scripts import mve_a2 as A2
    A2.run_batch = RO.run_batch


def dev(out, cells, budget):
    import jax
    _heartbeat_rebind()
    from optsearch.f0 import env as E, SIM_RELEASE
    from optsearch.f0.world import build_world
    from optsearch.f0.rollout import run_batch, stack
    from optsearch.f0 import sweep as SW, ladder as LD
    from optsearch.scripts.mve_a2 import run_cell, configs, chunk_for, block_keys, J_of
    from optsearch.campaign.x4_regime import RF, BUDGET, TUNE_KEY, EVAL_KEY, H, RI
    os.makedirs(out, exist_ok=True)
    tot = {"cells": 0, "episodes": 0, "secs": 0.0}
    for (site, motion, N) in cells:
        nm = f"c4_{site}_{AREA}_{motion}_N{N}"
        if os.path.exists(os.path.join(out, nm + ".json")):
            continue
        t0 = time.time()
        w = build_world(site, AREA, motion, base="clearing", rf=RF["on"])
        S = E.to_static(w)
        ch = chunk_for(N, w.Rp)
        n_t, n_e = budget.get(N, BUDGET[N])
        tune, best, ev, n_eps = run_cell(w, N, n_t, n_e, TUNE_KEY, EVAL_KEY, "greedy")
        print(f"RC-PROGRESS {json.dumps({'done': 1, 'total': 4})}", flush=True)
        arms = {a: tune["sel"][a][RI] for a in tune["sel"]}          # arm -> selected config name at r_a 50 m
        arms["best_rule"] = arms[best[RI]]
        ev = {k: v for k, v in ev.items() if k in set(arms.values())}
        cf = {f"{c[0]}:{c[1]}": c for c in configs(w, N)}
        b_arm, b_gi = arms["best_rule"].split(":")
        twin = f"oracle:{b_arm}{b_gi}"
        arms["twin_best"] = twin
        ke = block_keys(EVAL_KEY, n_e)
        kt = block_keys(TUNE_KEY, n_t)
        if twin not in ev:
            c = cf[twin]
            ev[twin] = run_batch(S, N, ke, stack([c[3]] * n_e), stack([c[2]] * n_e), H, chunk=ch)
            n_eps += n_e
        print(f"RC-PROGRESS {json.dumps({'done': 2, 'total': 4})}", flush=True)
        # R0: tuned IAMSAR sweep (as campaign/sweep_r0.py)
        sw = [SW.make_sweep_config(g, w, N, SW.cell_area_km2(w)) for g in SW.GRID]
        o = SW.run_sweep_batch(S, N, np.concatenate([kt] * len(sw)), stack([c[1] for c in sw for _ in range(n_t)]),
                               stack([c[0] for c in sw for _ in range(n_t)]), H, chunk=ch)
        Jt0 = J_of(o["tau"]).reshape(len(sw), n_t, 4).mean(1)
        g0 = int(np.argmin(Jt0[:, RI]))
        ev[f"R0:{g0}"] = SW.run_sweep_batch(S, N, ke, stack([sw[g0][1]] * n_e), stack([sw[g0][0]] * n_e), H, chunk=ch)
        arms["R0"] = f"R0:{g0}"
        n_eps += n_t * len(sw) + n_e
        print(f"RC-PROGRESS {json.dumps({'done': 3, 'total': 4})}", flush=True)
        # R1: fleet greedy, floor delivery (f0/ladder.py), tuned over altitude
        r1 = [r for r in LD.rung_configs(w, N) if r[0] == "R1"]
        o = run_batch(S, N, np.concatenate([kt] * len(r1)), stack([r[3] for r in r1 for _ in range(n_t)]),
                      stack([r[2] for r in r1 for _ in range(n_t)]), H, chunk=ch)
        Jt1 = J_of(o["tau"]).reshape(len(r1), n_t, 4).mean(1)
        g1 = int(np.argmin(Jt1[:, RI]))
        ev[f"R1:{g1}"] = run_batch(S, N, ke, stack([r1[g1][3]] * n_e), stack([r1[g1][2]] * n_e), H, chunk=ch)
        arms["R1"] = f"R1:{g1}"
        n_eps += n_t * len(r1) + n_e
        secs = time.time() - t0
        rec = dict(experiment="C4-profiles", site=site, cls=site[:2], area=AREA, motion=motion, N=N, rf="on",
                   base="clearing", sim_release=SIM_RELEASE, R=w.R, Rp=w.Rp, n_tune=n_t, n_eval=n_e, episodes=n_eps,
                   secs=round(secs, 1), seeds={"tune": TUNE_KEY, "eval": EVAL_KEY}, device=str(jax.devices()[0]),
                   arms=arms, best_rule=best[RI], J_tune=tune["J_tune"], R0_J_tune=Jt0[:, RI].round(2).tolist(),
                   R1_J_tune=Jt1[:, RI].round(2).tolist(),
                   stats={k: _arm_stats(ev[k], n_e) for k in sorted(set(arms.values()))})
        _save(out, nm, rec, ev)
        print(f"RC-PROGRESS {json.dumps({'done': 4, 'total': 4})}", flush=True)
        st = rec["stats"]
        print(f"{nm}: {n_eps} eps {secs:.0f}s R0={st[arms['R0']]['J8h']:.1f} R1={st[arms['R1']]['J8h']:.1f} "
              f"best={arms['best_rule']}={st[arms['best_rule']]['J8h']:.1f} twin={st[twin]['J8h']:.1f}", flush=True)
        tot["cells"] += 1
        tot["episodes"] += n_eps
        tot["secs"] += secs
    json.dump({"c4_cells": tot["cells"], "c4_episodes": tot["episodes"], "c4_secs": round(tot["secs"], 1)},
              open(os.path.join(out, "c4.metrics.json"), "w"))


def ho(out, cells, budget):
    import jax
    _heartbeat_rebind()
    from optsearch.f0 import env as E, SIM_RELEASE
    from optsearch.f0.world import build_world
    from optsearch.f0.rollout import run_batch, stack
    from optsearch.scripts.mve_a2 import configs, chunk_for, block_keys, J_of, RULES
    from optsearch.campaign.x4_regime import RF, BUDGET, TUNE_KEY, EVAL_KEY, H, RI
    os.makedirs(out, exist_ok=True)
    tot = {"cells": 0, "episodes": 0, "secs": 0.0}
    for ci, (site, motion, N) in enumerate(cells):
        nm = f"c4ho_{site}_{AREA}_{motion}_N{N}"
        if os.path.exists(os.path.join(out, nm + ".json")):
            continue
        t0 = time.time()
        w = build_world(site, AREA, motion, base="clearing", rf=RF["on"])
        S = E.to_static(w)
        ch = chunk_for(N, w.Rp)
        n_t, n_e = budget.get(N, BUDGET[N])
        cf = [c for c in configs(w, N) if c[0] in RULES]
        names = [f"{c[0]}:{c[1]}" for c in cf]
        J = {}
        ev = {}
        for blk, key, n in (("tune", TUNE_KEY, n_t), ("eval", EVAL_KEY, n_e)):
            k = block_keys(key, n)
            o = run_batch(S, N, np.concatenate([k] * len(cf)), stack([c[3] for c in cf for _ in range(n)]),
                          stack([c[2] for c in cf for _ in range(n)]), H, chunk=ch)
            J[blk] = J_of(o["tau"]).reshape(len(cf), n, 4).mean(1)[:, RI].round(3).tolist()
            if blk == "eval":
                for j, nmc in enumerate(names):
                    ev[nmc] = {f: o[f][j * n:(j + 1) * n] for f in ("tau", "t_conf", "in_area0", "conn_steps", "fly_steps")}
            print(f"RC-PROGRESS {json.dumps({'done': 2 * ci + (blk == 'eval') + 1, 'total': 2 * len(cells)})}", flush=True)
        secs = time.time() - t0
        rec = dict(experiment="C4-profiles/ho", site=site, cls=site[:2], area=AREA, motion=motion, N=N, rf="on",
                   base="clearing", sim_release=SIM_RELEASE, R=w.R, Rp=w.Rp, n_tune=n_t, n_eval=n_e,
                   episodes=len(cf) * (n_t + n_e), secs=round(secs, 1), seeds={"tune": TUNE_KEY, "eval": EVAL_KEY},
                   device=str(jax.devices()[0]), configs=names, J_tune=J["tune"], J_eval=J["eval"],
                   stats={k: _arm_stats(ev[k], n_e) for k in names})
        _save(out, nm, rec, ev)
        print(f"{nm}: {rec['episodes']} eps {secs:.0f}s best_tune={names[int(np.argmin(J['tune']))]}", flush=True)
        tot["cells"] += 1
        tot["episodes"] += rec["episodes"]
        tot["secs"] += secs
    json.dump({"c4ho_cells": tot["cells"], "c4ho_episodes": tot["episodes"], "c4ho_secs": round(tot["secs"], 1)},
              open(os.path.join(out, "c4ho.metrics.json"), "w"))


def parse(s):
    out = []
    for c in s.split(","):
        site, motion, N = c.split(":")
        out.append((site, motion, int(N)))
    return out


if __name__ == "__main__":
    from optsearch.campaign.x4_regime import parse_budget
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dev", "ho"])
    ap.add_argument("out")
    ap.add_argument("--cells", required=True)
    ap.add_argument("--budget", default="")
    a = ap.parse_args()
    (dev if a.cmd == "dev" else ho)(os.path.expandvars(a.out), parse(a.cells), parse_budget(a.budget))
