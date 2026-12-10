"""X3-verify-001 addendum A2 (D0058 / H-G3-4): derived rule vs the strong keep-cue baseline.

Protocol: Docs/Research/optsearch/experiments/freeze/X3-verify-001.md, Addendum A2.

  python -m optsearch.verify.a2 run OUT [--cells i,j,...]      cells by index into CELLS
  python -m optsearch.verify.a2 analyze "RAW1:RAW2:..." OSDIR  -> OSDIR/results_A2.json, verdict_A2.json

World: F0 with rf = (refix_canopy, imagery_dispatch, sublink, keep_cue) on, verified_id and mast off; area 75 %; N = 16.
Policies, each on its 8-config grid (x3.grids()), all in the same keep-cue world:
  Bk = tuned F0 candidate layer + keep-cue (strong baseline, (a));  D = derived rule ((b));  Da = derived stopping
  threshold alone on top of Bk ((c)).
Seeds: f0.checks.balanced_keys(S, area_mass, 41, n_t) for tuning, (42, n_e) for evaluation; I14 checked and recorded.
"""
import argparse, json, os, time
import numpy as np

H = 480
N = 16
RF = (True, True, True, True, False, False)
TUNE_ROOT, EVAL_ROOT = 41, 42
N_T, N_E = 256, 2048
# (site, motion, base, best comm rule). The best rule per cell is fixed before any A2 run: the arm with the lowest
# evaluation RMST_8h in MVE-A2 (rf on, greedy, same cell; ~/.cache/drones-runs/2026-12/optsearch/mve_a2/cells.jsonl).
CELLS = [("E2b_olympic", "fast", "canopy", "sbd"),
         ("E2b_olympic", "hashimoto", "canopy", "sbd"),
         ("E5b_columbia", "fast", "canopy", "proid"),
         ("E5b_columbia", "hashimoto", "canopy", "sbd"),
         ("E5b_columbia", "hashimoto", "clearing", "sbd")]          # clearing control (not binding)
POLS = {"Bk": "B", "D": "D", "Da": "Da"}


def cell_id(c):
    return f"{c[0][:3]}-{c[1][0]}-{c[2]}"


def run(out, idxs):
    import jax
    from optsearch.f0 import env as E
    from optsearch.f0.checks import balanced_keys, in_area_share, i14_ok
    from optsearch.f0.policies import make_config
    from optsearch.f0.world import build_world
    from optsearch.verify import runner as VR, policies as VP, x3
    os.makedirs(os.path.join(out, "cells"), exist_ok=True)
    resf = os.path.join(out, "cells.jsonl")
    log = open(os.path.join(out, "run.log"), "a")
    g = x3.grids()
    for i in idxs:
        site, motion, base, rule = CELLS[i]
        w = build_world(site, 75, motion, base=base, rf=RF)
        S = E.to_static(w)
        assert bool(S.rf[3]) and bool(S.rf[1]) and not bool(np.asarray(S.rf[4:]).any())
        kt = balanced_keys(S, w.area_mass, TUNE_ROOT, N_T)
        ke = balanced_keys(S, w.area_mass, EVAL_ROOT, N_E)
        i14 = {}
        for nm, kk in (("tune", kt), ("eval", ke)):
            sh = in_area_share(S, kk)
            ok, z = i14_ok(sh, w.area_mass, len(kk))
            i14[nm] = {"share": sh, "area_mass": float(w.area_mass), "z": float(z), "ok": bool(ok)}
        assert i14["eval"]["ok"] and i14["tune"]["ok"], i14
        for comm in ("oracle", rule):
            t0 = time.time()
            cf = []
            for lab, gname in POLS.items():
                for gi, c in enumerate(g[gname]):
                    pp, fl = make_config(comm, dict(m=c.get("m", 3), alt_s=0, **x3.RELAY_CFG.get(comm, {})), w, N, True)
                    if gname == "B":
                        pp = pp._replace(m=np.int32(c["m"]), m_max=np.int32(c["m_max"]))
                        vp = VP.vparams(mode=0)
                    else:
                        vp = VP.vparams(**c)
                    cf.append((lab, gi, (pp, vp), fl))
            o = VR.run_batch(S, N, np.concatenate([kt] * len(cf)), VR.stack([c[3] for c in cf for _ in range(N_T)]),
                             VR.stack([c[2] for c in cf for _ in range(N_T)]), H, VP.policy, VP.init_vstate,
                             chunk=x3.chunk(N, w.Rp))
            J = np.where(o["tau"][:, 1] < 0, H, np.minimum(o["tau"][:, 1], H)).reshape(len(cf), N_T).mean(1)
            sel = {}
            for lab in POLS:
                idx = [j for j, c in enumerate(cf) if c[0] == lab]
                sel[lab] = idx[int(np.argmin(J[idx]))]
            need = list(sel.values())
            oe = VR.run_batch(S, N, np.concatenate([ke] * len(need)), VR.stack([cf[j][3] for j in need for _ in range(N_E)]),
                              VR.stack([cf[j][2] for j in need for _ in range(N_E)]), H, VP.policy, VP.init_vstate,
                              chunk=x3.chunk(N, w.Rp))
            ev = {lab: {f: oe[f][k * N_E:(k + 1) * N_E] for f in x3.FIELDS} for k, lab in enumerate(sel)}
            arm = "oracle" if comm == "oracle" else "best"
            cid = cell_id(CELLS[i])
            rec = dict(site=cid, N=N, comm=arm, rule=comm, lam=19.0, cell=list(CELLS[i]), rf=list(RF), n_t=N_T, n_e=N_E,
                       binding=base == "canopy", i14=i14, secs=round(time.time() - t0, 1),
                       J_tune={f"{c[0]}:{c[1]}": round(float(J[j]), 2) for j, c in enumerate(cf)},
                       sel={lab: f"{cf[j][0]}:{cf[j][1]}" for lab, j in sel.items()},
                       sel_cfg={lab: g[POLS[lab]][cf[j][1]] for lab, j in sel.items()})
            np.savez_compressed(os.path.join(out, "cells", f"{cid}_{N}_{arm}_lam19.npz"),
                                **{f"{p}|{f}": v for p, d in ev.items() for f, v in d.items()})
            with open(resf, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            Jm = {p: float(np.where(d["tau"][:, 1] < 0, H, np.minimum(d["tau"][:, 1], H)).mean()) for p, d in ev.items()}
            print(f"{cid} {arm}({comm}): {rec['secs']}s sel={rec['sel']} J=" +
                  " ".join(f"{p}:{v:.1f}" for p, v in Jm.items()) + f" I14 z={i14['eval']['z']:.2f}", file=log, flush=True)
            json.dump({"a2_cells_done": sum(1 for _ in open(resf))}, open(os.path.join(out, "a2.metrics.json"), "w"))


def analyze(raws, osdir):
    from optsearch.verify import analyze as AN
    rng = np.random.default_rng(1)
    cells = AN.load(raws)
    # analyze.load keys files by (site, N, comm, lam); here 'B' is called 'Bk'
    for c in cells:
        c["ev"]["B"] = c["ev"].pop("Bk")
    def pool(sub, p):
        pairs = [(c["ev"][p], c["ev"]["B"]) for c in sub]
        return AN.boot_all(pairs, rng, 2000)
    groups = {"all": cells,
              "oracle": [c for c in cells if c["comm"] == "oracle"],
              "best": [c for c in cells if c["comm"] == "best"],
              "binding_best": [c for c in cells if c["comm"] == "best" and c["binding"]],
              "binding_oracle": [c for c in cells if c["comm"] == "oracle" and c["binding"]],
              "clearing_best": [c for c in cells if c["comm"] == "best" and not c["binding"]]}
    res = {"groups": {}, "cells": []}
    for gname, sub in groups.items():
        if sub:
            res["groups"][gname] = {"cells": [f"{c['site']}:{c['rule']}" for c in sub],
                                    **{p: pool(sub, p) for p in ("D", "Da")}}
    for c in cells:
        row = {k: c[k] for k in ("site", "comm", "rule", "binding", "i14", "sel", "sel_cfg", "n_t", "n_e")}
        row["arms"] = {p: {k: round(float(v), 4) for k, v in AN.stats(d, np.arange(len(d["tau"]))).items()}
                       for p, d in c["ev"].items()}
        row["phases"] = {p: AN.phases(d) for p, d in c["ev"].items()}
        row["diff_vs_Bk"] = {p: AN.boot_all([(c["ev"][p], c["ev"]["B"])], rng, 1000) for p in ("D", "Da")}
        res["cells"].append(row)
    json.dump(res, open(os.path.join(osdir, "results_A2.json"), "w"), indent=1, default=float)
    G = res["groups"]
    dJ = G["all"]["D"]["J8h"]
    pass_a = dJ[0] <= -2.0 and dJ[1][1] < 0
    dl = G["binding_best"]["Da"]["lat"]
    pass_b = dl[0] <= -3.0 and dl[1][1] < 0
    v = {"experiment": "X3-verify-001", "addendum": "A2", "hypotheses": ["H1", "H2", "H-G3-4"], "valid": True,
         "label": "exploratory",
         "pass_rule": {"a": "D - Bk pooled RMST_8h <= -2 min with CI upper < 0 (all 10 cell-arms)",
                       "b": "Da - Bk conditional latency <= -3 min with CI upper < 0 (4 binding cells, best comm rule)"},
         "outcome": {"a": "pass" if pass_a else "fail", "b": "pass" if pass_b else "fail",
                     "relabel": ([] if pass_a else ["retract 'a derived verification rule'; report 'retention fixes an "
                                                     "F0 default' (keep-cue effect, X min, from v1/A1 vs A2)"]) +
                                ([] if pass_b else ["delete 'delay-aware' from every claim"])},
         "estimate": {g: {"D_dJ8h": G[g]["D"]["J8h"], "Da_dJ8h": G[g]["Da"]["J8h"], "D_dlat": G[g]["D"]["lat"],
                          "Da_dlat": G[g]["Da"]["lat"], "D_dpdel30": G[g]["D"]["pdel30"], "D_dnfd": G[g]["D"]["nfd"],
                          "D_psi60_pct": G[g]["D"]["psi60"]} for g in G},
         "ci": "95 % stratified world bootstrap (2000), paired CRN, balanced_keys blocks",
         "n": {"cell_arms": len(cells), "eval_worlds_per_cell_arm": N_E, "tune_worlds_per_config": N_T},
         "i14": {c["site"] + ":" + c["comm"]: c["i14"] for c in cells}, "notes": ""}
    json.dump(v, open(os.path.join(osdir, "verdict_A2.json"), "w"), indent=1, default=float)
    print(json.dumps(v["outcome"]), json.dumps({g: {k: v["estimate"][g][k] for k in ("D_dJ8h", "Da_dlat", "D_dlat")}
                                                 for g in v["estimate"]}, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze"])
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--cells", default="0,1,2,3,4")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.a, [int(x) for x in a.cells.split(",")])
    else:
        analyze(a.a, a.b)
