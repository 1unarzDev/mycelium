"""Diagnostic (12-06 night): where does the objective's headroom sit in the settled world?
Brackets: comms oracle (comm = perfect / none vs the real radio world) and detector-specificity oracle (FA_SCALE 0),
at two team sizes, with the hand-set rule. Oracles are diagnostics, never world assumptions.
  python results/scripts/diag_value.py --seeds 160 --procs 360 [--cells N3:real:1,N3:perfect:1,...]
writes results/diag/<tag>.csv"""
import argparse, csv, math, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from _pool import pmap, _site                                       # noqa: E402

SITES = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia"]
TEAMS = {"N3": (3, 1), "N12": (12, 2)}
CELLS = ["N3:real:1", "N3:perfect:1", "N3:none:1", "N3:real:0",
         "N12:real:1", "N12:perfect:1", "N12:none:1", "N12:real:0"]


def _team(tm):
    if tm in TEAMS:
        return TEAMS[tm]
    ns, nr = tm[1:].split("R")                      # "N3R0" = 3 searchers, 0 relays
    return int(ns), int(nr)


def mission(a):
    """cell = team:comm:fa[:opt+opt...]; opts: far (base 3 km from the IPP on every seed), slots=K, packs=K, lora"""
    cell, seed, tmax = a
    tm, comm, fa = cell.split(":")[:3]
    opts = dict((o.split("=") + [""])[:2] for o in (cell.split(":")[3].split("+") if cell.count(":") >= 3 else []))
    from optsearch.sim import engine as E
    from optsearch.world import detect as D
    from optsearch.plan import greedy as G
    D.set_threshold(0.25); D.FA_SCALE = float(fa)
    sid = SITES[seed % len(SITES)]
    from optsearch.world import climate as CL
    from optsearch.belief.grid import Belief
    ns, nr = _team(tm)
    dk = {"radio": "lora"} if "lora" in opts else {}
    team = [E.DroneSpec(**dk) for _ in range(ns)] + [E.DroneSpec(role="relay", **dk) for _ in range(nr)]
    kw = {"ipp_offset": (3000.0, 0.0)} if "far" in opts else ({"ipp_offset": (1500.0, 0.0)} if (seed // len(SITES)) % 2 else {})
    w0 = None
    if "slots" in opts or "packs" in opts:
        import dataclasses
        w0 = E.World(_site(sid), team, seed=seed, t_max=tmax, comm=comm, **kw)
        lg = w0.cond.logistics
        lg = dataclasses.replace(lg, **({"charge_slots": int(opts["slots"])} if "slots" in opts else {}),
                                 **({"packs_per_drone": int(opts["packs"])} if "packs" in opts else {}))
        w0.cond.logistics = lg
        kw["cond"] = w0.cond
    w = E.World(_site(sid), team, seed=seed, t_max=tmax, comm=comm, **kw)
    r0 = math.hypot(w.subject.x - w.ipp[0], w.subject.y - w.ipp[1])
    r = w.run(G.GreedyRate(responder=True))
    tdet = min([e[0] for e in w.events if e[1] == "det" and e[3]], default=None)
    tdel = min([e[0] for e in w.events if e[1] == "deliver" and e[3]], default=None)
    ss = r.get("subj_state") or {}
    from optsearch.world import behavior as BH
    p_out = BH.p_out(BH.CATS[w.category], w.ipp) if w.category else 0.0     # report P(found) x (1 - p_out)
    pos = Belief(w.prior).posterior(w.know[w.N], w.t)[1]["p_found_mass"]     # base's believed POD (stationary)
    return dict(cell=cell, seed=seed, site=sid, remote=(seed // len(SITES)) % 2, found=int(r["found"]), T=float(r["T"]),
                lost=int(r["lost"]), dets_true=int(r["dets_true"]), dets_false=int(r["dets_false"]),
                false_dispatch=int(r.get("false_dispatch", 0)), pack_wait_s=float(r.get("pack_wait_s", 0)),
                t_det=tdet, t_del=tdel, dist_under=float(r["dist_under"]), dist_above=float(r["dist_above"]),
                subj_r0=round(r0), p_out=round(float(p_out), 4), pos_base=round(float(pos), 4), pos_T=round(float(r.get("pos_T", 0)), 4),
                etd_rb=round(float(r.get("etd_rb", tmax))), category=r.get("category"), delay_h=r.get("delay_h"),
                moving=ss.get("moving"), immobile=ss.get("immobile"), dead=ss.get("dead"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=160)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--tmax", type=int, default=3 * 3600)
    ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--tag", default="value")
    a = ap.parse_args()
    out = os.path.join(os.path.dirname(__file__), "..", "diag"); os.makedirs(out, exist_ok=True)
    cells = a.cells.split(",")
    jobs = [(c, 700000 + k, a.tmax) for k in range(a.seeds) for c in cells]      # same seeds as every other diag cell      # interleave cells (balanced tail)
    rows = pmap(mission, jobs, procs=a.procs, ckpt=os.path.join(out, f"{a.tag}.ckpt.jsonl"))
    with open(os.path.join(out, f"{a.tag}.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    import numpy as np
    for c in cells:
        rr = [r for r in rows if r["cell"] == c]
        fd = np.array([r["found"] for r in rr]); dt = np.array([r["dets_true"] > 0 for r in rr])
        print(f"{c:16s} n {len(rr)} found {fd.mean():.3f}±{1.96*fd.std()/math.sqrt(len(rr)):.3f} any-true-det {dt.mean():.3f} "
              f"lost {np.mean([r['lost'] for r in rr]):.2f} FA {np.mean([r['dets_false'] for r in rr]):.0f} "
              f"false_disp {np.mean([r['false_dispatch'] for r in rr]):.1f} packwait_h {np.mean([r['pack_wait_s'] for r in rr])/3600:.1f}",
              flush=True)
