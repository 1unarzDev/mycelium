"""Difficulty / regime sweep (12-06 night, redirect: find regimes where policies separate before the method sprint).
Blank missions (World(blank=True): true subject undetectable, full horizon) -> POS(t) of the flown passes against the
true prior and etd_rb = expected detection time censored at t_max (low variance; stationary-subject Rao-Blackwellisation
under the calibrated pass model). Policies at hand-set defaults. Paired seeds across all cells (600000 + k is W16's dev
block; this sweep uses 750000 + k). Base at the IPP (even seeds) or 1.5 km away (odd seeds), 6 dev forests.
  python results/scripts/sweep_regime.py --seeds 96 --procs 380 [--teams N2R0,...] [--hours 3,6] [--pols rule,...] [--tag sweep]
Teams: legacy N<s>R<r> or the fleet grammar of optsearch/eval/fleet.py ("4C", "3A+1F", "2A+2C", "6A:t320"; teams are
comma-separated, so camera lists inside a group use '.'). --base-dx sets the remote base offset (m east of the IPP).
Fleet columns (evaluation only, optsearch/eval/coverage_metrics.py): dup_share / dup_self / dup_other, missed_mass /
reach_mass / missed_share, pos_share_<class>, dup_<t>m and missed_<t>m every 30 min, n_drones, fleet_usd.
writes results/diag/<tag>.csv"""
import argparse, csv, math, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from _pool import pmap, _site                                       # noqa: E402

SITES = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia"]


def make(pol):
    from optsearch.plan import greedy as G, baselines as B, comms_baselines as CB, rollout as RO
    return {"rule": lambda: G.GreedyRate(responder=True), "mow_under": lambda: B.Lawnmower("under"),
            "mow_above": lambda: B.Lawnmower("above"), "connected": lambda: CB.Connected(),
            "rendezvous": lambda: CB.Rendezvous(), "rollout": lambda: RO.RolloutPlanner()}[pol]()


def mission(a):
    pol, tm, hours, seed = a[:4]
    base_dx = a[4] if len(a) > 4 else 1500.0
    from optsearch.sim import engine as E
    from optsearch.world import detect as D, behavior as BH
    from optsearch.eval import coverage_metrics as CM, fleet as FL
    D.set_threshold(0.25); D.FA_SCALE = 1.0
    team = FL.make_team(tm)                      # legacy N<s>R<r>: same specs as before
    sid = SITES[seed % len(SITES)]
    kw = {"ipp_offset": (float(base_dx), 0.0)} if (seed // len(SITES)) % 2 else {}   # not seed % 2: that ties remote to site
    w = E.World(_site(sid), team, seed=seed, t_max=int(hours * 3600), blank=True, **kw)
    r = w.run(make(pol))
    curve = {int(t): round(p, 4) for t, p in w.pos_curve if int(t) % 1800 == 0}
    cm = CM.from_world(w)
    co = cm["course"]
    cov = dict(dup_share=round(cm["dup_share"], 5), dup_self=round(cm["dup_self"], 5), dup_other=round(cm["dup_other"], 5),
               missed_mass=round(cm["missed_mass"], 5), reach_mass=round(cm["reach_mass"], 5),
               missed_share=round(cm["missed_share"], 5), n_drones=len(team),
               fleet_usd=FL.fleet_usd(team, w.cond.logistics.packs_per_drone),
               **{f"pos_share_{k}": round(v["pos_share"], 5) for k, v in cm["per_class"].items()},
               **{f"dup_{int(t) // 60}m": round(x, 4) for t, x in zip(co["t"], co["dup_share"]) if int(t) % 1800 == 0},
               **{f"missed_{int(t) // 60}m": round(x, 4) for t, x in zip(co["t"], co["missed_mass"]) if int(t) % 1800 == 0})
    return dict(pol=pol, team=tm, hours=hours, seed=seed, site=sid, remote=(seed // len(SITES)) % 2, base_dx=base_dx,
                pos_T=round(float(r["pos_T"]), 4), **cov,
                etd_rb=round(float(r["etd_rb"])), lost=int(r["lost"]), dets_false=int(r["dets_false"]),
                false_dispatch=int(r.get("false_dispatch", 0)), pack_wait_s=round(float(r.get("pack_wait_s", 0))),
                dist_under=round(float(r["dist_under"])), dist_above=round(float(r["dist_above"])),
                category=w.category, p_out=round(float(BH.p_out(BH.CATS[w.category], w.ipp)), 4),
                **{f"pos_{t // 1800 * 30}m": v for t, v in curve.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=96)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--teams", default="N2R0,N4R0,N8R0,N16R0,N3R1")
    ap.add_argument("--hours", default="3,6")
    ap.add_argument("--pols", default="rule,mow_under,mow_above,connected")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--tag", default="sweep")
    ap.add_argument("--base-dx", type=float, default=1500.0, help="remote base offset (m) for odd (seed // n_sites)")
    a = ap.parse_args()
    out = os.path.join(os.path.dirname(__file__), "..", "diag"); os.makedirs(out, exist_ok=True)
    si, sn = (int(x) for x in a.shard.split("/"))
    from optsearch.eval import fleet as FL
    bx = () if a.base_dx == 1500.0 else (a.base_dx,)       # default jobs keep their old checkpoint keys
    jobs = [(p, t, float(h), 750000 + k) + bx for k in range(a.seeds) for h in a.hours.split(",")
            for t in a.teams.split(",") for p in a.pols.split(",")]
    jobs = sorted(jobs, key=lambda j: -FL.team_size(j[1]) * j[2])                  # longest first (balanced tail)
    jobs = jobs[si::sn]
    rows = pmap(mission, jobs, procs=a.procs, ckpt=os.path.join(out, f"{a.tag}_{si}of{sn}.ckpt.jsonl"))
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k.startswith(("pos_", "dup_", "missed_")) and k != "pos_T", k))
    with open(os.path.join(out, f"{a.tag}_{si}of{sn}.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    print("done", len(rows), flush=True)
