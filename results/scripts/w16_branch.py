"""W16 (12-06): branch calibration of rollout's block objective (W22 bug report: in-model J gain ~33 s per decision,
closed-loop gain <= 0). At sampled decisions where ro_xcraq deviates from the rule's block, the world and planner are
forked: branch A executes the rule's block (candidate 0), branch B the rollout's pick; both continue with the same
planner restricted to the base block (dev_margin = inf: rule blocks + role rollout), i.e. exactly J's semantics
(this action now, base policy after). Realized d = obj_rb(B) - obj_rb(A) (blank missions: Rao-Blackwellised, low noise)
is compared with predicted dJ = J(B) - J(A), with the candidates' block features for the split by type.

usage: python w16_branch.py --seeds 24 --seed0 620000 --per 4 --procs 100 --out results/diag/w16_branch.jsonl
reduced diagnostic (stress-suite report, not a gate): --seeds 12 --per 2  -> <out>_summary.json
"""
import argparse, copy, json, math, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from _pool import pmap, _site                                       # noqa: E402

SITES = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia"]


class _Fork(Exception):
    pass


def _dcopy(obj):
    """deepcopy that shares modules (planner / world objects hold module references, which cannot be copied)."""
    memo = {id(m): m for m in list(sys.modules.values()) if m is not None}
    return copy.deepcopy(obj, memo)


def _feat(P, w, i, cand, mass0):
    from optsearch.plan import greedy as G
    band, (r, c) = cand
    if band == "rtb":
        return dict(band="rtb")
    d = w.drones[i]
    bx, by = d.believed
    pr = P._prof(w, i)
    dist = float(math.hypot(P.BX[r, c] - bx, P.BY[r, c] - by))
    return dict(band=band, r=int(r), c=int(c), dist=dist, m=float(mass0[r, c]), pod=float(pr.v.pod[band][r, c]),
                t_s=float(pr.v.t_search[band][r, c]), haz=float(pr.haz[r, c]) if band == "under" else 0.0,
                qab=float(pr.qab[r, c]) if band == "under" else 0.0, switch=int(band != d.band))


def branch_job(a):
    seed, sid, tmax, k_t, kw = a
    from optsearch.sim import engine as E
    from optsearch.plan import greedy as G, rollout as RO
    rng = np.random.default_rng([seed, k_t])
    t_target = float(rng.uniform(0.0, 0.8 * tmax))
    specs = [E.DroneSpec() for _ in range(3)] + [E.DroneSpec(role="relay")]
    w = E.World(_site(sid), specs, seed=seed, t_max=tmax, blank=True, **({"ipp_offset": (1500.0, 0.0)} if seed % 2 else {}))
    P = RO.RolloutPlanner(**{**RO.VARIANTS["ro_xcraq"], **kw})
    real = P._search
    snap = {}

    def spy(w_, i):
        if w_.t >= t_target and not snap and not P._pending(w_, i):
            d = w_.drones[i]
            b, _ = P.belief.posterior(w_.know[i], w_.t)
            mass0 = P._base_mass(w_, i, G.block_sum(b))
            searchers = [j for j in range(w_.N) if P.role.get(j, w_.team[j].role) == "searcher"
                         and (j == i or not P.gone(w_, i, j))]
            agents, me = P._agents(w_, i, searchers)
            agents += P._relay_agents(w_, i)
            cands = P._candidates(w_, d, mass0, agents[me])
            Js = [P._simulate(w_, agents, {me: cd}, mass0) for cd in cands]
            k = int(np.argmin(Js))
            if k != 0:                                    # a deviation from the rule's block: fork here
                snap.update(wP=_dcopy((w_, P)), cands=cands, Js=Js, k=k, i=i, t=w_.t,
                            fA=_feat(P, w_, i, cands[0], mass0), fB=_feat(P, w_, i, cands[k], mass0),
                            pos_now=float(w_.pos_curve[-1][1]) if w_.pos_curve else 0.0)
                raise _Fork()
        return real(w_, i)
    P._search = spy
    P.reset(w)
    try:
        while not w.done:
            if w.t % 10 == 0:
                P.decide(w)
            w.step()
    except _Fork:
        pass
    if not snap:
        return dict(seed=seed, site=sid, k_t=k_t, t_target=t_target, no_dev=True)
    i_f = snap["i"]
    res = {}
    for lab, kc in (("A", 0), ("B", snap["k"])):
        wb, Pb = _dcopy(snap["wP"])                       # world + planner together (shared refs)
        Pb._search = RO.RolloutPlanner._search.__get__(Pb)
        band, (r, c) = snap["cands"][kc]
        if band == "rtb":
            Pb.mode[i_f] = "rtb"
            wb.set_plan(i_f, E.Plan([(0.0, 0.0)], band="above", speed=8.0, sense=False, on_arrival="land", tag="rtb"))
        else:
            Pb._issue(wb, i_f, band, int(r), int(c))
        Pb.dev_margin = 1e18                              # continuation: base blocks (+ role rollout), J's semantics
        first = True
        while not wb.done:
            if wb.t % 10 == 0 and not first:
                Pb.decide(wb)
            first = False
            wb.step()
        rr = wb.result()
        res[lab] = dict(obj_rb=float(rr["obj_rb"]), pos_T=float(rr["pos_T"]), lost=int(rr["lost"]),
                        aborts=int(rr.get("aborts", 0)))
    return dict(seed=seed, site=sid, k_t=k_t, t=snap["t"], i=i_f, dJ=float(snap["Js"][snap["k"]] - snap["Js"][0]),
                J0=float(snap["Js"][0]), d_obj=res["B"]["obj_rb"] - res["A"]["obj_rb"],
                d_pos=res["B"]["pos_T"] - res["A"]["pos_T"], A=res["A"], B=res["B"], fA=snap["fA"], fB=snap["fB"],
                pos_now=snap["pos_now"], n_cand=len(snap["cands"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=24)
    ap.add_argument("--seed0", type=int, default=620000)
    ap.add_argument("--tmax", type=int, default=10800)
    ap.add_argument("--per", type=int, default=4, help="fork targets per seed (random times in [0, 0.8 tmax])")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--kw", default="{}")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    kw = json.loads(a.kw)
    jobs = [(a.seed0 + k, SITES[(k // 2) % 6], a.tmax, kt, kw) for k in range(a.seeds) for kt in range(a.per)]
    rows = pmap(branch_job, jobs, procs=a.procs, ckpt=a.out + ".ckpt.jsonl")
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    sm = summarise(rows)
    with open(a.out.replace(".jsonl", "") + "_summary.json", "w") as f:
        json.dump(sm, f, indent=1)
    print(json.dumps(sm, indent=1))


def summarise(rows):
    """reported diagnostic (not a gate): predicted dJ vs realized d_obj_rb per fork, by band transition, with the power
    of the fork test stated (the realized noise per fork is ~20x the predicted effect: sign agreement ~0.5 and slope ~0
    are expected even for a correct model; the mission-level comparison is the decisive one)."""
    R = [r for r in rows if not r.get("no_dev")]

    def st(S):
        if len(S) < 2:
            return dict(n=len(S))
        dJ = np.array([r["dJ"] for r in S]); d = np.array([r["d_obj"] for r in S])
        se = float(d.std(ddof=1) / math.sqrt(len(d)))
        return dict(n=len(S), pred_dJ=float(dJ.mean()), real_d_obj=float(d.mean()), real_se=se,
                    z_vs_pred=float((d.mean() - dJ.mean()) / se) if se > 0 else None,
                    slope=float(np.polyfit(dJ, d, 1)[0]) if dJ.std() > 0 else None, sign_agree=float(np.mean(d < 0)),
                    n_needed_2se=int(math.ceil((2 * d.std(ddof=1) / max(abs(dJ.mean()), 1e-9)) ** 2)))
    out = dict(all=st(R), forks_tried=len(rows), no_dev=len(rows) - len(R))
    tr = lambda r: f"{r['fA'].get('band')}->{r['fB'].get('band')}"
    out["by_transition"] = {k: st([r for r in R if tr(r) == k]) for k in sorted(set(map(tr, R)))}
    return out


if __name__ == "__main__":
    main()
