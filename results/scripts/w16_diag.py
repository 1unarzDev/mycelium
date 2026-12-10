"""W16 (12-06): why the rule's POS saturates. Blank missions (World(blank=True)), per-searcher time shares by activity
(searching / transit to block / band switch / RTB / ground: swap + pack wait / confirm / report / idle) and a per-visit
log (block mass, POD, distance, prior visits, aborted fraction). Works for GreedyRate and RolloutPlanner.
  python results/scripts/w16_diag.py --pol rule --team 3:1 --seeds 8 --procs 6 --out <csv/jsonl>"""
import argparse, json, math, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from _pool import pmap, _site                                       # noqa: E402

SITES = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia"]
ACTS = ["search", "to_block", "band_switch", "rtb", "ground", "confirm", "report", "relay", "idle", "dead"]


def make_pol(pol, kw=None):
    """precedence: tuned rule knobs (kw['_prm']) < rollout variant < explicit kw."""
    from optsearch.plan import greedy as G, rollout as RO
    kw = dict(kw or {})
    prm = kw.pop("_prm", {})
    if not pol.startswith("ro") or pol == "ro_relay":
        kw = {**prm, **kw}
    if pol == "rule":
        return G.GreedyRate(responder=True, **kw)
    if pol == "rule_x":
        return RO.RuleAbove(**kw)
    if pol.startswith("ro") and pol != "ro_relay":
        return RO.RolloutPlanner(**{**prm, **RO.VARIANTS.get(pol, {}), **kw})
    if pol == "ro_relay":
        return RO.RolloutRelay(**kw)
    raise ValueError(pol)


def classify(w, d):
    if not d.alive:
        return "dead"
    if w.t < d.swap_until or (d.band == "ground" and d.plan is None):
        return "ground"
    if d.transit_s > 0:
        return "band_switch"
    tag = d.plan.tag if d.plan is not None else ""
    if tag in ("rtb", "failsafe"):
        return "rtb"
    if tag.startswith("xfer"):
        return "to_block"
    if tag.startswith("blk"):
        return "to_block" if d.wp_i == 0 else ("search" if d.wp_i < len(d.plan.wps) else "idle")
    if tag.startswith("confirm"):
        return "confirm"
    if tag == "report":
        return "report"
    if tag.startswith("relay"):
        return "relay"
    return "idle"


def _chip_features(w, P, t, pkt, sc, rv):
    """features of a chip at submission to the review queue (evaluation only)."""
    from optsearch.world import site as S
    r, c = S.Site.xy_cell(*pkt["est"])
    r, c = min(max(r, 1), S.N - 2), min(max(c, 1), S.N - 2)
    pr_, pc_ = S.Site.xy_cell(*(pkt.get("pos") or pkt["est"]))
    pr_, pc_ = min(max(pr_, 0), S.N - 1), min(max(pc_, 0), S.N - 1)
    post = P.R._post(w.N) if getattr(P, "R", None) is not None else w.prior
    near = [k for k, q in w.know[w.N].dets.items() if k != pkt["id"] and abs(q["t"] - t) <= 600
            and math.hypot(q["est"][0] - pkt["est"][0], q["est"][1] - pkt["est"][1]) <= 30.0]
    return dict(t=float(t), true=int(pkt["true"]), conf=float(pkt["conf"]), cam=pkt.get("cam"), band=pkt.get("band"),
                sd=float(pkt["sd"]), cover=float(w.site.cells["cover"][pr_, pc_]), score=float(sc),
                m_post=float(post[r - 1:r + 2, c - 1:c + 2].sum()), m_prior=float(w.prior[r - 1:r + 2, c - 1:c + 2].sum()),
                rank=sum(1 for q in rv.queue[:-1] if q[2] > sc), qlen=len(rv.queue) - 1, n_near=len(near),
                src=int(pkt["src"]), est=[float(pkt["est"][0]), float(pkt["est"][1])],
                v2=float(P.R.p_true_v2(w.N, pkt)) if getattr(P, "R", None) is not None and hasattr(P.R, "p_true_v2")
                else float("nan"))


def mission(a):
    pol, team, sid, seed, tmax, blank, kw = a
    from optsearch.sim import engine as E
    from optsearch.plan import greedy as G
    from optsearch.world import detect as D
    kw = dict(kw)
    dump = bool(kw.pop("_chips", False))
    screen = bool(kw.pop("_screen", False))          # stratum screening: stop at the first true detection
    from optsearch.plan import respond as RS
    RS.P_TRUE_MODEL = kw.pop("ptrue", "v1")          # review priority / P(true) model, same for every policy
    mem = kw.pop("mem", None)                        # reviewer memory radius (m), same for every policy; None = off
    RS.REV_MEMORY_M = None if mem is None else float(mem)
    sp = kw.pop("sp", None)                          # world persistent-clutter share s_p (World clutter_share); None = default
    RS.LEAD_VALUE = bool(kw.pop("lv", False))        # value rule for leads (respond.LEAD_VALUE), same for every policy
    from optsearch.belief import grid as GB
    rc = kw.pop("recheck", None)                     # W15 re-check of rejected leads (belief.grid.RECHECK_REJECTED)
    if rc is not None:
        GB.RECHECK_REJECTED = bool(rc)
    if "thr" in kw.get("_prm", {}):                 # detector threshold: a tuned knob of the rule, same for all policies
        kw["_prm"] = dict(kw["_prm"]); kw.setdefault("thr", kw["_prm"].pop("thr"))
    D.set_threshold(kw.pop("thr", 0.25)); D.FA_SCALE = float(kw.pop("fa", 1.0))      # fa 0: diagnostic oracle only
    ns, nr = map(int, team.split(":"))
    specs = [E.DroneSpec() for _ in range(ns)] + [E.DroneSpec(role="relay") for _ in range(nr)]
    w = E.World(_site(sid), specs, seed=seed, t_max=tmax, blank=blank,
                **({"ipp_offset": (1500.0, 0.0)} if seed % 2 else {}), **({} if sp is None else {"clutter_share": float(sp)}))
    P = make_pol(pol, kw)
    visits, dec_t = [], []
    real_search = P._search

    def search_spy(w_, i):
        d = w_.drones[i]
        b, _ = P.belief.posterior(w_.know[i], w_.t)
        mass = G.block_sum(b)
        t0 = time.perf_counter()
        real_search(w_, i)
        dec_t.append(time.perf_counter() - t0)
        tag = d.plan.tag if d.plan is not None else ""
        tag = tag[4:] if tag.startswith("xferblk") else tag           # GreedyRate above_transit transfer leg
        if tag.startswith("blk"):
            r, c = map(int, tag[3:-1].split(","))
            band = {"u": "under", "a": "above"}[tag[-1]]
            bx, by = P.BX[r, c], P.BY[r, c]
            x, y = d.believed
            visits.append(dict(t=w_.t, i=i, band=band, rc=(r, c), m=float(mass[r, c]), mmax=float(mass.max()),
                               pod=float(P.pod[band][r, c]), dist=math.hypot(bx - x, by - y), dbase=math.hypot(bx, by),
                               e=d.energy / w_.pack_j, plan=d.plan, done=0.0))
    P._search = search_spy
    acc = {k: 0 for k in ACTS}
    t_start = time.perf_counter()
    P.reset(w)
    # chip funnel (detections -> delivered to base -> reviewed -> confirmed): submit time per packet, review outcomes
    sub_t, revs = {}, []
    rv = w.review
    real_submit, real_rstep = rv.submit, rv.step

    true_rank = []

    chips = []

    det_t0 = {}

    def submit_spy(t, pkt):
        sub_t[pkt["id"]] = (t, pkt["true"])
        det_t0[pkt["id"]] = float(pkt["t"])
        real_submit(t, pkt)
        sc = rv.queue[-1][2]
        if pkt["true"]:                          # where a true chip lands in the priority queue (score, rank, length)
            true_rank.append((float(t), float(sc), sum(1 for q in rv.queue[:-1] if q[2] > sc), len(rv.queue) - 1))
        if dump and (pkt["true"] or pkt["id"] % 10 == 0):      # chip features (evaluation only: 'true' is truth)
            chips.append(_chip_features(w, P, t, pkt, sc, rv))

    def rstep_spy(t, rng):
        out = real_rstep(t, rng)
        revs.extend((td, pk["id"], pk["true"], ok) for td, pk, ok in out)
        return out
    rv.submit, rv.step = submit_spy, rstep_spy
    prev = {}
    open_v = {}
    while not w.done:
        if w.t % 10 == 0:
            t0 = time.perf_counter()
            P.decide(w)
        for i, d in enumerate(w.drones):
            if w.team[i].role != "searcher" and getattr(P, "role", {}).get(i) != "searcher":
                continue
            if getattr(P, "role", {}).get(i, "searcher") != "searcher":
                acc["relay"] += 1
            else:
                acc[classify(w, d)] += 1
            if visits and visits[-1]["i"] == i and visits[-1]["plan"] is d.plan:
                open_v[i] = visits[-1]
            v = open_v.get(i)
            if v is not None:
                if v["plan"] is d.plan:
                    v["done"] = d.wp_i / max(len(d.plan.wps), 1)
                else:
                    open_v.pop(i)
        w.step()
        if screen and w.stats.get("dets_true", 0) > 0:
            break
    wall = time.perf_counter() - t_start
    r = w.result()
    # per-visit summary
    vs = [v for v in visits]
    n = len(vs)
    nprior = {}
    rev = 0
    for v in vs:
        k = (v["rc"], v["band"])
        if nprior.get(v["rc"], 0) > 0:
            rev += 1
        nprior[v["rc"]] = nprior.get(v["rc"], 0) + 1
    gain = [v["m"] * v["pod"] * v["done"] for v in vs]
    st = w.stats
    wt = [td - sub_t[k][0] for td, k, tr, ok in revs if tr]
    wf = [td - sub_t[k][0] for td, k, tr, ok in revs if not tr]
    rv_done = {k: (td, ok) for td, k, tr, ok in revs if tr}
    # evaluation only: reviewed false chips from persistent clutter objects, and repeats of an object already reviewed
    cobj = getattr(w, "clutter_obj", {}) or {}
    seen_o, rev_clut_f, rev_rep_f = set(), 0, 0
    for td, k, tr, ok in sorted(revs):
        o = None if tr else cobj.get(k)
        if o is None:
            continue
        rev_clut_f += 1
        rev_rep_f += o in seen_o
        seen_o.add(o)
    true_life = [(det_t0[k], float(v[0]), *(rv_done[k] if k in rv_done else (None, None)))   # (t_det, t_sub, t_rev, ok)
                 for k, v in sub_t.items() if v[1]]
    true_dets = [e for e in w.events if e[1] == "det" and e[3]]                  # all true detections (held or sent)
    funnel = dict(true_lags=[(float(v[0]), (float(rv_done[k][0]) if k in rv_done else None), (bool(rv_done[k][1]) if k in rv_done else None))
                             for k, v in sub_t.items() if v[1]],         # per true chip: (delivered, reviewed or None, confirmed)
                  rev_clut_f=rev_clut_f, rev_rep_f=rev_rep_f, det_t=int(st.get("dets_true", 0)), det_f=int(st.get("dets_false", 0)),
                  true_life=true_life, t_det1=min([float(e[0]) for e in true_dets] or [float("nan")]),
                  t_found=float(w.t_found) if w.t_found is not None else float("nan"),
                  sub_t=sum(1 for v in sub_t.values() if v[1]), sub_f=sum(1 for v in sub_t.values() if not v[1]),
                  rev_t=len(wt), rev_f=len(wf), conf_t=sum(1 for _, _, tr, ok in revs if tr and ok),
                  conf_f=sum(1 for _, _, tr, ok in revs if not tr and ok),
                  wait_t=float(np.mean(wt)) if wt else float("nan"), wait_f=float(np.mean(wf)) if wf else float("nan"),
                  q_end_t=sum(1 for q in rv.queue if q[1]["true"]), q_end_f=sum(1 for q in rv.queue if not q[1]["true"]),
                  busy=len(revs) * rv.t_review_s / max(float(w.t), 1.0),
                  t_sub_t1=min([v[0] for v in sub_t.values() if v[1]] or [float("nan")]), true_rank=true_rank,
                  q_scores=[float(np.quantile([q[2] for q in rv.queue], x)) for x in (0.5, 0.9, 0.99)]
                  if rv.queue else [])
    pos_h = [max([q for t, q in w.pos_curve if t <= h * 3600] or [0.0]) for h in (1, 2, 3)]
    out = dict(pol=pol, team=team, site=sid, seed=seed, remote=seed % 2, ptrue=RS.P_TRUE_MODEL, mem=RS.REV_MEMORY_M, recheck=bool(getattr(GB, "RECHECK_REJECTED", False)),
               sp=getattr(w, "clutter_share", 0.0), clut=dict(getattr(w, "clutter_stats", {})), etd_rb=r["etd_rb"], pos_T=r["pos_T"],
               pos_1h=pos_h[0], pos_2h=pos_h[1], found=int(r["found"]), T=float(r["T"]),
               pack_wait_s=r.get("pack_wait_s", 0.0), lost=int(r["lost"]), wall=wall, fd=int(r["false_dispatch"]),
               aborts=int(r.get("aborts", 0)), obj=float(r["etd_rb"] + 600.0 * r["lost"] + 300.0 * r["false_dispatch"]),
               obj_rb=float(r.get("obj_rb", float("nan"))), cost=float(r["cost"]),
               **{k: float(r[k]) for k in ("obj_act_rb", "etd_act_rb", "pos_act_T") if k in r},
               dec_n=len(dec_t), dec_mean=float(np.mean(dec_t)) if dec_t else 0.0, dec_max=float(np.max(dec_t)) if dec_t else 0.0,
               n_visits=n, revisit_frac=rev / max(n, 1), under_frac=float(np.mean([v["band"] == "under" for v in vs])) if n else 0.0,
               abort_frac=float(np.mean([v["done"] < 0.95 for v in vs])) if n else 0.0,
               done_mean=float(np.mean([v["done"] for v in vs])) if n else 0.0,
               dist_mean=float(np.mean([v["dist"] for v in vs])) if n else 0.0,
               dbase_mean=float(np.mean([v["dbase"] for v in vs])) if n else 0.0,
               m_over_mmax=float(np.median([v["m"] / max(v["mmax"], 1e-12) for v in vs])) if n else 0.0,
               pod_mean=float(np.mean([v["pod"] for v in vs])) if n else 0.0,
               gain_sum=float(np.sum(gain)), dist_under=r.get("dist_under", 0.0), dist_above=r.get("dist_above", 0.0),
               **funnel, **({"chips": chips} if dump else {}), **{"s_" + k: v for k, v in acc.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pol", default="rule")
    ap.add_argument("--team", default="3:1")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=600000)
    ap.add_argument("--tmax", type=int, default=10800)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--kw", default="{}")
    ap.add_argument("--prm", default=None, help="tuned rule knobs (results/tune/<tag>/rule_best.json: best_mean_prm, or "
                    "final_mean with --prm-key final_mean) applied to every policy: the rule as reference, rollout's base")
    ap.add_argument("--prm-key", default="best_mean_prm")
    ap.add_argument("--chips", action="store_true", help="dump per-chip features (all true, 10%% of false chips)")
    ap.add_argument("--screen", action="store_true", help="stratum screen: end each mission at its first true detection "
                    "(result keys det_t > 0 = stratum C); other result keys are then truncated")
    ap.add_argument("--seed-list", default=None, help="file of seeds (one per line); site index k = seed - seed0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    # site (k // 2) % 6 with base placement by seed parity: every forest gets both placements (k % 6 would tie the
    # placement to the forest)
    kw = json.loads(a.kw)
    if a.chips:
        kw["_chips"] = True
    if a.screen:
        kw["_screen"] = True
    if a.prm:                                    # tuned knobs: lowest precedence (see make_pol)
        kw["_prm"] = json.load(open(a.prm))[a.prm_key]
    ks = ([int(x) - a.seed0 for x in open(a.seed_list).read().split()] if a.seed_list else range(a.seeds))
    jobs = [(p, tm, SITES[(k // 2) % 6], a.seed0 + k, a.tmax, not a.real, kw)
            for k in ks for p in a.pol.split(",") for tm in a.team.split(",")]
    rows = pmap(mission, jobs, procs=a.procs, ckpt=a.out + ".ckpt.jsonl")
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
