"""Glimpse-start battery (data brief O5; W29 12-07): the owner's opening scene measured directly.

Each episode starts at a weak-glimpse event placed by a FIXED rule and runs to resolution under every responder arm
from the identical state (paired, common random numbers):
  1. world = eval_final.make_world(regime cfg, seed) (site = sites[seed % n], remote base = (seed // n) % 2), blank;
     team planner = the rule at the finals knobs (results/tune/frozen_v11sel) + PIPE_FINAL (thr 0.25), the same for every arm.
  2. warm-up: the team flies the blank mission to t0 = 10 floor(U(T_LO, T_HI) / 10) (episode RNG [seed, 29]), then on
     to the first decision step (t % 10 == 0) at which some searcher is eligible (alive, role searcher, under the
     canopy, not transiting, flying a sensing search-block plan 'blk*', no own mode); one eligible searcher is drawn
     uniformly. No eligible searcher by t0 + T_WAIT: the episode is void (a row with void=1, no arm rows).
  3. glimpse (stratum drawn with P_TRUE_SHARE, a sampling share, not the world's base rate; camera drawn uniformly among
     the holder's cams usable now, no RGB at night). PLACEMENT RULE (lead 12-07, fixed before fresh): the subject's
     position is drawn uniformly over the camera's under-canopy footprint (the engine's forward sector, radius
     R_DET_UNDER, full horizontal FOV, lateral edges included; nothing behind the camera is in view at the frame of
     the glimpse) and accepted with probability equal to the engine's per-frame detection probability p there; the
     chip's confidence is drawn from the engine's score model (Beta(2 + 6p, 3)) and the pair is kept only if the chip
     is weak (conf < the rule's conf_report), else both are redrawn.
     true:  the subject is moved there, made stationary (exhausted, lying; responsiveness as drawn) and the blank flag
            is lifted; the chip is the engine's packet (position noise N(0, 3 m), sd = max(drift sd, 2 m)).
     false: no subject anywhere (the world stays blank). With probability clutter_share (s_p, the world's persistent
            share of confirmed FAs) and a clutter object in the footprint, the chip comes from the most person-like
            object there (lowest firing rank for that modality; it re-fires on repeat looks, engine clutter model), else
            from a transient FA point drawn uniformly over the footprint; conf ~ Beta(2, 4) (engine) kept below
            conf_report.
     N_TRY candidates at most (then the best-p candidate with the weakest of its confidence draws; flagged tries=-1).
  4. branch: copy.deepcopy(world, policy) per arm (heavy read-only site data shared via the memo; the planner's two
     closures re-bound), the last arm runs on the originals. Horizon t0 + H.
Arms = the response to the glimpse chip only (every other chip, before and after, goes to the value rule, identically
in all arms; teammates and base are unchanged). The holder's other undecided chips of that decision step are marked
decided at the injection so the glimpse is the chip the responder rules on (GreedyRate._respond rules on one chip per
step).
  planner     respond.Responder.choose (the value rule, PIPE_FINAL), as in every finals mission
  continue    'continue' (ignore: deliver at the first predicted link on the plan)
  confirm     'confirm+continue' (slow 12 m orbit, then the plan)
  transmit    'transmit' (climb out to the cheapest predicted transmit point, report leg)
  confirm_tx  'confirm+transmit'
  base_rule   the rule's report rule without the responder (GreedyRate use_resp off): if conf >= conf_report and the
              holder has had no own base contact for 4 s, climb out where it is and report, else continue
Metrics per (episode, arm): found (base review confirmed a true chip by t0 + H) and t_rep = t_found - t0, glimpse chip
delivered / reviewed times, false dispatches, drones lost, holder seconds off search (confirm / report plans), team
POS gained over the window (evaluation record, blank POS). Costs on the primary metric's scale (engine constants):
  true:  cost = min(t_rep, H) + V_MISS (1 - found) + c_loss lost + c_fd FD
  false: cost = c_loss lost + c_fd FD - V_MISS dPOS_window    (only paired differences between arms are meaningful)
  mixed: P_TRUE_WEAK cost_true + (1 - P_TRUE_WEAK) cost_false with P_TRUE_WEAK the world's measured share of true chips
         among weak glimpses (see --p-true / analyse), reported at 0.5x and 2x.
Seeds: --block glimpse_dev (680000-699999, dev forests) or glimpse_fresh (1020000-1029999, held-out forests); the
eval_final guards run in main and in every job.
  python results/scripts/glimpse_battery.py --tag gb_canary --seed0 680000 --seeds 8 --procs 2
  python results/scripts/glimpse_battery.py --tag gb_canary --analyse
  fresh (held-out sets A + B): --block glimpse_fresh --pipe final --radio halow|lora --seed0 1020000 --seeds N --shard i/n
"""
import argparse, copy, csv, json, math, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_final as EF                                                   # noqa: E402
from _pool import pmap                                                    # noqa: E402

ARMS = ("planner", "continue", "confirm", "transmit", "confirm_tx", "base_rule")
FIXED = {"continue": "continue", "confirm": "confirm+continue", "transmit": "transmit", "confirm_tx": "confirm+transmit"}
H = 1800              # episode horizon after the glimpse (s)
T_LO, T_HI = 600, 2700  # glimpse time window (s into the mission; as eval/stress.glimpse_point)
T_WAIT = 1200         # max wait after t0 for an eligible searcher
N_TRY = 400
P_TRUE_SHARE = 2.0 / 3.0  # sampling share of true-glimpse episodes (NOT the base rate; mixed cost uses P_TRUE_WEAK)
REGIME = dict(name="glimpse", team="N3R1", tmax=10800, base="alt", base_dx=1500.0, radio="halow", sites=None,
              packs=None, slots=None, charge_w=None, comm="real", c_fd_s=None)
SEED_BLOCK_OF = {"glimpse_dev": "dev", "glimpse_fresh": "fresh"}


def cfg_for(block, radio="halow"):
    cfg = dict(REGIME, radio=radio)
    if radio != "halow":
        cfg["name"] = f"glimpse_{radio}"
    if block == "glimpse_fresh":
        cfg["sites"] = EF.heldout_ab()
    else:
        cfg["sites"] = list(EF.DEV_FOREST)
    return cfg


def knobs():
    """the rule's finals knobs (frozen_v11sel, the one-world selection), operating point PIPE_FINAL thr."""
    f = os.path.join(HERE, "..", "tune", "frozen_v11sel", "rule_best.json")
    prm = dict(json.load(open(f))["best_mean_prm"])
    prm["thr"] = float(EF.PIPE_FINAL["thr"])
    return prm


def apply_pipe(pipe):
    from optsearch.plan import respond as RS
    from optsearch.belief import grid as GB
    from optsearch.world import detect as D
    D.FA_SCALE = 1.0
    RS.P_TRUE_MODEL = pipe["score"]; RS.LEAD_VALUE = bool(pipe["lead_value"])
    RS.REV_MEMORY_M = pipe["rev_mem"]; GB.RECHECK_REJECTED = bool(pipe["recheck"])
    RS.REPORT_SCHED = bool(pipe.get("report_sched", False))   # W30 report scheduling (finals PIPE key; dev runs: off)


# ---- episode construction ------------------------------------------------------------------------------------------
def eligible(w, pol):
    out = []
    for i, d in enumerate(w.drones):
        if (d.alive and w.role_now[i] == "searcher" and d.band == "under" and d.transit_s <= 0 and d.plan is not None
                and d.plan.sense and d.plan.tag.startswith("blk") and d.wp_i < len(d.plan.wps)
                and pol.mode.get(i) is None and w.t >= d.swap_until):
            out.append(i)
    return out


def _cams_now(w, d):
    from optsearch.world import detect as D
    return [c for c in d.spec.cams if not (w.night and D.mod_of(c) == "rgb")]


def _p_look(w, d, cam, sx, sy):
    """the engine's per-look detection probability of a subject at (sx, sy) from drone d under the canopy (marginal
    over the per-pass effect; World._look_under without the pass draw)."""
    from optsearch.world import detect as D, site as S
    from optsearch.sim import engine as E
    r = math.hypot(sx - d.x, sy - d.y)
    if not 1.0 < r < E.R_DET_UNDER:
        return 0.0
    rr, cc = S.Site.xy_cell(d.x, d.y)
    v = min(float(d.plan.speed), float(w.vsafe[1.0][rr, cc]))
    vis = w.trunks.vis_under(d.x, d.y, sx, sy) * w._conceal()
    return float(D.p_frame(D.px_on_target(r, cam), vis, D.blur_px(v, r, cam), cam, w.contrast,
                           b0_off=w.cond.b0("under") + w.subject.thermal_offset(), band="under"))


def _in_grid(x, y):
    from optsearch.world import site as S
    lim = (S.C0 - 2) * S.RES
    return abs(x) < lim and abs(y) < lim


def _chip(w, d, x, y, true, p, cam, conf, rng):
    """the engine's detection packet (World._detect) with a given confidence; noise from the episode RNG."""
    sd = max(d.drift_sd, 2.0)
    est = (x - d.err[0] + rng.normal(0, 3.0), y - d.err[1] + rng.normal(0, 3.0))
    if true:
        w._chip_p[w.pkt_id] = float(p)
    pkt = dict(id=w.pkt_id, t=w.t, src=d.i, est=est, sd=sd, conf=float(conf), true=true, bytes=E_B_DET(), sent=0.0,
               cam=cam, band=d.band, pos=d.believed)
    w.pkt_id += 1
    d.held.append(pkt)
    w.know[d.i].dets[pkt["id"]] = pkt
    w.stats["dets_true" if true else "dets_false"] += 1
    w.events.append((w.t, "det", d.i, true, round(float(conf), 2)))
    return pkt


def E_B_DET():
    from optsearch.sim import engine as E
    return E.B_DET


def _weak_conf(rng, a, b, cr, n=200):
    """conf ~ Beta(a, b) conditioned on conf < cr (None if n draws all fail)."""
    for _ in range(n):
        c = float(rng.beta(a, b))
        if c < cr:
            return c
    return None


def _footprint_pt(d, hd, h, rng, r_min=1.0):
    from optsearch.sim import engine as E
    R = E.R_DET_UNDER
    r = math.sqrt(rng.uniform(r_min ** 2, R ** 2))          # uniform in area over the sector
    a = hd + rng.uniform(-h, h)
    return d.x + r * math.cos(a), d.y + r * math.sin(a), r


def inject(w, i, true, rng, cr=0.5):
    """the glimpse chip (see the module docstring, step 3). Returns (packet, info)."""
    from optsearch.world import detect as D
    from optsearch.sim import engine as E
    d = w.drones[i]
    cams = _cams_now(w, d)
    cam = cams[int(rng.integers(len(cams)))]
    hd = w._heading(d)
    h = math.radians(D.CAMS[cam]["hfov"]) / 2
    info = dict(cam=cam)
    if true:
        s = w.subject
        if s.bs is not None:
            s.bs.moving, s.bs.exhausted = False, True
        s.mobile, s.lying = False, True
        best, acc = None, None
        for k in range(N_TRY):
            x, y, r = _footprint_pt(d, hd, h, rng, r_min=1.5)
            if not _in_grid(x, y):
                continue
            s.x, s.y = x, y                      # (_conceal reads the subject's state; position-free)
            p = _p_look(w, d, cam, x, y)
            if best is None or p > best[2]:
                best = (x, y, p, r)
            if rng.random() < p:
                c = float(rng.beta(2 + 6 * p, 3))
                if c < cr:
                    acc = (x, y, p, r, c)
                    info["tries"] = k + 1
                    break
        if acc is None:
            x, y, p, r = best
            c = _weak_conf(rng, 2 + 6 * p, 3, cr)
            acc = (x, y, p, r, c if c is not None else 0.999 * cr)
            info["tries"] = -1
        x, y, p, r, c = acc
        s.x, s.y = float(x), float(y)
        w.blank = False
        d.__dict__.setdefault("trk", {})[cam] = 0          # the track just confirmed (World._track_look)
        pkt = _chip(w, d, x, y, True, p, cam, c, rng)
        info.update(src="subject", p_look=round(p, 4), r=round(r, 1),
                    bearing=round(math.degrees((math.atan2(y - d.y, x - d.x) - hd + math.pi) % (2 * math.pi) - math.pi), 1))
    else:
        c = _weak_conf(rng, 2, 4, cr)
        X, Y, U, I, C, RH = w.clutter_objects(d.x, d.y, E.R_DET_UNDER + 1.0)
        ex, ey = X - d.x, Y - d.y
        rr = np.hypot(ex, ey)
        ok = (rr > 1.0) & (rr < E.R_DET_UNDER) & \
            (np.abs((np.arctan2(ey, ex) - hd + math.pi) % (2 * math.pi) - math.pi) < h)
        use_obj = bool(ok.any()) and rng.random() < w.clutter_share
        if use_obj:
            m = np.nonzero(ok)[0]
            k = int(m[np.argmin(U[m, 0 if D.mod_of(cam) == "thermal" else 1])])
            oid = int(I[k])
            w._clut_first.setdefault(oid, w.t)
            w.clutter_obj[w.pkt_id] = oid
            w.clutter_stats["tracks"] += 1
            w._clut_pass.setdefault((d.i, cam), {})[oid] = w.t
            pkt = _chip(w, d, float(X[k]), float(Y[k]), False, 0.0, cam, c, rng)
            info.update(src="clutter", r=round(float(rr[k]), 1))
        else:
            x, y, r = _footprint_pt(d, hd, h, rng)
            pkt = _chip(w, d, x, y, False, 0.0, cam, c, rng)
            info.update(src="transient", r=round(r, 1))
    info.update(conf=round(float(pkt["conf"]), 4), pkt=int(pkt["id"]))
    return pkt, info


def warm_up(cfg, seed, prm, pipe, true=None):
    """build the world, fly to the glimpse, inject it. Returns (w, pol, info) or (None, None, info) if void."""
    from optsearch.world import detect as D
    apply_pipe(pipe)
    D.set_threshold(prm.get("thr", 0.25))
    rng = np.random.default_rng([int(seed), 29])
    is_true = bool(rng.random() < P_TRUE_SHARE) if true is None else bool(true)
    t0 = 10 * int(rng.uniform(T_LO, T_HI) / 10)
    w, sid, off = EF.make_world(cfg, seed, blank=True)
    pol = EF.make_policy("rule", prm, pipe)
    pol.reset(w)
    info = dict(site=sid, set=EF.set_of(sid), remote=int(off is not None), stratum="true" if is_true else "false",
                t0_draw=t0)
    while not w.done:
        if w.t % 10 == 0:
            if w.t >= t0:
                el = eligible(w, pol)
                if el:
                    break
                if w.t > t0 + T_WAIT:
                    info.update(void=1, t0=None)
                    return None, None, info
            pol.decide(w)
        w.step()
    if w.done:
        info.update(void=1, t0=None)
        return None, None, info
    i = el[int(rng.integers(len(el)))]
    info.update(void=0, t0=int(w.t), holder=int(i), n_eligible=len(el))
    info.update(lost_warm=int(w.stats["lost"]), dist_under_t0=round(float(w.stats["dist_under"])))
    pkt, gi = inject(w, i, is_true, rng, cr=float(getattr(pol, "conf_report", 0.5)))
    info.update(gi)
    for q in w.drones[i].held:                            # the glimpse is the chip the responder rules on now
        if q["id"] != pkt["id"]:
            pol.decided.add(q["id"])
    try:                                                  # the responder's own P(true) of the glimpse (no side effects)
        info["p_true_resp"] = round(float(pol.R.p_true(i, pkt)), 5)
    except Exception:
        info["p_true_resp"] = None
    w._record_pos()                                       # evaluation only: POS at the glimpse
    info["pos_t0"] = w.pos_curve[-1][1]
    return w, pol, info


# ---- arms -----------------------------------------------------------------------------------------------------------
def _fixed_choose(R, forced, gid, pol=None):
    """the arm's response to the glimpse chip `gid` only; every other chip goes to the value rule (all arms alike)."""
    orig = R.choose

    def choose(i, pkt, n_searchers):
        best, info = orig(i, pkt, n_searchers)
        if pkt["id"] != gid:
            return best, info
        if forced == "value":
            R.glimpse_choice = (best, best)
            return best, info
        R.rep.pop(i, None)                                # undo the value rule's report leg (if it chose transmit)
        ch = forced
        if forced == "base_rule":                         # GreedyRate's report rule (use_resp off): climb out where it is
            w = R.w                                       # if conf >= conf_report and no own base contact for 4 s
            d = w.drones[i]
            cr = getattr(pol, "conf_report", 0.5)
            if pkt["conf"] >= cr and w.know[i].last_contact[i] < w.t - 4:
                ch = "transmit"
                info = dict(info, xy_tx=tuple(map(float, d.believed)), t_tx=0.0, x_tx=0.0)
            else:
                ch = "continue"
        elif forced.startswith("confirm") and R.confirm_model(i, pkt["est"], sd=float(pkt.get("sd", 0.0) or 0.0)) is None:
            ch = forced.split("+")[1]                     # class cannot confirm (tether): the second part
        if ch.endswith("transmit"):
            from optsearch.plan import respond as RS
            if RS.XFER_PRICE:
                t_conf = R.confirm_model(i, pkt["est"])[0] if ch.startswith("confirm") else 0.0
                R.report_start(i, pkt, t_pred=info["t_tx"] + info["x_tx"], t0=R.w.t + t_conf)
        info = dict(info, value_choice=best)
        R.glimpse_choice = (best, ch)
        return ch, info
    R.choose = choose


def _rebind(w, pol):
    """after deepcopy: closures created in GreedyRate.reset capture the original world / policy via default args or
    cells (functions are copied by reference); rebuild them on the copies."""
    if getattr(pol, "use_resp", False) and hasattr(pol, "R"):
        pol.R.status = lambda i, j, w=w, pol=pol: pol.gone(w, i, j)
        if getattr(pol, "review_priority", True):
            w.review.score = lambda pkt, R=pol.R, w=w: R.p_true(w.N, pkt)
        if getattr(pol.R, "rtb_e", None) is not None:
            pol.R.rtb_e = lambda i, w=w, pol=pol: pol.rtb_e(w, i)


def _stale_closures(objs, originals):
    """function attributes of objs whose defaults / closure cells reference any of `originals` (by identity)."""
    bad = []
    ids = {id(o) for o in originals}
    for o in objs:
        for k, v in list(getattr(o, "__dict__", {}).items()):
            if callable(v) and hasattr(v, "__code__"):
                refs = list(v.__defaults__ or ()) + [c.cell_contents for c in (v.__closure__ or ())]
                if any(id(x) in ids for x in refs):
                    bad.append(f"{type(o).__name__}.{k}")
    return bad


def _share_memo(w):
    memo = {}
    for name in ("site", "links", "pl_cache", "trunks", "n_t", "d_t", "vsafe", "_vs", "vis_above", "kappa_true",
                 "canopy_top", "dist_gap", "open_mask", "prior", "_clut_blocks", "_cls"):
        o = getattr(w, name, None)
        if o is not None:
            memo[id(o)] = o
    return memo


def branch(w, pol):
    import types
    copy._deepcopy_dispatch.setdefault(types.ModuleType, copy._deepcopy_atomic)   # modules held as attributes: shared
    w2, pol2 = copy.deepcopy((w, pol), _share_memo(w))
    _rebind(w2, pol2)
    bad = _stale_closures([pol2, getattr(pol2, "R", None), w2, w2.review, getattr(pol2, "TS", None)],
                          [w, pol, getattr(pol, "R", None), w.review])
    if bad:
        raise RuntimeError(f"branch: closures still bound to the original world / policy: {bad}")
    return w2, pol2


def run_arm(w, pol, arm, info):
    t0 = info["t0"]
    gid = info["pkt"]
    hold = info["holder"]
    if arm in FIXED:
        _fixed_choose(pol.R, FIXED[arm], gid, pol)
    elif arm == "base_rule":
        _fixed_choose(pol.R, "base_rule", gid, pol)
    else:
        _fixed_choose(pol.R, "value", gid, pol)          # planner: records the value rule's choice only
    w.t_max = t0 + H
    fd0, lost0, du0 = w.false_dispatch, w.stats["lost"], w.stats["dist_under"]
    dets0 = w.stats["dets_true"], w.stats["dets_false"]
    off_s = 0
    t_dlv = t_rev = None
    rev_ok = None
    first_plan = None
    while not w.done:
        if w.t % 10 == 0:
            pol.decide(w)
            if first_plan is None:
                p = w.drones[hold].plan
                first_plan = p.tag if p is not None else ""
        w.step()
        d = w.drones[hold]
        if d.alive and d.plan is not None and d.plan.tag.startswith(("confirm", "report", "xferconfirm")):
            off_s += 1
        if t_dlv is None and gid in w.know[w.N].dets:
            t_dlv = w.t - t0
        if t_rev is None and gid in w.know[w.N].reviewed:
            t_rev, rev_ok = w.t - t0, bool(w.know[w.N].reviewed[gid])
    w._record_pos()
    found = int(w.t_found is not None)
    t_rep = float(w.t_found - t0) if found else None
    lost = int(w.stats["lost"] - lost0)
    fd = int(w.false_dispatch - fd0)
    dpos = float(w.pos_curve[-1][1] - info["pos_t0"])
    if info["stratum"] == "true":
        cost = min(t_rep if found else H, H) + w.v_miss_s * (1 - found) + w.c_loss_s * lost + w.c_fd_s * fd
    else:
        cost = w.c_loss_s * lost + w.c_fd_s * fd - w.v_miss_s * dpos
    gc = getattr(pol.R, "glimpse_choice", (None, None))
    losses = [(int(e[0] - t0), int(e[2]), str(e[3]), w.drones[e[2]].plan.tag[:10] if w.drones[e[2]].plan else "")
              for e in w.events if e[1] == "lost" and e[0] >= t0]
    return dict(arm=arm, value_choice=gc[0], choice=gc[1], losses=losses, dist_under=round(float(w.stats["dist_under"] - du0)),
                found=found, t_rep=t_rep, t_end=int(w.t - t0), lost=lost, fd=fd, dpos=round(dpos, 6),
                cost=round(float(cost), 2), off_s=off_s, t_dlv=t_dlv, t_rev=t_rev, rev_ok=rev_ok,
                first_plan=(first_plan or "")[:12], dets_true=int(w.stats["dets_true"] - dets0[0]),
                dets_false=int(w.stats["dets_false"] - dets0[1]), v_miss_s=float(w.v_miss_s),
                c_loss_s=float(w.c_loss_s), c_fd_s=float(w.c_fd_s))


def episode(job):
    EF.guard_job(dict(cfg=job["cfg"], seed=job["seed"], block=job.get("block")))
    t_wall = time.time()
    c0 = time.process_time()
    try:
        w, pol, info = warm_up(job["cfg"], job["seed"], job["prm"], job["pipe"], job.get("true"))
        base = dict(seed=job["seed"], block=job.get("block"), radio=job["cfg"].get("radio"),
                    report_sched=bool(job["pipe"].get("report_sched", False)), **info)
        if w is None:
            return [dict(base, arm=None, warm_cpu_s=round(time.process_time() - c0, 1))]
        base["warm_cpu_s"] = round(time.process_time() - c0, 1)
        arms = job.get("arms") or ARMS
        rows = []
        for k, arm in enumerate(arms):
            c1 = time.process_time()
            wa, pa = (w, pol) if k == len(arms) - 1 else branch(w, pol)
            r = run_arm(wa, pa, arm, info)
            rows.append(dict(base, **r, arm_cpu_s=round(time.process_time() - c1, 1)))
        for r in rows:
            r["ep_cpu_s"] = round(time.process_time() - c0, 1)
            r["ep_wall_s"] = round(time.time() - t_wall, 1)
        return rows
    except Exception:
        import traceback
        return [dict(seed=job["seed"], arm=None, error=traceback.format_exc()[-2000:])]


# ---- P(true | weak glimpse): the world's own rate --------------------------------------------------------------------
def ptrue_job(job):
    """one real dev mission (the team planner of the battery: rule + PIPE_FINAL, same regime): every chip any drone
    produced (t, conf, true, band, cam). P(true | weak glimpse) = share of true chips among under-canopy chips."""
    EF.guard_job(dict(cfg=job["cfg"], seed=job["seed"], block=job.get("block")))
    from optsearch.world import detect as D
    apply_pipe(job["pipe"])
    D.set_threshold(job["prm"].get("thr", 0.25))
    c0 = time.process_time()
    w, sid, off = EF.make_world(job["cfg"], job["seed"], blank=False)
    r = w.run(EF.make_policy("rule", job["prm"], job["pipe"]))
    pk = {}
    for kn in w.know:
        for k, p in kn.dets.items():
            pk[k] = p
    chips = [(int(p["t"]), round(float(p["conf"]), 3), int(bool(p["true"])), p.get("band", "?"), p.get("cam", "?"))
             for p in sorted(pk.values(), key=lambda p: p["id"])]
    return [dict(seed=job["seed"], site=sid, found=int(r["found"]), T=float(r["T"]), chips=chips,
                 cpu_s=round(time.process_time() - c0, 1))]


def ptrue_summary(rows):
    n = dict(all=[0, 0], under=[0, 0], under_win=[0, 0], under_weak=[0, 0])
    per_m, per_w = [], []
    for r in rows:
        if r.get("error"):
            continue
        m, mw = [0, 0], [0, 0]
        for t, conf, tr, band, cam in r["chips"]:
            n["all"][tr] += 1
            if band == "under":
                n["under"][tr] += 1
                m[tr] += 1
                if T_LO <= t <= T_HI + T_WAIT:
                    n["under_win"][tr] += 1
                if conf < 0.5:
                    n["under_weak"][tr] += 1
                    mw[tr] += 1
        per_m.append(m)
        per_w.append(mw)
    out = {k: dict(n_true=v[1], n_false=v[0], p=(v[1] / max(v[0] + v[1], 1))) for k, v in n.items()}
    # mission-cluster bootstrap CI of the under-canopy share
    rng = np.random.default_rng(0)
    for key, lst in (("under", per_m), ("under_weak", per_w)):
        pm = np.array(lst, float) if lst else np.zeros((0, 2))
        if len(pm) > 1:
            bs = []
            for _ in range(2000):
                s = pm[rng.integers(len(pm), size=len(pm))].sum(0)
                bs.append(s[1] / max(s.sum(), 1))
            out[key]["ci95"] = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    out["n_missions"] = len(per_m)
    out["found"] = float(np.mean([r["found"] for r in rows if not r.get("error")])) if per_m else None
    return out


# ---- analysis -------------------------------------------------------------------------------------------------------
def _ci(x, rng, B=2000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    bs = rng.choice(x, (B, len(x))).mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def analyse(rows, p_true, ref="planner", out=None):
    rng = np.random.default_rng(0)
    ok = [r for r in rows if r.get("arm") and not r.get("error")]
    eps = {}
    for r in ok:
        eps.setdefault(r["seed"], {})[r["arm"]] = r
    arms = [a for a in ARMS if any(a in e for e in eps.values())]
    S = dict(p_true_weak=p_true, n_void=sum(1 for r in rows if r.get("void") == 1 and not r.get("arm")),
             n_err=sum(1 for r in rows if r.get("error")), arms={}, paired={})
    for st in ("true", "false"):
        E_ = {s: e for s, e in eps.items() if next(iter(e.values()))["stratum"] == st}
        S[f"n_{st}"] = len(E_)
        for a in arms:
            v = [e[a] for e in E_.values() if a in e]
            if not v:
                continue
            m = dict(n=len(v), cost=float(np.mean([x["cost"] for x in v])), cost_ci=_ci([x["cost"] for x in v], rng),
                     fd=float(np.mean([x["fd"] for x in v])), lost=float(np.mean([x["lost"] for x in v])),
                     off_s=float(np.mean([x["off_s"] for x in v])), dpos=float(np.mean([x["dpos"] for x in v])))
            if st == "true":
                f = [x["found"] for x in v]
                m.update(found=float(np.mean(f)), found_ci=_ci(f, rng),
                         t_rep_med=(float(np.median([x["t_rep"] for x in v if x["found"]])) if any(f) else None),
                         t_rep_mean_found=(float(np.mean([x["t_rep"] for x in v if x["found"]])) if any(f) else None),
                         dlv=float(np.mean([x["t_dlv"] is not None for x in v])))
            S["arms"][f"{st}:{a}"] = m
            if a != ref:
                pr = [(e[a], e[ref]) for e in E_.values() if a in e and ref in e]
                if len(pr) >= 2:
                    dc = [x["cost"] - y["cost"] for x, y in pr]
                    pdict = dict(n=len(pr), d_cost=float(np.mean(dc)), d_cost_ci=_ci(dc, rng),
                                 sd_cost=float(np.std(dc, ddof=1)))
                    if st == "true":
                        dt = [x["t_rep"] - y["t_rep"] for x, y in pr if x["found"] and y["found"]]
                        if len(dt) >= 2:
                            pdict.update(d_trep_bothfound=float(np.mean(dt)), d_trep_ci=_ci(dt, rng), n_bothfound=len(dt))
                        df = [x["found"] - y["found"] for x, y in pr]
                        pdict.update(d_found=float(np.mean(df)), d_found_ci=_ci(df, rng),
                                     sd_found=float(np.std(df, ddof=1)))
                    # power (lead's rule): n = (2.8 SD / (0.6 delta))^2 at delta = the observed mean difference
                    for kk in ("cost", "found"):
                        sd_, d_ = pdict.get(f"sd_{kk}"), pdict.get(f"d_{kk}")
                        if sd_ is not None and d_:
                            pdict[f"n_need_{kk}"] = int(math.ceil((2.8 * sd_ / (0.6 * abs(d_))) ** 2))
                    S["paired"][f"{st}:{a}-{ref}"] = pdict
    # mixed cost per arm at P_TRUE_WEAK, 0.5x, 2x: stratum means (stratified estimator)
    S["mixed"] = {}
    for mult in (0.5, 1.0, 2.0):
        p = min(p_true * mult, 1.0)
        row = {}
        for a in arms:
            ct, cf = S["arms"].get(f"true:{a}"), S["arms"].get(f"false:{a}")
            if ct and cf:
                row[a] = p * ct["cost"] + (1 - p) * cf["cost"]
        # paired difference vs ref with a stratified SE
        dif = {}
        for a in arms:
            if a == ref:
                continue
            pt, pf = S["paired"].get(f"true:{a}-{ref}"), S["paired"].get(f"false:{a}-{ref}")
            if pt and pf:
                se = math.sqrt((p * pt["sd_cost"]) ** 2 / pt["n"] + ((1 - p) * pf["sd_cost"]) ** 2 / pf["n"])
                dif[a] = dict(d=p * pt["d_cost"] + (1 - p) * pf["d_cost"], ci95=1.96 * se)
        S["mixed"][f"{mult:g}x"] = dict(p=p, cost=row, diff_vs_ref=dif)
    # break-even P(true): the share of true glimpses at which an arm's mixed cost equals the reference's
    S["breakeven_p"] = {}
    for a in arms:
        pt, pf = S["paired"].get(f"true:{a}-{ref}"), S["paired"].get(f"false:{a}-{ref}")
        if pt and pf and pt["d_cost"] != pf["d_cost"]:
            pstar = -pf["d_cost"] / (pt["d_cost"] - pf["d_cost"])
            S["breakeven_p"][a] = dict(p=pstar, arm_better_above=bool(pt["d_cost"] < pf["d_cost"]))
    S["planner_choice"] = {}
    for r in ok:
        if r["arm"] == ref:
            k = f'{r["stratum"]}:{r.get("value_choice")}'
            S["planner_choice"][k] = S["planner_choice"].get(k, 0) + 1
    cpu = [r["ep_cpu_s"] for r in ok if r.get("ep_cpu_s")]
    per_ep = {}
    for r in ok:
        per_ep[r["seed"]] = r["ep_cpu_s"]
    S["cpu_s_per_episode"] = float(np.mean(list(per_ep.values()))) if per_ep else None
    S["cpu_s_per_arm"] = float(np.mean([r["arm_cpu_s"] for r in ok])) if ok else None
    S["warm_cpu_s"] = float(np.mean([r["warm_cpu_s"] for r in ok])) if ok else None
    if out:
        json.dump(S, open(out, "w"), indent=1, default=float)
    return S


def print_summary(S, ref="planner"):
    print(f"episodes true {S.get('n_true')} false {S.get('n_false')} void {S['n_void']} err {S['n_err']}; "
          f"cpu/episode {S['cpu_s_per_episode']:.0f} s (warm {S['warm_cpu_s']:.0f}, per arm {S['cpu_s_per_arm']:.0f})")
    for k, m in S["arms"].items():
        extra = (f" found {m['found']:.3f} [{m['found_ci'][0]:.3f},{m['found_ci'][1]:.3f}] t_rep_med {m['t_rep_med']}"
                 f" dlv {m['dlv']:.2f}" if "found" in m else f" dpos {m['dpos']:.5f}")
        print(f"  {k:18s} n {m['n']:4d} cost {m['cost']:9.1f} [{m['cost_ci'][0]:.0f},{m['cost_ci'][1]:.0f}] "
              f"fd {m['fd']:.2f} lost {m['lost']:.3f} off_s {m['off_s']:.0f}{extra}")
    for k, m in S["paired"].items():
        extra = f" dfound {m['d_found']:+.3f} [{m['d_found_ci'][0]:+.3f},{m['d_found_ci'][1]:+.3f}] sd {m['sd_found']:.3f}" \
            if "d_found" in m else ""
        if "d_trep_bothfound" in m:
            extra += f" dt_rep(both found, n {m['n_bothfound']}) {m['d_trep_bothfound']:+.0f} [{m['d_trep_ci'][0]:+.0f},{m['d_trep_ci'][1]:+.0f}] s"
        print(f"  {k:24s} n {m['n']:4d} dcost {m['d_cost']:+9.1f} [{m['d_cost_ci'][0]:+.0f},{m['d_cost_ci'][1]:+.0f}] "
              f"sd {m['sd_cost']:.0f}{extra} n_need cost {m.get('n_need_cost')} found {m.get('n_need_found')}")
    print("  planner choices:", S.get("planner_choice"))
    print("  break-even P(true) vs ref:", {a: (round(v["p"], 4), "arm better above" if v["arm_better_above"] else "arm better below")
                                           for a, v in S.get("breakeven_p", {}).items()})
    for k, m in S["mixed"].items():
        print(f"  mixed {k} p={m['p']:.3f}: " + " ".join(f"{a} {c:.0f}" for a, c in m["cost"].items()))
        print("      vs ref: " + " ".join(f"{a} {v['d']:+.0f}±{v['ci95']:.0f}" for a, v in m["diff_vs_ref"].items()))


def read_rows(d):
    rows = []
    import glob
    for f in sorted(glob.glob(os.path.join(d, "ckpt*.jsonl"))):     # (ptrue_ckpt.jsonl is not matched)
        for line in open(f):
            rows.extend(json.loads(line)["r"])
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--block", default="glimpse_dev", choices=tuple(SEED_BLOCK_OF))
    ap.add_argument("--seed0", type=int, default=680000)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--shard", default=None, help="i/n")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--pipe", default="final", choices=("final",),
                    help="detection pipeline: eval_final.PIPE_FINAL (the only option; stated for the launch record)")
    ap.add_argument("--radio", default="halow", choices=("halow", "lora"),
                    help="team radio stratum (regime switch; same seeds give a radio-paired comparison)")
    ap.add_argument("--p-true", type=float, default=None, help="P(true | weak glimpse) for the mixed cost")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--ptrue", action="store_true", help="run real dev missions and measure P(true | weak glimpse)")
    a = ap.parse_args()
    d = os.path.join(HERE, "..", "final", a.tag.split(",")[0])
    os.makedirs(d, exist_ok=True)
    pt = a.p_true if a.p_true is not None else P_TRUE_WEAK
    if a.analyse:
        rows = []                                          # --tag a,b,c: merge disjoint-seed runs (written to a's dir)
        for tg in a.tag.split(","):
            rows += read_rows(os.path.join(HERE, "..", "final", tg))
        seen = {}
        for r in rows:
            seen.setdefault((r.get("seed"), r.get("arm")), []).append(r)
        dup = [k for k, v in seen.items() if len(v) > 1]
        if dup:
            raise SystemExit(f"duplicate (seed, arm) rows across tags: {dup[:5]}")
        S = analyse(rows, pt, out=os.path.join(d, "glimpse_summary.json"))
        with open(os.path.join(d, "episodes.csv"), "w", newline="") as f:
            keys = sorted({k for r in rows for k in r})
            wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
        print_summary(S)
        return
    cfg = cfg_for(a.block, a.radio)
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    EF.guard_run(a.block, seeds, [cfg])
    with open(os.path.join(d, "guard_log.jsonl"), "a") as f:
        f.write(json.dumps(dict(t=time.time(), block=a.block, seed0=seeds[0], seed1=seeds[-1], sites=cfg["sites"],
                                radio=a.radio, pipe=EF.PIPE_FINAL, script="glimpse_battery")) + "\n")
    prm = knobs()
    if a.ptrue:
        if a.block != "glimpse_dev":
            raise SystemExit("--ptrue is a dev measurement")
        jobs = [dict(cfg=cfg, seed=s, prm=prm, pipe=EF.PIPE_FINAL, block=a.block, mode="ptrue") for s in seeds]
        rows = [x for r in pmap(ptrue_job, jobs, procs=a.procs, ckpt=os.path.join(d, "ptrue_ckpt.jsonl")) for x in r]
        P = ptrue_summary(rows)
        json.dump(P, open(os.path.join(d, "ptrue_summary.json"), "w"), indent=1)
        print(json.dumps(P, indent=1))
        return
    jobs = [dict(cfg=cfg, seed=s, prm=prm, pipe=EF.PIPE_FINAL, block=a.block, arms=a.arms.split(","), H=H)
            for s in seeds]
    tag = "ckpt.jsonl"
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        jobs = jobs[i::n]
        tag = f"ckpt_{i}of{n}.jsonl"
    t = time.time()
    pmap(episode, jobs, procs=a.procs, ckpt=os.path.join(d, tag))
    print(f"done {len(jobs)} episodes in {time.time() - t:.0f} s")


# P(true | weak glimpse) (lead 12-07: fixed before any fresh episode): the world's measured share of true chips among
# weak (conf < conf_report = 0.5) under-canopy chips in real dev missions of the battery's team planner (rule + PIPE_FINAL,
# N3R1, frozen knobs, world v1.1): 11 true / 11,182 chips in 139 missions (--ptrue, glimpse_dev seeds 690000-690143,
# results/final/w29_ptrue*/; mission-cluster bootstrap 95 % CI 0.00025-0.0021). Reported with 0.5x and 2x.
P_TRUE_WEAK = 0.00098

if __name__ == "__main__":
    main()
