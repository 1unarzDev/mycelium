"""C4 behaviour profiles (HANDOFF_6H §4 C4): fit MotionParams presets to published lost-person rings, G-MECH, job prep.

  fit    OUT_DIR                 MC fit (f0.motion.simulate_tracks) -> presets_fit.csv, presets_fit.json
  gmech  OUT_DIR X4_RAW_DIR      displacement before the X4 median find time -> gmech.csv, gmech.json
  jobs   OUT_DIR                 C4 job spec (not submitted) + canary spec -> c4_jobs.json, c4_canary.json

Ring targets (km, horizontal distance from the IPP at find, 25/50/75/95 %):
  * dementia: Koester, Lost Person Behavior (dbS 2008), Dementia chapter, distance table p. 164 (km block), read from
    the publisher's sample chapter https://www.dbs-sar.com/LPB/Dementia.pdf. Mobility (hours) table same page.
  * hiker: repo ISRID rings (worldpack/sites.py RINGS; Koester 2008 via SAREnv25 Table 1, LIT_D §1.1); mobility 50 % = 3 h
    (ISRID via Doherty 2014, secondary, LIT_D §"Speed and becoming stationary").
  * child 10-12, hunter, runner: 25/50/75 % only, from the IGT4SAR transcription of Koester 2008 (Ferguson 2013) as
    shipped in https://sar.weleber.net/static/app.js (LPB_DATA, km = miles x 1.609). The book's 95 % rows and mobility
    tables for these categories were NOT available; their stop/rest rates stay at the default (Hashimoto-calibrated)
    values. Transcription cross-checked against the primary/verified rows: dementia TM/DM and hiker TM/DM agree to
    <= 0.05 km. Child 7-9 and 10-12 have identical temperate-mountain rows; 10-12 is used.
Model quantity matched: distance from the IPP after absorption (stop for good), i.e. the final location (T = 10/p_stop,
<= 72 h). Distance is exactly linear in v_move under common random numbers, so for each heading_sd on a grid the
log-LSQ optimal v_move is closed form; heading_sd is picked by the smallest RMS log-ring error.
"""
import argparse, csv, glob, json, math, os, sys
import numpy as np
from optsearch.f0.params import MotionParams, MOTION
from optsearch.f0.motion import simulate_tracks

Q = (25, 50, 75, 95)
TM, DM = "temperate_mountain", "dry_mountain"
SRC_LPB_DEM = "Koester 2008 LPB, Dementia ch., p.164 distance & mobility tables (dbs-sar.com/LPB/Dementia.pdf)"
SRC_REPO = "repo ISRID rings worldpack/sites.py (Koester 2008 via SAREnv25 Tab.1)"
SRC_IGT = "Koester 2008 via IGT4SAR/Ferguson 2013 transcription (sar.weleber.net app.js LPB_DATA); 25/50/75 only"
# name -> (category, terrain class, rings km (None = not available), ring source, mobility hours {q: h} or None, mob src)
TARGETS = {
    "dementia_tm": ("dementia", TM, (0.3, 0.8, 1.9, 8.3), SRC_LPB_DEM, {50: 0.25, 75: 3.8, 95: 18.0}, SRC_LPB_DEM),
    "dementia_dm": ("dementia", DM, (1.0, 1.9, 3.1, 6.1), SRC_LPB_DEM, {50: 4.5}, SRC_LPB_DEM + " (dry n=6)"),
    "hiker_tm": ("hiker", TM, (1.1, 3.1, 5.8, 18.3), SRC_REPO, {50: 3.0}, "ISRID via Doherty 2014 (LIT_D, secondary)"),
    "hiker_dm": ("hiker", DM, (1.6, 3.2, 6.5, 19.3), SRC_REPO, {50: 3.0}, "ISRID via Doherty 2014 (LIT_D, secondary)"),
    "child10_12_tm": ("child_10_12", TM, (0.80, 1.61, 3.22, None), SRC_IGT, None, None),
    "child10_12_dm": ("child_10_12", DM, (0.80, 2.09, 7.24, None), SRC_IGT + " (row 'Dry', no terrain split)", None, None),
    "hunter_tm": ("hunter", TM, (0.97, 2.09, 4.83, None), SRC_IGT, None, None),
    "hunter_dm": ("hunter", DM, (2.09, 4.83, 8.05, None), SRC_IGT, None, None),
    "runner": ("runner", "all", (1.45, 2.57, 3.38, None), SRC_IGT + " (no terrain split)", None, None),
}
BASE = MOTION["hashimoto"]
HSD = (0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.4)
PSTOP_GRID = (1 / 60, 1 / 120, 1 / 240, 1 / 360, 1 / 720, 1 / 1440)   # only where no mobility table is available
V_RANGE = (18.0, 84.0)     # m/min: instantaneous walking speed 0.3-1.4 m/s (Tobler off/on path, LIT_D)
N_FIT, SEED_FIT = 1500, 11


def p_stop_from_mobility(mob):
    """Constant per-minute stop hazard: log-LSQ over the given mobility quantiles (exponential T_stop)."""
    if not mob:
        return BASE.p_stop
    lam = math.exp(np.mean([math.log(-math.log(1 - q / 100)) - math.log(h * 60) for q, h in mob.items()]))
    return 1 - math.exp(-lam)


def final_dist(mp, n=N_FIT, seed=SEED_FIT):
    T = int(min(72 * 60, math.ceil(10 / mp.p_stop)))
    pos, _ = simulate_tracks(mp, T, n, seed)
    return np.linalg.norm(pos[:, -1], axis=1) / 1000.0


def fit_one(name):
    cat, cls, rings, rsrc, mob, msrc = TARGETS[name]
    qi = [i for i, r in enumerate(rings) if r is not None]
    tgt = np.array([rings[i] for i in qi])
    best = None
    for psm, ps, h in [(a, b, c) for a in (BASE.p_start_moving, 1.0)
                       for b in ([p_stop_from_mobility(mob)] if mob else PSTOP_GRID) for c in HSD]:
            if psm != BASE.p_start_moving and best[0] < 0.5:     # p_start_moving = 1 only if the default cannot fit
                break
            mp1 = MotionParams(mobile=True, v_move_m=1.0, heading_sd=h, p_move_rest=BASE.p_move_rest,
                               p_rest_move=BASE.p_rest_move, p_stop=ps, p_start_moving=psm)
            d = final_dist(mp1)
            qd = np.maximum(np.percentile(d, [Q[i] for i in qi]), 1e-5)       # unit-speed distances (km per m/min)
            lv = float(np.clip(np.mean(np.log(tgt) - np.log(qd)), *np.log(V_RANGE)))
            err = float(np.sqrt(np.mean((np.log(tgt) - np.log(qd) - lv) ** 2)))
            if best is None or err < best[0]:
                best = (err, h, math.exp(lv), ps, psm)
    err, h, v, ps, psm = best
    mp = MotionParams(mobile=True, v_move_m=round(v, 2), heading_sd=h, p_move_rest=BASE.p_move_rest,
                      p_rest_move=BASE.p_rest_move, p_stop=ps, p_start_moving=psm)
    d = final_dist(mp, n=4 * N_FIT, seed=SEED_FIT + 1)          # validation on fresh draws, rounded v
    qd = np.percentile(d, Q)
    pos, st = simulate_tracks(mp, 480, 4000, 5)
    vnet = {hh: float(np.linalg.norm(pos[:, hh * 60], axis=1).mean() / (hh * 3600)) for hh in (1, 2, 8)}
    T_stop = None
    if mob:   # model mobility quantiles: time to absorbing stop (geometric, closed form)
        T_stop = {q: round(math.log(1 - q / 100) / math.log(1 - ps) / 60, 2) for q in mob}
    return dict(name=name, category=cat, terrain=cls, ring_source=rsrc, mobility_source=msrc or "n/a (default rates)",
                v_move_m=mp.v_move_m, heading_sd=mp.heading_sd, p_move_rest=mp.p_move_rest, p_rest_move=mp.p_rest_move,
                p_stop=round(ps, 6), p_start_moving=mp.p_start_moving,
                **{f"tgt{q}_km": rings[i] for i, q in enumerate(Q)},
                **{f"fit{q}_km": round(float(qd[i]), 3) for i, q in enumerate(Q)},
                **{f"err{q}_pct": (round(100 * (qd[i] / rings[i] - 1), 1) if rings[i] else None) for i, q in enumerate(Q)},
                p_stop_basis="mobility table (log-LSQ, exponential)" if mob else "fitted to rings (grid; no mobility table)",
                rms_log_err=round(err, 3), vnet1h_ms=round(vnet[1], 3), vnet2h_ms=round(vnet[2], 3),
                vnet8h_ms=round(vnet[8], 3), mob_target_h=mob, mob_model_h=T_stop)


def cmd_fit(out):
    os.makedirs(out, exist_ok=True)
    rows = []
    for name in TARGETS:
        r = fit_one(name)
        print(json.dumps(r), flush=True)
        rows.append(r)
    json.dump(rows, open(os.path.join(out, "presets_fit.json"), "w"), indent=1)
    keys = [k for k in rows[0] if k not in ("mob_target_h", "mob_model_h")] + ["mob_target_h", "mob_model_h"]
    with open(os.path.join(out, "presets_fit.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(r[k]) if isinstance(r[k], dict) else r[k]) for k in keys})


# --------------------------------------------------------------------------------------------------------- G-MECH
DEV = ("E1a_smokies", "E2b_olympic", "E5b_columbia", "E6b_joshuatree")
NS = (4, 16, 64, 256)
H, RI = 480, 1


def preset_for(profile, site):
    if profile in ("hashimoto", "fast", "runner"):
        return profile
    return f"{profile}_{'dm' if site.startswith('E6') else 'tm'}"


def median_find(raw, site, N, motion="hashimoto"):
    import csv as _c
    f = sorted(set(glob.glob(os.path.join(raw, "os-x4-regime-00[13]", "*", f"x4_{site}_75_{motion}_N{N}_rfon.npz"))))
    assert len(f) == 1, (site, N, f)
    res = os.path.join(os.path.dirname(__file__), "../../../../Docs/Research/optsearch/experiments/X4-regime-001/results.csv")
    best = [r["best_rule"] for r in _c.DictReader(open(res)) if r["site"] == site and r["area"] == "75"
            and r["motion"] == motion and r["N"] == str(N) and r["rf"] == "on"][0]
    z = np.load(f[0])
    tau = z[f"{best}|tau"][:, RI].astype(float)
    tcen = np.where(tau >= 0, np.minimum(tau, H), H)
    return float(np.median(tcen)), float((tau >= 0).mean()), best, os.path.relpath(f[0], raw), tcen


def cmd_gmech(out, raw):
    os.makedirs(out, exist_ok=True)
    meds, pooled = {}, {}
    for s in DEV:
        allt = []
        for N in NS:
            m, p8, best, fn, tcen = median_find(raw, s, N)
            meds[(s, N)] = dict(med=m, P8h=p8, best=best, file=fn)
            allt.append(tcen)
        pooled[s] = float(np.median(np.concatenate(allt)))
    profiles = ("dementia", "child10_12", "hiker", "hunter", "runner", "hashimoto", "fast")
    rng = np.random.default_rng(7)
    n = 20000
    x0 = rng.random((n, 2)) * 1000.0                         # uniform start inside a 1 km region
    cache, rows = {}, []
    for prof in profiles:
        for s in DEV:
            pre = preset_for(prof, s)
            if pre not in cache:
                pos, _ = simulate_tracks(MOTION[pre], H, n, 3)
                p = pos + x0[:, None, :]
                out_ = ((p < 0) | (p >= 1000)).any(axis=2)    # (n, H+1) outside the start region
                cache[pre] = (np.maximum.accumulate(out_, axis=1).mean(0), out_.mean(0))
            ever, now = cache[pre]
            for N in NS + ("pooled",):
                t = pooled[s] if N == "pooled" else meds[(s, N)]["med"]
                ti = int(round(t))
                rows.append(dict(profile=prof, preset=pre, site=s, N=N, median_find_min=round(t, 1),
                                 left_by_tmed=round(float(ever[ti]), 3), outside_at_tmed=round(float(now[ti]), 3)))
    summ = {}
    for prof in profiles:
        pr = [r for r in rows if r["profile"] == prof and r["N"] == "pooled"]
        v = [r["left_by_tmed"] for r in pr]
        summ[prof] = dict(per_site=dict(zip(DEV, v)), mean=round(float(np.mean(v)), 3), min=round(min(v), 3),
                          sites_ge20=int(sum(x >= 0.2 for x in v)), matters=bool(np.mean(v) >= 0.2))
    with open(os.path.join(out, "gmech.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    mobile = [p for p in ("dementia", "child10_12", "hiker", "hunter", "runner") if summ[p]["matters"]]
    rec = dict(source="X4-regime-001 per-episode npz (best_rule arm, r_a 50 m, area 75, rf on, motion hashimoto), "
                      "~/.cache/drones-runs/2026-12/optsearch/os-x4-regime-00{1,3}/<job>/x4_<site>_75_hashimoto_N<N>_rfon.npz;"
                      " best_rule from experiments/X4-regime-001/results.csv; tau censored at 480 min",
               median_find={f"{s}:N{N}": meds[(s, N)] for s in DEV for N in NS}, median_find_pooled=pooled,
               summary=summ, passing_profiles=mobile, verdict="primary" if len(mobile) >= 2 else "robustness")
    json.dump(rec, open(os.path.join(out, "gmech.json"), "w"), indent=1, default=float)
    print(json.dumps(dict(pooled=pooled, summary=summ, verdict=rec["verdict"]), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "gmech"])
    ap.add_argument("args", nargs="+")
    a = ap.parse_args()
    {"fit": lambda: cmd_fit(a.args[0]), "gmech": lambda: cmd_gmech(*a.args)}[a.cmd]()
