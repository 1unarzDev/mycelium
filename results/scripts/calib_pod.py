"""Planner-vs-truth calibration of one search pass (the check that would have caught the 8x look-log bug).

For band in {under, above}, lateral offset o and thermal class: plant a stationary subject in a random forest cell, fly
one drone straight past it (under: 5 m AGL at 2 m/s; above: canopy p90 + 15 m at 8 m/s), and record
  truth   P(confirmed true track during the pass)          (engine looks: ray geometry, per-stand kappa, pass effect)
  model   planner lateral POD for that offset              (plan/model.py tables: same detector, nominal kappa)
  log     1 - exp(look-log miss) at the subject's cell      (what the team's belief records for that pass)
Truth uses the per-mission concealment draw; model/log use the mean concealment, so compare on averages over
missions. Writes results/calib_pod.csv and prints a table.
usage: calib_pod.py <n_per_cell> [procs] [site]
Fleet classes / sensor tiers (SYSTEM §13 validation; W20): --airframe C --cams thermal_640 --bands under --jitter 12.5
--out results/calib_pod_fleet_C.csv. Above-canopy speed is max(--v-above, class v_min) (fixed wing); --v-under 2.0."""
import argparse, csv, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from _pool import pmap, _site

CASES = [("under", o) for o in (0.0, 5.0, 10.0, 20.0, 30.0)] + [("above", o) for o in (0.0, 5.0, 10.0)] + \
        [("under", -45.0), ("above", -20.0)]      # negative = uniform random offset in [0, |off|]: mean = W / (2|off|)
THERMAL = ["good", "poor"]
JITTER = 8.0      # subject placed uniformly within +-JITTER m of the cell centre (12.5 = anywhere in the 25 m cell: the
                  # like-for-like comparison for the cell-averaged log column)


def job(a):
    band, off, th, seed, sid = a[:5]
    fl = a[5] if len(a) > 5 else {}
    jitter = fl.get("jitter", JITTER)
    from optsearch.sim import engine as E
    from optsearch.plan import model as M
    from optsearch.world import site as S, detect as D
    s = _site(sid)
    from optsearch.world import subject as SU
    spec = E.DroneSpec(**{k: (tuple(v) if k == "cams" else v) for k, v in fl.get("spec", {}).items()})
    w = E.World(s, [spec], seed=seed, t_max=10 ** 6, subj_prm=SU.SubjectParams(behavior=False),
                cond_kw=dict(time_of_day="day", wind_ms=0.0, temp_c=20.0, thermal=th))   # sensing chain only
    rng = np.random.default_rng(seed + 17)
    forest = np.argwhere((s.cells["cover"] > 0.7) & (np.abs(np.indices((S.N, S.N)) - S.C0).max(0) < 120))
    r, c = forest[rng.integers(len(forest))]
    sx, sy = S.Site.cell_xy(r, c)
    sx += rng.uniform(-jitter, jitter); sy += rng.uniform(-jitter, jitter)
    sb = w.subject
    sb.x, sb.y, sb.mobile, sb.responsive = float(sx), float(sy), False, False
    if off < 0:
        off = float(rng.uniform(0, -off))
    hd = rng.uniform(0, 2 * math.pi)
    ux, uy = math.cos(hd), math.sin(hd)
    nx, ny = -uy, ux
    L = 70.0
    x0, y0 = sx - L * ux + off * nx, sy - L * uy + off * ny
    x1, y1 = sx + L * ux + off * nx, sy + L * uy + off * ny
    d = w.drones[0]
    d.x, d.y, d.band = x0, y0, band
    d.agl = w._agl_d(d, band) if hasattr(w, "_agl_d") else w.agl_for(band, x0, y0)
    v = fl.get("v_under", 2.0) if band == "under" else max(fl.get("v_above", 8.0), w.v_range_of(0)[0] if hasattr(w, "v_range_of") else 0.0)
    w.set_plan(0, E.Plan([(x1, y1)], band=band, speed=v, sense=True, on_arrival="hover"))
    from optsearch.world import flight as F
    haz = F.hazard_per_m
    F.hazard_per_m = lambda v_, vs_, *a_, **k_: 0.0 * np.asarray(v_, float)   # sensing chain only: no collision aborts
    try:
        for _ in range(int(4 * L / (v / (E.TORTUOSITY if band == "under" else 1.0))) + 5):   # to the end of the pass
            w.step()
            if d.wp_i >= 1:
                break
    finally:
        F.hazard_per_m = haz
    found = int(w.stats["dets_true"] > 0)
    w._close_chunks()
    miss = float(np.asarray(w.know[0].miss()).reshape(S.N, S.N)[r, c])
    mod = getattr(D, "mod_of", lambda x: x)
    cams = [cm for cm in d.spec.cams if not (mod(cm) == "rgb" and w.night)]
    vs1 = w.vsafe_of(0, 1.0) if hasattr(w, "vsafe_of") else w.vsafe[1.0]
    pods = []
    for cm in cams:
        b0 = w.cond.b0(band) if mod(cm) == "thermal" else 0.0
        if band == "under":
            ext = float(w.n_t[r, c] * w.d_t[r, c] + D.KAPPA_UNDER)
            pods.append(M._lateral_pd_under(ext, off, float(M.flown_under(v, float(vs1[r, c]))), cm, b0))
        else:
            pods.append(M._lateral_pd_above(float(w.vis_above[r, c]), off, v, cm, d.agl, b0))
    model = 1 - float(np.prod([1 - p for p in pods]))
    return dict(band=band, off=a[1], off_used=round(off, 2), thermal=th, seed=seed, found=found, model=round(model, 4),
                log=round(1 - math.exp(miss), 4), conceal=round(w.conceal, 3), cover=round(float(s.cells["cover"][r, c]), 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("n", nargs="?", type=int, default=200)
    ap.add_argument("procs", nargs="?", type=int, default=8)
    ap.add_argument("site", nargs="?", default="E1a_smokies")
    ap.add_argument("--airframe", default=None)
    ap.add_argument("--cams", default=None, help="comma-separated camera keys (detect.CAMS)")
    ap.add_argument("--compute", default=None, help="flight.COMPUTE tier")
    ap.add_argument("--bands", default="under,above")
    ap.add_argument("--jitter", type=float, default=None)
    ap.add_argument("--v-under", type=float, default=2.0)
    ap.add_argument("--v-above", type=float, default=8.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    n, procs, sid = a.n, min(a.procs, 8), a.site
    spec = {}
    if a.airframe:
        spec["airframe"] = a.airframe
    if a.cams:
        spec["cams"] = a.cams.split(",")
    if a.compute:
        spec["compute"] = a.compute
    fl = dict(spec=spec, v_under=a.v_under, v_above=a.v_above, **({"jitter": a.jitter} if a.jitter is not None else {}))
    bands = a.bands.split(",")
    CASES = [(b, o) for b, o in CASES if b in bands]
    default = not spec and a.jitter is None and a.v_under == 2.0 and a.v_above == 8.0
    jobs = [(b, o, th, 10_000 + k, sid) + (() if default else (fl,)) for b, o in CASES for th in THERMAL for k in range(n)]
    rows = pmap(job, jobs, procs=procs)
    out = a.out or os.path.join(os.path.dirname(__file__), "..", "calib_pod.csv")
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print(f"{'band':6} {'off':>5} {'thermal':8} {'n':>5} {'truth':>7} {'model':>7} {'log':>7}")
    for b, o in CASES:
        for th in THERMAL:
            x = [r for r in rows if r["band"] == b and r["off"] == o and r["thermal"] == th]
            t = np.mean([r["found"] for r in x]); se = math.sqrt(max(t * (1 - t), 1e-4) / len(x))
            print(f"{b:6} {o:5.0f} {th:8} {len(x):5d} {t:7.3f}±{1.96 * se:.3f} {np.mean([r['model'] for r in x]):7.3f} "
                  f"{np.mean([r['log'] for r in x]):7.3f}")
