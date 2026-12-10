"""Component checks against sourced/measured targets. Writes results/world_checks.json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from _pool import pmap, _site

DEV = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia",
       "E6a_superstition", "E6b_joshuatree"]
DIST = [50, 100, 200, 300, 400, 600, 800, 1000, 1500, 2000]


def site_job(sid):
    from optsearch.world import stems, flight as F, radio as R, detect as D
    try:
        s = _site(sid)
    except FileNotFoundError as e:
        return dict(site=sid, error=str(e))
    n, d = stems.cell_obstacles(s.cells)
    forest = (s.cells["cover"] > 0.7)
    vs = F.v_safe(n, d)
    L = R.LinkModel(s)
    rng = np.random.default_rng(0)
    rr, cc = np.nonzero(forest)
    out = dict(site=sid, forest_share=float(forest.mean()), stems_ha_p50=float(np.median(n[forest]) * 1e4) if forest.any() else 0,
               vsafe_p10_50_90=[float(x) for x in np.percentile(vs[forest], [10, 50, 90])] if forest.any() else [],
               vis_above_p50=float(np.median(D.vis_above_cell(s.cells)[forest])) if forest.any() else None, links={})
    if not forest.any():
        return out
    k = rng.choice(len(rr), 150)
    from optsearch.world.site import Site
    ax, ay = Site.cell_xy(rr[k], cc[k]); a = np.c_[ax, ay]
    for name, hb in [("searcher-searcher", 5.0), ("searcher-relay", None)]:
        res = {}
        for dist in DIST:
            th = rng.uniform(0, 2 * np.pi, len(a)); b = a + dist * np.c_[np.cos(th), np.sin(th)]
            ok = (np.abs(b) < 4900).all(1)
            if hb is None:
                br, bc = Site.xy_cell(b[ok, 0], b[ok, 1]); h = s.cells["h_p90"][br, bc] + 15.0
            else:
                h = hb
            pl = L.path_loss(a[ok], 5.0, b[ok], h)
            res[dist] = {r: float(R.RADIOS[r].p_up(pl).mean()) for r in ("halow", "lora")}
        out["links"][name] = res
    return out


def radio_validation():
    """Bianco & Marrocco 2023 geometry reproduced (optsearch/tests/test_radio_validation.py): flat 10 m stand, UAV at
    the edge at h = 3/10/30 m, body-worn node at 1.3 m, 868 MHz; model PL vs Eq. (1) and the range where model PL meets
    their budget (14 dBm, 0 dBi, -11 dBi body, -6.2 dB polarization, S50 -129 dBm measured on SX1276 boards)."""
    from scipy.optimize import brentq
    from optsearch.world import radio as R

    class Stand:
        def ground(self, x, y): return np.zeros(np.shape(x))
        def canopy(self, x, y): return np.where(np.asarray(x, float) >= 2.0, 10.0, 0.0)
    L = R.LinkModel(Stand())
    pl = lambda d, h: float(L.path_loss([[0.0, 0.0]], h, [[d, 0.0]], 1.3, f_ghz=0.868)[0])
    eq1 = lambda d, h: 10.69 + 41.9 * np.log10(d) - 0.12 * h
    out = dict(measured_range_m={3: 597, 10: 676, 30: 589}, model_version=R.MODEL_VERSION)
    for h in (3.0, 10.0, 30.0):
        out[f"h{int(h)}"] = dict(model_minus_eq1_db={d: round(pl(d, h) - eq1(d, h), 2) for d in (100, 200, 400, 600, 700)},
                                 range_m={s50: round(brentq(lambda d: pl(d, h) - (14 - 17.2 - s50), 20, 5000))
                                          for s50 in (-127, -129, -131)})
    return out


if __name__ == "__main__":
    from optsearch.world import flight as F
    v = np.linspace(0, 15, 31)
    res = dict(airframe=dict(A=F.summary(F.AF), B=F.summary(F.AIRFRAME_B), speed=v.tolist(),
                             power_A=F.power_w(v, F.AF).tolist()),
               latency=dict(det_on=F.latency(det_on=1), det_off=F.latency(det_on=0)),
               targets=dict(endurance_A_min=14.5, endurance_B_min=21.8, under_speed_measured="1.4-2.9 m/s (ForVis)",
                            lora_forest_range_m="589-676 (Bianco 2023)", halow_nlos_m="~120 (arXiv 2605.17349)"),
               radio_validation=radio_validation(), sites=pmap(site_job, DEV, procs=2))
    out = os.path.join(os.path.dirname(__file__), "..", "world_checks.json")
    json.dump(res, open(out, "w"), indent=1, default=float)
    print("wrote", out)
