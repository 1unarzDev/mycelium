"""Braking-rule safe speed and loss/abort hazard per airframe class on the dev forests (SYSTEM §13; W20 12-06).
Per site and class over forest cells (cover > 0.5): median / p10 v_safe (detector on), hazard per km at the rule's
2 m/s commanded (engine: min(cmd, v_safe)), realized speed, share of forest cells with v_safe < 1 m/s, and expected
loss/abort events per km flown at 2 m/s. Writes results/fleet/vsafe_by_class.json and prints a table.
usage: PYTHONPATH=. python results/scripts/fleet_vsafe_table.py [classes]"""
import json, os, sys
import numpy as np
from optsearch.world import site as S, stems, flight as F

DEV = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia"]


def main():
    classes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["A", "C", "D", "C:orin_agx", "D:orin_agx"]
    out = {}
    print(f"{'site':16} {'cls':12} {'width':>5} {'vs_med':>6} {'vs_p10':>6} {'<1m/s':>6} {'haz/km@2':>8} {'v_fly':>5} "
          f"{'J/m':>5} {'km/pk':>5} {'block':>5}")
    for sid in DEV:
        s = S.load(sid)
        n_t, d_t = stems.cell_obstacles(s.cells, rd=stems.rd_for(s.meta))
        m = np.asarray(s.cells["cover"]) > 0.5
        for k in classes:
            c = F.resolve_class(*k.split(":")) if ":" in k else F.resolve_class(k)
            vs = np.asarray(F.v_safe(n_t, d_t, c.af, c.nav, 1.0))[m]
            vf = F.realized_speed(2.0, vs)
            jpm = F.power_w(vf, c.af) / np.maximum(vf, 1e-3)               # J per flown metre at the rule's 2 m/s
            v = np.minimum(2.0, vs)
            hz = F.hazard_per_m(v, vs) * 1000.0
            row = dict(width_m=c.af.width_m, r_sense_m=c.nav.r_sense_m, vs_median=float(np.median(vs)),
                       vs_p10=float(np.percentile(vs, 10)), frac_below_1=float(np.mean(vs < 1.0)),
                       haz_per_km_2ms_median=float(np.median(hz)), haz_per_km_2ms_mean=float(np.mean(hz)),
                       v_fly_median=float(np.median(F.realized_speed(2.0, vs))), n_cells=int(m.sum()),
                       stems_per_ha_median=float(np.median(np.asarray(n_t)[m]) * 1e4),
                       j_per_m_median=float(np.median(jpm)),
                       frac_impassable=float(np.mean(~F.passable(np.asarray(n_t)[m], np.asarray(d_t)[m], c.af, c.nav))),
                       km_under_per_pack=float(F.usable_j(c.af) / np.median(jpm) / 1e3))
            out.setdefault(sid, {})[k] = row
            print(f"{sid:16} {k:12} {row['width_m']:5.2f} {row['vs_median']:6.2f} {row['vs_p10']:6.2f} "
                  f"{row['frac_below_1']:6.3f} {row['haz_per_km_2ms_median']:8.3f} {row['v_fly_median']:5.2f} "
                  f"{row['j_per_m_median']:5.0f} {row['km_under_per_pack']:5.2f} {row['frac_impassable']:5.3f}")
    p = os.path.join(os.path.dirname(__file__), "..", "fleet", "vsafe_by_class.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    pooled = {k: {q: float(np.median([out[s_][k][q] for s_ in DEV])) for q in out[DEV[0]][k]} for k in classes}
    out["_median_over_sites"] = pooled
    print("median over dev sites:")
    for k in classes:
        r = pooled[k]
        print(f"  {k:12} v_safe {r['vs_median']:.2f} m/s, hazard {r['haz_per_km_2ms_median']:.2f}/km at 2 m/s, "
              f"{r['j_per_m_median']:.0f} J/m, {r['km_under_per_pack']:.2f} km under canopy per pack")
    json.dump(out, open(p, "w"), indent=1)


if __name__ == "__main__":
    main()
