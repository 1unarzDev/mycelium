"""W7 task B, sim side: what world/stems.py gives per dev site (forest cells = CHM p90 > 5 m on the 25 m grid), plus
the IPP and the forested-cell elevation band used to match FIA plots.
run: PYTHONPATH=. python results/scripts/w7_sim_stems.py <out.json>"""
import json
import sys

import numpy as np

from optsearch.world import site as S, stems as T

SITES = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia"]


def q(a):
    return dict(p10=round(float(np.percentile(a, 10)), 4), p50=round(float(np.median(a)), 4),
                p90=round(float(np.percentile(a, 90)), 4), mean=round(float(np.mean(a)), 4))


def main(out):
    man = json.load(open(f"{S.WP_DIRS['dev']}/manifest.json"))
    ipp = {s["site_id"]: s["ipp"] for s in man["sites"]}
    res = {}
    for sid in SITES:
        z = np.load(f"{S.WP_DIRS['dev']}/{sid}.npz")
        cells = S.cell_stats(type("X", (), {"id": sid})(), cache=True)
        n, d = T.cell_obstacles(cells)
        f = np.asarray(cells["h_p90"]) > T.H_MIN
        dem = np.asarray(z["in_dem"], float)
        res[sid] = dict(ipp_lat=ipp[sid]["lat"], ipp_lon=ipp[sid]["lon"], forest_cell_share=round(float(f.mean()), 3),
                        elev_ipp=round(float(dem[S.C0, S.C0]), 1),
                        elev_forest_p10=round(float(np.percentile(dem[f], 10)), 1),
                        elev_forest_p90=round(float(np.percentile(dem[f], 90)), 1),
                        h_p90_m=q(cells["h_p90"][f]), cover=q(cells["cover"][f]),
                        stems_ha=q(n[f] * 1e4), qmd_cm=q(d[f] * 100), sdi_sim=q(n[f] * 1e4 * (d[f] * 100 / 25.4) ** 1.605),
                        rd=T.RD, sdi_max=T.SDI_MAX, dbh_per_h=T.DBH_PER_H)
        print(sid, res[sid]["stems_ha"]["p50"], res[sid]["qmd_cm"]["p50"], res[sid]["elev_forest_p10"],
              res[sid]["elev_forest_p90"])
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
