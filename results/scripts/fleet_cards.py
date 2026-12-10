"""Per-class "fleet card" (SYSTEM §13; W20 12-06): results/fleet/classes.json, read by the eval harness and the paper.

Per class (flight.CLASSES, default NavStack / class nav, no compute tier):
  endurance   mission (reserve, cold 1, capacity factor 1) hover / best-cruise minutes; full (reserve 0) datasheet-
              comparable figures; fixed wing: cruise and loiter after the VTOL take-off + landing energy
  under       canopy at the rule's 2 m/s commanded, per dev forest and median over sites: v_safe, flown speed
              (flight.realized_speed), hazard per km flown, J per straight-line metre (path = TORTUOSITY x straight),
              out-and-back reach radius per pack (usable energy / (2 x J/m)), share of forest cells impassable
              (flight.passable, reported only: the engine does not enforce it)
  above       at cruise (multirotor: best-range speed <= v_max; fixed wing: v_cruise), no wind: J/m (x p_above_mult),
              out-and-back reach radius per pack (fixed wing: VTOL energy deducted)
  ops         price, wind limits (launch / recall), bands, roles, swap time, packs, charge time, tether height
usage: PYTHONPATH=. python results/scripts/fleet_cards.py"""
import json, math, os
import numpy as np
from optsearch.world import site as S, stems, flight as F, conditions as CO
from optsearch.sim import engine as E

DEV = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia"]
V_UNDER = 2.0


def blocking_density(af, nav, d_trunk=0.18):
    """trunks/ha at which the stand stops being passable for this class (QMD d_trunk, default understorey)."""
    c = af.width_m + 2 * nav.margin_m
    rest = 1.1281 - nav.n_under * math.pi * ((nav.d_under + c) / 2) ** 2
    return max(rest, 0.0) / (math.pi * ((d_trunk + c) / 2) ** 2) * 1e4


def main():
    lg = CO.Logistics()
    fields = {sid: stems.cell_obstacles(S.load(sid).cells, rd=stems.rd_for(S.load(sid).meta)) + (S.load(sid).cells,)
              for sid in DEV}
    out = {}
    for name in F.CLASSES:
        c = F.resolve_class(name)
        af, nav = c.af, c.nav
        su = F.class_summary(af)
        card = dict(name=name, mass_kg=af.mass_kg, width_m=af.width_m, battery_wh=af.battery_wh,
                    bands=list(af.bands), roles=list(af.roles), fixed_wing=af.fw is not None,
                    tether_h_max_m=af.tether.h_max_m if af.tether else None, price_usd=af.price_usd,
                    wind_launch_ms=af.wind_launch_ms if af.wind_launch_ms is not None else CO.WIND_LIMIT,
                    wind_recall_ms=af.wind_recall_ms if af.wind_recall_ms is not None else CO.WIND_LIMIT,
                    swap_s=af.swap_s if af.swap_s is not None else lg.swap_s,
                    packs=af.packs if af.packs is not None else lg.packs_per_drone,
                    charge_full_min=(af.charge_s_full / 60.0 if af.charge_s_full else
                                     (af.battery_wh * 3600.0 / (lg.charge_w * lg.charge_eff) / 60.0
                                      if af.tether is None else None)),
                    cams_ok=list(af.cams_ok) if af.cams_ok is not None else None,
                    blocking_trunks_per_ha_qmd018=round(blocking_density(af, nav), 0))
        if af.tether is not None:
            card.update(endurance=dict(mission_hover_min=None, note="unlimited (tether)"), under=None, above=None)
            out[name] = card
            continue
        U = F.usable_j(af)
        if af.fw is not None:
            e_v = af.fw.e_vtol_j
            card["endurance"] = dict(mission_cruise_min=su["flight_mission_min"],
                                     mission_loiter_min=(U - e_v) / su["P_hover_W"] / 60.0,
                                     full_cruise_min=su["flight_full_min"], v_cruise=af.fw.v_cruise,
                                     v_loiter=su["v_loiter"], vtol_j=e_v, turn_radius_cruise_m=su["turn_radius_cruise_m"])
            v = af.fw.v_cruise
            jpm_a = float(F.power_w(v, af)) * af.p_above_mult / v
            card["above"] = dict(v_ms=v, j_per_m=jpm_a, reach_km_out_back=(U - e_v) / (2 * jpm_a) / 1e3)
        else:
            vs = np.linspace(0.5, af.v_max, 400)
            P = F.power_w(vs, af)
            ib = int(np.argmin(P / vs))
            card["endurance"] = dict(mission_hover_min=su["hover_mission_min"], mission_best_min=su["flight_mission_min"],
                                     full_hover_min=su["hover_full_min"], full_best_min=su["flight_full_min"],
                                     P_hover_W=su["P_hover_W"])
            jpm_a = float(P[ib]) * af.p_above_mult / float(vs[ib])
            card["above"] = dict(v_ms=float(vs[ib]), j_per_m=jpm_a, reach_km_out_back=U / (2 * jpm_a) / 1e3)
        if "under" in af.bands:
            per = {}
            for sid, (n_t, d_t, cells) in fields.items():
                m = np.asarray(cells["cover"]) > 0.5
                vsf = np.asarray(F.v_safe(n_t, d_t, af, nav, 1.0))[m]
                vf = F.realized_speed(V_UNDER, vsf)
                jpm = F.power_w(vf, af) / np.maximum(vf, 1e-3) * E.TORTUOSITY      # per straight-line metre
                hz = F.hazard_per_m(np.minimum(V_UNDER, vsf), vsf) * 1e3 * E.TORTUOSITY
                per[sid] = dict(v_safe_median=float(np.median(vsf)), v_fly_median=float(np.median(vf)),
                                hazard_per_km_median=float(np.median(hz)), j_per_m_median=float(np.median(jpm)),
                                reach_km_out_back=float(U / (2 * np.median(jpm)) / 1e3),
                                blocked_share=float(np.mean(~F.passable(np.asarray(n_t)[m], np.asarray(d_t)[m], af, nav))))
            med = {k: float(np.median([per[s_][k] for s_ in DEV])) for k in per[DEV[0]]}
            card["under"] = dict(v_cmd=V_UNDER, median_over_sites=med, by_site=per,
                                 note="hazard and J per straight-line metre (path = TORTUOSITY x straight); blocked "
                                      "share reported only (percolation not enforced in the engine)")
        else:
            card["under"] = None
        out[name] = card
    meta = dict(source="docs/scouting/FLEET_2026-12-06.md (W19) via optsearch/world/flight.py; W20 12-06",
                convention="mission = Wh x kappa x (1 - reserve 0.2) at capacity factor 1; reach = out-and-back radius",
                world_wind_limit_ms=CO.WIND_LIMIT, wind_at="flight altitude (WIND_ABOVE_FRAC x u100)")
    p = os.path.join(os.path.dirname(__file__), "..", "fleet", "classes.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(dict(_meta=meta, **out), open(p, "w"), indent=1, default=float)
    print(f"{'cls':5} {'hover':>6} {'best':>6} {'J/m_u':>6} {'R_u km':>6} {'J/m_a':>6} {'R_a km':>6} {'vs':>5} "
          f"{'haz/km':>6} {'block%':>6} {'$':>7} {'wind':>9}")
    for k, cd in out.items():
        en, u, a = cd["endurance"], cd["under"], cd["above"]
        h = en.get("mission_hover_min") or en.get("mission_loiter_min")
        b = en.get("mission_best_min") or en.get("mission_cruise_min")
        um = u["median_over_sites"] if u else {}
        f = lambda x, fmt: (fmt % x) if x is not None else "-"
        print(f"{k:5} {f(h, '%6.1f')} {f(b, '%6.1f')} {f(um.get('j_per_m_median'), '%6.0f')} "
              f"{f(um.get('reach_km_out_back'), '%6.2f')} {f(a and a['j_per_m'], '%6.0f')} "
              f"{f(a and a['reach_km_out_back'], '%6.1f')} {f(um.get('v_safe_median'), '%5.2f')} "
              f"{f(um.get('hazard_per_km_median'), '%6.2f')} {f(um.get('blocked_share') and 100 * um['blocked_share'], '%6.2f')} "
              f"{f(cd['price_usd'], '%7.0f')} {cd['wind_launch_ms']:4.1f}/{cd['wind_recall_ms']:4.1f}")


if __name__ == "__main__":
    main()
