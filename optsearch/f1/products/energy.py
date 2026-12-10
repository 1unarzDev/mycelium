"""Speed-dependent multirotor power (Zeng, Xu & Zhang 2019 rotary-wing form, flat-plate parasite term) for the 2 kg
class (plan 2.4). The battery is sized so that endurance at 15 m/s = 40 min: that is F0's ASSUMPTION carried over, not
an external anchor. Hover endurance, best-range and minimum-power speeds are outputs (reported in SIM-F1-bench)."""
import math
import numpy as np


def power_w(v, p1):
    W = p1.mass_kg * 9.81
    A = p1.n_rotor * math.pi * p1.rotor_r_m ** 2
    v0 = math.sqrt(W / (2 * p1.rho_air * A))
    Pi = W * v0 / p1.fm
    P0 = p1.profile_frac * Pi
    v = np.asarray(v, float)
    ind = Pi * np.sqrt(np.maximum(np.sqrt(1 + v ** 4 / (4 * v0 ** 4)) - v ** 2 / (2 * v0 ** 2), 0.0))
    return P0 * (1 + 3 * v ** 2 / p1.u_tip ** 2) + ind + 0.5 * p1.rho_air * p1.cd_area_m2 * v ** 3


def summary(p1):
    vs = np.linspace(0.0, 25.0, 2501)
    P = power_w(vs, p1)
    Pc = float(power_w(p1.v_cruise, p1))
    E_j = Pc * p1.endurance_cruise_min * 60.0
    i_br = int(np.argmin(P[1:] / vs[1:])) + 1
    return dict(P_hover_w=float(P[0]), P_cruise_w=Pc, battery_wh=E_j / 3600.0, v_best_range=float(vs[i_br]),
                v_min_power=float(vs[int(np.argmin(P))]), endurance_hover_min=E_j / P[0] / 60.0,
                endurance_slow_min=E_j / float(power_w(p1.v_slow, p1)) / 60.0,
                endurance_best_range_min=E_j / P[i_br] / 60.0, endurance_min_power_min=E_j / P.min() / 60.0,
                range_cruise_km=p1.endurance_cruise_min * 60 * p1.v_cruise / 1000.0,
                range_best_km=E_j / P[i_br] * vs[i_br] / 1000.0)


def drain_rel(v, p1):
    """Energy per minute at speed v in units of 'minutes at cruise' (F0's energy unit)."""
    return np.asarray(power_w(v, p1)) / float(power_w(p1.v_cruise, p1))


def climb_rel(dh_m, p1):
    """Climb energy for dh (m, >0 only) in cruise-minutes."""
    return p1.mass_kg * 9.81 * np.maximum(dh_m, 0.0) / p1.eta_climb / (float(power_w(p1.v_cruise, p1)) * 60.0)
