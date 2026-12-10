"""F2 (W13, 12-06): the flight model against real under-canopy flight data. Run:
    PYTHONPATH=. pytest -q optsearch/tests/test_flight_validation.py

Real data (all public; numbers copied here so the test needs no download):
  K25  Karhunen et al. 2025, arXiv 2512.14340v3: 1.875 kg quad, Livox Mid-360, FAST-LIO2/IPC, 60 m goal flights at
       1-1.5 m AGL in boreal plots of ~1040 (medium) and ~2220 (difficult) trees/ha. Table 3 (speeds), Table 4 and the
       per-flight tables (failures, end points -> exposure). Its Table 1 surveys other forest flights (Han 2025:
       500 trees/ha, 5 m/s target, 3.7 m/s flown; Karjalainen 2025: 2000 trees/ha, 8/9 flights of 42 m at 1 m/s).
  LIU  Liu et al. RA-L 2022 (arXiv 2109.06479) Table I: XY drift on a 1.1 km loop, 3.93 m SLOAM+VIO, 7.92 m VIO.
  FV   ForVis, Kiani et al. arXiv 2609.35482 Table I: under-canopy manual flights 58-94 m, mean 1.37-2.42 m/s
       (path / duration), max 3.55-7.01 m/s.
  ZH   Zhou et al. Sci. Robot. 2022 data_benchmark.zip (bamboo, formation, tracking logs; W13 scripts): flying speed
       median 0.83-1.0 m/s (planner cap ~1 m/s), no collisions, raw VIO vs corrected odometry 0.6-5.2 % of path.
"""
import math

import numpy as np
import pytest
from scipy.stats import poisson

from optsearch.world import flight as F

K25_MED = (0.104, 0.18)      # stems / m^2, QMD m (QMD not reported: ASSUMED for spruce at that density)
K25_DIF = (0.222, 0.13)
# optimized system, (forest, target m/s): (tree + NaN + unstable events, flown metres from per-flight tables)
K25_CELLS = {("med", 1.0): (0, 812.0), ("med", 2.0): (1, 912.0), ("dif", 1.0): (0, 963.0), ("dif", 2.0): (5, 737.0)}


def _vs(f):
    return float(F.v_safe(*(K25_MED if f == "med" else K25_DIF)))


def test_safe_speed_brackets_karhunen_outcomes():
    # medium plot: 2 m/s target flown with 1/15 safety failures -> v_safe should sit at or above ~2 m/s;
    # difficult plot: 2 m/s failed 10/15 (5 safety), 1 m/s 15/15 -> v_safe between 1 and 2 m/s.
    assert 2.0 <= _vs("med") <= 3.5
    assert 1.0 <= _vs("dif") < 2.0
    assert abs(_vs("med") - F.V_SAFE_REF) < 0.05          # hazard reference forest is the K25 medium plot


def test_safe_speed_vs_published_density_survey():
    # K25 Table 1: Han 2025 flew 3.7 m/s (5 m/s target) at 500 trees/ha; ZH ~0.9 m/s without collisions in dense bamboo
    vs500 = float(F.v_safe(0.05, 0.25))
    assert 3.0 <= vs500 <= 5.0
    dens = np.array([0.02, 0.05, 0.1, 0.2, 0.4])
    assert np.all(np.diff(F.v_safe(dens, 0.2)) < 0)          # denser -> slower


def test_realized_speed_matches_karhunen_table3():
    # flying speed / target: 0.80 (med 1), 0.74 (med 2), 0.74 (dif 1), 0.66 (dif 2); ranges per cell from Table 3
    rng = {("med", 1.0): (0.70, 0.84), ("med", 2.0): (1.23, 1.58), ("dif", 1.0): (0.62, 0.79), ("dif", 2.0): (1.06, 1.56)}
    for (f, v), (lo, hi) in rng.items():
        assert lo <= float(F.realized_speed(v, _vs(f))) <= hi, (f, v)
    assert F.TORT_REAL[0] <= 1.1 <= F.TORT_REAL[1]           # engine TORTUOSITY


def test_hazard_level_fits_karhunen_failures():
    exp_tot = obs_tot = 0.0
    for (f, v), (k, metres) in K25_CELLS.items():
        vs = _vs(f)
        lam = float(F.hazard_per_m(min(v, vs), vs)) * metres
        exp_tot += lam; obs_tot += k
        p = min(poisson.cdf(k, lam), poisson.sf(k - 1, lam))  # two-sided tail
        assert p > 0.05, (f, v, k, lam)
    assert abs(exp_tot - obs_tot) < 0.5                       # MLE: expected total = observed total


def test_hazard_consistent_with_other_flights():
    # Karjalainen 2025 (K25 Table 1): 1 failure in 9 x 42 m at 1 m/s, 2000 trees/ha
    vs = float(F.v_safe(0.2, 0.13))
    lam = float(F.hazard_per_m(1.0, vs)) * 9 * 42
    assert poisson.sf(0, lam) > 0.05 and poisson.cdf(1, lam) > 0.05
    # ForVis offline VIO failures under canopy (state estimation only) must be below the total hazard at ~1.7 m/s
    assert F.hazard_per_m(1.7, F.V_SAFE_REF) > 1.2e-4


def test_dev_forest_safe_speed_in_real_envelope():
    import sys
    sys.path.insert(0, "results/scripts")
    try:
        from _pool import _site
        from optsearch.world import stems
        s = _site("E2b_olympic")
    except Exception as e:                                   # pragma: no cover - worldpack missing
        pytest.skip(f"site not available: {e}")
    n, d = stems.cell_obstacles(s.cells, rd=stems.rd_for(s.meta))
    f = (s.cells["cover"] > 0.7) & (n > 0)
    med = float(np.median(F.v_safe(n, d)[f]))
    # 330 stems/ha (+ understorey): between K25 medium (2.6) and Han's 500/ha flight (3.7 flown); ForVis manual
    # under-canopy max speeds 3.55-7.01 m/s, means 1.37-2.42 m/s
    assert 2.6 <= med <= 4.5
    assert F.realized_speed(2.0, med) <= 2.42                 # realized flying speed inside the ForVis mean range


def test_drift_fraction_and_growth():
    # LIU Table I XY column: 0.36 % (SLOAM+VIO) - 0.72 % (VIO); the platform is lidar + VIO
    assert 0.0036 <= F.DRIFT_FRAC <= 0.0072
    # the engine process with direction persistence DRIFT_CORR_M: mean |error| after the 1.1 km loop within LIU XY
    rng = np.random.default_rng(0)
    L, tort, n = 1100.0, 1.1, 20000
    legs = [F.DRIFT_CORR_M] * int(L // F.DRIFT_CORR_M) + [L % F.DRIFT_CORR_M]
    e = np.zeros((n, 2))
    for leg in legs:
        a = rng.uniform(0, 2 * np.pi, n)
        e += F.DRIFT_FRAC * tort * leg * np.c_[np.cos(a), np.sin(a)]
    assert 3.93 <= float(np.linalg.norm(e, axis=1).mean()) <= 7.92
    # short flights: linear (bias-like) growth as in the ZH logs; camera-only VIO (ZH median 2.6 %, FV 1.9-3.1 %)
    # is the upper end of the sweep, not the default
    assert F.DRIFT_FRAC < 0.019


def test_energy_and_endurance():
    for af, end in ((F.AF, 14.5), (F.AIRFRAME_B, 21.8)):
        sm = F.summary(af)
        assert abs(sm["endurance_hover_min"] - end) < 0.2
        P = F.power_w(np.array([0.0, 1.0, 2.0, 3.0]), af)
        assert np.all(np.abs(P / P[0] - 1) < 0.02)           # under-canopy speeds cost ~hover power
        # momentum theory: ideal hover power of 4 x 7-inch rotors; overall FM x drive efficiency must be < 0.65
        T = af.mass_kg * F.G
        p_ideal = math.sqrt(T ** 3 / (2 * af.rho_air * 4 * math.pi * (0.0889 ** 2)))
        assert 0.4 < p_ideal / (P[0] - af.p_avionics_w) < 0.65
    # energy per straight-line metre at 2 m/s commanded in a K25-medium forest: realized speeds raise it ~1.35x
    vs = _vs("med")
    j_engine = float(F.power_w(2.0)) / (2.0 / 1.1)
    j_real = float(F.power_w(F.realized_speed(2.0, vs))) / (float(F.realized_speed(2.0, vs)) / 1.1)
    assert 1.25 < j_real / j_engine < 1.45


def test_compute_load_couples_into_safe_speed():
    # owner #21: heavier compute -> longer processing latency (M/M/1) -> lower safe speed -> higher hazard
    n, d = 0.035, 0.35                                        # dev-forest median (330 stems/ha, QMD 0.35-0.49)
    v_on, v_off = float(F.v_safe(n, d, det_on=1.0)), float(F.v_safe(n, d, det_on=0.0))
    assert v_on < v_off
    sat = F.NavStack(rho_nav=0.9, rho_det=0.3)                # utilisation capped at 0.97
    v_sat = float(F.v_safe(n, d, nav=sat))
    assert v_sat < 0.75 * v_on
    assert max(v_on, v_off) < 7.0                             # 7 m/s is beyond the braking rule in forest at any load
    assert F.hazard_per_m(min(7.0, v_sat), v_sat) == pytest.approx(F.hazard_per_m(v_on, v_on))  # capped at v_safe
    assert F.hazard_per_m(min(3.0, v_sat), v_sat) > 1.5 * F.hazard_per_m(3.0, v_on)
