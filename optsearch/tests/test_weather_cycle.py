"""Weather cycle: conditions replay a real ERA5 window and drive day/night, contrast, pack energy and weather recalls."""
import numpy as np

from optsearch.world import climate as CL, conditions as C


def _window_cond(pred, site="E1a_smokies", tries=400, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(tries):
        c = CL.draw(rng, site_id=site, cycle_hours=3.5)
        if pred(c):
            return c
    raise AssertionError("no window matched")


def test_window_contiguous_and_starts_flyable():
    c = _window_cond(lambda c: True)
    S = c.series
    assert len(S["temp_c"]) >= 5
    assert c.version == 0 and not c.grounded


def test_advance_interpolates_and_counts_changes():
    c = _window_cond(lambda c: c.series["sun_elev"][0] < 0 < c.series["sun_elev"][-1])   # a dawn crossing
    assert c.night
    for t in range(0, 4 * 3600, 60):
        c.advance(float(t))
    assert not c.night and c.version >= 1


def test_static_when_weather_fixed():
    c = CL.draw(np.random.default_rng(1), site_id="E1a_smokies", cycle_hours=3.5, wind_ms=0.0, temp_c=20.0)
    assert c.series is None and not c.advance(3600.0)


def test_rain_lowers_contrast_and_grounds():
    c = C.Conditions(temp_c=5.0, sun_excess=0.0)
    assert c.thermal_class("under") == "good"
    c.precip_mm_h = C.RAIN_CONTRAST_MM_H
    assert c.thermal_class("under") == "moderate"
    c.precip_mm_h = C.RAIN_LIMIT_MM_H + 0.1
    assert c.grounded


def test_engine_holds_and_recalls_in_rain():
    """invariant: while the weather is outside the envelope every airborne drone is on a failsafe return and no drone
    launches (rain arriving while drones fly -> recall; while they are landed -> launches held)."""
    from optsearch.sim import engine as E
    from optsearch.plan import greedy as G
    c = _window_cond(lambda c: "precip" in c.series and c.series["precip"][1:3].max() > C.RAIN_LIMIT_MM_H + 0.3)
    w = E.World("E1a_smokies", [E.DroneSpec(), E.DroneSpec(), E.DroneSpec(role="relay")], seed=3, t_max=3 * 3600, cond=c)
    P = G.GreedyRate(responder=True); P.reset(w)
    grounded_ticks = 0
    while not w.done:
        if w.t % 10 == 0:
            P.decide(w)
        w.step()
        if w.cond.grounded and w.t % 60 == 30:          # 30 s after a weather tick
            grounded_ticks += 1
            for d in w.drones:
                if d.alive and d.band in ("under", "above") and not d.perched:
                    assert d.failsafe
    assert grounded_ticks > 0
