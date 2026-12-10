"""Behaviour proposal (world/behavior.py): sourced tables reproduce, fits are consistent, weather moves hazards the
right way, and the state machine is deterministic per seed."""
import math

import numpy as np

from optsearch.world import behavior as B

H = B.CATS["hiker"]


def test_hiker_ring_matches_koester_p184():
    x, F = B.ring_quantiles(H, "mtn")
    assert tuple(x[1:5]) == (1.1, 3.1, 5.8, 18.3)
    assert np.allclose(B.ring_cdf(H, [1.1, 3.1, 5.8, 18.3]), [.25, .5, .75, .95])
    r = B.sample_ring_km(np.random.default_rng(0), H, "mtn", size=20000)
    assert abs(np.median(r) - 3.1) < 0.15


def test_flat_used_when_no_mountain_ring():
    p = B.CATS["runner"]
    assert np.isclose(B.ring_cdf(p, 2.6, "mtn"), 0.5)


def test_mobility_fit_reproduces_hiker_quantiles():
    p0, k, lam = B.mobility_params(H)
    assert p0 == 0.25 and 0.5 < k < 3
    F = lambda t: p0 + (1 - p0) * (1 - math.exp(-(t / lam) ** k))
    assert abs(F(3) - 0.50) < 0.03 and abs(F(6) - 0.75) < 0.05 and abs(F(14) - 0.95) < 0.04


def test_mix_weights():
    w = B.mix_weights()
    assert abs(sum(w.values()) - 1) < 1e-9 and min(w.values()) > 0
    assert max(w, key=w.get) == "hiker" and w["hunter"] > w["despondent"] > w["dementia"]
    cats = [B.draw_category(np.random.default_rng(i)) for i in range(400)]
    assert 0.25 < cats.count("hiker") / 400 < 0.45


def test_survival_time_anchors_and_monotone():
    for T, st in ((-30, 1.8), (-20, 2.5), (-10, 4.1)):            # Tikuisis 1995, nude
        assert abs(B.survival_time_h(T, 0.0) - st) / st < 0.05
    assert math.isinf(B.survival_time_h(10, 0.0)) and math.isinf(B.survival_time_h(0, 1.0))
    assert B.survival_time_h(-15, 1.0) > B.survival_time_h(-15, 0.5) > B.survival_time_h(-20, 0.5)
    # CESM -15 C, 60-70 y female (scale 0.53): 1.0 clo median 5.6 h
    assert abs(0.53 * B.survival_time_h(-15, 1.0) - 5.6) < 0.6


def _subj(cat="hiker", **kw):
    s = B.State(category=cat, responsive=True, evading=False, night_traveller=False, frailty=1.0)
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_darkness_and_rain_raise_hazards():
    day, night = B.Hour(15, sun_elev=30), B.Hour(15, sun_elev=-10)
    s = _subj(moving_h=1.0)
    assert B.hazards(H, night, s)["stop"] > 10 * B.hazards(H, day, s)["stop"]
    s.night_traveller = True
    assert B.hazards(H, night, s)["stop"] < 2 * B.hazards(H, day, s)["stop"]
    assert B.hazards(H, B.Hour(15, precip_mm_h=3.0), s)["shelter"] > 0 == B.hazards(H, day, s)["shelter"]
    paused = _subj(moving=False, pause="night")
    assert B.hazards(H, night, paused)["start"] == 0 < B.hazards(H, day, paused)["start"]


def test_cold_wet_still_vs_warm():
    cold = B.Hour(0, sun_elev=-10, precip_mm_h=3.0, season="leaf_off")
    still_wet = _subj(moving=False, wet=True)
    hz = B.hazards(H, cold, still_wet)
    assert hz["immobile"] > hz["unresponsive"] > 0
    assert B.hazards(H, B.Hour(20), _subj(moving=False, wet=True))["immobile"] == 0
    assert B.cold_dose_rate_per_h(H, cold, _subj(moving=True, wet=True)) < B.cold_dose_rate_per_h(H, cold, still_wet)


def test_dementia_overnight_cold_rain_becomes_immobile():
    p = B.CATS["dementia"]
    rng = np.random.default_rng(1)
    s = _subj("dementia", moving=False, exhausted=True, frailty=p.cold_frailty * B.FRAILTY_MEDIAN)
    hours = [B.Hour(1.0, sun_elev=-20, precip_mm_h=2.0, season="leaf_off")] * 30
    s, tr = B.run(p, hours, rng, s=s)
    assert s.wet and s.immobile and s.unresponsive
    assert not B.can_respond(s)
    hs, _ = B.run(H, [B.Hour(20.0, sun_elev=40)] * 30, rng, s=_subj())
    assert hs.cold_dose == 0 and not hs.immobile


def test_visibility_speed_and_shelter_cell():
    s = _subj(moving=False, sheltered=True)
    assert B.visibility_factor(s) == B.SHELTER_VIS
    s.signalling = True
    assert B.visibility_factor(s) == 1.0
    m = _subj(moving_h=10.0)
    assert B.speed_multiplier(H, B.Hour(15, sun_elev=-5), m) < B.speed_multiplier(H, B.Hour(15), m) < 1
    assert B.speed_multiplier(H, B.Hour(15), _subj(moving=False)) == 0
    kap = np.ones((9, 9)); kap[5, 3] = 0.05
    assert B.shelter_cell(kap, 4, 4) == (5, 3)


def test_p_alive_steps_and_fallback():
    assert B.p_alive(H, 3) == .97 and B.p_alive(H, 30) == .76 and B.p_alive(H, 500) == .49
    assert B.p_alive(B.CATS["child_4_6"], 30) == H.survival[1]     # n = 8 < 10 -> hiker row


def test_wet_bulb_stull_check_value():
    assert abs(B.stull_wet_bulb(20.0, 50.0) - 13.7) < 0.1        # Stull 2011 worked example


def test_deterministic_per_seed():
    def go(seed):
        rng = np.random.default_rng(seed)
        s = B.draw_subject(rng)
        hours = [B.Hour(5 + i % 10, sun_elev=40 - 8 * i, precip_mm_h=1.0 if i % 5 == 0 else 0.0) for i in range(12)]
        return B.run(B.CATS[s.category], hours, rng, s=s)[1]
    assert go(3) == go(3)
