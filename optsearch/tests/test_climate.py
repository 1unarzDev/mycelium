"""Tests for the proposed per-site climatology draw (world/climate.py). Run: PYTHONPATH=. pytest -q optsearch/tests/test_climate.py"""
import json
import math
import os

import numpy as np
import pytest

from optsearch.world import climate as K, conditions as C


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """synthetic site: 4 hours, each a distinct (season, period); one windy no-fly hour."""
    p = str(tmp_path_factory.mktemp("clim") / "hours.npz")
    s = "X/"
    arr = {s + "hour": np.arange(5, dtype=np.int32),
           s + "month": np.array([7, 7, 7, 1, 7], np.int8),
           s + "temp_c": np.array([25.0, 12.0, 8.0, -3.0, 30.0], np.float16),
           s + "cloud": np.array([10, 50, 90, 0, 0], np.uint8),
           s + "u100": np.array([3.0, 4.0, 5.0, 6.0, 20.0], np.float16),     # last: 0.63 x 20 > 10 -> no-fly
           s + "u10": np.ones(5, np.float16),
           s + "dir100_from": np.array([270, 180, 0, 90, 270], np.int16),
           s + "sw": np.array([800, 50, 0, 600, 900], np.int16),
           s + "is_day": np.array([1, 1, 0, 1, 1], np.int8),
           s + "sun_elev": np.array([60.0, 5.0, -20.0, 25.0, 60.0], np.float16),
           s + "morning": np.array([0, 1, 0, 1, 1], np.int8)}
    np.savez(p, meta_json=json.dumps({"X": {}}), **arr)
    return p


def test_no_site_is_conditions_draw():
    a = K.draw(np.random.default_rng(3), season="leaf_off")
    b = C.draw(np.random.default_rng(3), season="leaf_off")
    assert a.summary() == b.summary() and a.cloud == b.cloud and a.sun_excess == b.sun_excess


def test_samples_one_joint_hour_of_the_right_season_and_period(tiny):
    rng = np.random.default_rng(0)
    for _ in range(50):
        c = K.draw(rng, time_of_day="day", season="leaf_on", site_id="X", path=tiny)
        # only hour 0 qualifies: hour 4 is no-fly, hour 3 is leaf-off
        assert (c.temp_c, round(c.cloud, 2), c.wind_ms) == (25.0, 0.1, 3.0)
        assert 0.9 * 5 * math.sin(math.radians(60)) <= c.sun_excess <= 0.9 * 15 * math.sin(math.radians(60)) + 1e-9
    c = K.draw(rng, time_of_day="dawn", season="leaf_on", site_id="X", path=tiny)
    assert c.temp_c == 12.0
    c = K.draw(rng, time_of_day="night", season="leaf_on", site_id="X", path=tiny)
    assert c.temp_c == 8.0 and c.sun_excess == 0.0
    c = K.draw(rng, time_of_day="day", season="leaf_off", site_id="X", path=tiny)
    assert c.temp_c == -3.0
    with pytest.raises(ValueError):
        K.draw(rng, time_of_day="dawn", season="leaf_off", site_id="X", path=tiny)


def test_wind_direction_convention(tiny):
    # ERA5 270 deg = wind from the west = blowing towards +x (east), conditions' convention (rad, x east)
    c = K.draw(np.random.default_rng(1), time_of_day="day", season="leaf_on", site_id="X", path=tiny)
    assert abs(math.cos(c.wind_dir) - 1.0) < 1e-9
    h = K.sample_hour(np.random.default_rng(1), "X", "leaf_on", "dawn", path=tiny)   # from the south -> north (+y)
    assert abs(math.sin(h["wind_dir"]) - 1.0) < 1e-9


def test_fixed_arguments_are_held(tiny):
    c = K.draw(np.random.default_rng(2), time_of_day="day", season="leaf_on", site_id="X", path=tiny,
               temp_c=0.0, wind_ms=1.0, cloud=1.0)
    assert (c.temp_c, c.wind_ms, c.cloud, c.sun_excess) == (0.0, 1.0, 1.0, 0.0)


@pytest.mark.skipif(not os.path.exists(K.HOURS_NPZ), reason="results/world/site_climate_hours.npz not built")
def test_real_climatology_sanity():
    dev = ["E1a_smokies", "E1b_shenandoah", "E2a_ncascades", "E2b_olympic", "E5a_newriver", "E5b_columbia"]
    assert set(dev) <= set(K.sites())          # held-out sites are also present; their climate is not tested here
    rng = np.random.default_rng(0)
    for sid in dev:
        on = [K.draw(rng, time_of_day="day", season="leaf_on", site_id=sid).temp_c for _ in range(300)]
        off = [K.draw(rng, time_of_day="day", season="leaf_off", site_id=sid).temp_c for _ in range(300)]
        night = [K.draw(rng, time_of_day="night", season="leaf_on", site_id=sid).temp_c for _ in range(300)]
        assert np.median(on) > np.median(off) + 5 and np.median(on) > np.median(night)
        assert all(C.WIND_ABOVE_FRAC * K.draw(rng, season="leaf_off", site_id=sid).wind_ms <= C.WIND_LIMIT
                   for _ in range(200))


def test_sw_sun_model(tiny):
    c = K.draw(np.random.default_rng(4), time_of_day="day", season="leaf_on", site_id="X", path=tiny, sun_model="sw")
    assert 5 * 0.8 - 1e-9 <= c.sun_excess <= 15 * 0.8 + 1e-9          # hour 0: SW 800 W/m2
