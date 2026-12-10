"""C4 profile presets are additive: the default motion regimes are bitwise unchanged (golden hashes taken before the
presets were added, 2026-12-05)."""
import hashlib
from optsearch.f0.params import MOTION, MotionParams, PROFILES
from optsearch.f0.motion import simulate_tracks, kernel_q

GOLD = {
    "hashimoto": ("f9b9f173f502ce2d11e382ec7a62afb1a1d3bb8030b71c46f83461781c8b073f",
                  "74692422888636954790fa19a5a830fb709db3d349c569b95ab63294c8e564e0"),
    "fast": ("a289a5dc01722d9c3f207a85a48cf0f53249b657c95ffeae7cf1f1187cb71405",
             "14d6f51c8254733cd8a263bf24d75e4f9fb71f4814a7f60144fdcbf7a3249f27"),
}


def test_defaults_unchanged():
    assert MOTION["static"] == MotionParams(mobile=False)
    assert MOTION["hashimoto"] == MotionParams(mobile=True)
    assert MOTION["fast"] == MotionParams(mobile=True, v_move_m=60.0, heading_sd=0.4, p_move_rest=1 / 40.0,
                                          p_rest_move=1 / 20.0, p_stop=1 / 720.0, p_start_moving=0.5)


def test_defaults_bitwise():
    for m, (h_tr, h_q) in GOLD.items():
        pos, st = simulate_tracks(MOTION[m], 120, 500, 0)
        assert hashlib.sha256(pos.tobytes() + st.tobytes()).hexdigest() == h_tr, m
        assert hashlib.sha256(kernel_q(MOTION[m], 120, n=2000).tobytes()).hexdigest() == h_q, m


def test_presets_registered_and_mobile():
    for k, mp in PROFILES.items():
        assert MOTION[k] is mp and mp.mobile and 18.0 <= mp.v_move_m <= 84.0
