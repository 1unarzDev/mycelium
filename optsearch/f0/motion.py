"""Subject motion (F0) and the two tables the base / drones use to reason about it.

True motion (mobile): 3-state chain {moving, resting, stopped-for-good}; while moving, a correlated random walk at
v_move with heading diffusion. Static subjects never move. The base and drones do NOT see the true state; they use:
  q_t[t]            per-step probability that the subject crosses into each one of the 4 neighbouring 1 km regions
                    (Monte Carlo over the motion model, population mix at time t) -> region Markov kernel for beliefs;
  G[s, r, fb, age]  P(|X_{fix+age} - xhat| <= r_a[r]) for fix noise s in {hit, confirm}, fix-time bucket fb (30 min),
                    age in minutes (MC). Static: Rayleigh closed form, age-independent.
Both are public model knowledge (part of the scenario), not privileged state.
"""
import numpy as np
from .params import F0Params, MotionParams

FB_MIN = 30          # fix-time bucket width (min)


def simulate_tracks(mp: MotionParams, T: int, n: int, seed: int = 0):
    """Return positions (n, T+1, 2) in metres and states (n, T+1) for the mobile model."""
    rng = np.random.default_rng(seed)
    pos = np.zeros((n, T + 1, 2))
    st = np.where(rng.random(n) < mp.p_start_moving, 0, 1)
    states = np.zeros((n, T + 1), np.int8)
    states[:, 0] = st
    hd = rng.uniform(0, 2 * np.pi, n)
    for t in range(T):
        moving = st == 0
        hd = hd + rng.normal(0, mp.heading_sd, n)
        step = np.where(moving, mp.v_move_m, 0.0)
        pos[:, t + 1, 0] = pos[:, t, 0] + step * np.cos(hd)
        pos[:, t + 1, 1] = pos[:, t, 1] + step * np.sin(hd)
        u = rng.random(n)
        stop = (st < 2) & (u < mp.p_stop)
        u2 = rng.random(n)
        nst = st.copy()
        nst[(st == 0) & (u2 < mp.p_move_rest)] = 1
        nst[(st == 1) & (u2 < mp.p_rest_move)] = 0
        nst[stop] = 2
        st = nst
        states[:, t + 1] = st
    return pos, states


def kernel_q(mp: MotionParams, H: int, n: int = 20000, seed: int = 1, L_m: float = 1000.0):
    """q_t (H,) per-direction crossing probability per step for a 1 km region."""
    if not mp.mobile:
        return np.zeros(H, np.float32)
    pos, _ = simulate_tracks(mp, H, n, seed)
    dx = np.diff(pos[:, :, 0], axis=1)            # (n, H)
    q = np.maximum(dx, 0).mean(0) / L_m
    return q.astype(np.float32)


def g_table(p: F0Params, mp: MotionParams, n: int = 20000, seed: int = 2):
    """G (2, n_r, n_fb, H+1) float32."""
    H = p.H
    sigs = np.array([p.sig_hit_m, p.sig_conf_m])
    rs = np.array(p.r_a_m)
    n_fb = int(np.ceil(H / FB_MIN))
    G = np.zeros((2, len(rs), n_fb, H + 1), np.float32)
    if not mp.mobile:
        for si, s in enumerate(sigs):
            for ri, r in enumerate(rs):
                G[si, ri] = 1.0 - np.exp(-r ** 2 / (2 * s ** 2))
        return G
    rng = np.random.default_rng(seed)
    pos, _ = simulate_tracks(mp, 2 * H, n, seed)
    eps = rng.normal(0, 1, (n, 2))
    for fb in range(n_fb):
        f0 = fb * FB_MIN + FB_MIN // 2
        D = pos[:, f0:f0 + H + 1, :] - pos[:, f0:f0 + 1, :]            # (n, H+1, 2)
        for si, s in enumerate(sigs):
            d = np.linalg.norm(D + s * eps[:, None, :], axis=2)         # (n, H+1)
            for ri, r in enumerate(rs):
                G[si, ri, fb] = (d <= r).mean(0)
    return G


def net_speed_ms(mp: MotionParams, hours=(1, 2, 4, 8), n=20000):
    pos, _ = simulate_tracks(mp, int(max(hours) * 60), n, 3)
    return {h: float(np.linalg.norm(pos[:, h * 60], axis=1).mean() / (h * 3600)) for h in hours}
