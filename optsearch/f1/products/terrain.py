"""Terrain-aware subject motion (plan 2.5): fields, numpy reference agent, speed calibration, public block kernel.

Fields come from the WorldPack outer rasters (100 m, whole 40 km tile, IPP frame): DEM, slope, water, WorldCover class,
distance to trail/road and to drainage. One minute per step (F0's dt). Activity chain = F0's MotionParams (moving /
resting / stopped); each mobile subject also carries one strategy:
  0 random walk (F0's correlated walk)   1 route travel (towards / along trails and roads)   2 direction travel
  3 drainage following (downhill)        4 view enhancing (uphill; stops on a flat top)      5 staying put
The mix weights (F1Params.strat_mix) are ASSUMPTIONS until B3 is matched. Speed = v_move * scale * Tobler(directional
slope) / Tobler(0) * vegetation factor; water and slopes > 45 deg are barriers. `scale` is calibrated so that mean net
displacement at 2 h equals F0's profile (so F0 vs F1 differences come from shape, not speed).
The env (env.py) runs the same rules in JAX; tests compare the two in distribution.
"""
import math
import numpy as np

NSTRAT = 6


def fields(z):
    """Static motion fields (float32, (400, 400), row 0 = north) from a WorldPack npz dict."""
    dem = z["dem"].astype(np.float64)
    gy_, gx_ = np.gradient(dem, 100.0)              # d/drow (southwards), d/dcol (eastwards)
    gx, gy = gx_, -gy_                              # east, north components of grad z
    route = np.minimum(z["dist_trail"], z["dist_road"]).astype(np.float64)
    ry_, rx_ = np.gradient(route, 100.0)
    wc = z["wc_class"]
    veg = np.where(wc == 10, 0.7, np.where(np.isin(wc, (20, 30, 90, 95)), 0.85, 1.0))
    barrier = z["water"].astype(bool) | (z["slope"] > 45.0)
    return dict(gx=gx.astype(np.float32), gy=gy.astype(np.float32), rx=rx_.astype(np.float32),
                ry=(-ry_).astype(np.float32), route=route.astype(np.float32), veg=veg.astype(np.float32),
                barrier=barrier, n=dem.shape[0])


def idx(F, x_km, y_km):
    """IPP-frame km -> (row, col) on the 100 m outer grid (IPP at the centre of cell 200, 200)."""
    col = np.clip(np.floor((x_km + 20.05) / 0.1).astype(np.int64), 0, F["n"] - 1)
    row = np.clip(np.floor((20.05 - y_km) / 0.1).astype(np.int64), 0, F["n"] - 1)
    return row, col


def tobler_rel(s):
    return np.exp(-3.5 * np.abs(s + 0.05)) / math.exp(-3.5 * 0.05)


def desired_heading(F, st, x, y, hd, rng, mp):
    r, c = idx(F, x, y)
    n = len(x)
    out = hd + rng.normal(0, mp.heading_sd, n)                         # 0: random walk
    gx, gy = F["gx"][r, c], F["gy"][r, c]
    gn = np.hypot(gx, gy) + 1e-9
    rx, ry = F["rx"][r, c], F["ry"][r, c]
    rn = np.hypot(rx, ry) + 1e-9
    wr = np.clip(F["route"][r, c] / 100.0, 0.0, 1.0)
    vx = wr * (-rx / rn) + (1 - wr) * np.cos(hd)
    vy = wr * (-ry / rn) + (1 - wr) * np.sin(hd)
    h1 = np.arctan2(vy, vx) + rng.normal(0, 0.2, n)
    h2 = hd + rng.normal(0, 0.1, n)
    h3 = np.arctan2(0.5 * (-gy / gn) + 0.5 * np.sin(hd), 0.5 * (-gx / gn) + 0.5 * np.cos(hd)) + rng.normal(0, 0.3, n)
    h4 = np.arctan2(0.5 * (gy / gn) + 0.5 * np.sin(hd), 0.5 * (gx / gn) + 0.5 * np.cos(hd)) + rng.normal(0, 0.3, n)
    out = np.select([st == 1, st == 2, st == 3, st == 4], [h1, h2, h3, h4], out)
    flat_top = (st == 4) & (gn < 0.02)
    return out, flat_top


def step(F, x, y, hd, act, strat, rng, mp, scale):
    """One minute for arrays of agents (x, y in km). act: 0 moving, 1 resting, 2 stopped. Returns new arrays."""
    n = len(x)
    hd2, flat_top = desired_heading(F, strat, x, y, hd, rng, mp)
    moving = (act == 0) & (strat != 5)
    r, c = idx(F, x, y)
    s_dir = F["gx"][r, c] * np.cos(hd2) + F["gy"][r, c] * np.sin(hd2)
    on_route = F["route"][r, c] < 25.0
    v = mp.v_move_m / 1000.0 * scale * tobler_rel(s_dir) * np.where(on_route, 1.0, F["veg"][r, c])
    nx, ny = x + np.where(moving, v, 0.0) * np.cos(hd2), y + np.where(moving, v, 0.0) * np.sin(hd2)
    r2, c2 = idx(F, nx, ny)
    blocked = F["barrier"][r2, c2] & moving
    nx, ny = np.where(blocked, x, nx), np.where(blocked, y, ny)
    hd2 = np.where(blocked, hd2 + rng.choice([-1.0, 1.0], n) * math.pi / 2, hd2)
    u = rng.random((2, n))
    a2 = act.copy()
    a2[(act == 0) & (u[0] < mp.p_move_rest)] = 1
    a2[(act == 1) & (u[0] < mp.p_rest_move)] = 0
    a2[(act < 2) & (u[1] < mp.p_stop)] = 2
    a2[flat_top & (act == 0)] = 2
    return nx, ny, hd2, a2


def init_agents(n, rng, mp, p1, x=None, y=None):
    strat = rng.choice(NSTRAT, n, p=np.asarray(p1.strat_mix) / np.sum(p1.strat_mix))
    act = np.where(rng.random(n) < mp.p_start_moving, 0, 1)
    act = np.where(strat == 5, 2, act)
    return strat, act, rng.uniform(0, 2 * math.pi, n)


def simulate(F, x, y, T, mp, p1, scale, seed=0, record_every=1):
    rng = np.random.default_rng(seed)
    n = len(x)
    strat, act, hd = init_agents(n, rng, mp, p1)
    xs = [x.copy()]
    ys = [y.copy()]
    for t in range(T):
        x, y, hd, act = step(F, x, y, hd, act, strat, rng, mp, scale)
        if (t + 1) % record_every == 0:
            xs.append(x.copy())
            ys.append(y.copy())
    return np.stack(xs, 1), np.stack(ys, 1)


def f0_net_disp_km(mp, hours=(1, 2, 4, 8), n=20000):
    from optsearch.f0.motion import simulate_tracks
    pos, _ = simulate_tracks(mp, int(max(hours) * 60), n, 3)
    return {h: float(np.linalg.norm(pos[:, h * 60], axis=1).mean() / 1000.0) for h in hours}


def calibrate_scale(F, starts_xy, mp, p1, n=4000, seed=5, iters=4):
    """Scale so that mean net displacement at 2 h = F0's (same activity chain)."""
    target = f0_net_disp_km(mp)[2]
    sc = 1.0
    for _ in range(iters):
        X, Y = simulate(F, starts_xy[:n, 0].copy(), starts_xy[:n, 1].copy(), 120, mp, p1, sc, seed)
        dnet = float(np.hypot(X[:, -1] - X[:, 0], Y[:, -1] - Y[:, 0]).mean())
        sc *= target / max(dnet, 1e-6)
    X, Y = simulate(F, starts_xy[:n, 0].copy(), starts_xy[:n, 1].copy(), 480, mp, p1, sc, seed + 1)
    got = {h: float(np.hypot(X[:, h * 60] - X[:, 0], Y[:, h * 60] - Y[:, 0]).mean()) for h in (1, 2, 4, 8)}
    return sc, dict(target_km=f0_net_disp_km(mp), f1_km=got)


# ---------------------------------------------------------------- public block kernel (250 m tile lattice)
LB = 160            # 40 km / 250 m


def blk_tile(x_km, y_km):
    """Tile-wide 250 m lattice nested in F0's 1 km regions (region edges at -20.05 + k km)."""
    col = np.clip(np.floor((x_km + 20.05) / 0.25).astype(np.int64), 0, LB - 1)
    row = np.clip(np.floor((20.05 - y_km) / 0.25).astype(np.int64), 0, LB - 1)
    return row * LB + col


def stencil(F, mp, p1, scale, n_agents=20000, T=480, seed=7):
    """Moving-only transition stencil per tile block: K[b, 9] over offsets (dr, dc) in {-1,0,1}^2 (row-major), from
    agents seeded uniformly over the tile with the strategy mix, every step forced 'moving' (strategies 0-4).
    Returns K (LB*LB, 9) float32 (rows sum to 1; blocks never visited get the identity)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-19.9, 19.9, n_agents)
    y = rng.uniform(-19.9, 19.9, n_agents)
    strat, act, hd = init_agents(n_agents, rng, mp, p1)
    strat = np.where(strat == 5, 0, strat)
    cnt = np.zeros((LB * LB, 9), np.float64)
    b = blk_tile(x, y)
    for t in range(T):
        x, y, hd, _ = step(F, x, y, hd, np.zeros(n_agents, np.int64), strat, rng, mp, scale)
        b2 = blk_tile(x, y)
        dr = np.clip(b2 // LB - b // LB, -1, 1)
        dc = np.clip(b2 % LB - b % LB, -1, 1)
        np.add.at(cnt, (b, (dr + 1) * 3 + (dc + 1)), 1.0)
        b = b2
    tot = cnt.sum(1, keepdims=True)
    K = np.where(tot > 0, cnt / np.maximum(tot, 1), 0.0)
    K[tot[:, 0] == 0, 4] = 1.0
    return K.astype(np.float32)


def moving_fraction(mp, p1, T=480, n=200000, seed=11):
    """Population share moving at each minute (activity chain + stay-put share), t = 0..T."""
    rng = np.random.default_rng(seed)
    strat, act, _ = init_agents(n, rng, mp, p1)
    out = np.zeros(T + 1)
    for t in range(T + 1):
        out[t] = np.mean(act == 0)
        u = rng.random((2, n))
        a2 = act.copy()
        a2[(act == 0) & (u[0] < mp.p_move_rest)] = 1
        a2[(act == 1) & (u[0] < mp.p_rest_move)] = 0
        a2[(act < 2) & (u[1] < mp.p_stop)] = 2
        act = a2
    return out


def propagate(p0, K, m):
    """Public prior on the tile lattice: p_{t+1} = (1 - m_t) p_t + m_t K^T p_t; mass leaving the tile is dropped
    (returned separately). p0 (LB*LB,), K (LB*LB, 9), m (T+1,). Returns P (T+1, LB*LB), lost (T+1,)."""
    T = len(m) - 1
    P = np.zeros((T + 1, LB * LB))
    lost = np.zeros(T + 1)
    p = p0.astype(np.float64).copy()
    rr, cc = np.divmod(np.arange(LB * LB), LB)
    for t in range(T + 1):
        P[t] = p
        if t == T:
            break
        q = np.zeros_like(p)
        for o in range(9):
            dr, dc = o // 3 - 1, o % 3 - 1
            r2, c2 = rr + dr, cc + dc
            ok = (r2 >= 0) & (r2 < LB) & (c2 >= 0) & (c2 < LB)
            mv = p * K[:, o]
            np.add.at(q, r2[ok] * LB + c2[ok], mv[ok])
            lost[t + 1] += m[t] * mv[~ok].sum()
        p = (1 - m[t]) * p + m[t] * q
    return P, lost
