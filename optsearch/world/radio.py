"""Link model through terrain and foliage at 915 MHz (SYSTEM.md §2 "Radio"). Replaces worldpack/linkmodel.py and fixes
its three bugs: (1) default frequency is the platform's 0.915 GHz, not 2.4; (2) canopy comes from the 1 m CHM along the
path, not a flat 20 m wherever tree_frac > 0.5; (3) foliage on a path whose woodland run touches both ends is counted
once (one run), never once per end.

Path loss PL = base + terrain diffraction + terminal woodland excess + interior canopy
  base     FSPL if a terminal is in woodland, else max(FSPL, plane earth 40 log d - 20 log h1 h2).
  terrain  Deygout (<= 3 edges, ITU-R P.526 J(nu)) over the DTM profile MINUS Deygout over the smooth (least-squares
           line) profile, floored at 0: the smooth-ground part is already in the base term (delta-Bullington idea,
           ITU-R P.526-16 §4.5 / P.452-17 §4.5.4).
  woodland ITU-R P.833-10 §2 A = A_m [1 - exp(-d gamma / A_m)] per woodland run touching a terminal (d = slant length
           of that run inside the canopy volume, from the 1 m CHM; inter-crown gaps shorter than `gap_m` are closed),
           + the measured near-ground penalty once per link with a terminal in woodland.
  interior canopy that touches no terminal: the smaller of the extra Deygout loss over canopy tops and the P.833
           excess through it (the field takes the easier route; never both).
Recalibrated 12-06 (W12, F1) against Bianco & Marrocco 2023 (IEEE TAP, arXiv 2303.12754): the old model applied plane
earth, Deygout over flat ground and the +13.2 dB penalty (itself derived vs FSPL) together, i.e. counted ground
proximity three times (23 dB over the measured median at 600 m, h_UAV = 3 m), and a single 1 m CHM gap split one
woodland run into two (2 A_m) plus knife edges over the canopy between them. Measured: path loss nearly independent
of UAV height (eta 0.12 dB/m, Table III) and no coherent component (Rician fit = Rayleigh, Table IV discussion), so no
two-ray ground term under canopy.
Fading: log-normal shadowing sigma per location pair; per-update fade; burst dropouts as a 2-state Markov chain.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

MODEL_VERSION = "w12-2026-12-06"   # bump on any change that alters path loss or p_up; use in on-disk link-table cache keys
C = 299792458.0
RE_EFF = 6371000.0 * 4.0 / 3.0


def fspl_db(d_m, f_ghz):
    return 20 * np.log10(np.maximum(d_m, 1.0) / 1000.0) + 20 * np.log10(f_ghz * 1000.0) + 32.45


def plane_earth_db(d_m, h1, h2):
    return 40 * np.log10(np.maximum(d_m, 1.0)) - 20 * np.log10(np.maximum(h1, 0.5) * np.maximum(h2, 0.5))


def j_nu(nu):
    v = nu - 0.1
    return np.where(nu > -0.78, 6.9 + 20 * np.log10(np.sqrt(v * v + 1) + v), 0.0)


def weissberger_db(depth_m, f_ghz):
    d = np.clip(depth_m, 0.0, 400.0)
    return np.where(d > 14, 1.33 * f_ghz ** 0.284 * d ** 0.588, 0.45 * f_ghz ** 0.284 * d)


# Near-ground penalty: Bianco & Marrocco 2023 Eq. (1) / Table III (PL = 10.69 + 41.9 log10 d - 0.12 h, 868 MHz, body-worn
# Rx at ~1.3 m in a 10 m poplar stand, UAV hovering at the edge at h = 3/10/30 m) minus this model (FSPL + P.833 on the
# same geometry, no penalty): median offset 12.2 dB over h = 3/10/30 m, d = 100-700 m, flat 10 m stand and 1 m CHM
# textures of three dev sites scaled to 10 m (per-height medians 6.9-15.0; W12 validation,
# optsearch/tests/test_radio_validation.py). Their PL already excludes body gain (-11 dBi) and polarization (-6.2 dB)
# taken at the 75 % CCDF (Eq. 3), so the true offset may be up to ~5 dB larger. Swept 6-18.
NEAR_GROUND_DB = 12.2
# Lateral-wave sensitivity variant (Foliage(lateral_db_dec=10, near_ground_db=LATERAL_NG_DB)): same fit with +10 dB/decade
# beyond P.833 saturation, rms 2.2 dB vs 1.6 dB for P.833 alone; it bounds the > 700 m extrapolation (beyond the data).
LATERAL_NG_DB = 8.5


@dataclass(frozen=True)
class Foliage:
    am_db: float = 26.5             # P.833-10 Table 1, mixed forest, 949 MHz (sweep 21.6-30.4 from Eq. 2 fits)
    gamma_db_m: float = 0.17        # P.833-10 Table 1, 949 MHz
    near_ground_db: float = NEAR_GROUND_DB   # NEAR_GROUND_DB above; applied once per link with a woodland end
    gap_m: float = 20.0             # CHM gaps shorter than this inside a woodland run do not end the run (inter-crown
                                    # gaps at 1 m CHM resolution; 1st Fresnel radius at 915 MHz is 3-9 m at 50-500 m).
                                    # ASSUMED (model resolution), swept 0-50
    model: str = "p833"             # "p833" | "weissberger"
    lateral_db_dec: float = 0.0     # sensitivity variant (not default): extra dB/decade of woodland depth beyond the P.833
                                    # saturation depth A_m/gamma (156 m), i.e. lateral-wave 40 log d beyond it as in Bianco's
                                    # gamma = 4.19 fit; P.833 alone gives 20 log d. Use 10 with near_ground_db = LATERAL_NG_DB

    def am(self, f_ghz):
        return self.am_db

    def excess(self, d_m, f_ghz):
        d = np.asarray(d_m, float)
        if self.model == "weissberger":
            return weissberger_db(d, f_ghz)
        am = self.am(f_ghz)
        a = am * (1.0 - np.exp(-d * self.gamma_db_m / am))
        if self.lateral_db_dec:
            ds = am / self.gamma_db_m
            a = a + self.lateral_db_dec * np.log10(np.maximum(d, ds) / ds)
        return a


@dataclass(frozen=True)
class Radio:
    name: str
    f_ghz: float
    ptx_dbm: float
    g_ant_dbi: float                # each end
    modes: tuple                    # ((goodput_bps, sensitivity_dbm), ...) best first
    sigma_db: float = 3.5           # shadowing (Sun & Matolak 2017 L-band hilly, 3.2-3.9)
    burst_db: float = 20.0          # extra loss in the Markov bad state (ASSUMED, swept; P.833 bursts up to 50 dB)
    p_gb: float = 0.02              # P(good -> bad) per second (ASSUMED)
    p_bg: float = 0.5               # P(bad -> good) per second (ASSUMED)
    margin_db: float = 3.0          # goodput(): a mode is used only if its budget closes with this margin (engine)
    step_fade_db: float = 2.0       # sd of the per-update fade the engine adds (sim/engine.py _links: normal(0, 2.0))

    @property
    def mapl(self):                 # most robust mode, no margin
        return self.ptx_dbm + 2 * self.g_ant_dbi - min(s for _, s in self.modes)

    @property
    def p_bad(self):                # stationary share of the burst state (2-state chain, any update cadence)
        return self.p_gb / (self.p_gb + self.p_bg)

    def p_up(self, pl_db):
        """P(link up) = exact expectation of the engine's link event (sim/engine.py _links): up iff goodput > 0, i.e.
        PL + shadow N(0, sigma) + fade N(0, step_fade) + burst_db * [bad] <= mapl - margin, with the burst state at its
        stationary share. Shadowing is per location pair and unknown to a planner, so it is integrated out here."""
        pl = np.asarray(pl_db, float)
        thr = self.mapl - self.margin_db
        sd = np.hypot(self.sigma_db, self.step_fade_db)
        return (1.0 - self.p_bad) * ndtr((thr - pl) / sd) + self.p_bad * ndtr((thr - self.burst_db - pl) / sd)

    def goodput(self, pl_db, margin_db=None):
        """bps of the fastest mode whose budget closes with margin (0 if none)."""
        margin_db = self.margin_db if margin_db is None else margin_db
        pl = np.asarray(pl_db, float)
        out = np.zeros_like(pl)
        for bps, sens in reversed(self.modes):
            ok = self.ptx_dbm + 2 * self.g_ant_dbi - sens - margin_db >= pl
            out = np.where(ok, bps, out)
        return out


# Radio tiers from datasheets (docs/scouting/PARAMS_2026-12-06.md §C, §5a).
# HaLow sensitivities carry the measured ~6 dB real-board penalty (ZHAW NRC7394 bench: -101 vs -107 dBm). HaLow goodput
# = PHY x 0.77 MAC efficiency (ZHAW iperf, 2.3 of 3.0 Mbit/s at 1 MHz MCS7); application goodput on commodity dongles is
# lower, 0.4-0.67 of the top PHY rate at 1 m (Xu et al. arXiv 2605.17349 Fig. 1: 1.6/4.2/9.1/13.0 Mbit/s at 1/2/4/8 MHz;
# MCS not reported) -> MAC efficiency swept 0.5-0.77.
# LoRa: datasheet sensitivity, NO board penalty (W12 12-06): SX1276 T-beam boards at SF7/125 decoded at 50 % packet
# delivery near -129 dBm on the ground and with a 1-3 dB higher noise floor on a UAV (-112.5 to -115 vs -115 to -117.5
# dBm) in the LoRa-SaR / UAV-LoRa avalanche datasets (Zenodo 13932869, 17339095; max-distance walks: PDR 0.84 at -125,
# 0.3-0.6 at -130 dBm); Bianco 2023 implies ~-131 dBm signal at the measured range edge. Datasheet -124 is therefore
# not optimistic for a UAV-borne SX126x; swept 0-6 dB penalty.
# Shadowing sigma 8.05 dB (Bianco 2023 sigma_SF), drawn once per location pair (spatially consistent); per-update fade
# 2 dB (engine); burst state +10 dB (no sub-GHz burst data: P.833 bursts are 38-42 GHz).
IMPL_DB = 6.0           # HaLow real-board penalty (ZHAW)
IMPL_LORA_DB = 0.0      # LoRa real-board penalty (avalanche datasets, above)
HALOW = Radio("halow", 0.915, 25.5, 2.0,
              ((0.77 * 4.3e6, -93.0 + IMPL_DB), (0.77 * 0.7e6, -103.0 + IMPL_DB), (0.77 * 0.15e6, -107.0 + IMPL_DB)),
              sigma_db=8.05, burst_db=10.0, p_gb=0.005, p_bg=0.3)
# LoRa SX1262: SF7/125 (hopping, 0.4 s dwell -> ~51 B packets) and SF12/500 (DTS). Goodput ~ payload / time on air.
LORA = Radio("lora", 0.915, 22.0, 2.0,
             ((51 * 8 / 0.1027, -124.0 + IMPL_LORA_DB), (20 * 8 / 0.330, -129.0 + IMPL_LORA_DB)),
             sigma_db=8.05, burst_db=10.0, p_gb=0.005, p_bg=0.3)
RADIOS = {"halow": HALOW, "lora": LORA}


class LinkModel:
    """Path loss between points on a Site (local coords, heights AGL)."""

    def __init__(self, site, foliage=Foliage(), step_m=2.0, merge_m=100.0):
        self.s, self.fol, self.step, self.merge = site, foliage, step_m, merge_m

    def path_loss(self, a_xy, a_agl, b_xy, b_agl, f_ghz=0.915, return_parts=False):
        a_xy = np.atleast_2d(np.asarray(a_xy, float)); b_xy = np.atleast_2d(np.asarray(b_xy, float))
        n = max(len(a_xy), len(b_xy))
        a_xy = np.broadcast_to(a_xy, (n, 2)); b_xy = np.broadcast_to(b_xy, (n, 2))
        a_agl = np.broadcast_to(np.asarray(a_agl, float), (n,)); b_agl = np.broadcast_to(np.asarray(b_agl, float), (n,))
        D = np.hypot(*(b_xy - a_xy).T)
        K = int(max(np.ceil(D.max() / self.step), 2))
        t = np.linspace(0.0, 1.0, K + 1)[None, :]                  # includes both ends
        x = a_xy[:, :1] + t * (b_xy[:, :1] - a_xy[:, :1])
        y = a_xy[:, 1:] + t * (b_xy[:, 1:] - a_xy[:, 1:])
        g = self.s.ground(x, y)
        can = self.s.canopy(x, y)
        za = g[:, 0] + a_agl; zb = g[:, -1] + b_agl
        d1 = t * D[:, None]
        zray = za[:, None] + t * (zb - za)[:, None]
        inside = (zray - g) < can                                    # ray inside the canopy volume
        if self.fol.gap_m > 0:                                       # close short inter-crown gaps
            idx = np.broadcast_to(np.arange(K + 1), inside.shape)
            prev = np.maximum.accumulate(np.where(inside, idx, -1), axis=1)
            nxt = np.minimum.accumulate(np.where(inside, idx, K + 1)[:, ::-1], axis=1)[:, ::-1]
            gap = (nxt - prev - 1) * (D / K)[:, None]
            inside = inside | ((prev >= 0) & (nxt <= K) & (gap < self.fol.gap_m))
        seg = np.sqrt(D ** 2 + (zb - za) ** 2) / K                   # slant length per sample
        # woodland runs touching terminal a / b (counted once if one run spans the whole path)
        run_a = np.cumprod(inside, axis=1)
        run_b = np.cumprod(inside[:, ::-1], axis=1)[:, ::-1]
        la = run_a.sum(1) * seg; lb = run_b.sum(1) * seg
        whole = run_a[:, -1] == 1
        lb = np.where(whole, 0.0, lb)
        term = (run_a == 1) | (run_b == 1)
        wood_end = (la > 0) | (lb > 0)
        fol = self.fol.excess(la, f_ghz) + self.fol.excess(lb, f_ghz)
        fol = fol + np.where(wood_end, self.fol.near_ground_db, 0.0)
        # diffraction: terrain (minus the smooth-ground part) and interior canopy; earth bulge
        lam = C / (f_ghz * 1e9)
        bulge = d1 * (D[:, None] - d1) / (2 * RE_EFF)
        tt = np.broadcast_to(t, g.shape)
        tm = tt.mean(1, keepdims=True); gm = g.mean(1, keepdims=True)
        slope = ((tt - tm) * (g - gm)).sum(1, keepdims=True) / ((tt - tm) ** 2).sum(1, keepdims=True)
        g0 = np.minimum(gm - slope * tm, g[:, :1]); g1 = np.minimum(gm + slope * (1 - tm), g[:, -1:])
        smooth = g0 + tt * (g1 - g0)                                 # LS line, not above either terminal's ground
        inner = slice(1, -1)
        d_in = d1[:, inner]
        dey = lambda obs: self._deygout(obs[:, inner], d_in, za, zb, D, lam)
        d_ter = dey(g + bulge)
        d_sm = dey(smooth + bulge)
        d_can = dey(g + np.where(term, 0.0, can) + bulge)
        diff_ter = np.maximum(d_ter - d_sm, 0.0)
        interior = inside & ~term
        lint = interior.sum(1) * seg
        can_x = np.maximum(d_can - d_ter, 0.0)
        can_x = np.where(lint > 0, np.minimum(can_x, self.fol.excess(lint, f_ghz)), can_x)
        diff = diff_ter + can_x
        d3 = np.hypot(D, zb - za)
        base = np.where(wood_end, fspl_db(d3, f_ghz), np.maximum(fspl_db(d3, f_ghz), plane_earth_db(d3, a_agl, b_agl)))
        pl = base + diff + fol
        if return_parts:
            return pl, dict(base=base, diff=diff, diff_terrain=diff_ter, canopy_interior=can_x, foliage=fol, d=d3,
                            wood_a=la, wood_b=lb, wood_interior=lint)
        return pl

    def _deygout(self, obs, d1, za, zb, D, lam):
        def max_nu(z1, z2, s1, s2, mask):
            L = np.maximum(s2 - s1, 1e-6)
            e1 = d1 - s1; e2 = s2 - d1
            ok = mask & (e1 > 0) & (e2 > 0)
            h = obs - (z1 + (z2 - z1) * (e1 / L))
            nu = h * np.sqrt(2 * L / (lam * np.maximum(e1, 1e-6) * np.maximum(e2, 1e-6)))
            nu = np.where(ok, nu, -np.inf)
            j = np.argmax(nu, axis=1)
            return j, nu[np.arange(len(j)), j]
        valid = np.ones_like(obs, bool)
        zeros = np.zeros(len(D))[:, None]
        j0, nu0 = max_nu(za[:, None], zb[:, None], zeros, D[:, None], valid)
        fin = np.isfinite(nu0)
        loss = np.where(fin, j_nu(np.where(fin, nu0, -9)), 0.0)
        hit = fin & (nu0 > -0.78)
        if hit.any():
            r = np.arange(len(D))
            s0 = d1[r, j0][:, None]; z0 = obs[r, j0][:, None]
            sub = np.abs(d1 - s0) >= self.merge
            _, nu1 = max_nu(za[:, None], z0, zeros, s0, sub)
            _, nu2 = max_nu(z0, zb[:, None], s0, D[:, None], sub)
            for nu in (nu1, nu2):
                ok = hit & np.isfinite(nu)
                loss = loss + np.where(ok, j_nu(np.where(ok, nu, -9)), 0.0)
        return loss
