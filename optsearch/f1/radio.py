"""G-COMMS radio tiers (OP-74, D0172): every number from a datasheet / regulation (experiments/G-COMMS/DESIGN.md
section 2 lists the source of each). Path loss is F1's own ITM tables (band 'mesh' = 2.4 GHz, 'hw' = 0.915 GHz);
a tier sets only the link budget (MAPL) and the throughput layer (f1/env._radio_imagery).

MAPL = P_tx + G_tx + G_rx - S_rx (dB), at the air rate the tier uses. Goodput g = the PHY air rate (an UPPER bound:
no MAC / FEC / retry overhead is charged, i.e. in the radio's favour) except LoRa, where g = the largest payload whose
time on air fits the FCC 15.247 400 ms dwell, divided by that time on air (Semtech SX1276 DS section 4.1.1 time-on-air
equations; CR 4/5, explicit header, CRC on, 8-symbol preamble).
"""
import dataclasses, math
import numpy as np

# payloads (DESIGN section 3). FLIR Lepton 3.5 (Engineering Datasheet 500-0659-00-09 Rev 400, section 4.2.3): 160 x 120
# px, raw14 carried as 16 bit/px -> full frame 38,400 B of pixel payload. Chip = a 64 x 64 px window of the same raw14
# frame around the detection = 8,192 B (derived). Telemetry: MAVLink 2 GLOBAL_POSITION_INT, 28 B payload + 12 B framing.
PAYLOADS = {"chip": 64 * 64 * 2.0, "frame": 160 * 120 * 2.0}
B_IMG = PAYLOADS["chip"]
B_TEL = 40.0
DT_S = 60.0                # F1 step


def lora_goodput(sf, bw=125e3, dwell=0.4, cr=1, npre=8):
    de = 1 if (sf >= 11 and bw == 125e3) else 0
    ts = 2 ** sf / bw

    def toa(pl):
        n = 8 + max(math.ceil((8 * pl - 4 * sf + 28 + 16) / (4 * (sf - 2 * de))) * (cr + 4), 0)
        return (npre + 4.25) * ts + n * ts
    pl = max(p for p in range(1, 256) if toa(p) <= dwell)
    return pl / toa(pl), pl


@dataclasses.dataclass(frozen=True)
class Tier:
    name: str
    band: str              # 'mesh' (2.4 GHz ITM table) | 'hw' (0.915 GHz ITM table)
    ptx_dbm: float
    g_ant_dbi: float       # each end
    sens_dbm: float
    g_Bps: float           # goodput bytes / s
    duty: float = 1.0      # per-transmitter regulatory duty cap
    offset_db: float = 0.0 # band correction on the ITM table (433 MHz only: FSPL frequency term)
    report_only: bool = False

    @property
    def mapl(self):
        return self.ptx_dbm + 2 * self.g_ant_dbi - self.sens_dbm


_LG7, _ = lora_goodput(7)
_LG9, _ = lora_goodput(9)
_F433 = -20 * math.log10(0.915 / 0.43392)      # -6.48 dB: FSPL(433.92 MHz) - FSPL(915 MHz)
# 15.231(e) at 433.92 MHz: 1,500-5,000 uV/m at 3 m over 260-470 MHz, linear -> 4,399 uV/m = 72.9 dBuV/m;
# EIRP = E + 20 log10(3 m) - 104.8 = -22.4 dBm
_E433 = 1500 + (433.92 - 260) / (470 - 260) * 3500
_EIRP433 = 20 * math.log10(_E433) + 20 * math.log10(3.0) - 104.8

TIERS = {
    # T1 ESP32-WROOM-32UE, ESP-NOW default 1 Mbps (802.11b): 19.5 dBm, -97.0 dBm, 2.33 dBi certified external antenna
    "espnow": Tier("espnow", "mesh", 19.5, 2.33, -97.0, 1e6 / 8),
    # T2 Holybro SiK V3 100 mW (stock PX4 / ArduPilot telemetry radio): 20 dBm, 2 dBi, -105 dBm @ 64 kbps default
    "sik": Tier("sik", "hw", 20.0, 2.0, -105.0, 64e3 / 8),
    # T2b RFD900x: 30 dBm, 2 dBi stock monopole, -105 dBm @ 64 kbps (BER 10^-5)  [report-only]
    "rfd900x": Tier("rfd900x", "hw", 30.0, 2.0, -105.0, 64e3 / 8, report_only=True),
    # T3a SX1276 PA_BOOST +20 dBm, SF7/BW125 -123 dBm; 2 dBi 915 MHz monopole (as T2); 400 ms dwell goodput
    "lora7": Tier("lora7", "hw", 20.0, 2.0, -123.0, _LG7),
    # T3b SX1276 SF9/BW125 -129 dBm
    "lora9": Tier("lora9", "hw", 20.0, 2.0, -129.0, _LG9),
}
# 433 MHz (HC-12 / SX1278) is not a legal US data link under 47 CFR 15.231 (control signals only; 15.231(e) caps the
# field strength at ~ -22 dBm EIRP and each transmission at 1 s with 30x silence): dropped on US sites (D0176 item 6).
EIRP_433_LEGAL_DBM = _EIRP433


def world_kwargs(tier):
    """build_world kwargs: the tier's band table at the tier MAPL (F1's own p1 knobs)."""
    from optsearch.f1.params import P1
    t = TIERS[tier]
    p1 = dataclasses.replace(P1, **({"mapl_mesh_db": t.mapl} if t.band == "mesh" else {"mapl_hw_db": t.mapl}))
    kw = dict(arm=t.band, p1=p1)
    if t.offset_db:
        kw["offset_db"] = t.offset_db
    return kw


def static_radio(tier, payload="chip"):
    t = TIERS[tier]
    return np.asarray([t.g_Bps, t.duty, PAYLOADS[payload], B_TEL, DT_S], np.float32)


def pi_img(tier, payload="chip", hops=1):
    """per-hop imagery time over one step: S * h / (g * duty * dt); > 1 = a chip cannot cross in one step of contact."""
    t = TIERS[tier]
    return PAYLOADS[payload] * hops / (t.g_Bps * t.duty * DT_S)


F_CAND = 0.033 / 60.0      # candidates per drone-second (field false-alarm rate 0.033 per drone-minute, F002)


def pi_load(tier, N, hops, payload="chip"):
    """payload load (framing Pi_L): f * N * S * h / (eta * R); >~ 1 = the channel cannot keep up on average."""
    t = TIERS[tier]
    return F_CAND * N * PAYLOADS[payload] * hops / (t.g_Bps * t.duty)


# ------------------------------------------------------------------------------------------------------------------
# OP-144 speed / dwell follow-on (W1; experiments/G-COMMS/CHANGES_W1_dwell.md). Every function below is opt-in: a Static
# built by gcomms.world() is unchanged unless with_dwell() is applied (extended 10-vector radio, optional spdx).
SPEED_K = (1.0, 1.5, 2.0)          # transit cruise multipliers of the OP-144 second DEV screen pass
R_BIN_KM = 0.05


def _median_range(d_km, pl_db, mapl, valid):
    """Largest distance bin (R_BIN_KM) whose median path loss is <= MAPL (link probability >= 0.5 at the median)."""
    d, pl = np.asarray(d_km, float)[valid], np.asarray(pl_db, float)[valid]
    if d.size == 0:
        return 0.0
    b = np.floor(d / R_BIN_KM).astype(int)
    best = 0.0
    for i in np.unique(b):
        if np.median(pl[b == i]) <= mapl:
            best = max(best, (i + 1) * R_BIN_KM)
    return float(best)


def footprints(S):
    """(R_db lo, R_db hi, R_dd lo, R_dd hi) km: ITM median link range at the world's MAPL per altitude band, from the
    Static's own tables (drone -> base sub-cells: pl_db; drone <-> drone block centres: pl_dd)."""
    pl_db, pl_dd = np.asarray(S.pl_db, np.float32), np.asarray(S.pl_dd, np.float32)
    bxy, base, mapl = np.asarray(S.blk_xy, float), np.asarray(S.base_xy, float), float(np.asarray(S.lk)[0])
    val = np.asarray(S.blk_valid, bool)
    Bp = bxy.shape[0]
    jj, ii = np.meshgrid(np.arange(4), np.arange(4))           # sub = i * 4 + j (env.sub_of)
    off = np.stack([-0.125 + (jj.ravel() + 0.5) * 0.0625, 0.125 - (ii.ravel() + 0.5) * 0.0625], 1)   # (16, 2)
    sxy = bxy[:, None, :] + off[None]                            # (Bp, 16, 2)
    d_db = np.linalg.norm(sxy - base[None, None], axis=2)
    v_db = np.broadcast_to(val[:, None], d_db.shape) & (pl_db[0] < 299)
    d_dd = np.linalg.norm(bxy[:, None] - bxy[None], axis=2)
    v_dd = val[:, None] & val[None] & ~np.eye(Bp, dtype=bool)
    out = []
    for a in (0, 1):
        out.append(_median_range(d_db, pl_db[a], mapl, v_db & (pl_db[a] < 299)))
    for a in (0, 1):
        out.append(_median_range(d_dd, pl_dd[a], mapl, v_dd & (pl_dd[a] < 299)))
    return tuple(out)


def speed_vec(k, p1=None):
    """Static.spdx = [k, P(k v_cruise) / P(v_cruise)] from F1's Zeng et al. 2019 rotary-wing power curve."""
    from optsearch.f1.params import P1
    from optsearch.f1.products import energy as EN
    p1 = p1 or P1
    return np.asarray([k, float(EN.drain_rel(k * p1.v_cruise, p1))], np.float32)


def with_dwell(S, tier, payload="chip", k=1.0, dwell=True, R=None):
    """Static with the OP-144 dwell-limited throughput layer (extended radio vector) and, for k != 1, the transit speed
    multiplier. dwell=False keeps the extended vector with dwell_on = 0 (must equal the 5-vector layer bitwise)."""
    R = footprints(S) if R is None else tuple(R)
    rad = np.concatenate([static_radio(tier, payload), np.asarray(R, np.float32),
                          np.asarray([1.0 if dwell else 0.0], np.float32)]).astype(np.float32)
    return S._replace(radio=rad, spdx=None if k == 1.0 else speed_vec(k))


def chord_s(R_m, v_mps, b_m=0.0):
    """seconds inside a footprint of radius R on a straight pass at closest approach b (validation arithmetic)."""
    return 2.0 * math.sqrt(max(R_m ** 2 - b_m ** 2, 0.0)) / v_mps


def pass_bytes(tier, R_m, v_mps, b_m=0.0, hops=1, contention=1, dt=DT_S):
    """bytes delivered over one straight pass: g * duty * min(dwell, step-capped) / (min(h, 3) c); per-step contact is
    capped at dt, so a pass longer than one step delivers g * duty * dwell spread over several steps (no cap here)."""
    t = TIERS[tier] if tier in TIERS else None
    g, duty = (t.g_Bps, t.duty) if t else (1e12, 1.0)
    return g * duty * chord_s(R_m, v_mps, b_m) / (min(hops, 3) * contention)


# ---- OP-171 field-calibrated footprint (pre-data amendment "F1-cal"; W1). Measurement: the study-06 915 MHz field link
# 50 % edge 451 m [442, 461] (D0095; SIM-F1-bench B5), in the FIELD geometry: horizontal path, both ends below the canopy
# (drones 7-9 m, canopy 14-18 m), i.e. the whole path in foliage. Documented path-loss model = F1's nominal foliage model,
# which D0095 fitted to that edge: FSPL(915 MHz) + Weissberger(depth = min(d, 400 m)). A sim tier's field-calibrated
# radius is the distance at which, in the same field geometry, its loss reaches the field edge loss plus its budget
# difference to the field radio: L(R_t) = L(451 m) + (MAPL_t - MAPL_field). MAPL_field = F1's documented field-radio
# budget (params.mapl_hw_db = 127 dB, *prov.* 125-130; reported as a range). No effect size enters.
FIELD_EDGE_M = 451.0       # D0095: study-06 915 MHz radios (20 dBm, 230 kbps), drones 7-9 m below a 14-18 m canopy,
                           # horizontal path; measured edge 451 m [442, 461]


def field_loss_db(d_m):
    """D0095's documented field model: FSPL + Weissberger with foliage depth = horizontal path (<= 400 m), 915 MHz."""
    from optsearch.worldpack.linkmodel import fspl_db, weissberger_db
    d = np.asarray(d_m, float)
    return fspl_db(d, 0.915) + weissberger_db(np.minimum(d, 400.0), 0.915)


def field_cal_offset_db(mapl_field=None):
    """Amendment F1-cal: link-budget correction from the measurement only. The field link closes at 451 m, so the
    radio's effective MAPL is L_field(451 m); the offset is that minus the nominal hardware MAPL (P1.mapl_hw_db = 127,
    prov. 125-130). Positive = the radio closed more loss than its nominal budget."""
    from optsearch.f1.params import P1
    mf = P1.mapl_hw_db if mapl_field is None else mapl_field
    return float(field_loss_db(FIELD_EDGE_M)) - float(mf)


def world_kwargs_fieldcal(tier, mapl_field=None):
    """The field-calibrated 915 MHz tier at the sim geometry: the sim's own documented link model (linkmodel.py:
    FSPL + Deygout over DEM+canopy + Weissberger per below-canopy end) at tier MAPL + field_cal_offset_db. Footprints
    (footprints(S)) and link tables both follow from it. 915 MHz (hw band) tiers only."""
    import dataclasses
    from optsearch.f1.params import P1
    t = TIERS[tier]
    assert t.band != "mesh", "field calibration is a 915 MHz measurement"
    kw = world_kwargs(tier)
    kw["p1"] = dataclasses.replace(P1, mapl_hw_db=t.mapl + field_cal_offset_db(mapl_field))
    return kw


def field_cal_radius_km(tier, mapl_field=None):
    """Disclosure only: the radius if the sim's drones flew at the D0095 field geometry (under canopy, horizontal),
    solved from L_field(R) = L_field(451) + MAPL_tier - MAPL_field. Not the sim geometry (a75 is above canopy)."""
    from optsearch.f1.params import P1
    mf = P1.mapl_hw_db if mapl_field is None else mapl_field
    target = float(field_loss_db(FIELD_EDGE_M)) + TIERS[tier].mapl - mf
    d = np.linspace(50.0, 60000.0, 1_199_000)
    L = field_loss_db(d)                                     # monotone in d
    i = int(np.searchsorted(L, target))
    return float(d[min(i, d.size - 1)]) / 1000.0
