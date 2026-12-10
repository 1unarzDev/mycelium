"""Lost-person behaviour vs category, weather, darkness and time lost (PROPOSAL; not wired into subject.py or the engine).

Spec and sources: docs/scouting/BEHAVIOR_2026-12-06.md. "K08 p.N" = Koester 2008, *Lost Person Behavior* (dbS Productions),
printed page N (ISRID tables, searches only, temperate domain = wilderness/rural, the domain of all six dev forests).
Every number is tagged: src (page) | der (arithmetic on src) | ASSUMED (no source; the doc gives the sweep range).

Model, per subject:
  * category drawn from the ISRID incident mix (temperate wilderness), ring prior per category and terrain;
  * traits at the last known point (LKP): responsive, evading, night traveller, frailty, injured/immobile at onset;
  * a state machine stepped in minutes through the hourly weather from the LKP onwards (spin-up before the search):
      moving --stop--> paused (night / shelter / heat rest / budget exhausted) --start--> moving
      any --hypothermia dose >= threshold--> immobile, then unresponsive
  * mobility budget: hazard of stopping for good follows the category's ISRID "mobility hours" (moving time only);
  * hypothermia: survival time of a sedentary person from Tikuisis 1995 anchors + CESM, wet / rain / moving corrections;
  * outputs: hazards per minute, visibility multiplier (shelter / hiding / signalling), speed multiplier, P(alive | t).
"""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

FIND_KEYS = ("structure", "road", "linear", "drainage", "water", "brush", "scrub", "woods", "field", "rock")


@dataclass(frozen=True)
class BehaviorParams:
    name: str
    n_incidents: int                       # category count in ISRID (K08 category header page)
    wild_frac: float                       # non-urban share of distance cases (der from the distance table n)
    temperate_frac: float                  # temperate share of non-urban distance cases (der)
    ring_mtn: tuple                        # km at 25/50/75/95 %, temperate mountainous (None -> ring_flat)
    ring_flat: tuple                       # km, temperate non-mountainous
    ring_n: tuple                          # (n_mtn, n_flat)
    mobility_h: tuple                      # hours moving at 25/50/75/95 % (None = only the median; "-" uses hiker)
    mobility_n: int
    find_temperate: tuple                  # % in FIND_KEYS order (temperate; "all" where noted)
    find_n: int
    survival: tuple                        # P(alive) for finds at <24, >24, >48, >72, >96 h (wilderness)
    survival_n: tuple
    p_responsive: float                    # trait: would answer / act on a call (before injury, sleep, hypothermia)
    p_evading: float                       # scenario "evading" share: hides from searchers
    p_night_travel: float                  # keeps moving after dark
    p_immobile0: float                     # immobile (injured / medical / suicide) at onset
    clo_leaf_on: float = 0.7               # dry intrinsic clothing insulation (ASSUMED, swept 0.4-1.0)
    clo_leaf_off: float = 1.3              # (ASSUMED, swept 0.9-1.8)
    cold_frailty: float = 1.0              # survival-time multiplier vs adult (ASSUMED for children / elderly)
    unresp_if_immobile0: bool = False      # onset immobility is unresponsive (despondent: suicide)
    pages: str = ""


# ---------------------------------------------------------------------------------------------------------------------
# Category table. Rings, mobility, find, survival: K08 tables (pages in `pages`); all src unless commented.
# p_responsive 0.975 = ISRID mobile subjects responsive 78 / (78 + 2) (K08 p.48 pie, searches; der); category overrides
# are src where K08 gives a number, else ASSUMED (doc §1.5). p_night_travel: hiker 30-40 % (K08 p.183) -> 0.35 src,
# hunter 40-80 % (K08 p.193) -> 0.6 src, others ASSUMED. p_immobile0 = trauma + medical scenario shares (src, der sum).
# ---------------------------------------------------------------------------------------------------------------------
_R = 0.975
CATS = {
    "hiker": BehaviorParams(
        "hiker", 3837, 1121 / 1129, 842 / 1121, (1.1, 3.1, 5.8, 18.3), (0.6, 1.8, 3.2, 9.9), (568, 274),
        (0, 3, 6, 14), 232, (13, 13, 25, 12, 8, 2, 3, 7, 14, 4), 312,
        (.97, .76, .60, .52, .49), (2460, 361, 118, 51, 23),
        _R, 0.01, 0.35, 0.07 + 0.02, pages="K08 pp.183-185"),
    "hunter": BehaviorParams(
        "hunter", 2230, 1.0, 820 / 998, (1.0, 2.1, 4.8, 17.2), (0.6, 1.6, 3.1, 13.7), (355, 465),
        (0, 4, 8, 26), 273, (8, 33, 12, 10, 20, 0, 2, 12, 0, 2), 52,
        (.97, .85, .71, .50, .33), (1388, 161, 45, 20, 12),
        _R, 0.0, 0.60, 0.01 + 0.02, clo_leaf_on=0.9, clo_leaf_off=1.6, pages="K08 pp.193-195"),
    "child_1_3": BehaviorParams(
        "child_1_3", 254, 132 / 149, 119 / 132, (0.2, 0.3, 0.6, 4.5), (0.2, 0.3, 1.0, 3.2), (58, 61),
        (0, 1, 2, 4.3), 46, (29, 15, 14, 9, 10, 1, 2, 13, 6, 1), 197,          # mobility table is ages 1-6, find 1-12
        (.95, .83, .75, .67, .67), (147, 12, 4, 3, 3),
        0.3, 0.01, 0.2, 0.01 + 0.01, cold_frailty=0.5, pages="K08 pp.129-131"),  # "tend not to respond" p.129 -> 0.3 ASSUMED
    "child_4_6": BehaviorParams(
        "child_4_6", 315, 147 / 172, 128 / 147, (0.2, 0.8, 1.5, 3.7), (0.2, 0.6, 1.5, 6.6), (38, 90),
        (0, 1, 2, 4.3), 46, (29, 15, 14, 9, 10, 1, 2, 13, 6, 1), 197,
        (.98, .38, .33, .0, .0), (191, 8, 3, 2, 1),
        0.5, 0.03, 0.2, 0.01 + 0.01, cold_frailty=0.5, pages="K08 pp.134-136"),  # "may hide or not respond" p.134 ASSUMED
    "child_7_9": BehaviorParams(
        "child_7_9", 311, 138 / 160, 117 / 138, (0.8, 1.6, 3.2, 11.3), (0.2, 0.8, 2.0, 8.0), (38, 79),
        (1, 1, 3, 5.7), 25, (29, 15, 14, 9, 10, 1, 2, 13, 6, 1), 197,
        (.98, .69, .33, .0, .0), (176, 13, 3, 1, 1),
        0.7, 0.04, 0.3, 0.02, cold_frailty=0.7, pages="K08 pp.139-141"),
    "child_10_12": BehaviorParams(
        "child_10_12", 374, 158 / 176, 129 / 158, (0.8, 1.6, 3.2, 9.0), (0.4, 1.6, 4.8, 10.0), (72, 57),
        (1, 3, 5, 10), 41, (29, 15, 14, 9, 10, 1, 2, 13, 6, 1), 197,
        (.98, .86, .75, .50, .0), (257, 22, 4, 2, 1),
        0.7, 0.10, 0.3, 0.01 + 0.01, cold_frailty=0.8, pages="K08 pp.144-146"),
    "youth_13_15": BehaviorParams(
        "youth_13_15", 415, 1.0, 154 / 173, (0.8, 2.1, 4.8, 21.4), (0.6, 1.3, 3.2, 10.0), (74, 80),
        (0.1, 3.5, 5, 12), 59, (25, 21, 13, 8, 8, 0, 2, 19, 4, 0), 59,
        (.99, .81, .67, .67, .67), (273, 21, 9, 3, 3),
        _R, 0.06, 0.35, 0.01 + 0.01, pages="K08 pp.150-152"),
    "dementia": BehaviorParams(
        "dementia", 1051, 299 / 635, 270 / 299, (0.3, 0.8, 1.9, 8.3), (0.3, 1.0, 2.4, 12.8), (95, 175),
        (0, 0.25, 3.8, 18), 42, (20, 18, 9, 9, 7, 6, 0, 17, 14, 0), 207,
        (.95, .77, .60, .60, .46), (736, 79, 30, 20, 13),
        0.01, 0.0, 0.5, 0.0, clo_leaf_on=0.5, clo_leaf_off=0.8, cold_frailty=0.53,   # 1 % responsive p.163 (src);
        pages="K08 pp.161-165"),   # dress often inappropriate p.162 (clo ASSUMED); frailty = CESM 60-70 y F scale (der)
    "despondent": BehaviorParams(
        "despondent", 962, 330 / 426, 296 / 330, (0.3, 1.1, 3.2, 21.6), (0.3, 0.8, 2.3, 17.3), (103, 193),
        (0, 2, 5, 20), 38, (26, 12, 6, 8, 15, 1, 0, 25, 6, 2), 337,
        (.75, .43, .32, .19, .11), (474, 144, 75, 48, 37),
        0.1, 0.03, 0.3, 0.25, unresp_if_immobile0=True, pages="K08 pp.170-174"),   # "rarely respond" p.172 -> 0.1 ASSUMED; immobile0 = 1 - 0.75
    "gatherer": BehaviorParams(                          #   alive < 24 h (der: suicide at onset)
        "gatherer", 213, 1.0, 94 / 108, (1.5, 3.2, 6.4, 12.9), (1.5, 3.2, 6.4, 12.9), (94, 0),
        "-", 0, (0, 30, 30, 20, 0, 0, 0, 10, 0, 10), 10,                   # no mobility table: "once lost, behaviour
        (.99, .88, .56, .40, .25), (157, 25, 9, 5, 4),                       # similar to hikers" p.178 -> hiker (der)
        _R, 0.0, 0.35, 0.02 + 0.06, clo_leaf_on=0.6, clo_leaf_off=1.1, pages="K08 pp.178-180"),
    "runner": BehaviorParams(
        "runner", 30, 1.0, 1.0, None, (1.4, 2.6, 3.4, 5.8), (0, 14),
        (None, 5, None, None), 9, (0, 29, 29, 0, 0, 0, 0, 14, 29, 0), 7,
        (.95, .0, .0, .0, .0), (19, 2, 1, 0, 0),
        _R, 0.0, 0.35, 0.05, clo_leaf_on=0.3, clo_leaf_off=0.7, pages="K08 pp.226-227"),  # minimal clothing p.226
    "mental_illness": BehaviorParams(
        "mental_illness", 180, 54 / 92, 46 / 54, (0.6, 2.3, 8.3, 14.6), (0.8, 1.0, 2.3, 8.1), (23, 23),
        (None, 12.5, None, None), 8, (15, 24, 24, 6, 18, 0, 3, 6, 6, 0), 64,
        (.94, .76, .77, .80, .80), (95, 25, 13, 5, 5),
        0.3, 0.57, 0.5, 0.0, pages="K08 pp.199-202"),    # evading 57 % p.202 (src); responsive ASSUMED
    "intellectual_disability": BehaviorParams(
        "intellectual_disability", 263, 88 / 132, 67 / 88, (0.6, 1.6, 3.2, 11.3), (0.3, 1.0, 2.1, 11.8), (31, 36),
        (0, 4, 5.2, 9), 12, (24, 12, 2, 5, 7, 7, 2, 31, 7, 2), 70,
        (.96, .82, .60, .20, .33), (179, 28, 10, 5, 3),
        0.07, 0.03, 0.3, 0.0, pages="K08 pp.206-209"),   # 93 % unresponsive p.206 (src)
    "autistic": BehaviorParams(
        "autistic", 62, 20 / 36, 1.0, None, (0.6, 1.6, 3.7, 15.2), (0, 20),
        (0, 4, 5.2, 9), 0, (45, 18, 0, 0, 9, 0, 9, 9, 9, 0), 11,          # no mobility table: intellectual
                                                                             # disability's (ASSUMED similar)
        (1.0, .67, .50, .50, .50), (51, 3, 2, 0, 0),
        0.1, 0.0, 0.3, 0.06, pages="K08 pp.115-117"),    # "expected to be unresponsive" p.116 -> 0.1 ASSUMED
    "angler": BehaviorParams(
        "angler", 328, 1.0, 87 / 102, (0.3, 1.5, 5.5, 9.9), (0.8, 1.6, 3.9, 14.9), (25, 62),
        (0, 2, 7, 21), 26, (13, 13, 19, 6, 38, 0, 6, 6, 0, 0), 16,          # find: all domains
        (.89, .56, .25, .0, .0), (177, 18, 8, 4, 4),
        _R, 0.0, 0.35, 0.01 + 0.02, pages="K08 pp.106-108"),
    "camper": BehaviorParams(
        "camper", 196, 1.0, 35 / 61, (0.2, 2.2, 3.0, 39.5), (0.2, 1.1, 3.2, 12.8), (17, 18),
        "-", 0, (0, 36, 27, 9, 9, 0, 0, 18, 0, 0), 11,
        (.97, .63, .29, .25, .0), (789, 16, 7, 4, 2),
        _R, 0.03, 0.35, 0.02, pages="K08 pp.120-122"),
    "worker": BehaviorParams(
        "worker", 191, 1.0, 1.0, (1.0, 1.9, 3.2, 11.8), (0.6, 0.6, 0.6, 0.6), (29, 11),   # flat: median only
        (3, 7, 10, 19), 25, (25, 0, 25, 0, 25, 0, 0, 25, 0, 0), 4,
        (.94, .65, .55, .57, .60), (129, 23, 11, 7, 5),
        _R, 0.0, 0.35, 0.04 + 0.06, pages="K08 pp.289-291"),
    "mountain_biker": BehaviorParams(
        "mountain_biker", 343, 1.0, 25 / 57, (3.1, 4.0, 11.3, 25.0), (3.1, 4.0, 11.3, 25.0), (25, 0),
        (3, 4, 6, 10), 23, (14, 7, 36, 14, 0, 7, 0, 7, 14, 0), 15,          # find: all domains
        (.98, .78, .33, .0, .0), (180, 9, 3, 1, 1),
        _R, 0.0, 0.35, 0.03 + 0.14, pages="K08 pp.214-216"),
}


# Alternative mix for national parks without hunting (src: YOSAR Missing Person Data 2000-2011, Doherty & Doke, NSF
# 1031914, Located layer, 218 records, SubjectCat counts mapped onto CATS; "Mental Retardation" -> intellectual_disability,
# "Child" (age unknown, 1 record) -> child_7_9). Dropped as outside CATS / outside a summer forest search: Skier-Nordic 16,
# Climber 13, Snowshoer 4, Snowboarder 3, Vehicle 2, Substance Abuse 1 (39 records). No hunters: hunting is closed in
# Yosemite and in four of the six dev parks (docs/scouting/PRIOR_2026-12-06.md §5). Sweep between the two mixes.
YOSAR_COUNTS = dict(hiker=134, youth_13_15=12, child_10_12=7, child_7_9=4 + 1, child_4_6=2, child_1_3=1, runner=4,
                    angler=3, despondent=3, intellectual_disability=2, autistic=2, worker=2, dementia=1,
                    mental_illness=1)
MIX_SOURCE = "isrid"        # "isrid" (temperate wilderness, hunters incl.) | "yosar" (national park, no hunters)
MIX_LAMBDA = None           # if set (0..1): blend = (1 - l) * yosar + l * isrid (sweep axis); overrides MIX_SOURCE


def mix_weights(cats=None, source=None, lam=None):
    """Category mix. 'isrid': ISRID incident mix for temperate wilderness: count x non-urban share x temperate share
    (der). 'yosar': YOSAR located-subject counts (src). lam in [0, 1] blends yosar (0) -> isrid (1). Returns dict."""
    cats = cats or CATS
    lam = MIX_LAMBDA if lam is None else lam
    source = source or MIX_SOURCE
    wi = {k: p.n_incidents * p.wild_frac * p.temperate_frac for k, p in cats.items()}
    si = sum(wi.values())
    wi = {k: v / si for k, v in wi.items()}
    wy = {k: float(YOSAR_COUNTS.get(k, 0)) for k in cats}
    sy = sum(wy.values()) or 1.0
    wy = {k: v / sy for k, v in wy.items()}
    if lam is None:
        lam = 0.0 if source == "yosar" else 1.0
    w = {k: (1 - lam) * wy[k] + lam * wi[k] for k in cats}
    return {k: v for k, v in w.items() if v > 0}


# per-site category mix (W10, PRIOR_2026-12-06 §4): national parks with hunting banned (36 CFR 2.2) use the YOSAR
# located-subject mix (lam 0); sites where hunting is allowed use the ISRID temperate-wilderness mix (lam 1).
# MIX_LAMBDA, when set, overrides every site (sweep 0 / 0.5 / 1).
SITE_MIX_LAMBDA = {"E1a_smokies": 0.0, "E1b_shenandoah": 0.0, "E2a_ncascades": 0.0, "E2b_olympic": 0.0,
                   "E5a_newriver": 1.0, "E5b_columbia": 1.0,
                   # held-out forests, same rule by land unit (W18): Mount Rainier NP bans hunting; Linville Gorge /
                   # Pisgah NF, White Mountain NF, Shasta-Trinity NF, Hells Canyon NRA (USFS), Daniel Boone NF allow it
                   "E1c_blueridge": 1.0, "E1d_whitemtns": 1.0, "E2c_rainier": 0.0, "E2d_trinity": 1.0,
                   "E5c_hellscanyon": 1.0, "E5d_redriver": 1.0,
                   # held-out set B: NY Forest Preserve, Allegheny NF, Three Sisters Wilderness (Deschutes/Willamette
                   # NF), Sawtooth NRA (USFS), Big South Fork NRRA (NPS unit where hunting is authorised), Rogue River
                   # (BLM / Rogue River-Siskiyou NF) all allow hunting
                   "E1h_adirondack": 1.0, "E1m_allegheny": 1.0, "E2h_threesisters": 1.0, "E2k_sawtooth": 1.0,
                   "E5i_bigsouthfork": 1.0, "E5j_rogue": 1.0}


def site_lambda(site_id):
    return MIX_LAMBDA if MIX_LAMBDA is not None else SITE_MIX_LAMBDA.get(site_id, 1.0)


def draw_category(rng, cats=None, lam=None):
    w = mix_weights(cats, lam=lam)
    keys = list(w)
    return keys[int(rng.choice(len(keys), p=np.array([w[k] for k in keys])))]


# ---------------------------------------------------------------------------------------------------------------------
# Ring prior (crow-flight distance from the IPP). Spec, validation and sources: docs/scouting/PRIOR_2026-12-06.md.
# F(r) is piecewise linear in (ln r, probit F) through the published 25/50/75/95 % rings (exact at the quartiles), with
# lognormal tails outside them: below the 25 % ring and above the 95 % ring the slope is 1 / sigma, sigma = least-squares
# lognormal fit of ln q on the normal quantiles of the four published rings (der). Distance is lognormal in ISRID
# (Twardy, Koester & Gatt 2006 natsar App. B.1.1: "the log of Distance closely approximates a Normal distribution";
# MapScore ISRID lognormal table). The old form (linear in r from 0 to the 25 % ring, CDF = 1 at 2 x the 95 %) put a
# constant radial pdf, i.e. areal density ~ 1/r, at the IPP: hiker P(< 250 m) 0.057 vs 0.031 (ISRID lognormal) and
# 0.034 (YOSAR hikers).
# ---------------------------------------------------------------------------------------------------------------------
TAIL_P95_TO_P100 = 2.0      # kept for ring_quantiles() callers only; the CDF no longer ends at a finite distance
_RING_P = np.array([.25, .5, .75, .95])
_RING_Z = np.array([-0.6744897501960817, 0.0, 0.6744897501960817, 1.6448536269514722])     # probit of _RING_P
RING_SIGMA_MIN = 0.3        # floor on the tail sigma for degenerate tables (der guard; only worker flat, median-only)
RING_LOW_SIGMA_SCALE = 1.0  # multiplier on sigma below the 25 % ring (sweep axis for the near-IPP mass; ASSUMED 1, swept
                            # 0.85-1.3: 1.06 = MapScore ISRID hiker temperate-mountain sigma 1.258 / LS 1.184; 1.3 = the
                            # 25-50 % segment slope, an upper bound). Hiker P(< 250 m) 0.016 / 0.027 / 0.032 / 0.051.


def ring_table(p, terrain="mtn"):
    """Published 25/50/75/95 % rings (km) for the category and terrain; flat when no mountain ring exists."""
    return p.ring_mtn if (terrain == "mtn" and p.ring_mtn is not None) else p.ring_flat


def ring_quantiles(p, terrain="mtn"):
    """(km, F) anchor points: 0, the four published rings, TAIL_P95_TO_P100 x 95 % (legacy display form)."""
    q = ring_table(p, terrain)
    return np.array([0.0, *q, TAIL_P95_TO_P100 * q[3]]), np.array([0.0, .25, .5, .75, .95, 1.0])


@lru_cache(maxsize=None)
def ring_lognormal(q):
    """Least-squares lognormal through the four rings: (mu, sigma) of ln(km) (der). q: tuple of 4 km values."""
    lq = np.log(np.asarray(q, float))
    zc = _RING_Z - _RING_Z.mean()
    sig = float(np.dot(zc, lq - lq.mean()) / np.dot(zc, zc))
    sig = max(sig, RING_SIGMA_MIN)
    return float(lq.mean() - sig * _RING_Z.mean()), sig


@lru_cache(maxsize=None)
def _ring_knots(q):
    lq = np.log(np.asarray(q, float))
    for i in range(1, 4):                                   # strictly increasing knots (ties in small-n tables)
        lq[i] = max(lq[i], lq[i - 1] + 1e-3)
    _, sig = ring_lognormal(tuple(q))
    return lq, sig


def _ring_z(q, r_km):
    lq, sig = _ring_knots(tuple(q))
    lr = np.log(np.maximum(np.asarray(r_km, float), 1e-9))
    z = np.interp(lr, lq, _RING_Z)
    z = np.where(lr < lq[0], _RING_Z[0] + (lr - lq[0]) / (sig * RING_LOW_SIGMA_SCALE), z)
    return np.where(lr > lq[3], _RING_Z[3] + (lr - lq[3]) / sig, z)


def ring_cdf(p, r_km, terrain="mtn"):
    """P(crow-flight distance from the IPP <= r_km) for the category (unbounded plane)."""
    from scipy.special import ndtr
    out = ndtr(_ring_z(ring_table(p, terrain), r_km))
    return np.where(np.asarray(r_km, float) <= 0, 0.0, out)


def ring_density_area(p, r_km, terrain="mtn"):
    """Probability per km^2 at distance r_km from the IPP: f(r) / (2 pi r) (-> 0 at the IPP)."""
    q = ring_table(p, terrain)
    lq, sig = _ring_knots(tuple(q))
    r = np.maximum(np.asarray(r_km, float), 1e-6)
    lr = np.log(r)
    k = np.searchsorted(lq, lr).clip(1, 3)                  # segment index (1..3) inside the quartiles
    slope = np.where(lr < lq[0], 1.0 / (sig * RING_LOW_SIGMA_SCALE),
                     np.where(lr > lq[3], 1.0 / sig, (_RING_Z[k] - _RING_Z[k - 1]) / (lq[k] - lq[k - 1])))
    z = _ring_z(q, r)
    pdf_r = np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) * slope / r
    return pdf_r / (2 * math.pi * r)


def sample_ring_km(rng, p, terrain="mtn", size=None):
    from scipy.special import ndtri
    q = ring_table(p, terrain)
    lq, sig = _ring_knots(tuple(q))
    z = ndtri(rng.random(size))
    lr = np.interp(z, _RING_Z, lq)
    lr = np.where(z < _RING_Z[0], lq[0] + (z - _RING_Z[0]) * sig * RING_LOW_SIGMA_SCALE, lr)
    lr = np.where(z > _RING_Z[3], lq[3] + (z - _RING_Z[3]) * sig, lr)
    return np.exp(lr)


def p_out(p, ipp=(0.0, 0.0), half_m=5000.0, terrain="mtn", n_theta=1440):
    """Probability that the subject lies outside the square planning grid [-half_m, half_m]^2 (x, y in m, grid centred
    on the base) when the IPP is at `ipp` (m): 1 - mean over bearings of F(distance from the IPP to the grid edge).
    Exact for the isotropic ring; category_prior's in-grid prior is the conditional given 'inside'. Report
    P(found) = P(found | in grid) x (1 - p_out)."""
    th = (np.arange(n_theta) + 0.5) / n_theta * 2 * np.pi
    c, s = np.cos(th), np.sin(th)
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(c > 1e-12, (half_m - ipp[0]) / c, np.where(c < -1e-12, (-half_m - ipp[0]) / c, np.inf))
        ty = np.where(s > 1e-12, (half_m - ipp[1]) / s, np.where(s < -1e-12, (-half_m - ipp[1]) / s, np.inf))
    rb = np.maximum(np.minimum(tx, ty), 0.0)
    return float(1.0 - np.mean(ring_cdf(p, rb / 1000.0, terrain)))


def ring_cell_mass(p, ipp=(0.0, 0.0), n=400, res_m=25.0, terrain="mtn", ss=5):
    """see _ring_cell_mass; the cache key includes RING_LOW_SIGMA_SCALE so a sweep never reads a stale entry."""
    return _ring_cell_mass(p, (float(ipp[0]), float(ipp[1])), int(n), float(res_m), terrain, int(ss), RING_LOW_SIGMA_SCALE)


@lru_cache(maxsize=40)
def _ring_cell_mass(p, ipp, n, res_m, terrain, ss, _lo_scale):
    """Ring probability mass of each cell of an n x n grid (res_m cells, grid centred on (0, 0), row 0 = north), by
    ss x ss sub-sampling of ring_density_area around the IPP. Sums to ~ 1 - p_out. Cached (read-only float32;
    18 categories x 2 IPP placements fit the cache)."""
    c0 = n // 2
    o = ((np.arange(ss) + 0.5) / ss - 0.5) * res_m
    xs = (np.arange(n) - c0) * res_m - ipp[0]
    ys = (c0 - np.arange(n)) * res_m - ipp[1]
    m = np.zeros((n, n))
    for a in o:
        for b in o:
            m += ring_density_area(p, np.hypot(xs[None, :] + a, ys[:, None] + b) / 1000.0, terrain)
    m = (m * ((res_m / 1000.0) ** 2 / ss ** 2)).astype(np.float32)     # 0.64 MB per (category, IPP) entry
    m.setflags(write=False)
    return m


# ---------------------------------------------------------------------------------------------------------------------
# Mobility budget: Weibull on the mobile part of the ISRID "mobility hours" (moving time). A 25 % quantile of 0 h means
# at least a quarter never travelled after becoming lost: point mass P0_STILL (= 0.25, the bound; ISRID "stayed put"
# 28 %, K08 p.57). Fit: least squares of ln(-ln(1-p_c)) on ln t over the conditional quantiles (der).
# ---------------------------------------------------------------------------------------------------------------------
P0_STILL = 0.25
K_DEFAULT = None            # categories with only a median use the hiker shape (der)


def _mobility_fit(q):
    pts = [(pp, t) for pp, t in zip((.25, .5, .75, .95), q) if t is not None]
    p0 = P0_STILL if (q[0] is not None and q[0] == 0) else 0.0
    xs, ys = [], []
    for pp, t in pts:
        if t <= 0:
            continue
        pc = (pp - p0) / (1 - p0)
        xs.append(math.log(t)); ys.append(math.log(-math.log(1 - pc)))
    if len(xs) == 1:                                    # median only: hiker shape
        k = _mobility_fit(CATS["hiker"].mobility_h)[1]
        lam = math.exp(xs[0] - ys[0] / k)
        return p0, k, lam
    A = np.vstack([xs, np.ones(len(xs))]).T
    k, c = np.linalg.lstsq(A, np.array(ys), rcond=None)[0]
    return p0, float(k), float(math.exp(-c / k))


@lru_cache(maxsize=None)
def mobility_params(p):
    """(p_never_moves, weibull_k, weibull_lambda_h) for the category (der)."""
    q = CATS["hiker"].mobility_h if p.mobility_h == "-" else p.mobility_h
    return _mobility_fit(q)


# ---------------------------------------------------------------------------------------------------------------------
# Hypothermia. Survival time (core to 30 C) of a sedentary adult male, ST = A(I) / (Tb(I) - T_eff) h for T_eff < Tb:
#   nude, 1 km/h wind: ST 1.8 / 2.5 / 4.1 h at -30 / -20 / -10 C (Tikuisis 1995, Int J Biometeorol 39:94, abstract)
#     -> A0 64.2 h K, Tb0 5.65 C (der; 0 C predicted 11.4 h vs 9.0 h in the paper)
#   two loose layers, 5 km/h: 4.0 / 5.6 / 8.6 / 15.4 h at -50 / -40 / -30 / -20 C -> A2 170.9, Tb2 -9.11 C (der)
#   linear in in-situ clo with the two-layer case = I2 1.76 clo and a 60-70 y female scale 0.53, fitted to the CESM
#   -15 C table (Tikuisis & Keefe 2012, NRC CR-2012-01 Table 2, medians 0.5-2.0 clo; rms log error 0.08) (der).
# Endpoints (core temperature, linear cooling 37 -> 30 C, der): immobile at 34 C (3/7 of ST: shivering fatigue /
# can't keep pace, Thompson & Hayward 1996), unresponsive at 32 C (5/7; Swiss staging HT II 32-28 C "impaired
# consciousness", Durrer 2003, UNVERIFIED), dead at 30 C.
# ---------------------------------------------------------------------------------------------------------------------
HYPO_A0, HYPO_TB0 = 64.2, 5.65
HYPO_A2, HYPO_TB2, HYPO_I2 = 170.9, -9.11, 1.76
ST_CAP_H = 36.0             # CESM gives no prediction beyond 36 h (NRC CR-2012-01 p.4); dose rate 0 above (der)
F_IMMOBILE, F_UNRESP = 3 / 7, 5 / 7
WET_CLO = 0.70              # in-situ clo multiplier when clothing is wet: wet underwear raises heat loss 19-42 %
                            # (Henriksson 2012, Prehosp Disaster Med 27:53) -> 1/1.42..1/1.19 = 0.70..0.84; 0.70 (der)
DT_RAIN_K = 10.0            # extra cooling when soaked and exposed (ASSUMED, bracketed 6-13 K by Tikuisis 1999
                            # J Appl Physiol 86:1319: 10 C + shower + 6 km/h, 3/13 at 4.5 h with Tre 36.1-36.4 C)
P_SOAK_MM_H = 2.0           # rain rate giving the full DT_RAIN_K under canopy (ASSUMED, swept 1-5)
DT_MOVE_K = 8.0             # walking heat production as an air-temperature credit (ASSUMED, swept 4-12; walking in
                            # 5 C rain held core 36.4-36.8 C for 4 h in 5/7 finishers, Thompson & Hayward 1996)
WET_AFTER_MM = 2.0          # cumulative rain (mm, exposed) that wets clothing (ASSUMED, swept 0.5-5)
DRY_RATE_H = 1 / 6.0        # wet clothing dries at this rate when not raining (ASSUMED, swept 1/2-1/12)
FRAILTY_SD = 0.25           # lognormal sd of the individual survival-time multiplier (der: CESM 5-95 % spread at
                            # 1.0 clo is 4.1-7.2 h around 5.6 h -> sd 0.17; widened for age/sex mix, ASSUMED)
FRAILTY_MEDIAN = 0.75       # adult population median between male (1.0) and 60-70 y female (0.53) (ASSUMED)


def clo_wind_factor(v_ms):
    """Dynamic insulation correction for air speed (ISO 9920 / ISO 7933 form, standard not re-read: UNVERIFIED).
    Under canopy v ~ 0.04 u100 < 0.3 m/s, so the factor is ~1."""
    v = max(v_ms, 0.15)
    return float(min(1.0, math.exp(0.043 - 0.398 * v + 0.066 * v * v)))


def survival_time_h(t_eff_c, clo):
    """Sedentary adult male survival time (h) at effective air temperature and in-situ clo; inf if no net cooling."""
    I = max(clo, 0.0) / HYPO_I2
    A = HYPO_A0 + (HYPO_A2 - HYPO_A0) * I
    Tb = HYPO_TB0 + (HYPO_TB2 - HYPO_TB0) * I
    if t_eff_c >= Tb:
        return math.inf
    return A / (Tb - t_eff_c)


# ---------------------------------------------------------------------------------------------------------------------
# Darkness, shelter, heat, fatigue
# ---------------------------------------------------------------------------------------------------------------------
DARK_SUN_ELEV = 0.0         # sun elevation below which the subject treats it as night (ASSUMED, swept -6..+5;
                            # under canopy it is dark earlier)
STOP_DARK_MED_MIN = 15.0    # non-night-travellers stop within this median after dark (ASSUMED, swept 5-60)
RESUME_DAY_MED_MIN = 30.0   # paused subjects resume after daylight returns (ASSUMED, swept 10-120)
RAIN_SHELTER_MM_H = 0.5     # rain rate that triggers shelter seeking (ASSUMED; = conditions.RAIN_CONTRAST_MM_H)
SHELTER_RATE_H = 0.5        # per hour of rain, mobile subjects seek shelter (ASSUMED, swept 0-2; ISRID "sought
                            # shelter" ~4 % of strategy reports, K08 p.59 figure, no weather link)
COLD_SHELTER_C = 5.0        # effective temperature below which subjects also seek shelter at night (ASSUMED, 0-10)
RESUME_DRY_MED_MIN = 60.0   # sheltered subjects resume this long after rain stops (ASSUMED, 20-180)
HEAT_TWB_C = 24.0           # wet-bulb above which moving subjects stop to rest in shade (ASSUMED, swept 22-27;
                            # uncompensable at rest only at ~30.6 C humid, Vecellio 2022 J Appl Physiol 132:340)
HEAT_STOP_MED_MIN = 60.0
FATIGUE_PER_H = 0.013       # speed loss per hour moving (der: 100 km march 5.7 -> 4.2 km/h, Appl Sci 16:6203,
                            # duration ~20 h ASSUMED -> 1.3 %/h; crowd GPS shows none; swept 0-0.03)
FATIGUE_FLOOR = 0.4
NIGHT_SPEED = 0.5           # night travellers' speed multiplier (ASSUMED, swept 0.3-0.8)
SHELTER_VIS = 0.5           # visibility multiplier while sheltering in cover (ASSUMED, swept 0.3-0.8)
HIDE_VIS = 0.5              # evading subjects (ASSUMED, swept 0.2-0.8)
SLEEP_P = 0.7               # stationary subjects asleep (unresponsive) at night (ASSUMED, swept 0.3-1; K08 p.57:
                            # most found stationary "because they are fatigued, asleep or unconscious")


def stull_wet_bulb(t_c, rh_pct):
    """Wet-bulb temperature, Stull 2011 J Appl Meteor Climatol 50:2267 Eq. 1 (src; valid RH 5-99 %, T -20..50 C)."""
    rh = min(max(rh_pct, 5.0), 99.0)
    return (t_c * math.atan(0.151977 * math.sqrt(rh + 8.313659)) + math.atan(t_c + rh) - math.atan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * math.atan(0.023101 * rh) - 4.686035)


def tobler_factor(slope):
    """Tobler 1993 hiking function relative to flat ground (src): exp(-3.5 |s + 0.05|) / exp(-3.5 * 0.05)."""
    return math.exp(-3.5 * abs(slope + 0.05)) / math.exp(-0.175)


# ---------------------------------------------------------------------------------------------------------------------
# State and conditions
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Hour:
    temp_c: float
    sun_elev: float = 30.0
    precip_mm_h: float = 0.0
    wind_local_ms: float = 0.2          # air speed at the person (under canopy ~0.04 u100: conditions.WIND_UNDER_FRAC)
    rh: float = 70.0
    season: str = "leaf_on"

    @classmethod
    def from_series(cls, S, k, season="leaf_on", wind_frac=0.042):
        g = lambda key, d: float(S[key][k]) if key in S else d
        return cls(temp_c=g("temp_c", 15.0), sun_elev=g("sun_elev", 30.0), precip_mm_h=g("precip", 0.0),
                   wind_local_ms=wind_frac * g("u100", 3.0), rh=g("rh", 70.0), season=season)

    @property
    def dark(self):
        return self.sun_elev < DARK_SUN_ELEV


@dataclass
class State:
    category: str
    responsive: bool
    evading: bool
    night_traveller: bool
    frailty: float
    moving: bool = True
    exhausted: bool = False             # mobility budget used: stays put for good
    pause: str = ""                     # "", "night", "shelter", "heat"
    sheltered: bool = False
    immobile: bool = False
    unresponsive: bool = False          # hypothermic / injured unresponsive (permanent)
    asleep: bool = False
    night_drawn: bool = False           # sleep drawn once per night
    dead: bool = False
    wet: bool = False
    rain_mm: float = 0.0                # exposed rain since last dry
    t_lost_h: float = 0.0
    moving_h: float = 0.0
    cold_dose: float = 0.0              # fraction of survival time used (1 = 30 C core)
    signalling: bool = False

    @property
    def stationary(self):
        return not self.moving


def draw_subject(rng, category=None, cats=None):
    cats = cats or CATS
    category = category or draw_category(rng, cats)
    p = cats[category]
    p0, _, _ = mobility_params(p)
    s = State(category=category,
              responsive=bool(rng.random() < p.p_responsive),
              evading=bool(rng.random() < p.p_evading),
              night_traveller=bool(rng.random() < p.p_night_travel),
              frailty=float(p.cold_frailty * FRAILTY_MEDIAN * math.exp(FRAILTY_SD * rng.normal())))
    if rng.random() < p.p_immobile0:
        s.moving, s.immobile, s.exhausted = False, True, True
        s.unresponsive = p.unresp_if_immobile0
        s.dead = p.unresp_if_immobile0
    elif rng.random() < p0:
        s.moving, s.exhausted = False, True
    return s


def _effective(p, h, s):
    clo = p.clo_leaf_on if h.season == "leaf_on" else p.clo_leaf_off
    clo *= clo_wind_factor(h.wind_local_ms) * (WET_CLO if s.wet else 1.0)
    expose = 0.3 if s.sheltered else 1.0                   # shelter keeps off 70 % of the rain (ASSUMED, 0.1-0.6)
    soak = DT_RAIN_K * min(1.0, h.precip_mm_h * expose / P_SOAK_MM_H) if s.wet else 0.0
    t_eff = h.temp_c - soak + (DT_MOVE_K if s.moving else 0.0)
    return t_eff, clo


def cold_dose_rate_per_h(p, h, s):
    """d(cold_dose)/dt (1/h): 1 / (frailty x ST), 0 if no net cooling or ST above the 36 h cap."""
    t_eff, clo = _effective(p, h, s)
    st = survival_time_h(t_eff, clo) * s.frailty
    return 0.0 if st > ST_CAP_H else 1.0 / st


def _med(m):
    return math.log(2) / m


def hazards(p, h, s):
    """Hazard rates per minute for the hour's conditions and the subject's state.
    keys: stop, start, shelter, immobile, unresponsive. The hypothermia terms are the rate at which the cold dose
    approaches the next threshold (doses are deterministic given the weather; reported as hazards for the planner)."""
    out = dict(stop=0.0, start=0.0, shelter=0.0, immobile=0.0, unresponsive=0.0)
    if s.dead:
        return out
    t_eff, _ = _effective(p, h, s)
    if s.moving:
        _, k, lam = mobility_params(p)
        tau = max(s.moving_h, 1e-3)
        out["stop"] += (k / lam) * (tau / lam) ** (k - 1) / 60.0          # budget (Weibull hazard in moving time)
        if h.dark and not s.night_traveller:
            out["stop"] += _med(STOP_DARK_MED_MIN)
        twb = stull_wet_bulb(h.temp_c, h.rh)
        if twb >= HEAT_TWB_C and not h.dark:
            out["stop"] += _med(HEAT_STOP_MED_MIN)
        if h.precip_mm_h >= RAIN_SHELTER_MM_H or (h.dark and t_eff - DT_MOVE_K < COLD_SHELTER_C):
            out["shelter"] = SHELTER_RATE_H / 60.0
    elif not (s.exhausted or s.immobile):
        if s.pause == "night" and not h.dark:
            out["start"] = _med(RESUME_DAY_MED_MIN)
        elif s.pause == "shelter" and h.precip_mm_h < RAIN_SHELTER_MM_H and not h.dark:
            out["start"] = _med(RESUME_DRY_MED_MIN)
        elif s.pause == "heat" and stull_wet_bulb(h.temp_c, h.rh) < HEAT_TWB_C - 2:
            out["start"] = _med(HEAT_STOP_MED_MIN)
    rate = cold_dose_rate_per_h(p, h, s) / 60.0
    if rate > 0:
        if not s.immobile:
            out["immobile"] = rate / max(F_IMMOBILE - s.cold_dose, 1e-6)
        if not s.unresponsive:
            out["unresponsive"] = rate / max(F_UNRESP - s.cold_dose, 1e-6)
    return out


def step(p, h, s, dt_min, rng):
    """Advance the state by dt_min minutes (<= 10 recommended) under hour h. Returns the same State (mutated)."""
    if s.dead:
        return s
    dt_h = dt_min / 60.0
    s.t_lost_h += dt_h
    hz = hazards(p, h, s)
    if s.moving:
        s.moving_h += dt_h
        if rng.random() < 1 - math.exp(-hz["shelter"] * dt_min):
            s.moving, s.pause, s.sheltered = False, "shelter", True
        elif rng.random() < 1 - math.exp(-hz["stop"] * dt_min):
            s.moving = False
            _, k, lam = mobility_params(p)
            budget_h = (k / lam) * (max(s.moving_h, 1e-3) / lam) ** (k - 1)
            share = budget_h / 60.0 / max(hz["stop"], 1e-12)
            if rng.random() < share:
                s.exhausted = True
            elif h.dark and not s.night_traveller:
                s.pause = "night"
            else:
                s.pause = "heat"
    elif rng.random() < 1 - math.exp(-hz["start"] * dt_min):
        s.moving, s.pause, s.sheltered, s.asleep = True, "", False, False
    # wetting / drying
    if h.precip_mm_h > 0:
        s.rain_mm += h.precip_mm_h * dt_h * (0.3 if s.sheltered else 1.0)
        s.wet = s.wet or s.rain_mm >= WET_AFTER_MM
    elif s.wet and rng.random() < 1 - math.exp(-DRY_RATE_H * dt_h):
        s.wet, s.rain_mm = False, 0.0
    # hypothermia dose and thresholds
    s.cold_dose += cold_dose_rate_per_h(p, h, s) * dt_h
    if s.cold_dose >= F_IMMOBILE:
        s.moving, s.immobile, s.exhausted = False, True, True
    if s.cold_dose >= F_UNRESP:
        s.unresponsive = True
    if s.cold_dose >= 1.0:
        s.dead = True
    if h.dark and not s.moving:
        if not s.night_drawn:
            s.asleep, s.night_drawn = bool(rng.random() < SLEEP_P), True
    else:
        s.asleep, s.night_drawn = False, False
    return s


def can_respond(s):
    """Would act on a call / drone now (subject.py's `responsive`, made state-dependent)."""
    return s.responsive and not (s.evading or s.unresponsive or s.asleep or s.dead)


def visibility_factor(s):
    """Multiplier on the engine's persistent visibility draw (engine `conceal`, higher = easier to see)."""
    if s.signalling:
        return 1.0
    f = 1.0
    if s.sheltered:
        f *= SHELTER_VIS
    if s.evading:
        f *= HIDE_VIS
    return f


def speed_multiplier(p, h, s, slope=None):
    """Multiplier on subject.py's net displacement speed u_net (0.064 m/s)."""
    if not s.moving:
        return 0.0
    m = max(FATIGUE_FLOOR, 1.0 - FATIGUE_PER_H * s.moving_h)
    if h.dark:
        m *= NIGHT_SPEED
    if slope is not None:
        m *= tobler_factor(slope)
    return m


def shelter_cell(kappa, r, c, radius_cells=2):
    """Cell to shelter in: densest crown (lowest gap fraction kappa) within radius (ASSUMED 2 cells = 50 m)."""
    n0, n1 = kappa.shape
    r0, r1 = max(r - radius_cells, 0), min(r + radius_cells + 1, n0)
    c0, c1 = max(c - radius_cells, 0), min(c + radius_cells + 1, n1)
    sub = kappa[r0:r1, c0:c1]
    i, j = np.unravel_index(int(np.argmin(sub)), sub.shape)
    return r0 + i, c0 + j


SURV_EDGES_H = (0.0, 24.0, 48.0, 72.0, 96.0)
MIN_SURV_N = 10             # rows with fewer cases fall back to the hiker row (der)


def p_alive(p, t_lost_h):
    """ISRID P(alive | found at t_lost_h), wilderness, step function at 24 h blocks (K08 p.89 definition)."""
    i = int(np.searchsorted(SURV_EDGES_H, t_lost_h, side="right") - 1)
    i = min(max(i, 0), 4)
    if p.survival_n[i] < MIN_SURV_N:
        return CATS["hiker"].survival[i]
    return p.survival[i]


def run(p, hours, rng, s=None, dt_min=5.0):
    """Step a subject through a list of Hour objects (spin-up from the LKP). Returns the final State and a per-hour
    trace of (moving, sheltered, immobile, unresponsive, wet, cold_dose)."""
    s = s or draw_subject(rng, p.name)
    trace = []
    for h in hours:
        for _ in range(int(round(60 / dt_min))):
            step(p, h, s, dt_min, rng)
        trace.append((s.moving, s.sheltered, s.immobile, s.unresponsive, s.wet, s.cold_dose))
    return s, trace
