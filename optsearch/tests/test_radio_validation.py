"""world/radio.py against measured forest links (W12, world item F1, 12-06).

Reference measurement: Bianco & Marrocco, "Body-UAV Near-Ground LoRa Links through a Mediterranean Forest", IEEE TAP
2023, arXiv 2303.12754. 868 MHz, SF7/125, 14 dBm; UAV (0 dBi dipole) hovering at the forest edge at h = 3 / 10 / 30 m;
body-worn receiver (jacket pocket, ~1.3 m) walking up to 720 m into a ~10 m young poplar stand on flat ground.
  Eq. (1) / Table III: PL = 10.69 + 41.9 log10 d - 0.12 h  (sigma_SF 8.05 dB); PL excludes body gain -11 dBi and
  polarization -6.2 dB (Eq. 3).  Table II: radio range 597 / 676 / 589 m at h = 3 / 10 / 30 m.
Receiver sensitivity for the range check: 50 % packet delivery at about -129 dBm on SX1276 boards at SF7/125 (LoRa-SaR
avalanche dataset, Zenodo 13932869, max-distance walks: PDR 0.84 at -125 dBm, 0.3-0.6 at -130 dBm), +-2 dB.
"""
import inspect
import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq

from optsearch.world import radio as R

F_BIANCO = 0.868
H_UAV = (3.0, 10.0, 30.0)
H_BODY = 1.3
RANGE_MEAS = {3.0: 597.0, 10.0: 676.0, 30.0: 589.0}
MAPL_BIANCO = 14.0 + 0.0 - 11.0 - 6.2 + 129.0          # Ptx + G_uav + G_body + polarization - S_50
SIGMA_SF = 8.05


class Stand:
    """Flat ground; forest from x = 2 m on (the UAV hovers at x = 0, just outside); canopy from `chm` (rows = y,
    cols = x, 1 m pixels) or a uniform `h`."""

    def __init__(self, h=10.0, chm=None):
        self.h, self.chm = h, chm

    def ground(self, x, y):
        return np.zeros(np.shape(x))

    def canopy(self, x, y):
        x = np.asarray(x, float)
        if self.chm is None:
            c = np.full(x.shape, self.h)
        else:
            r = np.clip(np.asarray(y, float).astype(int) + self.chm.shape[0] // 2, 0, self.chm.shape[0] - 1)
            c = self.chm[r, np.clip(x.astype(int), 0, self.chm.shape[1] - 1)]
        return np.where(x >= 2.0, c, 0.0)


def eq1(d, h):
    return 10.69 + 41.9 * np.log10(d) - 0.12 * h


def _pl(L, d, h):
    d = np.atleast_1d(np.asarray(d, float))
    return L.path_loss(np.zeros((len(d), 2)), h, np.c_[d, np.zeros(len(d))], H_BODY, f_ghz=F_BIANCO)


DS = np.arange(100.0, 701.0, 50.0)


def test_bianco_path_loss_curve_flat_stand():
    """model PL within the measured scatter of Eq. (1) at every height and distance, no height bias."""
    L = R.LinkModel(Stand(10.0))
    for h in H_UAV:
        res = _pl(L, DS, h) - eq1(DS, h)
        assert abs(np.median(res)) <= 3.0, f"h={h}: median model - Eq.1 = {np.median(res):.1f} dB"
        assert np.abs(res).max() <= SIGMA_SF, f"h={h}: max |model - Eq.1| = {np.abs(res).max():.1f} dB"


def test_bianco_range_inside_measured_envelope():
    """distance where model median PL meets the Bianco budget lies in the measured 589-676 m envelope, widened by the
    +-2 dB sensitivity uncertainty (x/ 1.12 at 41.9 dB/decade)."""
    L = R.LinkModel(Stand(10.0))
    lo, hi = min(RANGE_MEAS.values()) / 1.12, max(RANGE_MEAS.values()) * 1.12
    for h in H_UAV:
        d50 = brentq(lambda d: float(_pl(L, d, h)[0]) - MAPL_BIANCO, 50.0, 5000.0)
        assert lo <= d50 <= hi, f"h={h}: model range {d50:.0f} m outside [{lo:.0f}, {hi:.0f}] (measured {RANGE_MEAS[h]:.0f})"


def test_bianco_height_insensitivity():
    """Measured eta = 0.12 dB/m (3.2 dB from 3 to 30 m). The pre-12-06 model (plane earth + flat-ground Deygout +
    penalty) gave 22 dB at 600 m and a 292 m range at h = 3 m."""
    L = R.LinkModel(Stand(10.0))
    p = [float(_pl(L, 600.0, h)[0]) for h in H_UAV]
    assert max(p) - min(p) <= 3.2 + 3.0, f"PL(600 m) over h = 3/10/30 m: {np.round(p, 1)}"


def test_lateral_variant_also_inside_data():
    """sensitivity variant (lateral-wave slope beyond P.833 saturation) stays inside the measured scatter too."""
    fol = replace(R.Foliage(), lateral_db_dec=10.0, near_ground_db=R.LATERAL_NG_DB)
    L = R.LinkModel(Stand(10.0), fol)
    for h in H_UAV:
        res = _pl(L, DS, h) - eq1(DS, h)
        assert abs(np.median(res)) <= 4.0 and np.abs(res).max() <= SIGMA_SF, f"h={h}: {np.round(res, 1)}"


@pytest.fixture(scope="module")
def dev_textures():
    """most-forested 800 m x 101 m strips of three dev sites' 1 m CHM, rescaled to a 10 m p90 (Bianco's stand)."""
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "results", "scripts"))
    try:
        from _pool import _site
        out = []
        for sid in ("E1a_smokies", "E5b_columbia", "E2b_olympic"):
            w = _site(sid).chm_window()
            best = max(((w[r:r + 101, c:c + 800] > 5).mean(), r, c) for r in range(0, 9000, 500)
                       for c in range(0, 9000, 800))
            b = w[best[1]:best[1] + 101, best[2]:best[2] + 800].astype(float)
            out.append(b * (10.0 / np.percentile(b, 90)))
        return out
    except (FileNotFoundError, ImportError) as e:
        pytest.skip(f"dev site data unavailable: {e}")


def test_bianco_on_dev_site_chm_textures(dev_textures):
    """real 1 m CHM texture (gaps, crowns) instead of a uniform slab: still inside the measured scatter."""
    for chm in dev_textures:
        L = R.LinkModel(Stand(chm=chm))
        for h in H_UAV:
            res = _pl(L, DS, h) - eq1(DS, h)
            assert abs(np.median(res)) <= 6.0 and np.abs(res).max() <= 1.5 * SIGMA_SF, f"h={h}: {np.round(res, 1)}"


def test_no_ground_double_count():
    """no Deygout loss from smooth flat ground (plane earth already covers it), and FSPL (not plane earth) when a
    terminal is in woodland."""
    L = R.LinkModel(Stand(0.0))
    _, p = L.path_loss([[0.0, 0.0]], 3.0, [[600.0, 0.0]], H_BODY, return_parts=True)
    assert p["diff"][0] < 1e-6 and p["foliage"][0] == 0.0
    assert p["base"][0] > R.fspl_db(600.0, 0.915) + 5          # open low link: plane earth applies
    L = R.LinkModel(Stand(10.0))
    _, p = L.path_loss([[0.0, 0.0]], 3.0, [[600.0, 0.0]], H_BODY, return_parts=True)
    assert abs(p["base"][0] - R.fspl_db(p["d"][0], 0.915)) < 1e-9


def test_crown_gap_does_not_split_woodland_run():
    """a 1-3 m CHM gap inside a stand changes PL by < 1 dB (it used to add a second A_m plus canopy knife edges)."""
    chm = np.full((11, 900), 25.0)
    chm[:, 300:303] = 0.0
    L0 = R.LinkModel(Stand(25.0)); L1 = R.LinkModel(Stand(chm=chm))
    a, b = [[10.0, 0.0]], [[610.0, 0.0]]
    assert abs(float(L1.path_loss(a, 5.0, b, 5.0)[0]) - float(L0.path_loss(a, 5.0, b, 5.0)[0])) < 1.0


@pytest.mark.parametrize("radio", ["halow", "lora"])
def test_p_up_is_engine_link_expectation(radio):
    """Radio.p_up == mean of the engine's link event (sim/engine.py _links) over shadowing, per-update fade and the
    stationary burst state, simulated here with the engine's formula."""
    rad = R.RADIOS[radio]
    rng = np.random.default_rng(0)
    n = 400_000
    for pl in (rad.mapl - 25.0, rad.mapl - 6.0, rad.mapl, rad.mapl + 6.0):
        bad = rng.random(n) < rad.p_bad
        plt = pl + rng.normal(0, rad.sigma_db, n) + rng.normal(0, rad.step_fade_db, n) + np.where(bad, rad.burst_db, 0)
        mc = float((rad.goodput(plt) > 0).mean())
        assert abs(float(rad.p_up(pl)) - mc) < 0.005, f"{radio} PL {pl:.1f}: p_up {float(rad.p_up(pl)):.4f} vs MC {mc:.4f}"


def test_engine_fade_constant_matches_radio():
    """the engine draws its per-update fade with sd 2.0 dB; Radio.step_fade_db must equal it (or the engine use it)."""
    from optsearch.sim import engine as E
    src = inspect.getsource(E)
    assert "step_fade_db" in src or (f"normal(0, {R.HALOW.step_fade_db})" in src and R.HALOW.step_fade_db == R.LORA.step_fade_db)
    assert "goodput(plt)" in src                                  # default margin = Radio.margin_db


def test_bianco_budget_lora_platform_sanity():
    """our 915 MHz LoRa budget (22 dBm, 2+2 dBi, -124 dBm) exceeds Bianco's body-worn link by ~23 dB, so on the same
    flat one-woodland-end geometry the 50 % range must be well beyond the measured 600 m (but not free-space km)."""
    L = R.LinkModel(Stand(10.0))
    f = lambda d: float(L.path_loss([[0.0, 0.0]], 10.0, [[d, 0.0]], 5.0)[0])
    thr = R.LORA.mapl - R.LORA.margin_db
    d50 = brentq(lambda d: f(d) - thr, 50.0, 50_000.0)
    assert 1500.0 < d50 < 20_000.0, d50
    assert math.isfinite(d50)
