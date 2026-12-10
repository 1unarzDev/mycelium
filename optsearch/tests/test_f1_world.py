"""S2 tests: F1 World / Static are F0 supersets; F0-limit and factor switches revert exactly; planner-computable
region fields are sane; guards. CPU, < 2 GB. Needs 50 % products for E6b_joshuatree and E2b_olympic."""
import dataclasses
import numpy as np
import pytest

from optsearch.f0 import world as W0, env as E0
from optsearch.f1 import world as W1, env as E1

SITE = "E2b_olympic"


def test_world_and_static_are_f0_supersets():
    f0 = [f.name for f in dataclasses.fields(W0.World)]
    f1 = [f.name for f in dataclasses.fields(W1.World)]
    assert f1[:len(f0)] == f0
    assert E1.Static._fields[:len(E0.Static._fields)] == E0.Static._fields
    assert E1.Obs._fields[:len(E0.Obs._fields)] == E0.Obs._fields
    assert E1.Act._fields[:3] == E0.Act._fields


def test_factor_switches_revert_region_fields():
    w0 = W0.build_world(SITE, 50, "hashimoto", base="canopy")
    wl = W1.build_world(SITE, 50, "hashimoto", base="canopy", factors=dict(links=False))
    assert np.array_equal(wl.p_rr, w0.p_rr) and np.array_equal(wl.p_rb, w0.p_rb)
    wd = W1.build_world(SITE, 50, "hashimoto", base="canopy", factors=dict(detection=False))
    assert np.array_equal(wd.rate, w0.rate)
    wm = W1.build_world(SITE, 50, "hashimoto", base="canopy", factors=dict(motion=False))
    assert np.allclose(wm.P_tab, w0.P_tab, atol=1e-6)
    wr = W1.build_world(SITE, 50, "hashimoto", base="canopy", factors=dict(resolution=False))
    assert wr.nsub == 1 and wr.Bp == w0.Rp


def test_planner_fields_sane():
    w = W1.build_world(SITE, 50, "hashimoto", base="clearing")
    R = w.R
    assert np.all((w.p_rr >= 0) & (w.p_rr <= 1)) and np.allclose(w.p_rr[:, :R, :R], w.p_rr[:, :R, :R].transpose(0, 2, 1), atol=1e-6)
    assert np.allclose(w.P_tab.sum(1), 1.0, atol=1e-5) and np.allclose(w.ppub.sum(1), 1.0, atol=1e-5)
    assert np.allclose(w.P_tab[:, :R], w.ppub[:, :16 * R].reshape(-1, R, 16).sum(2), atol=1e-6)
    # a drone over the clearing links to the base (F0 forced the whole base region to 1; F1 computes it)
    from scipy.special import ndtr
    B = 16 * R
    i, j = np.divmod(np.arange(16), 4)
    sxy = np.stack([(w.blk_xy[:B, 0][:, None] - 0.09375 + 0.0625 * j).ravel(), (w.blk_xy[:B, 1][:, None] + 0.09375 - 0.0625 * i).ravel()], 1)
    k = int(np.argmin(np.linalg.norm(sxy - w.base_xy, axis=1)))
    assert ndtr((w.mapl - w.pl_db[1, :B].reshape(-1)[k]) / 6.0) > 0.9
    assert np.all(w.rate[:, :R] > 0) and np.all(w.tsweep > 0)


def test_base_alias_and_foliage_ordering():
    """Canopy base d100: light foliage links more than nominal; the 915 MHz arm links more than 2.4 GHz."""
    def mean_p(**kw):
        w = W1.build_world(SITE, 50, "static", base="d100", **kw)
        from scipy.special import ndtr
        return float(ndtr((w.mapl - w.pl_db[0, :16 * w.R].astype(float)) / 6.0).mean())
    lo, nom, W = mean_p(foliage="low"), mean_p(foliage="nom"), mean_p(foliage="W")
    assert lo >= nom
    assert mean_p(arm="hw", foliage="nom") > nom
    wc = W1.build_world(SITE, 50, "static", base="canopy")
    wi = W1.build_world(SITE, 50, "static", base="ipp")
    assert np.array_equal(wc.pl_db, wi.pl_db)


def test_link_offset_moves_path_loss():
    a = W1.build_world(SITE, 50, "static", base="clearing")
    b = W1.build_world(SITE, 50, "static", base="clearing", offset_db=5.0)
    B = 16 * a.R
    assert np.allclose(b.pl_dd[:, :B, :B].astype(float) - a.pl_dd[:, :B, :B].astype(float), 5.0, atol=0.5)   # fp16 tables: 2 ulps at 128-512 dB


def test_guards(monkeypatch, tmp_path):
    monkeypatch.setattr(W1, "F1P_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        W1.load_products(SITE, 50)
    from optsearch.f1.products.build import build
    monkeypatch.delenv("OPTSEARCH_EVAL_TOKEN", raising=False)
    with pytest.raises(PermissionError):
        build("E2c_rainier", 50)
