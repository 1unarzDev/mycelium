"""Regression tests for the M0 world (world/, sim/, plan/). Run: PYTHONPATH=. pytest -q optsearch/tests/test_uc_world.py"""
import ast
import inspect
import pathlib

import numpy as np
import pytest

from optsearch.world import flight as F, radio as R, site as S

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def site():
    return S.load("E1a_smokies")


def test_endurance_matches_datasheet_arithmetic():
    # PARAMS §2: option A 14.5 min, option B 21.8 min hover endurance with 20 % reserve
    assert abs(F.summary(F.AF)["endurance_hover_min"] - 14.5) < 0.2
    assert abs(F.summary(F.AIRFRAME_B)["endurance_hover_min"] - 21.8) < 0.2


def test_radios_are_915mhz():
    # LESSONS bug 1: the old link model defaulted to 2.4 GHz
    for r in R.RADIOS.values():
        assert abs(r.f_ghz - 0.915) < 1e-9
    sig = inspect.signature(R.LinkModel.path_loss)
    assert sig.parameters["f_ghz"].default == 0.915


def test_canopy_comes_from_chm_not_flat(site):
    # LESSONS bug 2: canopy was a flat 20 m wherever tree_frac > 0.5
    rng = np.random.default_rng(0)
    xs, ys = rng.uniform(-4000, 4000, 2000), rng.uniform(-4000, 4000, 2000)
    h = site.canopy(xs, ys)
    assert len(np.unique(h)) > 10 and h.max() > 20.5


def test_foliage_counted_once_when_path_is_all_woodland(site):
    # LESSONS bug 3: both-ends-under-canopy double-counted foliage
    L = R.LinkModel(site)
    cov = site.cells["cover"]
    r, c = np.argwhere(cov > 0.95)[0]
    x, y = S.Site.cell_xy(r, c)
    pl, parts = L.path_loss([[x, y]], 3.0, [[x + 20.0, y]], 3.0, return_parts=True)
    if parts["wood_a"][0] >= parts["d"][0] - 1.0:              # one woodland run spans the whole path
        assert parts["wood_b"][0] == 0.0
        assert parts["foliage"][0] <= L.fol.am(0.915) + L.fol.near_ground_db + 1e-6


def test_safe_speed_rule():
    # owner #19: v t_d + v^2 / 2a = d_free; detector load lowers safe speed (#21)
    n, d = np.array([0.05]), np.array([0.25])
    v1, v0 = F.v_safe(n, d, det_on=1.0)[0], F.v_safe(n, d, det_on=0.0)[0]
    dfree = F.free_path(n, d)[0]
    td = F.stop_delay(det_on=1.0)                         # latency + jerk-limited braking onset (W13 F2)
    assert abs(v1 * td + v1 ** 2 / (2 * F.AF.a_brake) - dfree) < 1e-6
    assert v1 < v0


BANNED = {"subject", "adj", "err", "fade_bad", "shadow", "conceal", "inject", "lost_cause", "kappa_true"}
BANNED_KEYS = {"true"}                      # packet truth flag


def test_policies_do_not_read_truth():
    """policies may not touch truth attributes of the world (only knowledge, own drone, static layers)."""
    for f in ["plan/greedy.py", "plan/rollout.py", "plan/respond.py", "plan/baselines.py", "belief/team.py",
              "belief/grid.py", "plan/comms_baselines.py"]:
        tree = ast.parse((ROOT / f).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in BANNED:
                pytest.fail(f"{f}:{node.lineno} reads truth attribute .{node.attr}")
            if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value in BANNED_KEYS:
                pytest.fail(f"{f}:{node.lineno} reads packet truth key [{node.slice.value!r}]")
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
                    and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value in BANNED_KEYS):
                pytest.fail(f"{f}:{node.lineno} reads packet truth key .get({node.args[0].value!r})")
