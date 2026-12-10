"""F1 policies: F0's baseline family unchanged (region-level API), with Flags converted to F1 Flags (search speed).
The speed / altitude equal-budget tuning grid (plan 2.8, review item 8) is added at S7 via `with_speed`."""
import numpy as np
from optsearch.f0.policies import (PolicyParams, PState, init_pstate, baseline_policy, arm_grid,  # noqa: F401
                                   make_config as _make_config0)
from optsearch.f0 import policies as _P0
from .env import Flags

ARMS = getattr(_P0, "ARMS", None)


def to_f1_flags(fl, spd=1):
    return Flags(perfect=np.asarray(fl.perfect), sbd=np.asarray(fl.sbd), branch=np.asarray(getattr(fl, "branch", False)),
                 spd=np.asarray(spd, np.int32))


def make_config(*a, spd=1, **k):
    pp, fl = _make_config0(*a, **k)
    return pp, to_f1_flags(fl, spd)


def with_speed(fl, spd):
    return fl._replace(spd=np.asarray(spd, np.int32))
