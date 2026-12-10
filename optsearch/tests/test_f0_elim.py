"""OP-9 dispatch-by-elimination flag (rf[6]): default worlds keep the 6-flag tuple (bitwise golden: campaign/elim_golden)."""
import numpy as np
from optsearch.f0 import env as E


def test_rf_flags_default_unchanged():
    assert len(E.rf_flags()) == 6 and len(E.rf_flags(gate=1, refix=1, sublink=1)) == 6
    assert E.rf_flags(elim=True)[6] is True and len(E.rf_flags(elim=True)) == 7


def test_elim_enabled_trace_check():
    class S:                       # only .rf is read
        rf = np.zeros(6, bool)
    assert not E.elim_enabled(S)
    S.rf = np.zeros(7, bool)
    assert E.elim_enabled(S)
