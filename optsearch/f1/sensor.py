"""E-ML2 sensor parameters at F1 (prereg experiments/E-ML2-perception, FROZEN v2; code gaps G1/G2). Numpy only.

The F1 env reads p_conf / q_conf as module constants (f0.params P). E-ML2 needs them per world and per belief, so
Static carries an optional `sens` vector (default None = the constant path, not traced -> bitwise default):

  sens = [pconf_w, qconf_w, pconf_b, qconf_b, clip]   float32
    world  : a confirm look at a true object is positive w.p. min(pconf_w vfix, clip), at a false alarm w.p. qconf_w
    belief : the look's LLR uses pce_b = min(pconf_b vfix, clip) and qconf_b
  clip = +inf when no clip is wanted (min(x, inf) == x exactly).

The booked negative search evidence lnq = log(1 - q p vis) (f1.env.to_static) is rebuilt from a chosen p (G2):
the belief's pconf_b (consistent arms) or the nominal P.p_conf (R2c and M+-c split arms).
"""
import math
import numpy as np

SENS_FIELDS = ("pconf_w", "qconf_w", "pconf_b", "qconf_b", "clip")
CHANGED_FIELDS = ("sens", "lnq")          # the only Static fields sensor_static may change (prereg G1 test)


def lnq_table(q, visb, pconf, clip=None):
    """(Bp, S, 4) float64 log(1 - q min(pconf vis, clip)). With clip None (or not binding) this is exactly the
    expression f1.env.to_static has always used (same float64 op order), so the default stays bitwise."""
    q = np.asarray(q, np.float64)
    visb = np.asarray(visb, np.float64)
    if clip is None or not np.any(pconf * visb > clip):
        return np.log1p(-np.clip(q * pconf * visb[:, None, None], 0, 1 - 1e-7))
    pce = np.minimum(pconf * visb, clip)
    return np.log1p(-np.clip(q * pce[:, None, None], 0, 1 - 1e-7))


def sens_vector(pconf_w, qconf_w, pconf_b, qconf_b, clip=math.inf):
    v = np.array([pconf_w, qconf_w, pconf_b, qconf_b, clip], np.float32)
    assert np.all(np.isfinite(v[:4])) and np.all(v[:4] > 0) and v[4] > 0, v
    assert v[1] < 1 and v[3] < 1, "q_conf must be < 1"
    return v


def sensor_static(S, w, pconf_w, qconf_w, pconf_b, qconf_b, clip=math.inf, lnq_pconf=None, asarray=None):
    """S with `sens` set and lnq rebuilt. lnq_pconf: the p used in lnq (default pconf_b, i.e. the consistent belief;
    pass the nominal p_conf for the split arms). The clip applies to lnq only when it comes from the belief.
    asarray: array constructor for the Static (jnp.asarray in the env; np.asarray in numpy tests)."""
    if getattr(w, "lim", False):
        raise ValueError("sensor_static is F1-only (F0-limit keeps F0's constants)")
    asarray = asarray or np.asarray
    lp = pconf_b if lnq_pconf is None else lnq_pconf
    lc = clip if (lnq_pconf is None and math.isfinite(clip)) else None
    lnq = lnq_table(w.q, w.visb, lp, lc).astype(np.float32)
    return S._replace(sens=asarray(sens_vector(pconf_w, qconf_w, pconf_b, qconf_b, clip)), lnq=asarray(lnq))


def clip_bind_share(visb, pconf, clip, valid=None):
    """Share of (valid) blocks whose pconf vis exceeds the clip (a block-level companion to the look-level count the
    env reports as info['sens_bind'] / info['sens_looks'])."""
    visb = np.asarray(visb, np.float64)
    m = np.ones(len(visb), bool) if valid is None else np.asarray(valid, bool)
    return float(np.mean(pconf * visb[m] > clip)) if m.any() else 0.0
