"""C3 route toggles (HANDOFF_6H.md section 4 C3; theory.md section 4b, D0100). Named parameters only (D0104).

Each route of the completeness theorem is a NAMED switch over a mechanism that already exists in F1; nothing new is
simulated. Defaults reproduce the plain `f1.world.build_world(site, area)` path bitwise (tests/test_c3_routes.py).

  route (i)   objective  psi_T: None = RMST at H (default); T = indicator objective 1{tau <= T} (scored, and rules
                         re-selected, on it). Scoring-only: the simulator is unchanged.
  route (ii)  delivery   "cell" (default; clearing base, realism flags off: W(X) ~ a function of the subject's cell)
                         | "shadow" (canopy base + imagery-gate bundle rf_flags(gate, refix, sublink) on: terrain-
                         shadowed links, relays and teammates matter). Existing base / rf mechanisms.
  route (iii) motion     motion preset name (default "static"). F1 needs products ppub_<name> for it (the shipped
                         products have hashimoto and fast; W4's behaviour-profile presets need products before use).
  route (iv)  elimination  NO MECHANISM: the base dispatches only on a held candidate (no dispatch by elimination in
                         F0/F1). Not toggleable this push (no new sim features).
  route (v)   fa_rate    None = env default (F0Params.fa_rate = 0.033 per drone-minute, FIELD_ROC, the field rate);
                         a float sets it (0.0 = no false alarms). Mechanism: the existing claims.nofa patch of the
                         module constant P (E1.P, E0.P, PO.P) with the compiled-runner caches cleared, scoped by a
                         context manager. One fa value per process at a time (fine for per-cell jobs; a mixed-fa
                         generalist would need fa as data in Static).

CONTROL (all routes off) = stationary subject, fa = 0, cell-only delivery, no horizon.
"""
from contextlib import contextmanager
from dataclasses import dataclass, asdict, replace
import numpy as np

H = 480
RF_OFF = (False, False, False, False, False, False)
RF_SHADOW = (True, True, True, False, False, False)     # = rf_flags(gate=True, refix=True, sublink=True) = claims.RF_ON
DELIVERY = {"cell": ("clearing", RF_OFF), "shadow": ("canopy", RF_SHADOW)}


@dataclass(frozen=True)
class RouteCfg:
    psi_T: int = None          # (i)   None = RMST; T minutes = P(delivered by T) objective
    delivery: str = "cell"     # (ii)  "cell" | "shadow"
    motion: str = "static"     # (iii) motion preset name
    fa_rate: float = None      # (v)   None = env default (0.033 / drone-min); float overrides

    def __post_init__(self):
        if self.delivery not in DELIVERY:
            raise ValueError(f"delivery must be one of {list(DELIVERY)}, got {self.delivery!r}")
        if self.psi_T is not None and not 0 < int(self.psi_T) <= H:
            raise ValueError(f"psi_T must be in (0, {H}]")

    @property
    def base(self):
        return DELIVERY[self.delivery][0]

    @property
    def rf(self):
        return DELIVERY[self.delivery][1]

    def routes_on(self):
        """Which theorem routes this config opens (iv never: no mechanism)."""
        from optsearch.f0.params import F0Params
        fa = F0Params().fa_rate if self.fa_rate is None else self.fa_rate
        return dict(i=self.psi_T is not None, ii=self.delivery != "cell", iii=self.motion != "static", v=fa > 0)

    def as_dict(self):
        return asdict(self)


CONTROL = RouteCfg(psi_T=None, delivery="cell", motion="static", fa_rate=0.0)
FIELD_FA = None                                      # env default 0.033 = FIELD_ROC field rate


def cell_cfg(route, mobile="fast"):
    """Single-route cells = CONTROL with one route opened; 'all' opens every toggleable route."""
    return {"control": CONTROL,
            "i": replace(CONTROL, psi_T=120),
            "ii": replace(CONTROL, delivery="shadow"),
            "iii": replace(CONTROL, motion=mobile),
            "v": replace(CONTROL, fa_rate=FIELD_FA),
            "all": RouteCfg(psi_T=120, delivery="shadow", motion=mobile, fa_rate=FIELD_FA)}[route]


def build(site, cfg: RouteCfg, area=75, **wkw):
    """-> (world, Static) for the F1 world of this route config. Extra kwargs go to f1.world.build_world."""
    from optsearch.f1.world import build_world
    from optsearch.f1 import env as E
    w = build_world(site, area, cfg.motion, base=cfg.base, rf=cfg.rf, **wkw)
    return w, E.to_static(w)


_RUNNER_CACHES = []          # extra lru-cached runner factories to clear when P changes (ldel registers here)


@contextmanager
def fa_scope(cfg: RouteCfg):
    """Apply cfg.fa_rate for the duration (no-op when None). Clears compiled runners on entry and exit, since they
    captured P at trace time (same mechanism as f1.claims.nofa/restore)."""
    if cfg.fa_rate is None:
        yield
        return
    from optsearch.f1 import env as E1, rollout as RO1
    from optsearch.f0 import env as E0, policies as PO
    from optsearch.f0.params import F0Params
    p0 = (E1.P, E0.P, PO.P)
    clear = lambda: [RO1.make_runner.cache_clear()] + [c.cache_clear() for c in _RUNNER_CACHES]
    E1.P = E0.P = PO.P = replace(F0Params(), fa_rate=float(cfg.fa_rate))
    clear()
    try:
        yield
    finally:
        E1.P, E0.P, PO.P = p0
        clear()


def J_obj(tau, cfg: RouteCfg, ra=1):
    """Per-episode loss in the cell's objective. RMST: min(tau*, H) minutes. psi_T: 1 - 1{tau* <= T} (a loss in
    [0, 1]). tau: (B, NR) or (B,) dispatch times (-1 = never)."""
    t = np.asarray(tau)
    t = t[..., ra] if t.ndim > 1 else t
    if cfg.psi_T is None:
        return np.where(t >= 0, np.minimum(t, H), H).astype(float)
    return 1.0 - ((t >= 0) & (t <= cfg.psi_T)).astype(float)


def mie_psi(tau_rule, cfg: RouteCfg, ra=1, shift=5):
    """psi-cells: minimum important effect = psi change of a uniform 5-min shift of the rule's tau* (plan section 2)."""
    t = np.asarray(tau_rule)
    t = t[..., ra] if t.ndim > 1 else t
    ts = np.where(t >= 0, t + shift, t)
    return float(J_obj(ts, cfg).mean() - J_obj(t, cfg).mean())
