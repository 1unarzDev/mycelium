"""Fleet specs for the evaluation harnesses (SYSTEM §13): team grammar, team construction, fleet price.

Team grammar (one string per regime; whitespace ignored)
--------------------------------------------------------
  legacy   N<s>R<r>[A<a>]            s searchers + r relays + a perching anchors, all airframe A (frozen-world teams).
  fleet    group(+group)*            groups in the order written (planners see drones in that order)
  group    <count><class>[<role>][<cams>][@<compute>]
    class  letter A-F + optional     airframe class = key of flight.CLASSES (W19/W20 values): A current, B 186 Wh
           capitals / digits         variant, C compact long-endurance, C2 cheap above-canopy, D large multirotor (DN:
                                     with the nav kit), E fixed-wing VTOL, F / F100 tethered relay
    role   (none) searcher | r relay | p perching anchor (role relay, perch=True). Tethers (F, F100) are relays by default.
    cams   :k1[.k2]  replace the class default camera of the same modality (detect.mod_of) by key k of detect.CAMS
           =k1[.k2]  exact camera tuple
           default   DroneSpec's cameras restricted to the airframe's cams_ok (when declared)
    compute  @tier: flight.COMPUTE key (nav / detector computer: latency -> v_safe; tiled cameras need a big one)
  examples "4C", "3A+1F", "2A+2C", "6A:thermal_320", "2D:thermal_1280r+4A", "4C:thermal_1280t@orin_agx",
           "2DN+4A", "3A+1Ar" (= N3R1), "4C=thermal".
Class A drones are built without the `airframe` field, so legacy and "...A" teams are bit-identical to the frozen world
(and run before the per-drone refactor lands); other classes need DroneSpec(airframe=...) (W20, I1).

Fleet price (USD). Without a table: sum of the airframes' published kit prices (flight.Airframe.price_usd, W19:
  airframe + its standard payload and packs as sold); None if any class has no price. With a price table JSON (default
  results/fleet/prices.json, or $OPTSEARCH_PRICES):
  {"airframe": {"A": usd, ...},        airframe incl. flight stack and radio, no cameras, no packs
   "camera":   {"rgb": usd, "thermal": usd, "t320": usd, ...},
   "pack":     {"A": usd, ...},        one battery pack of that class
   "tether_station": usd}              optional extra for class F
  drone price = airframe + sum(camera of its cams) + packs_per_drone x pack; fleet = sum over drones. Any missing entry
  makes the fleet price None (never a silent zero).
"""
import json
import os
import re

LEGACY = re.compile(r"N(\d+)R(\d+)(?:A(\d+))?")
GROUP = re.compile(r"(\d+)([A-F][A-Z0-9]*)([rp]?)(?:([:=])([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*))?(?:@([a-z0-9_]+))?")
PRICES_JSON = os.path.join(os.path.dirname(__file__), "..", "..", "results", "fleet", "prices.json")
_PRICES = {}


def parse_team(tm):
    """team string -> list of groups dict(n, cls, role, perch, cams_op, cams). Raises ValueError on bad specs."""
    tm = "".join(str(tm).split())
    m = LEGACY.fullmatch(tm)
    if m:
        s, r, a = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
        out = [dict(n=s, cls="A", role="searcher", perch=False, cams_op=None, cams=None),
               dict(n=r, cls="A", role="relay", perch=False, cams_op=None, cams=None),
               dict(n=a, cls="A", role="relay", perch=True, cams_op=None, cams=None)]
        return [g for g in out if g["n"] > 0]
    out = []
    for part in tm.split("+"):
        g = GROUP.fullmatch(part)
        if not g:
            raise ValueError(f"team spec {tm!r}: group {part!r} is not <count><class A-F>[r|p][:cams|=cams] "
                             f"(or legacy N<s>R<r>[A<a>])")
        n, cls, ro, op, cams, comp = int(g.group(1)), g.group(2), g.group(3), g.group(4), g.group(5), g.group(6)
        if n <= 0:
            raise ValueError(f"team spec {tm!r}: zero-size group {part!r}")
        role = "relay" if (ro in ("r", "p") or (cls.startswith("F") and not ro)) else "searcher"   # F, F100: tethers
        out.append(dict(n=n, cls=cls, role=role, perch=(ro == "p"), cams_op=op,
                        cams=tuple(cams.split(".")) if cams else None, compute=comp))
    return out


def team_size(tm):
    return sum(g["n"] for g in parse_team(tm))


def team_counts(tm):
    """(searchers, relays, anchors) of a team string."""
    gs = parse_team(tm)
    return (sum(g["n"] for g in gs if g["role"] == "searcher"),
            sum(g["n"] for g in gs if g["role"] == "relay" and not g["perch"]),
            sum(g["n"] for g in gs if g["perch"]))


def modality(cam):
    """detector modality of a camera key (detect.mod_of); unknown keys by prefix (World rejects them anyway)."""
    from optsearch.world import detect as D
    if cam in D.CAMS:
        return D.mod_of(cam)
    return "rgb" if cam.startswith("rgb") else "thermal" if cam.startswith(("t", "thermal")) else cam


def _cams(default, op, cams):
    if op is None:
        return None
    if op == "=":
        return tuple(cams)
    out = list(default)
    for k in cams:
        mk = modality(k)
        idx = [i for i, c in enumerate(out) if modality(c) == mk]
        if idx:
            out[idx[0]] = k
        else:
            out.append(k)
    return tuple(out)


def make_team(tm, **spec_kw):
    """list of engine DroneSpecs for a team string (spec_kw, e.g. radio=, go to every drone)."""
    from optsearch.sim import engine as E
    team = []
    for g in parse_team(tm):
        kw = dict(spec_kw)
        if g["role"] != "searcher":
            kw["role"] = g["role"]
        if g["perch"]:
            kw["perch"] = True
        if g["cls"] != "A":
            kw["airframe"] = g["cls"]
        if g.get("compute"):
            kw["compute"] = g["compute"]
        try:
            sp0 = E.DroneSpec(**kw)
        except TypeError as e:
            raise ValueError(f"team {tm!r}: class {g['cls']} needs DroneSpec(airframe=...) (W20 per-drone refactor): "
                             f"{e}") from None
        cams = _cams(sp0.cams, g["cams_op"], g["cams"] or ())
        if cams is None and g["cls"] != "A":                  # class default: cameras the airframe can carry
            ok = getattr(_class_af(g["cls"]), "cams_ok", None)
            if ok is not None and any(c not in ok for c in sp0.cams):
                cams = tuple(c for c in sp0.cams if c in ok)
        if cams is not None:
            kw["cams"] = cams
        team += [E.DroneSpec(**kw) for _ in range(g["n"])]
    return team


def _class_af(cls):
    from optsearch.world import flight as F
    return getattr(F, "CLASSES", {}).get(cls, F.AF if cls == "A" else None)


def drone_class(sp):
    return str(getattr(sp, "airframe", None) or "A")


# ---------------------------------------------------------------------------------------------------------------------
def load_prices(path=None):
    path = path or os.environ.get("OPTSEARCH_PRICES") or PRICES_JSON
    if path not in _PRICES:
        _PRICES[path] = json.load(open(path)) if os.path.exists(path) else None
    return _PRICES[path]


def fleet_usd(team, packs_per_drone, prices=None):
    """fleet price in USD (module docstring) or None when the table or an entry is missing."""
    pr = prices if prices is not None else load_prices()
    if pr is None:                                         # published kit prices on the airframes
        tot = 0.0
        for sp in team:
            v = getattr(_class_af(drone_class(sp)), "price_usd", None)
            if v is None:
                return None
            tot += float(v)
        return round(tot, 2)
    if not pr:
        return None
    tot = 0.0
    try:
        for sp in team:
            k = drone_class(sp)
            tot += float(pr["airframe"][k]) + sum(float(pr["camera"][c]) for c in sp.cams)
            tot += int(packs_per_drone) * float(pr["pack"][k])
            if k == "F" and pr.get("tether_station") is not None:
                tot += float(pr["tether_station"])
    except (KeyError, TypeError):
        return None
    return round(tot, 2)
