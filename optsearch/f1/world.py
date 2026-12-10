"""F1 World: a field-name superset of f0.world.World (plan section 3).

build_world(site, area_pct, motion, p, link_penalty_db, base, rf, *, f0limit=False, factors=None, arm="mesh",
            foliage=None (-> P1.foliage_nominal = "W"), offset_db=0.0, sigma_db=None)

* Region-level F0 fields (rate, p_rr, p_rb, p_sky, vis, P_tab, decay, G) are the PLANNER-COMPUTABLE region averages of
  the F1 products under the nominal calibration (mesh arm, offset 0, foliage = P1.foliage_nominal, total sigma) -- never a truth draw,
  never the region centre (pre-registered, plan 2.1). F0 policies read only these.
* Truth fields for env.py: 250 m blocks (16 per area region), latent-visibility detection q[b, s, k], public block
  prior ppub, block decay, drone-drone / drone-base path loss (with the chosen arm, foliage level and link offset
  applied), terrain motion fields, energy ratios.
* f0limit=True: every factor reverts to F0 (blocks = regions, S = 1, q = F0 per-minute p_hit, F0 links, isotropic
  walk, energy 1 per flying minute); env.py then follows F0's code path and RNG streams (NC5).
* factors: dict over {links, detection, motion, energy, resolution}; False reverts that factor alone (ablation).
Base names: F0's 'clearing' = F1 'd0' (100 m clearing at the IPP); F0's 'canopy' (mapped canopy at the IPP) = F1 'ipp'
(real CHM at the IPP); also 'pole', 'forward', 'remote', 'd25', 'd50', 'd100', 'd200' (stand-depth dose-response).
"""
import dataclasses, json, math, os
from dataclasses import dataclass
import numpy as np
from scipy.special import ndtr

from optsearch.f0 import world as W0
from optsearch.f0.params import F0Params, MOTION
from optsearch.f0.world import SITES, manifest_hash, control_world as _f0_control_world   # noqa: F401 (re-export)
from .params import P1, F1Params
from .products import links as LK, energy as EN, terrain as TR

F1P_DIR = os.environ.get("OPTSEARCH_F1P_DIR") or (
    os.path.join(os.getcwd(), "src", "optsearch_f1p") if os.path.isdir(os.path.join(os.getcwd(), "src", "optsearch_f1p"))
    else os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/f1_products"))
FACTORS = ("links", "detection", "motion", "energy", "resolution")
BASE_ALIAS = {"clearing": "d0", "canopy": "ipp"}
S_LIM = 1


@dataclass
class World(W0.World):
    lim: bool = False
    factors: tuple = ()
    nsub: int = 16
    Bp: int = 0
    blk_reg: np.ndarray = None      # (Bp,) area-region index of each block (padding -> 0, invalid)
    blk_valid: np.ndarray = None
    blk_xy: np.ndarray = None       # (Bp, 2) km
    reg_blk: np.ndarray = None      # (Rp, nsub) block ids of each region (padding regions -> first pad block)
    q: np.ndarray = None            # (Bp, S, 4) per-sweep detection prob given latent sample; k = 2 * alt + spd
    qw: np.ndarray = None           # (Bp, S)
    visb: np.ndarray = None         # (Bp,) confirm / refix visibility factor
    tsweep: np.ndarray = None       # (2, 2) minutes per sweep [alt, spd]
    ppub: np.ndarray = None         # (H+1, Bp+1) public prior per block, outside last
    bdecay: np.ndarray = None       # (H+1, Bp)
    pl_dd: np.ndarray = None        # (2, Bp, Bp) path loss drone-drone at band (float16)
    pl_db: np.ndarray = None        # (2, Bp, 16) path loss base -> drone sub-cell (incl. foliage + offset)
    mapl: float = 115.0
    sig_r: float = 6.0
    sig_e: float = 0.0
    sky: np.ndarray = None          # (2, Bp) SBD success probability per step
    mot: dict = None                # terrain fields (F1 motion) or None
    mot_scale: float = 1.0
    strat_mix: tuple = ()
    e_rel: np.ndarray = None        # (4,) energy per minute in cruise-minutes: [search slow, cruise, loiter, landed=0]
    climb_rel: float = 0.0          # cruise-minutes for climbing low -> high band
    h_bands: tuple = (60.0, 120.0)
    arm: str = "mesh"
    foliage: str = "W"
    offset_db: float = 0.0
    products_sha: str = ""
    hum_delay: tuple = (0, 0)       # (lo, hi) minutes of the base's human imagery check (D0113); (0, 0) = instant (F0)


def load_products(site, area, itm=False):
    f = os.path.join(F1P_DIR, f"{site}_a{area}.npz")
    if not os.path.exists(f):
        raise FileNotFoundError(f"F1 products missing: {f} (build with optsearch/f1/products/build.py)")
    z = np.load(f)
    d = {k: z[k] for k in z.files}
    d["manifest"] = json.loads(str(d.pop("manifest_json")))
    if itm:
        fi = os.path.join(F1P_DIR, f"{site}_a{area}_itm.npz")
        if not os.path.exists(fi):
            raise FileNotFoundError(f"F1 ITM tables missing: {fi} (optsearch/f1/products/itm.py build_itm)")
        zi = np.load(fi)
        d.update({k: zi[k] for k in zi.files if k != "stats_json"})
        d["itm_stats"] = json.loads(str(zi["stats_json"]))
    return d


def _pad(a, n, axis=0, val=0):
    pw = [(0, 0)] * a.ndim
    pw[axis] = (0, n - a.shape[axis])
    return np.pad(a, pw, constant_values=val)


def _bp(B):
    return int(math.ceil(B / 128.0) * 128)


def build_world(site, area_pct, motion="static", p: F0Params = F0Params(), link_penalty_db=0.0, base="clearing",
                rf=(False, False, False), *, f0limit=False, factors=None, arm="mesh", foliage=None, offset_db=0.0,
                sigma_db=None, link_model=None, detect=None, offset_obs_db=0.0, p1: F1Params = P1, hum_delay=(0, 0),
                cache={}):
    hum_delay = tuple(int(x) for x in (hum_delay or (0, 0)))
    if hum_delay != (0, 0):
        if not 0 <= hum_delay[0] <= hum_delay[1]:
            raise ValueError(f"hum_delay must be (lo, hi) with 0 <= lo <= hi, got {hum_delay}")
        w = build_world(site, area_pct, motion, p, link_penalty_db, base, rf, f0limit=f0limit, factors=factors, arm=arm,
                        foliage=foliage, offset_db=offset_db, sigma_db=sigma_db, link_model=link_model, detect=detect,
                        offset_obs_db=offset_obs_db, p1=p1)
        return dataclasses.replace(w, hum_delay=hum_delay)
    foliage = foliage or p1.foliage_nominal
    link_model = link_model or p1.link_model
    fac = dict.fromkeys(FACTORS, not f0limit)
    if factors:
        fac.update(factors)
    key = (site, area_pct, motion, p, link_penalty_db, base, tuple(rf), tuple(sorted(fac.items())), arm, foliage,
           offset_db, sigma_db, link_model, detect, offset_obs_db, p1)
    if key in cache:
        return cache[key]
    f0base = base if base in ("clearing", "canopy", "forward", "remote") else "clearing"
    w0 = W0.build_world(site, area_pct, motion, p, link_penalty_db, f0base, rf)
    R, Rp = w0.R, w0.Rp
    H = p.H
    lim_all = not any(fac.values())
    kw = {f.name: getattr(w0, f.name) for f in dataclasses.fields(W0.World)}
    if lim_all:
        w = _lim_world(w0, kw, p, p1, site)
        cache[key] = w
        return w
    pr = load_products(site, area_pct, itm=(link_model == "itm"))
    tag = "_itm" if link_model == "itm" else ""
    if detect:                                     # D0099 detection variant (products/detvar.py)
        dv = np.load(os.path.join(F1P_DIR, f"{site}_a{area_pct}_det_{detect}.npz"))
        pr["q"], pr["qw"], pr["vis_conf"] = dv["q"], dv["qw"], dv["vis_conf"]
    man = pr["manifest"]
    assert man["R"] == R, (man["R"], R)
    B = 16 * R
    use_blocks = fac["resolution"]
    nsub = 16 if use_blocks else 1
    Bn = B if use_blocks else R
    Bp = _bp(Bn + 1) if use_blocks else Rp          # >= 1 padding block (padding regions map to it, ppub 0)
    blk_reg = np.zeros(Bp, np.int32)
    blk_reg[:Bn] = np.repeat(np.arange(R), nsub)
    blk_valid = np.zeros(Bp, bool)
    blk_valid[:Bn] = True
    reg_blk = np.full((Rp, nsub), Bn if Bn < Bp else Rp - 1, np.int32)
    reg_blk[:R] = np.arange(Bn).reshape(R, nsub)
    blk_xy = np.full((Bp, 2), 1e3, np.float32)
    blk_xy[:Bn] = pr["blk_xy"] if use_blocks else w0.reg_xy[:R]
    h_bands = tuple(float(x) for x in pr["h_bands"])
    tsw = pr["tsweep"].astype(np.float64) / 60.0                    # minutes, [alt, spd]
    # ---- detection
    qd = pr["q"].astype(np.float32)                                  # (B, S, 4)
    S_ = qd.shape[1]
    q_f1_reg_cruise = np.stack([qd[:, :, 2 * a + 1].mean(1).reshape(R, 16).mean(1) for a in range(2)])   # (2, R)
    rate_f1 = np.zeros((2, Rp), np.float32)
    rate_f1[:, :R] = -np.log1p(-np.clip(q_f1_reg_cruise / (16.0 * tsw[:, 1:2]), 0, 0.999))
    if fac["detection"]:
        if use_blocks:
            q = _pad(qd, Bp)
            qw = _pad(pr["qw"].astype(np.float32), Bp)
            qw[Bn:, 0] = 1.0
            visb = _pad(pr["vis_conf"].astype(np.float32), Bp, val=1.0)
        else:                                                         # region-level random search with F1 rates
            q = np.zeros((Bp, 1, 4), np.float32)
            for a in range(2):
                q[:R, 0, 2 * a:2 * a + 2] = (1 - np.exp(-rate_f1[a, :R]))[:, None]
            qw = np.ones((Bp, 1), np.float32)
            visb = np.ones(Bp, np.float32)
            visb[:R] = pr["vis_conf"].reshape(R, 16).mean(1)
    else:                                                             # F0 detection physics
        q = np.zeros((Bp, 1, 4), np.float32)
        for a in range(2):
            if use_blocks:
                qq = 1 - np.exp(-np.repeat(w0.rate[a, :R], 16) * 16.0 * tsw[a, 1])
                q[:Bn, 0, 2 * a:2 * a + 2] = qq[:, None]
            else:
                q[:R, 0, 2 * a:2 * a + 2] = (1 - np.exp(-w0.rate[a, :R] * p.dt))[:, None]
        qw = np.ones((Bp, 1), np.float32)
        visb = np.ones(Bp, np.float32)
    tsweep = tsw.astype(np.float32) if use_blocks else np.ones((2, 2), np.float32)
    # ---- motion / public prior
    if fac["motion"] and motion != "static":
        pp = pr[f"ppub_{motion}"].astype(np.float64)                 # (H+1, B)
        dec = pr[f"decay_{motion}"].astype(np.float32)
        G = pr[f"G_{motion}"]
        z = W0._load(site)
        F = TR.fields(z)
        mot = {k: F[k].astype(np.float32) for k in ("gx", "gy", "rx", "ry", "route", "veg")}
        mot["barrier"] = F["barrier"]
        mot_scale = float(man["motion"][motion]["scale"])
    else:
        rep = np.repeat(w0.P_tab[:, :R].astype(np.float64), 16, axis=1) / 16.0
        pp, G, mot, mot_scale = rep, w0.G, None, 1.0
        dec = np.repeat(w0.decay[:, None], B, axis=1).astype(np.float32)
    if not use_blocks:
        pp = pp.reshape(H + 1, R, 16).sum(2)
        dec = (dec.reshape(H + 1, R, 16) * _pad(np.ones(R), R)[None, :, None]).mean(2)
    ppub = np.zeros((H + 1, Bp + 1), np.float32)
    ppub[:, :Bn] = pp
    ppub[:, Bp] = 1.0 - pp.sum(1)
    bdecay = np.ones((H + 1, Bp), np.float32)
    bdecay[:, :Bn] = dec
    P_tab = np.zeros((H + 1, Rp + 1), np.float32)
    P_tab[:, :R] = pp.reshape(H + 1, R, -1).sum(2)
    P_tab[:, Rp] = 1.0 - P_tab[:, :R].sum(1)
    # ---- links
    fi = 0 if arm == "mesh" else 1
    f_ghz = p1.f_mesh_ghz if fi == 0 else p1.f_hw_ghz
    mapl = p1.mapl_mesh_db if fi == 0 else p1.mapl_hw_db
    sig = float(sigma_db if sigma_db is not None else p1.sigma_db)
    sig_e = min(p1.sigma_e_db, sig / 2.0)
    sig_r = math.sqrt(max(sig ** 2 - 2 * sig_e ** 2, 0.25))
    bname = BASE_ALIAS.get(base, base)
    if bname not in man["bases"]:
        raise KeyError(f"base {base} not in products {list(man['bases'])}")
    bmeta = man["bases"][bname]

    def base_pl(level, a, arm_i):
        f = p1.f_mesh_ghz if arm_i == 0 else p1.f_hw_ghz
        pl = pr[f"pl_db{tag}_{bname}_{a}_{arm_i}"].astype(np.float64)
        th = pr[f"theta_{bname}_{a}"].astype(np.float64)
        de = pr[f"bd_edge_{bname}"].astype(np.float64)
        dfol = LK.foliage_depth_m(de, bmeta["canopy_m"], bmeta["ant_m"], th)
        return pl + LK.foliage_db(dfol, level, f, p1)

    pl_dd = np.full((2, Bp, Bp), 300.0, np.float16)
    pl_db = np.full((2, Bp, 16), 300.0, np.float32)
    p_rr = np.zeros((2, Rp, Rp), np.float32)
    p_rb = np.zeros((2, Rp), np.float32)
    if offset_obs_db and link_model != "itm":
        raise ValueError("offset_obs_db needs the ITM tables (Fresnel obstruction flags)")
    i4, j4 = np.divmod(np.arange(16), 4)
    cell = (np.arange(B) // 16) * 4 + ((i4 // 2) * 2 + (j4 // 2))[np.arange(B) % 16]       # 500 m cell of each block
    for a in range(2):
        dd = pr[f"pl_dd{tag}_{a}_{fi}"].astype(np.float32) + offset_db
        db = base_pl(foliage, a, fi).reshape(B, 16) + offset_db
        if offset_obs_db:                         # tipping axis: shift obstructed links only (prereg 4)
            dd = dd + offset_obs_db * pr[f"obs_dd_{a}"][cell[:, None], cell[None, :]]
            db = db + offset_obs_db * pr[f"obs_db_{bname}_{a}"][:, None]
        if use_blocks:
            pl_dd[a, :B, :B] = dd
            pl_db[a, :B] = db
        else:                                     # region-level: planner-average P converted back to an equivalent PL
            pr_ = ndtr((mapl - dd) / sig).reshape(R, 16, R, 16).mean((1, 3))
            pb_ = ndtr((mapl - db) / sig).reshape(R, 256).mean(1)
            pl_dd[a, :R, :R] = mapl - sig * _ndtri(pr_)
            pl_db[a, :R] = (mapl - sig * _ndtri(pb_))[:, None]
        # planner-computable nominal region averages (mesh arm, offset 0, nominal foliage, total sigma)
        ddn = pr[f"pl_dd{tag}_{a}_0"].astype(np.float32)
        dbn = base_pl(p1.foliage_nominal, a, 0).reshape(B, 16)
        p_rr[a, :R, :R] = ndtr((p1.mapl_mesh_db - ddn) / p1.sigma_db).reshape(R, 16, R, 16).mean((1, 3))
        p_rb[a, :R] = ndtr((p1.mapl_mesh_db - dbn) / p1.sigma_db).reshape(R, 256).mean(1)
    if not fac["links"]:
        p_rr, p_rb = w0.p_rr, w0.p_rb
    sky = np.zeros((2, Bp), np.float32)
    skyb = p1.sbd_base * pr["sky"]
    sky[:, :Bn] = skyb if use_blocks else skyb.reshape(2, R, 16).mean(2)
    p_sky = np.zeros(Rp, np.float32)
    p_sky[:R] = skyb[0].reshape(R, 16).mean(1)
    vis = np.zeros(Rp, np.float32)
    vis[:R] = pr["vis_conf"].reshape(R, 16).mean(1)
    # ---- energy
    if fac["energy"]:
        es = EN.drain_rel([p1.v_slow, p1.v_cruise], p1)
        loiter = float(EN.drain_rel(EN.summary(p1)["v_min_power"], p1))
        e_rel = np.array([es[0], es[1], loiter, 0.0], np.float32)
        climb = float(EN.climb_rel(h_bands[1] - h_bands[0], p1))
    else:
        e_rel, climb = np.array([1.0, 1.0, 1.0, 0.0], np.float32), 0.0
    bxy = np.array(bmeta["xy_km"], np.float32)
    kw.update(rate=rate_f1 if fac["detection"] else w0.rate, p_rr=p_rr if fac["links"] else w0.p_rr,
              p_rb=p_rb if fac["links"] else w0.p_rb, p_sky=p_sky if fac["links"] else w0.p_sky, P_tab=P_tab,
              decay=bdecay[:, :Bn].mean(1).astype(np.float32), G=G, base_xy=bxy if fac["links"] else w0.base_xy,
              vis=vis if fac["detection"] else w0.vis, base=base)
    w = World(**kw, lim=False, factors=tuple(sorted(fac.items())), nsub=nsub, Bp=Bp, blk_reg=blk_reg,
              blk_valid=blk_valid, blk_xy=blk_xy, reg_blk=reg_blk, q=q, qw=qw, visb=visb, tsweep=tsweep, ppub=ppub,
              bdecay=bdecay, pl_dd=pl_dd, pl_db=pl_db, mapl=mapl, sig_r=sig_r, sig_e=sig_e, sky=sky, mot=mot,
              mot_scale=mot_scale, strat_mix=tuple(p1.strat_mix), e_rel=e_rel, climb_rel=climb, h_bands=h_bands,
              arm=arm, foliage=foliage, offset_db=offset_db, products_sha=man.get("sha256", ""))
    cache[key] = w
    return w


def _ndtri(p):
    from scipy.special import ndtri
    return ndtri(np.clip(p, 1e-9, 1 - 1e-9))


def _lim_world(w0, kw, p, p1, site):
    """F0-limit: blocks = regions, S = 1, q = F0 per-minute p_hit, one 'sweep' per searching minute, F0 links,
    F0 public prior and decay, isotropic walk, energy 1 per flying minute."""
    R, Rp, H = w0.R, w0.Rp, p.H
    q = np.zeros((Rp, 1, 4), np.float32)
    for a in range(2):
        q[:, 0, 2 * a:2 * a + 2] = (1 - np.exp(-w0.rate[a] * p.dt))[:, None]
    ppub = w0.P_tab.copy()
    bdecay = np.repeat(w0.decay[:, None], Rp, axis=1).astype(np.float32)
    reg_blk = np.arange(Rp, dtype=np.int32)[:, None]
    sky = np.stack([w0.p_sky, w0.p_sky]).astype(np.float32)
    return World(**kw, lim=True, factors=tuple((f, False) for f in FACTORS), nsub=1, Bp=Rp,
                 blk_reg=np.arange(Rp, dtype=np.int32), blk_valid=w0.valid.copy(), blk_xy=w0.reg_xy.copy(),
                 reg_blk=reg_blk, q=q, qw=np.ones((Rp, 1), np.float32), visb=np.ones(Rp, np.float32),
                 tsweep=np.ones((2, 2), np.float32), ppub=ppub, bdecay=bdecay,
                 pl_dd=np.zeros((2, 1, 1), np.float16), pl_db=np.zeros((2, 1, 16), np.float32), mapl=115.0,
                 sig_r=3.0, sig_e=0.0, sky=sky, mot=None, mot_scale=1.0, strat_mix=tuple(p1.strat_mix),
                 e_rel=np.array([1.0, 1.0, 1.0, 0.0], np.float32), climb_rel=0.0, h_bands=(60.0, 120.0))


def control_world(kind, p: F0Params = F0Params(), motion="fast", rf=(False, False, False)):
    """F0's planted controls in F0-limit form (PC1 ridge / NC1 open)."""
    w0 = _f0_control_world(kind, p, motion, rf)
    kw = {f.name: getattr(w0, f.name) for f in dataclasses.fields(W0.World)}
    return _lim_world(w0, kw, p, P1, w0.site)
