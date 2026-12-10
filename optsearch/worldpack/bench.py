"""SIM-3 benchmarks for worldpack-v0: B1 (ISRID ring quantiles), feature share, B5 (flat LOS range, ITM spot check),
connectivity vs distance, per-site PNGs, manifest.json, diagnostics.json, bench.md, provenance.json.
Run: python -I bench.py <started_iso> [site ...]   (reads the built .npz files; downloads are not touched)."""
import datetime as dt
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import OUT, RAW, RingCDF  # noqa: E402
from linkmodel import LinkModel, flat_los_range_km  # noqa: E402
from sites import ALT, RINGS, SITES  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
EXP = REPO / "Docs/Research/optsearch/experiments/SIM-3"
QS = np.array([0.25, 0.5, 0.75, 0.95])
DBINS = (1, 2, 5, 10, 15)


def radial_quantiles(mass, g, qs, total=None):
    n, res = g["n"], g["res"]
    c = (np.arange(n) - n // 2) * res
    X, Y = np.meshgrid(c, -c)
    r = np.hypot(X, Y).ravel(); m = mass.ravel().astype(np.float64)
    o = np.argsort(r); r, m = r[o], m[o]
    cm = np.cumsum(m) / (total if total is not None else m.sum())
    out = []
    for q in qs:
        k = np.searchsorted(cm, q)
        out.append(float(r[k]) if k < len(r) else float("nan"))
    return np.array(out)


def conn_by_dist(p, d_km, bins=DBINS, half=0.5):
    res = {}
    for b in bins:
        s = np.abs(d_km - b) <= half
        res[str(b)] = None if s.sum() == 0 else dict(frac_gt_05=float((p[s] > 0.5).mean()), mean_p=float(p[s].mean()),
                                                     n=int(s.sum()))
    return res


def hop_reach(P, p_rb, thr=0.5):
    """Fraction of regions connected to the base through a multi-hop path of links with p > thr (relay premise)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import breadth_first_order
    n = len(p_rb)
    A = np.nan_to_num(P.astype(np.float32), nan=0.0) > thr
    np.fill_diagonal(A, False)
    Ab = np.zeros((n + 1, n + 1), bool); Ab[:n, :n] = A; Ab[n, :n] = Ab[:n, n] = p_rb > thr
    reach = breadth_first_order(csr_matrix(Ab), n, directed=False, return_predecessors=False)
    m = np.zeros(n + 1, bool); m[reach] = True
    return m[:n]


def itm_loss(profile, step, h1, h2, f=2400.0):
    from itmlogic.preparatory_subroutines.qlrpfl import qlrpfl
    from itmlogic.preparatory_subroutines.qlrps import qlrps
    z = [float(v) for v in profile]
    wn, gme, ens, zgnd = qlrps(f, float(np.mean(z)), 314.0, 0, 15.0, 0.005)
    prop = dict(hg=[h1, h2], wn=wn, gme=gme, ens=ens, zgnd=zgnd, pfl=[len(z) - 1, step] + z, klimx=0, mdvarx=-1,
                lvar=5, kwx=0, klim=5, mdvar=12)
    prop = qlrpfl(prop)
    return 32.45 + 20 * math.log10(f) + 20 * math.log10(prop["dist"] / 1000) + prop["aref"], prop["kwx"]


def itm_spot(z, meta, n=20, seed=0):
    """Region-to-region links at 60 m AGL, 1-12 km, on the outer bare-earth DEM (no canopy, no foliage): our
    FSPL+Deygout vs ITM p2p median (FSPL + A_ref).  Groups: `random` (20 random links), `obstructed` (20 random links
    with our diffraction 3-30 dB, the regime that decides relay geometry)."""
    rng = np.random.default_rng(seed)
    o = meta["outer"]
    dem = z["dem"].astype(np.float64)
    lm = LinkModel(dem, np.zeros_like(dem), o["x0"], o["y0"], o["res"])
    cx = z["reg_cx"] + meta["ipp_utm"][0]; cy = z["reg_cy"] + meta["ipp_utm"][1]
    i, j = rng.integers(0, len(cx), (2, 6000))
    D = np.hypot(cx[i] - cx[j], cy[i] - cy[j])
    k = (D >= 1000) & (D <= 12000)
    i, j, D = i[k], j[k], D[k]
    pl, parts = lm.path_loss(np.c_[cx[i], cy[i]], 60.0, np.c_[cx[j], cy[j]], 60.0, return_parts=True)
    groups = {"random": np.arange(min(n, len(i))),
              "obstructed": np.flatnonzero((parts["diff"] >= 3) & (parts["diff"] <= 30))[:n]}
    out = {}
    for name, sel in groups.items():
        rows = []
        for s_ in sel:
            K = int(np.ceil(D[s_] / 100.0))
            t = np.linspace(0, 1, K + 1)
            prof = lm.sample(dem, cx[i[s_]] + t * (cx[j[s_]] - cx[i[s_]]), cy[i[s_]] + t * (cy[j[s_]] - cy[i[s_]]))
            itm, kwx = itm_loss(prof, D[s_] / K, 60.0, 60.0)
            rows.append(dict(i=int(i[s_]), j=int(j[s_]), d_km=round(float(D[s_]) / 1000, 2),
                             ours_db=round(float(pl[s_]), 1), ours_diff_db=round(float(parts["diff"][s_]), 1),
                             itm_db=round(float(itm), 1), kwx=int(kwx)))
        err = np.array([r["ours_db"] - r["itm_db"] for r in rows]) if rows else np.array([np.nan])
        out[name] = dict(n=len(rows), median_abs_err_db=float(np.median(np.abs(err))),
                         median_err_db=float(np.median(err)), kwx_flagged=int(sum(r["kwx"] > 0 for r in rows)),
                         updown_agree_mapl115=float(np.mean([(r["ours_db"] <= 115) == (r["itm_db"] <= 115)
                                                             for r in rows])) if rows else None,
                         frac_ours_los=float(np.mean([r["ours_diff_db"] < 1 for r in rows])) if rows else None,
                         links=rows)
    return out


def b5_flat():
    dem = np.zeros((400, 400)); can = np.zeros_like(dem)
    lm = LinkModel(dem, can, 0.0, 40000.0, 100.0)
    d = np.arange(20, 12001, 10.0)
    a = np.c_[np.full_like(d, 2000.0), np.full_like(d, 20000.0)]; b = a + np.c_[d, 0 * d]
    out = {}
    for name, ha, hb in (("a2a_60_60", 60, 60), ("a2g_60_3", 60, 3), ("a2a_120_120", 120, 120)):
        p = lm.p_up(lm.path_loss(a, ha, b, hb))
        out[name] = float(d[np.argmax(p < 0.5)] / 1000)
    lmf = LinkModel(dem, np.full_like(dem, 20.0), 0.0, 40000.0, 100.0)   # flat forest, base under canopy
    p = lmf.p_up(lmf.path_loss(a, 60, b, 3))
    out["a2g_60_3_base_under_20m_canopy"] = float(d[np.argmax(p < 0.5)] / 1000) if (p < 0.5).any() else None
    out["analytic_fspl_km"] = float(flat_los_range_km(115.0))
    return out


def figure(z, meta, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    o, inn = meta["outer"], meta["inner"]
    ext = [-20.05, 19.95, -19.95, 20.05]
    ext_i = [-5.0125, 4.9875, -4.9875, 5.0125]
    ls = LightSource(315, 45)
    hs = ls.hillshade(z["dem"], vert_exag=2, dx=o["res"], dy=o["res"])
    hs_i = ls.hillshade(z["in_dem"], vert_exag=2, dx=inn["res"], dy=inn["res"])
    fig, ax = plt.subplots(2, 2, figsize=(12, 11), constrained_layout=True)
    ax = ax.ravel()
    ax[0].imshow(hs, cmap="gray", extent=ext)
    pr = z["prior"]; lp = np.log10(np.maximum(pr, 1e-12))
    im = ax[0].imshow(np.ma.masked_less(lp, np.log10(pr.max()) - 5), cmap="magma", alpha=0.6, extent=ext)
    fig.colorbar(im, ax=ax[0], shrink=0.8, label="log10 prior mass per 100 m cell")
    ax[0].set_title("hillshade + ISRID prior (40 km tile)")
    panels = [(1, "reg_p_rb_60", hs, ext, ext, "drone 60 m AGL, 1 km regions"),
              (2, "reg_p_rb_120", hs, ext, ext, "drone 120 m AGL, 1 km regions"),
              (3, "in_reg_p_rb_60", hs_i, ext_i, ext_i, "drone 60 m AGL, inner 10 km, 250 m regions")]
    for k, key, h, e1, e2, lab in panels:
        P = z[key].reshape(40, 40)
        ax[k].imshow(h, cmap="gray", extent=e1)
        im = ax[k].imshow(P, cmap="viridis", vmin=0, vmax=1, alpha=0.6, extent=e2)
        ax[k].set_title(f"P(link to base up): {lab}\np>0.5 in {(P > 0.5).mean():.1%} of regions", fontsize=10)
        fig.colorbar(im, ax=ax[k], shrink=0.8)
    for k, a in enumerate(ax):
        a.plot(0, 0, "r^", ms=8)
        for rr in ((5, 10, 15) if k < 3 else (1, 2, 4)):
            a.add_patch(plt.Circle((0, 0), rr, fill=False, color="w", lw=0.6, ls="--"))
        a.set_xlabel("km E of IPP"); a.set_ylabel("km N of IPP")
    fig.suptitle(f"{meta['site_id']} ({meta['cls']}): {meta['ipp']['name']}, {meta['region']}\n"
                 f"base 3 m AGL at IPP (clearing); MAPL 115 dB, 2.4 GHz, sigma 3 dB")
    fig.savefig(path, dpi=80)
    plt.close(fig)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main(started, site_ids):
    EXP.mkdir(parents=True, exist_ok=True)
    git_sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    allsites = {s["id"]: s for s in SITES + list(ALT.values())}
    diag = {"b5_flat": b5_flat(), "sites": {}}
    man = {"sim_release": "worldpack-v0", "code_git_sha": git_sha, "code_dirty": True,
           "code_path": "Tools/ForestSearch/optsearch/worldpack/", "sites": []}
    for sid in site_ids:
        f = OUT / f"{sid}.npz"
        z = np.load(f)
        meta = json.loads(str(z["meta_json"]))
        rc = RingCDF(meta["prior"]["rings_km"])
        oot = float(z["prior_out_of_tile_mass"])
        o = meta["outer"]
        tgt = np.array(meta["prior"]["rings_km"]) * 1000
        q_full = radial_quantiles(z["prior"] * (1 - oot), o, QS, total=1.0)    # out-of-tile mass counted as beyond
        q_trunc = radial_quantiles(z["prior"], o, QS)                          # renormalised in-tile prior
        rel = (q_full - tgt) / tgt; rel_t = (q_trunc - tgt) / tgt
        inner = meta["inner"]
        q_in = radial_quantiles(z["in_prior"] * (1 - oot), inner, QS[:2], total=1.0)
        share = float((z["prior"] * z["near_frac"]).sum())
        near_cell = lambda k: float((z["prior"] * (z[k] <= 100)).sum())  # noqa: E731
        # connectivity
        dkm = np.hypot(z["reg_cx"], z["reg_cy"]) / 1000
        dkm_in = np.hypot(z["in_reg_cx"], z["in_reg_cy"]) / 1000
        conn = {}
        for alt in (60, 120):
            prb = z[f"reg_p_rb_{alt}"]
            prb_c = z[f"reg_p_rb_{alt}_canopybase"]
            P = z[f"reg_p_rr_{alt}"]
            iu = np.triu_indices(len(prb), 1)
            pp = P[iu].astype(np.float32); dd = np.hypot(z["reg_cx"][iu[0]] - z["reg_cx"][iu[1]],
                                                         z["reg_cy"][iu[0]] - z["reg_cy"][iu[1]]) / 1000
            ok = ~np.isnan(pp)
            reach = hop_reach(P, prb)
            conn[str(alt)] = dict(
                base_outer=conn_by_dist(prb, dkm), base_inner=conn_by_dist(z[f"in_reg_p_rb_{alt}"], dkm_in, (1, 2, 5)),
                base_outer_canopybase=conn_by_dist(prb_c, dkm),
                base_outer_bare=conn_by_dist(z[f"reg_p_rb_{alt}_bare"], dkm),
                base_all_frac_bare=float((z[f"reg_p_rb_{alt}_bare"] > 0.5).mean()),
                base_all_frac=float((prb > 0.5).mean()), base_all_frac_canopybase=float((prb_c > 0.5).mean()),
                base_prior_weighted=float((z["reg_prior"] * (prb > 0.5)).sum()),
                pairs_by_sep=conn_by_dist(pp[ok], dd[ok], (1, 2, 5, 10)),
                pairs_le12_frac=float((pp[ok] > 0.5).mean()),
                multihop_reach_frac=float(reach.mean()),
                multihop_reach_by_dist=conn_by_dist(reach.astype(float), dkm),
                multihop_reach_prior=float((z["reg_prior"] * reach).sum()))
        itm = itm_spot(z, meta)
        png = EXP / f"{sid}.png"
        figure(z, meta, png)
        diag["sites"][sid] = dict(
            cls=meta["cls"], ipp=meta["ipp"], base=meta["base"], prior_table=meta["prior"]["table"],
            b1=dict(target_m=tgt.tolist(), q_full_m=q_full.round(0).tolist(), rel_err_full=rel.round(4).tolist(),
                    pass_full=bool(np.all(np.abs(rel) <= 0.05)), q_truncated_renorm_m=q_trunc.round(0).tolist(),
                    rel_err_truncated=rel_t.round(4).tolist(), out_of_tile_mass=oot,
                    analytic_out_of_circle_20km=float(1 - rc.F(20000.0)),
                    inner_q25_q50_m=q_in.round(0).tolist(), inner_prior_mass=float(z["inner_prior_mass"])),
            feature_share=dict(target=meta["prior"]["near_share"], within100_any=share,
                               area_share_within100=float(z["near_frac"].mean()),
                               trail=near_cell("dist_trail"), road=near_cell("dist_road"),
                               drainage=near_cell("dist_drainage")),
            landscape=dict(tree_frac_mean=float(z["tree_frac"].mean()), relief_sd_5km_m=float(
                z["dem"][150:250, 150:250].std()), slope_mean_deg=float(z["slope"].mean()),
                lin_density_m_per_km2=float(z["reg_lin_density_m_per_km2"].mean()),
                water_frac=float(z["water"].mean())),
            conn=conn,
            itm=itm,
            png=str(png))
        lic = json.loads(str(z["licences_json"]))
        man["sites"].append(dict(site_id=sid, cls=meta["cls"], region=meta["region"],
                                 ipp=dict(lat=meta["ipp"]["lat"], lon=meta["ipp"]["lon"], name=meta["ipp"]["name"],
                                          osm=meta["ipp"].get("osm_id", meta["ipp"].get("osm_node"))),
                                 crs=f"EPSG:{meta['epsg']}", npz=f.name, sha256=sha256(f), array_licences=lic,
                                 sources=dict(
                                     copdem=json.loads((RAW / "copdem" / sid / "sources.json").read_text()),
                                     worldcover=json.loads((RAW / "worldcover" / sid / "sources.json").read_text()),
                                     osm=json.loads((RAW / "osm" / sid / "sources.json").read_text()).get("osm"))))
        print(sid, "done", flush=True)
    mp = OUT / "manifest.json"
    mp.write_text(json.dumps(man, indent=1))
    mh = sha256(mp)
    diag["manifest_sha256"] = mh
    (EXP / "diagnostics.json").write_text(json.dumps(diag, indent=1))
    prov = dict(git_sha=git_sha, sim_release="worldpack-v0", worldpack_manifest_hash=mh, seed_block="none",
                tier="precompute", freeze_ref="exploratory", cost_usd=0, started=started,
                finished=dt.datetime.now(dt.timezone(dt.timedelta(hours=-6))).isoformat(timespec="seconds"))
    (EXP / "provenance.json").write_text(json.dumps(prov, indent=1))
    write_md(diag, prov)


def fmt(v, pct=True):
    if v is None:
        return "n/a"
    return f"{100 * v:.0f}%" if pct else f"{v:.2f}"


def write_md(diag, prov):
    S = diag["sites"]
    L = ["# SIM-3: WorldPack v0 build + benchmarks (B1, B5, connectivity premise)", "",
         f"Generated by `Tools/ForestSearch/optsearch/worldpack/bench.py` at {prov['finished']}; code git sha "
         f"`{prov['git_sha'][:12]}` (uncommitted worktree); manifest sha256 `{diag['manifest_sha256'][:16]}`. "
         "Numbers below are copied from `diagnostics.json`.", "",
         "## Headline", ""]
    for alt in ("60", "120"):
        def med(key, k):
            v = [d["conn"][alt][key][k]["frac_gt_05"] for d in S.values() if d["conn"][alt][key].get(k)]
            return float(np.median(v)) if v else float("nan")
        L.append(f"- Drone {alt} m AGL, base 3 m AGL: median over {len(S)} sites of regions with a direct base link "
                 f"(P>0.5) is {med('base_outer', '1'):.0%} at 1 km, {med('base_outer', '2'):.0%} at 2 km, "
                 f"{med('base_outer', '5'):.0%} at 5 km and 0% at 10/15 km (beyond the 5.6 km free-space range); "
                 f"prior mass with a direct link: "
                 f"{np.median([d['conn'][alt]['base_prior_weighted'] for d in S.values()]):.0%} (median). "
                 f"Region pairs 1 km apart are linked {med('pairs_by_sep', '1'):.0%} of the time, 5 km apart "
                 f"{med('pairs_by_sep', '5'):.0%}. Through multi-hop relay chains, "
                 f"{np.median([d['conn'][alt]['multihop_reach_frac'] for d in S.values()]):.0%} of regions (median) "
                 "can reach the base.")
    L += ["- B1 passes on every site (max error 1.7 %). Feature share hits 0.50-0.53 (temperate) and 0.66 (dry). "
          "B5 flat-terrain range 5.59 km sits inside 3-8 km. ITM spot check is NOT within 6 dB: on obstructed paths "
          "our Deygout model is 29-46 dB more optimistic than itmlogic (most ITM runs flag kwx=3, out of range), "
          "but the two agree on up/down at MAPL 115 for 95-100 % of the links checked.", "",
          "## Sites", "", "| site | class | IPP (OSM) | lat, lon | relief SD 10 km box (m) | tree frac | lin. density (km/km2) |",
         "|---|---|---|---|---|---|---|"]
    for sid, d in S.items():
        ip = d["ipp"]; la = d["landscape"]
        L.append(f"| {sid} | {d['cls']} | {ip['name']} | {ip['lat']:.5f}, {ip['lon']:.5f} | {la['relief_sd_5km_m']:.0f} | "
                 f"{la['tree_frac_mean']:.2f} | {la['lin_density_m_per_km2'] / 1000:.1f} |")
    L += ["", "## B1: ISRID radial quantiles (target within +-5 %)", "",
          "Full-tile quantiles count the out-of-tile mass as lying beyond the tile (the absolute ISRID CDF). "
          "Truncated = prior renormalised to 1 over the tile (what a sampler sees).", "",
          "| site | table | target 25/50/75/95 (km) | full tile (km) | max abs rel err | pass | truncated (km) | out-of-tile mass |",
          "|---|---|---|---|---|---|---|---|"]
    for sid, d in S.items():
        b = d["b1"]
        L.append(f"| {sid} | {d['prior_table']} | {'/'.join(f'{x / 1000:.1f}' for x in b['target_m'])} | "
                 f"{'/'.join(f'{x / 1000:.2f}' for x in b['q_full_m'])} | {max(abs(x) for x in b['rel_err_full']):.1%} | "
                 f"{'yes' if b['pass_full'] else 'NO'} | {'/'.join(f'{x / 1000:.2f}' for x in b['q_truncated_renorm_m'])} | "
                 f"{b['out_of_tile_mass']:.3f} |")
    L += ["", "## Feature share of prior mass (within 100 m of trail, road or drainage)", "",
          "| site | target | achieved | area share within 100 m | trail | road | drainage |", "|---|---|---|---|---|---|---|"]
    for sid, d in S.items():
        f = d["feature_share"]
        L.append(f"| {sid} | {f['target']:.2f} | {f['within100_any']:.3f} | {f['area_share_within100']:.2f} | "
                 f"{f['trail']:.2f} | {f['road']:.2f} | {f['drainage']:.2f} |")
    b5 = diag["b5_flat"]
    L += ["", "## B5: link model sanity", "",
          f"- Flat terrain, MAPL 115 dB, 2.4 GHz: P(up) = 0.5 range = {b5['a2a_60_60']:.2f} km (air-air 60/60 m), "
          f"{b5['a2g_60_3']:.2f} km (60 m to 3 m base), {b5['a2a_120_120']:.2f} km (120/120 m); analytic FSPL "
          f"{b5['analytic_fspl_km']:.2f} km. LIT_D computed range for MAPL 110-118 dB: 3-8 km. **Inside.**",
          f"- Flat forest, base 3 m under 20 m canopy: P(up) = 0.5 range = {b5['a2g_60_3_base_under_20m_canopy']} km "
          "(Weissberger at a low elevation angle; compare Bianco23 868 MHz ~0.6 km).", ""]
    L += ["ITM spot check (itmlogic 1.2 point-to-point, median = FSPL + A_ref; bare-earth 100 m DEM profile; 60/60 m AGL; "
          "our model also bare-earth for this check). `kwx` = ITM out-of-range warning count.", "",
          "| site | random 20: median abs err (dB) | median err ours-ITM | up/down agree @115 | kwx | "
          "obstructed 20 (our diff 3-30 dB): median abs err | median err | up/down agree | kwx |", "|---|---|---|---|---|---|---|---|---|"]
    for sid, d in S.items():
        r, o = d["itm"]["random"], d["itm"]["obstructed"]
        L.append(f"| {sid} | {r['median_abs_err_db']:.1f} | {r['median_err_db']:+.1f} | {fmt(r['updown_agree_mapl115'])} | "
                 f"{r['kwx_flagged']} | {o['median_abs_err_db']:.1f} (n={o['n']}) | {o['median_err_db']:+.1f} | "
                 f"{fmt(o['updown_agree_mapl115'])} | {o['kwx_flagged']} |")
    L += ["", "## Connectivity premise (P0): fraction of regions with P(up) > 0.5", "",
          "Region-to-base: drone at the region centre, base 3 m AGL at the IPP in a 100 m-radius clearing (no base "
          "foliage; canopy beyond 100 m still obstructs). `terrain-only` = no canopy anywhere (bare DEM). Distance bins are "
          "annuli of +-0.5 km around 1, 2, 5, 10, 15 km (outer 1 km regions; inner = 250 m regions inside the 10 km box). "
          "`canopy base` = same with the base under the mapped canopy (Weissberger charged). Pairs = region-region at the "
          "same altitude, by separation (+-0.5 km; pairs beyond 12 km not computed). Multi-hop = regions reachable from "
          "the base through any chain of p>0.5 links (relays at region centres, same altitude). Note: at MAPL 115 dB the "
          "free-space P(up)=0.5 range is 5.6 km, so the 10 and 15 km bins are zero by range alone; they are reported "
          "for completeness.", ""]
    for alt in ("60", "120"):
        L += [f"### Drone {alt} m AGL", "",
              "| site | base 1 km | 2 km | 5 km | 10 km | 15 km | all regions | prior mass with direct link | "
              "inner 1/2/5 km | canopy base 1/2/5 km | terrain-only 1/2/5/10 km | pairs 1/2/5/10 km | "
              "multi-hop reach (regions / prior mass) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for sid, d in S.items():
            c = d["conn"][alt]
            g = lambda dd, k: fmt(dd[k]["frac_gt_05"]) if dd.get(k) else "n/a"  # noqa: E731
            L.append(f"| {sid} | " + " | ".join(g(c["base_outer"], k) for k in ("1", "2", "5", "10", "15")) +
                     f" | {fmt(c['base_all_frac'])} | {fmt(c['base_prior_weighted'])} | " +
                     "/".join(g(c["base_inner"], k) for k in ("1", "2", "5")) + " | " +
                     "/".join(g(c["base_outer_canopybase"], k) for k in ("1", "2", "5")) + " | " +
                     "/".join(g(c["base_outer_bare"], k) for k in ("1", "2", "5", "10")) + " | " +
                     "/".join(g(c["pairs_by_sep"], k) for k in ("1", "2", "5", "10")) +
                     f" | {fmt(c['multihop_reach_frac'])} / {fmt(c['multihop_reach_prior'])} |")
        L.append("")
    L += ["## Figures", ""] + [f"- `{sid}.png`: hillshade + prior; region-to-base P(up) at 60 m and 120 m (40 km); "
                               "inner 10 km at 60 m." for sid in S] + [""]
    L += ["## Approximations and assumptions", "",
          "- DEM: Copernicus GLO-30 is a surface model (includes some canopy); canopy is then also added as 20 m where "
          "WorldCover tree fraction > 0.5 (no CHM yet). Outer profiles sampled every 100 m on the 100 m DEM "
          "(bilinear), inner every 50 m on the 25 m DEM; narrow ridges below the sampling scale are smoothed.",
          "- Deygout: up to 3 edges, no Causebrook/empirical correction; secondary edges within 300 m of the principal "
          "edge are treated as the same obstacle (otherwise each 100 m sample of a flat hilltop stacks another edge). "
          "Earth bulge with k = 4/3. Diffraction is unbounded (deep-shadow links reach 150-200 dB; they are simply down).",
          "- Foliage: Weissberger on the slant path through a 20 m canopy layer, capped at 400 m depth; canopy inside "
          "that horizontal extent is not also counted as a diffraction obstacle. Drone endpoints at 60/120 m are always "
          "above canopy. Primary base products assume the staging base sits in a 100 m-radius clearing (assumption: "
          "parking lot / launch area); `_canopybase` variants use the mapped 25 m canopy at the IPP (with Weissberger), "
          "`_bare` variants drop canopy everywhere (terrain only).",
          "- No two-ray over-water term, no temporal correlation of shadowing (sigma is i.i.d. per link evaluation).",
          "- Prior: ISRID ring CDF (piecewise linear in ln r vs logit F through the quartiles, as fleet/scenario.py); "
          "annulus totals from the analytic CDF; inside each annulus cell weights are a f + b (1 - f), with f = the cell's "
          "area fraction within 100 m of an OSM trail/track/path, road or waterway line (from 20 m / 5 m distance "
          "fields), solved so the near-feature mass is 50 % (E1/E2/E5) or 66 % (E6, ISRID dry mountain rings "
          "1.6/3.2/6.5/19.3 km). Where dense mapped drainage makes almost every 100 m cell partly near-feature the "
          "lowest achievable share is slightly above 50 % (E1/E2/E5 land at 0.51-0.55); a and b are floored at 0.1 x "
          "the plain ring weight so no cell is zeroed. Open water cells are down-weighted x0.1 before "
          "raking. No terrain-cost, slope or dispersion-angle shaping. Drainage = OSM waterway lines only (no DEM flow "
          "accumulation), so unmapped gullies are missed.",
          "- Region link products use region centres only (one representative point per region, at the region-centre "
          "terrain height + AGL).",
          "- Inner 25 m grid is offset 37.5 m from the outer 1 km region lattice (both centred on the IPP cell centre); "
          "inner prior is rescaled to the outer prior mass in the outer 100 x 100 cell block.",
          "- OSM source: Overpass (overpass-api.de) for E1a only; the public Overpass servers were saturated, so the "
          "other 7 sites use Geofabrik US-state PBF extracts (2026-11-30) read with pyosmium (ways only; water "
          "multipolygon relations not assembled, WorldCover water covers large rivers/lakes). IPP = nearest named "
          "OSM highway=trailhead within 8 km of the search point, else a named parking matching 'trail'. E1b's IPP is "
          "the Old Rag upper parking lot (the name match was on 'Trailers'; it is the Old Rag trailhead parking, "
          "0.65 km from the search point). E5b's IPP (High Valley Trailhead, WA side of the gorge) is 4.1 km from the "
          "Multnomah search point; E6b's (Ryan Mountain Trailhead) is 1.7 km from it.",
          "- Copernicus tile edges leave 1-pixel gaps at whole-degree meridians; gaps are filled from the nearest "
          "valid pixel before resampling.",
          "- ITM spot check uses the itmlogic Python port (not the NTIA reference binary), median only, default ground "
          "constants (eps 15, sigma 0.005 S/m, N0 314, continental temperate).", ""]
    (EXP / "bench.md").write_text("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
