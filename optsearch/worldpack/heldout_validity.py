"""SIM-5-heldout: build-validity checks for the G3 held-out WorldPacks ONLY (rule from the G3 review, 2026-12-02).

Computes B1 (ISRID radial quantiles of the prior), B5 (flat-terrain LOS range + ITM spot-check error summary) and file
integrity (array set/shapes vs a dev pack, finiteness, prior normalisation, grid metadata), then writes
worldpacks_heldout/manifest.json and experiments/SIM-5-heldout/{bench.json, provenance.json}.

It deliberately does NOT compute or print any link/connectivity statistic (direct-link fractions, prior mass with a
link, multihop reach, mesh/base degree), landscape summaries (canopy/tree fraction, slope, relief) or figures: those
are G3 model features and stay unseen until the G3 freeze.  The ITM spot check keeps only error summaries (no per-link
losses, no LOS fraction).
Run: OPTSEARCH_WP_OUTDIR=worldpacks_heldout python -I heldout_validity.py <started_iso> <code_sha_json> site ...
"""
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
assert os.environ.get("OPTSEARCH_WP_OUTDIR") == "worldpacks_heldout", "set OPTSEARCH_WP_OUTDIR=worldpacks_heldout"
from bench import QS, REPO, b5_flat, itm_spot, radial_quantiles, sha256  # noqa: E402
from build import OUT, RAW, RUNS  # noqa: E402

EXP = REPO / "Docs/Research/optsearch/experiments/SIM-5-heldout"
DEV_REF = RUNS / "worldpacks" / "E6b_joshuatree.npz"   # array set / shape reference (keys only)


def integrity(z, meta, ref_shapes):
    keys = set(z.files)
    chk = dict(same_array_set_as_dev=keys == set(ref_shapes),
               missing_vs_dev=sorted(set(ref_shapes) - keys), extra_vs_dev=sorted(keys - set(ref_shapes)),
               same_shapes_as_dev=all(z[k].shape == ref_shapes[k] for k in keys & set(ref_shapes)))
    chk["grid_outer_100m_400"] = meta["outer"]["res"] == 100.0 and meta["outer"]["n"] == 400
    chk["grid_inner_25m_400"] = meta["inner"]["res"] == 25.0 and meta["inner"]["n"] == 400
    lay = ["dem", "tree_frac", "canopy_h", "slope", "dist_trail", "dist_road", "dist_drainage", "dist_water",
           "near_frac", "prior", "lin_len"]
    chk["layers_finite"] = all(bool(np.isfinite(z[p + k]).all()) for p in ("", "in_") for k in lay)
    chk["dem_no_nodata"] = all(bool((z[p + "dem"] > -1000).all()) for p in ("", "in_"))
    chk["dem_no_zero_seam"] = all(int((z[p + "dem"] == 0).sum()) == 0 for p in ("", "in_"))
    chk["prior_nonneg"] = all(bool((z[p + "prior"] >= 0).all()) for p in ("", "in_"))
    chk["prior_outer_sums_to_1"] = bool(abs(float(z["prior"].sum()) - 1) < 1e-4)
    chk["prior_inner_matches_inner_mass"] = bool(abs(float(z["in_prior"].sum()) - float(z["inner_prior_mass"])) < 1e-4)
    chk["reg_prior_sums_to_1"] = bool(abs(float(z["reg_prior"].sum()) - 1) < 1e-4)
    pk = [k for k in z.files if "_p_" in k]
    chk["link_p_arrays_present"] = len(pk)
    chk["link_p_rb_finite_in_01"] = all(bool(np.isfinite(z[k]).all() and (z[k] >= 0).all() and (z[k] <= 1).all())
                                        for k in pk if "_p_rb_" in k)
    chk["link_p_rr_in_01_or_nan"] = all(bool(np.nan_to_num(z[k].astype(np.float32), nan=0.5).min() >= 0 and
                                             np.nan_to_num(z[k].astype(np.float32), nan=0.5).max() <= 1)
                                        for k in pk if "_p_rr_" in k)
    chk["all_pass"] = all(v for k, v in chk.items() if k not in ("missing_vs_dev", "extra_vs_dev",
                                                                  "link_p_arrays_present")) \
        and not chk["missing_vs_dev"] and not chk["extra_vs_dev"]
    return chk


def main(started, code_sha_json, site_ids):
    EXP.mkdir(parents=True, exist_ok=True)
    git_sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    ref = np.load(DEV_REF)
    ref_shapes = {k: ref[k].shape for k in ref.files}
    out = {"b5_flat": b5_flat(), "sites": {},
           "scope": "build validity only: B1, B5 (flat range + ITM error summary), file integrity. No link/"
                    "connectivity/degree statistics, no landscape summaries, no figures (G3 features, sealed until "
                    "freeze)."}
    man = {"sim_release": "worldpack-v0", "set": "heldout-G3", "code_git_sha": git_sha, "code_dirty": True,
           "code_path": "Tools/ForestSearch/optsearch/worldpack/", "sites": []}
    for sid in site_ids:
        f = OUT / f"{sid}.npz"
        z = np.load(f)
        meta = json.loads(str(z["meta_json"]))
        oot = float(z["prior_out_of_tile_mass"])
        tgt = np.array(meta["prior"]["rings_km"]) * 1000
        q_full = radial_quantiles(z["prior"] * (1 - oot), meta["outer"], QS, total=1.0)
        q_trunc = radial_quantiles(z["prior"], meta["outer"], QS)
        rel = (q_full - tgt) / tgt
        itm = itm_spot(z, meta)
        itm_s = {g: {k: v for k, v in d.items() if k not in ("links", "frac_ours_los")} for g, d in itm.items()}
        integ = integrity(z, meta, ref_shapes)
        out["sites"][sid] = dict(
            cls=meta["cls"], ipp=dict(name=meta["ipp"]["name"], lat=meta["ipp"]["lat"], lon=meta["ipp"]["lon"],
                                      osm_id=meta["ipp"].get("osm_id"), snap_m=meta["ipp"].get("snap_m"),
                                      source=meta["ipp"].get("source")),
            prior_table=meta["prior"]["table"], near_share_target=meta["prior"]["near_share"],
            b1=dict(target_m=tgt.tolist(), q_full_m=q_full.round(0).tolist(), rel_err_full=rel.round(4).tolist(),
                    max_abs_rel_err=float(np.max(np.abs(rel))), pass_full=bool(np.all(np.abs(rel) <= 0.05)),
                    q_truncated_renorm_m=q_trunc.round(0).tolist(), out_of_tile_mass=oot),
            b5_itm_spot=itm_s, integrity=integ, npz_sha256=sha256(f))
        man["sites"].append(dict(site_id=sid, cls=meta["cls"], region=meta["region"],
                                 ipp=dict(lat=meta["ipp"]["lat"], lon=meta["ipp"]["lon"], name=meta["ipp"]["name"],
                                          osm=meta["ipp"].get("osm_id")),
                                 crs=f"EPSG:{meta['epsg']}", npz=f.name, sha256=sha256(f),
                                 array_licences=json.loads(str(z["licences_json"])),
                                 sources=dict(
                                     copdem=json.loads((RAW / "copdem" / sid / "sources.json").read_text()),
                                     worldcover=json.loads((RAW / "worldcover" / sid / "sources.json").read_text()),
                                     osm=json.loads((RAW / "osm" / sid / "sources.json").read_text()).get("osm"))))
        print(sid, "B1", "pass" if out["sites"][sid]["b1"]["pass_full"] else "FAIL",
              "integrity", "pass" if integ["all_pass"] else "FAIL", flush=True)
    mp = OUT / "manifest.json"
    mp.write_text(json.dumps(man, indent=1))
    mh = sha256(mp)
    out["manifest_sha256"] = mh
    (EXP / "bench.json").write_text(json.dumps(out, indent=1))
    prov = dict(git_sha=git_sha, sim_release="worldpack-v0", worldpack_set="heldout-G3", worldpack_dir=str(OUT),
                worldpack_manifest_hash=mh, sites=list(site_ids), seed_block="none", tier="precompute",
                freeze_ref="pre-G3 (draft, not frozen)", cost_usd=0, started=started,
                finished=dt.datetime.now(dt.timezone(dt.timedelta(hours=-6))).isoformat(timespec="seconds"),
                code_sha256=json.loads(Path(code_sha_json).read_text()))
    (EXP / "provenance.json").write_text(json.dumps(prov, indent=1))
    print("manifest sha256", mh)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
