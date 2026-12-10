"""OP-9 route-iv headroom screen (prereg OP9-elim/prereg_headroom.md, D0169): dispatch by elimination off vs on.

  python -m optsearch.campaign.run optsearch.campaign.elim_screen run OUT --cells SITE:AREA:MOTION:N:CFG[,...]
  python -m optsearch.campaign.elim_screen score DIR [--out verdict.json]

run: per cell, X4's selected best-rule config (CFG, e.g. rtr:1) evaluated on the X4 evaluation block PRNGKey(4102)
(n_e = X4 BUDGET: 384 for N 4/16, 192 for N 64), rf on (gate, refix, sublink), clearing base:
  off      = the default world (6 flags; bitwise the pre-flag program, golden #4)
  on:R_e   = rf_flags(..., elim=True) with env.ELIM_AREA_KM = R_e in {0.564, 0.75, 1.0} km: an elimination dispatch sends
             a ground area team over the R_e disk around the base's best no-detection region; correct at every r_a if
             the subject is inside; tau = t + 1 (no ground-sweep delay: optimistic upper bound)
Paired on the same keys. Writes OUT/elim_<site>_<area>_<motion>_N<N>.json/.npz and OUT/elim_screen.metrics.json.
score: Δ = J8h(on) − J8h(off) per condition (r_a = 50 m); by N and R_e: mean, site-cluster bootstrap 95 % CI, ΔP8h,
Δ false dispatches, fraction of episodes with peak p_el ≥ 0.9. Verdict (fixed in the prereg): MATERIAL if at some R_e
(any N or pooled) mean Δ ≤ −5 min with site-CI upper bound < 0; else CLOSED. A MATERIAL screen needs an F1 run with a
sweep delay before any claim (D0169).
"""
import argparse, glob, json, os, time
import numpy as np

R_E = (0.564, 0.75, 1.0)
PREREG_SHA256 = "ab81f177ab9d60a3ac691ed56e27d2a66815c1becaeca558a8b48550e3dfa828"   # Docs/Research/optsearch/experiments/OP9-elim/prereg_headroom.md (D0169, frozen)


def run(out, cells):
    import jax
    from optsearch.f0 import env as E, SIM_RELEASE
    from optsearch.f0 import rollout as RO
    from optsearch.f0.world import build_world
    from optsearch.scripts.mve_a2 import configs, chunk_for, block_keys
    from optsearch.campaign.x4_regime import BUDGET, EVAL_KEY, H, RI
    os.makedirs(out, exist_ok=True)
    n_cells = 0
    for spec in cells.split(","):
        site, area, motion, N, arm, gi = spec.split(":")
        area, N, cfg = int(area), int(N), f"{arm}:{gi}"
        nm = f"elim_{site}_{area}_{motion}_N{N}"
        if os.path.exists(os.path.join(out, nm + ".json")):
            continue
        t0 = time.time()
        n_e = BUDGET[N][1]
        ke = block_keys(EVAL_KEY, n_e)
        res, arrs = {}, {}
        for tag, R in [("off", None)] + [(f"on{r}", r) for r in R_E]:
            E.ELIM_AREA_KM = R
            RO.make_runner.cache_clear()             # the radius is read at trace time: retrace per arm
            rf = E.rf_flags(gate=1, refix=1, sublink=1, elim=R is not None)
            w = build_world(site, area, motion, base="clearing", rf=rf)
            S = E.to_static(w)
            c = {f"{x[0]}:{x[1]}": x for x in configs(w, N)}[cfg]
            o = RO.run_batch(S, N, ke, RO.stack([c[3]] * n_e), RO.stack([c[2]] * n_e), H, chunk=chunk_for(N, w.Rp))
            tau = o["tau"][:, RI]
            tc = np.where(tau >= 0, np.minimum(tau, H), H).astype(float)
            r = {"J8h": float(tc.mean()), "P8h": float((tau >= 0).mean()), "P2h": float(((tau >= 0) & (tau <= 120)).mean()),
                 "nfd": float(o["nfd"][:, RI].mean())}
            if "elim_peak" in o:
                pk = o["elim_peak"].astype(float)
                r.update(peak_mean=float(pk.mean()), peak_max=float(pk.max()), frac_peak_ge_090=float((pk >= 0.9).mean()))
                arrs[f"{tag}|elim_peak"] = pk.astype(np.float32)
            res[tag] = r
            arrs[f"{tag}|tau"] = o["tau"].astype(np.int16)
            arrs[f"{tag}|nfd"] = o["nfd"].astype(np.int16)
        E.ELIM_AREA_KM = None
        rec = dict(experiment="OP9-elim-screen", prereg_sha256=PREREG_SHA256, site=site, area=area, motion=motion, N=N, cfg=cfg, rf="on", base="clearing",
                   sim_release=SIM_RELEASE, n_eval=n_e, eval_key=EVAL_KEY, r_a_m=50, R_e_km=list(R_E), arms=res,
                   secs=round(time.time() - t0, 1), device=str(jax.devices()[0]))
        json.dump(rec, open(os.path.join(out, nm + ".json"), "w"))
        np.savez_compressed(os.path.join(out, nm + ".npz"), **arrs)
        print(f"{nm}: off J8h={res['off']['J8h']:.1f} " + " ".join(
            f"{k}={v['J8h']:.1f}(pk>=.9 {v.get('frac_peak_ge_090', 0):.3f})" for k, v in res.items() if k != "off"), flush=True)
        n_cells += 1
    json.dump({"cells": n_cells}, open(os.path.join(out, "elim_screen.metrics.json"), "w"))


def _site_ci(rows, B=2000, seed=0):
    sites = sorted({r["site"] for r in rows})
    d = np.array([r["d"] for r in rows])
    idx = {s: np.array([i for i, r in enumerate(rows) if r["site"] == s]) for s in sites}
    rng = np.random.default_rng(seed)
    m = [d[np.concatenate([idx[sites[p]] for p in rng.integers(0, len(sites), len(sites))])].mean() for _ in range(B)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def score(dirn, out=None):
    recs = {}
    for f in sorted(glob.glob(os.path.join(dirn, "**", "elim_*.json"), recursive=True)):
        if f.endswith("metrics.json"):
            continue
        d = json.load(open(f))
        recs[(d["site"], d["area"], d["motion"], d["N"])] = d     # retries: same content key, last wins
    res = {"n_conditions": len(recs), "by": {}}
    material = False
    for R in R_E:
        tag = f"on{R}"
        for N in ["all"] + sorted({k[3] for k in recs}):
            rows = [{"site": k[0], "d": d["arms"][tag]["J8h"] - d["arms"]["off"]["J8h"],
                     "dP": d["arms"][tag]["P8h"] - d["arms"]["off"]["P8h"],
                     "dnfd": d["arms"][tag]["nfd"] - d["arms"]["off"]["nfd"],
                     "pk": d["arms"][tag].get("frac_peak_ge_090", 0.0)}
                    for k, d in recs.items() if N == "all" or k[3] == N]
            if not rows:
                continue
            ci = _site_ci(rows)
            s = {"n": len(rows), "dJ8h_mean": float(np.mean([r["d"] for r in rows])), "dJ8h_ci_site": ci,
                 "dP8h_mean": float(np.mean([r["dP"] for r in rows])), "dnfd_mean": float(np.mean([r["dnfd"] for r in rows])),
                 "frac_episodes_peak_ge_090": float(np.mean([r["pk"] for r in rows]))}
            s["material"] = bool(s["dJ8h_mean"] <= -5 and ci[1] < 0)
            material |= s["material"]
            res["by"][f"R{R}_N{N}"] = s
    res["verdict"] = "MATERIAL (screen only: needs an F1 sweep-delay run before any claim)" if material else \
        "CLOSED (route iv gives no material headroom in F0 even with optimistic timing)"
    print(json.dumps(res, indent=1))
    if out:
        json.dump(res, open(out, "w"), indent=1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--cells", required=True)
    s = sub.add_parser("score")
    s.add_argument("dir")
    s.add_argument("--out")
    a = ap.parse_args()
    run(a.out, a.cells) if a.cmd == "run" else score(a.dir, a.out)
