"""X4-regime-001 (H6, exploratory): F0-0.2 regime sweep of comm headroom over N x area x motion, 8 dev WorldPacks.

  run    --out DIR --cells SITE:AREA:MOTION:N:RF[,...] [--budget N=nt/ne,...]
  probe  --out DIR --shapes SITE:AREA:MOTION:N[,...]           (timing / peak-memory probe, used by the canary)
  analyze RAW_DIR OUT_DIR                                       (results.csv/json + figures from fetched cells)

Per cell (base = clearing; r_a = 50 m is the reported column; all 4 r_a are kept in the npz):
  * arms: the 5 rule arms (rtr, sbd, chain, proid, decoupled) x 4 configs and the perfect-comm oracle tuned over the
    perfect-comm twins of all 20 rule configs (MVE-A2 tuning parity, scripts/mve_a2.run_cell, greedy layer);
    'best_rule' = the rule arm with the lowest tuning J at r_a 50; 'decoupled' = the comm-aware decoupled planner
    (delivery-weighted search b*q^beta + separately placed relays + move-to-transmit), reported on its own;
  * seeds: tuning split(PRNGKey(4101), n_t), evaluation split(PRNGKey(4102), n_e) (new block, disjoint from MVE-A/A2);
  * metrics per arm: RMST_8h (= E min(tau*, 8h)), RMST_2h, P(found by 8h / 2h), mean tau* | found, steep-psi
    J (E[2^(-tau*/h) 1{found}] for h = 30/60/120 min), latency detection->delivery, time in contact
    (conn_steps / fly_steps), relay fraction (relay drones / N of the selected config), false dispatches;
  * gaps (paired bootstrap, B = 1000, positive = the comparator is worse than the oracle): best_rule - oracle,
    decoupled - oracle, best_rule - decoupled; per-found-mission headroom = dRMST_8h / P8h(oracle);
  * dimensionless groups: coverage = N sweep60 H / A (and visibility-weighted); connectivity = L / R_search for the
    drone-base and drone-drone 60 m link ranges L; mobility = subject net displacement at H / R_search;
    urgency = H / psi half-life (16, 8, 4); plus the hypotheses.md H6 set (kappa = L_120m / R_95, beta = d_B / R_95,
    M = v_s H / R_95, staleness = v_s (R_95 / v) / r_a, U = (R_95 / v) / T_psi). Link range L = the distance (1 km
    bins over the 40 km tile) at which fewer than half the links have P(up) >= 0.5.
"""
import argparse, glob, json, os, sys, time
import numpy as np

H = 480
RA = (25, 50, 100, 200)
RI = 1                                   # r_a = 50 m
TUNE_KEY, EVAL_KEY = 4101, 4102
from optsearch.f0.env import rf_flags
RF = {"on": rf_flags(gate=1, refix=1, sublink=1), "off": rf_flags()}            # realism bundle on / off (env order via rf_flags)
RULES = ("rtr", "sbd", "chain", "proid", "decoupled")
BUDGET = {4: (64, 384), 16: (64, 384), 64: (32, 192), 128: (32, 128), 256: (16, 96)}
HLS = (30, 60, 120)


def parse_cells(s):
    out = []
    for c in s.split(","):
        site, area, motion, N, rf = c.split(":")
        out.append((site, int(area), motion, int(N), rf))
    return out


def cell_name(site, area, motion, N, rf):
    return f"x4_{site}_{area}_{motion}_N{N}_rf{rf}"


# ---------------------------------------------------------------------------------------------------- groups
_G = {}


def link_range(d, p, thr=0.5, bin_km=1.0):
    """Distance at which the fraction of links with P(up) >= thr first drops below 1/2 (1 km bins)."""
    nb = int(np.ceil(np.nanmax(d) / bin_km)) + 1
    for b in range(nb):
        m = (d >= b * bin_km) & (d < (b + 1) * bin_km) & np.isfinite(p)
        if m.sum() >= 4 and (p[m] >= thr).mean() < 0.5:
            return b * bin_km + bin_km / 2
    return float(np.nanmax(d))


def groups(w, N, motion):
    """Brief's groups (R = the cell's search radius) and hypotheses.md H6 groups (R_95, link range at 120 m)."""
    from optsearch.f0 import world as W
    from optsearch.f0.params import F0Params, MOTION
    from optsearch.f0 import motion as MO
    P = F0Params()
    key = (w.site, w.area_pct)
    if key not in _G:
        z = W._load(w.site)
        meta = json.loads(str(z["meta_json"]))
        rings = meta["prior"]["rings_km"]
        R_s, R95 = float(rings[W.AREA_Q[w.area_pct]]), float(rings[3])
        A = float(z["reg_area_m2"][w.area_grid].sum() / 1e6)
        cx, cy = z["reg_cx"] / 1e3, z["reg_cy"] / 1e3
        db = np.hypot(cx - w.base_xy[0], cy - w.base_xy[1])
        iu = np.triu_indices(len(cx), 1)
        dd = np.hypot(cx[:, None] - cx[None], cy[:, None] - cy[None])[iu]
        L = {}
        for alt in (60, 120):
            L[f"L_base{alt}_km"] = link_range(db, z[f"reg_p_rb_{alt}"].astype(float))
            L[f"L_dd{alt}_km"] = link_range(dd, z[f"reg_p_rr_{alt}"].astype(np.float32)[iu].astype(float))
        mvis = float(w.vis[:w.R].mean())
        _G[key] = dict(R_search_km=R_s, R95_km=R95, A_km2=A, mean_vis=mvis,
                       base_offset=float(np.hypot(*w.base_xy)) / R95, **L)
    g = dict(_G[key])
    mk = ("mot", motion)
    if mk not in _G:
        mp = MOTION[motion]
        _G[mk] = 0.0 if not mp.mobile else MO.net_speed_ms(mp, hours=(8,), n=4000)[8]
    vs = _G[mk]                                         # subject net speed over 8 h, m/s
    disp_km = vs * H * 60 / 1000.0
    Rs, R95 = g["R_search_km"], g["R95_km"]
    g.update(N=N, subj_vnet_ms=vs, subj_disp8h_km=disp_km,
             # brief (W11 task): search radius of the cell
             coverage=N * P.sweep60 * H / g["A_km2"], coverage_vis=N * P.sweep60 * g["mean_vis"] * H / g["A_km2"],
             connectivity_base=g["L_base60_km"] / Rs, connectivity_dd=g["L_dd60_km"] / Rs,
             mobility=disp_km / Rs, chain_ratio=Rs / max(N * g["L_dd60_km"], 1e-9),
             **{f"urgency_{h}": H / h for h in HLS},
             # hypotheses.md H6 (theory 6): R_95, highest permitted altitude (120 m), transit time R_95 / v
             h6_kappa_dd=g["L_dd120_km"] / R95, h6_kappa_base=g["L_base120_km"] / R95, h6_beta=g["base_offset"],
             h6_mobility=disp_km / R95, h6_staleness=vs * 60 / 1000.0 * (R95 / P.v_cruise) / (RA[RI] / 1000.0),
             **{f"h6_urgency_{h}": (R95 / P.v_cruise) / h for h in HLS})
    return g


# ---------------------------------------------------------------------------------------------------- metrics
def _stats(e, idx):
    tau = e["tau"][idx, RI].astype(float)
    tc = e["t_conf"][idx].astype(float)
    found = tau >= 0
    tcen = np.where(found, np.minimum(tau, H), H)
    det = tc >= 0
    s = {"J8h": tcen.mean(), "J2h": np.minimum(tcen, 120).mean(), "P8h": found.mean(),
         "P2h": (found & (tau <= 120)).mean(),
         "tau_found": tau[found].mean() if found.any() else np.nan,
         "lat_det": (tcen[det] - tc[det]).mean() if det.any() else np.nan}
    for h in HLS:
        s[f"psi{h}"] = np.where(found, 2.0 ** (-tcen / h), 0.0).mean()
    return s


def relay_frac(name, N, mobile):
    from optsearch.f0.policies import arm_grid
    arm, cfg = name.split(":")
    if arm == "oracle":
        arm, gi = cfg[:-1], int(cfg[-1])
    else:
        gi = int(cfg)
    if arm not in ("chain", "decoupled"):
        return 0.0
    fr = arm_grid(arm, mobile)[gi]["fr"]
    n_r = int(max(1, round(fr * N)))
    return (min(n_r, N - 1) if N > 1 else 0) / N


def gap(ea, eb, B=1000, seed=0):
    """Paired bootstrap of comparator (a) minus oracle-like reference (b) for each metric."""
    n = len(ea["tau"])
    rng = np.random.default_rng(seed)
    idx = [np.arange(n)] + [rng.integers(0, n, n) for _ in range(B)]
    rows = []
    for i in idx:
        sa, sb = _stats(ea, i), _stats(eb, i)
        r = {"dJ8h": sa["J8h"] - sb["J8h"], "dJ2h": sa["J2h"] - sb["J2h"], "dP8h": sb["P8h"] - sa["P8h"],
             "per_found": (sa["J8h"] - sb["J8h"]) / max(sb["P8h"], 1e-9), "dlat": sa["lat_det"] - sb["lat_det"]}
        for h in HLS:
            r[f"dpsi{h}_pct"] = 100 * (1 - sa[f"psi{h}"] / max(sb[f"psi{h}"], 1e-12))
        rows.append(r)
    out = {}
    for k in rows[0]:
        v = np.array([r[k] for r in rows[1:]], float)
        out[k] = float(rows[0][k])
        out[k + "_ci"] = [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    return out


def summarize(w, N, tune, best_rule, ev):
    sel = {a: tune["sel"][a][RI] for a in RULES + ("oracle",)}
    best = best_rule[RI]
    n = len(ev[sel["oracle"]]["tau"])
    arms = {}
    for a, nm in sel.items():
        e = ev[nm]
        s = {k: float(v) for k, v in _stats(e, np.arange(n)).items()}
        s["cfg"] = nm
        s["conn_frac"] = float((e["conn_steps"] / np.maximum(e["fly_steps"], 1)).mean())
        s["relay_frac"] = relay_frac(nm, N, w.mobile)
        s["nfd"] = float(e["nfd"][:, RI].mean())
        s["J8h_tune"] = float(tune["J_tune"][nm][RI])
        arms[a] = s
    arms["best_rule"] = dict(arms[best], arm=best)
    return {"best_rule": best, "best_rule_by_ra": best_rule, "arms": arms,
            "gap_best_oracle": gap(ev[sel[best]], ev[sel["oracle"]]),
            "gap_dec_oracle": gap(ev[sel["decoupled"]], ev[sel["oracle"]], seed=1),
            "gap_best_dec": gap(ev[sel[best]], ev[sel["decoupled"]], seed=2)}


def compact(tune, ev):
    """Per-episode arrays of the configs selected at r_a 50 only (6 arms). Counters int32 (D0072 / G3 8.1: int16 wrapped
    conn_steps / fly_steps at N >= 128); tau / t_conf int16 (bounded by H = 480)."""
    out = {}
    for a in RULES + ("oracle",):
        nm = tune["sel"][a][RI]
        e = ev[nm]
        out[f"{a}|cfg"] = np.array(nm)
        out[f"{a}|tau"] = e["tau"].astype(np.int16)                  # (n, 4 r_a), -1 = not found by H
        out[f"{a}|t_conf"] = e["t_conf"].astype(np.int16)
        out[f"{a}|conn_steps"] = e["conn_steps"].astype(np.int32)
        out[f"{a}|fly_steps"] = e["fly_steps"].astype(np.int32)
        out[f"{a}|nfd"] = e["nfd"][:, RI].astype(np.int8)
        out[f"{a}|in_area0"] = e["in_area0"].astype(bool)
    return out


# ---------------------------------------------------------------------------------------------------- run
def run(out, cells, budget):
    import jax
    from optsearch.f0 import SIM_RELEASE
    from optsearch.f0.world import build_world, manifest_hash
    from optsearch.scripts.mve_a2 import run_cell
    os.makedirs(out, exist_ok=True)
    tot = {"cells": 0, "episodes": 0, "secs": 0.0}
    for (site, area, motion, N, rf) in cells:
        nm = cell_name(site, area, motion, N, rf)
        if os.path.exists(os.path.join(out, nm + ".json")):
            continue
        t0 = time.time()
        w = build_world(site, area, motion, base="clearing", rf=RF[rf])
        n_t, n_e = budget.get(N, BUDGET[N])
        tune, best, ev, n_eps = run_cell(w, N, n_t, n_e, TUNE_KEY, EVAL_KEY, "greedy")
        secs = time.time() - t0
        rec = dict(experiment="X4-regime-001", site=site, cls=site[:2], area=area, motion=motion, N=N, rf=rf,
                   base="clearing", layer="greedy", r_a=RA[RI], sim_release=SIM_RELEASE, wp_manifest_hash=manifest_hash(),
                   R=w.R, Rp=w.Rp, n_tune=n_t, n_eval=n_e, episodes=n_eps, secs=round(secs, 1),
                   ms_per_ep=round(1000 * secs / n_eps, 2), seeds={"tune": TUNE_KEY, "eval": EVAL_KEY},
                   device=str(jax.devices()[0]), groups=groups(w, N, motion), tune_sel=tune["sel"],
                   **summarize(w, N, tune, best, ev))
        json.dump(rec, open(os.path.join(out, nm + ".json"), "w"), default=float)
        np.savez_compressed(os.path.join(out, nm + ".npz"), **compact(tune, ev))
        g = rec["gap_best_oracle"]
        print(f"{nm}: {n_eps} eps {secs:.0f}s ({rec['ms_per_ep']} ms/ep) best={rec['best_rule']} "
              f"dJ8h={g['dJ8h']:+.1f} {np.round(g['dJ8h_ci'], 1).tolist()} per_found={g['per_found']:+.1f} "
              f"conn={rec['arms']['best_rule']['conn_frac']:.2f}", flush=True)
        tot["cells"] += 1
        tot["episodes"] += n_eps
        tot["secs"] += secs
    json.dump({"x4_cells": tot["cells"], "x4_episodes": tot["episodes"], "x4_secs": round(tot["secs"], 1)},
              open(os.path.join(out, "x4.metrics.json"), "w"))


def probe(out, shapes, eps_override=None):
    import jax
    from optsearch.f0 import env as E
    from optsearch.f0.world import build_world
    from optsearch.f0.rollout import run_batch, stack
    from optsearch.scripts.mve_a2 import configs, chunk_for
    os.makedirs(out, exist_ok=True)
    res = []
    for s in shapes.split(","):
        site, area, motion, N = s.split(":")
        area, N = int(area), int(N)
        w = build_world(site, area, motion, base="clearing", rf=RF["on"])
        S = E.to_static(w)
        cf = configs(w, N)
        ch = chunk_for(N, w.Rp)
        K = eps_override or int(min(ch, max(4, 4096 // N)))
        keys = np.asarray(jax.random.split(jax.random.PRNGKey(0), K))
        fl = stack([cf[0][3]] * K)
        pp = stack([cf[0][2]] * K)
        t0 = time.time()
        run_batch(S, N, keys, fl, pp, H, chunk=K)
        t1 = time.time()
        run_batch(S, N, keys, fl, pp, H, chunk=K)
        t2 = time.time()
        try:
            peak = jax.devices()[0].memory_stats().get("peak_bytes_in_use", 0) / 2**30
        except Exception:
            peak = None
        r = dict(shape=s, R=w.R, Rp=w.Rp, chunk=ch, K=K, compile_plus_first_s=round(t1 - t0, 1),
                 ms_per_ep=round(1000 * (t2 - t1) / K, 2), peak_gb=peak)
        print("probe", json.dumps(r), flush=True)
        res.append(r)
    json.dump({"device": str(jax.devices()[0]), "probes": res}, open(os.path.join(out, "probe.json"), "w"), indent=1)


# ---------------------------------------------------------------------------------------------------- analyze
FLAT_ARM = ("J8h", "J2h", "P8h", "P2h", "tau_found", "lat_det", "psi30", "psi60", "psi120", "conn_frac", "relay_frac",
            "nfd")
FLAT_GAP = ("dJ8h", "dJ2h", "dP8h", "per_found", "dlat", "dpsi30_pct", "dpsi60_pct", "dpsi120_pct")
FLAT_G = ("R_search_km", "R95_km", "A_km2", "L_base60_km", "L_dd60_km", "L_base120_km", "L_dd120_km", "mean_vis",
          "coverage", "coverage_vis", "connectivity_base", "connectivity_dd", "mobility", "subj_vnet_ms", "subj_disp8h_km",
          "chain_ratio", "h6_kappa_dd", "h6_kappa_base", "h6_beta", "h6_mobility", "h6_staleness", "h6_urgency_60")


def flatten(d):
    row = {k: d[k] for k in ("site", "cls", "area", "motion", "N", "rf", "R", "n_tune", "n_eval", "episodes", "secs",
                             "ms_per_ep", "best_rule", "sim_release")}
    for a in ("best_rule", "decoupled", "oracle", "rtr", "sbd", "chain", "proid"):
        for k in FLAT_ARM:
            row[f"{a}.{k}"] = d["arms"][a].get(k)
        row[f"{a}.cfg"] = d["arms"][a]["cfg"]
    for gname in ("gap_best_oracle", "gap_dec_oracle", "gap_best_dec"):
        for k in FLAT_GAP:
            row[f"{gname}.{k}"] = d[gname][k]
            row[f"{gname}.{k}_lo"], row[f"{gname}.{k}_hi"] = d[gname][k + "_ci"]
    for k in FLAT_G:
        row[f"g.{k}"] = d["groups"].get(k)
    return row


def analyze(raw, outdir):
    import csv
    files = sorted(f for r in raw.split(",") for f in glob.glob(os.path.join(r, "**", "x4_*.json"), recursive=True))
    recs = {}
    for f in files:
        d = json.load(open(f))
        recs[cell_name(d["site"], d["area"], d["motion"], d["N"], d["rf"])] = d
    rows = [flatten(d) for d in recs.values()]
    os.makedirs(outdir, exist_ok=True)
    if not rows:
        print("no cells yet")
        return
    keys = list(rows[0].keys())
    with open(os.path.join(outdir, "results.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, keys)
        wr.writeheader()
        wr.writerows(rows)
    # class-pooled regime map (mean over sites; CI = per-site spread is not a CI, so report n_sites and site range)
    agg = {}
    for r in rows:
        k = (r["rf"], r["motion"], r["area"], r["N"])
        agg.setdefault(k, []).append(r)
    regime = []
    for (rf, motion, area, N), rs in sorted(agg.items()):
        def m(key):
            v = np.array([x[key] for x in rs if x[key] is not None], float)
            return [float(np.nanmean(v)), float(np.nanmin(v)), float(np.nanmax(v))] if len(v) else None
        regime.append({"rf": rf, "motion": motion, "area": area, "N": N, "n_sites": len(rs),
                       **{k: m(k) for k in ("gap_best_oracle.dJ8h", "gap_best_oracle.per_found",
                                            "gap_best_oracle.dpsi60_pct", "gap_dec_oracle.dJ8h", "gap_best_dec.dJ8h",
                                            "oracle.P8h", "best_rule.conn_frac", "best_rule.relay_frac",
                                            "decoupled.relay_frac", "g.coverage", "g.connectivity_dd", "g.mobility")},
                       "n_sig_pos": int(sum(x["gap_best_oracle.dJ8h_lo"] > 0 for x in rs)),
                       "best_rule_counts": {a: sum(x["best_rule"] == a for x in rs) for a in RULES}})
    # rf on vs off on the sensitivity cells (paired by site/area/motion/N)
    on = {(r["site"], r["area"], r["motion"], r["N"]): r for r in rows if r["rf"] == "on"}
    rfcmp = []
    for r in rows:
        k = (r["site"], r["area"], r["motion"], r["N"])
        if r["rf"] == "off" and k in on:
            o = on[k]
            rfcmp.append({"site": k[0], "area": k[1], "motion": k[2], "N": k[3],
                          "dJ8h_off": r["gap_best_oracle.dJ8h"], "dJ8h_on": o["gap_best_oracle.dJ8h"],
                          "per_found_off": r["gap_best_oracle.per_found"], "per_found_on": o["gap_best_oracle.per_found"],
                          "oracle_J8h_off": r["oracle.J8h"], "oracle_J8h_on": o["oracle.J8h"],
                          "best_off": r["best_rule"], "best_on": o["best_rule"]})
    # MVE-A consistency (rf off cells that MVE-A also ran): does re-tuning pick the same rule arm / configs?
    cons = []
    mf = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/mve_a/cells.jsonl")
    if os.path.exists(mf):
        mv = {}
        for l in open(mf):
            m = json.loads(l)
            mv[(m["site"], m["area"], m["motion"], m["N"])] = m["rows"][RI]
        for d in recs.values():
            k = (d["site"], d["area"], d["motion"], d["N"])
            if d["rf"] == "off" and k in mv:
                ours = {a: int(d["tune_sel"][a][RI].split(":")[1]) for a in RULES}
                cons.append({"cell": list(k), "best_mvea": mv[k]["best_rule"], "best_x4": d["best_rule"],
                             "same_cfg_arms": sum(ours[a] == mv[k]["sel_cfg"][a] for a in RULES)})
    json.dump({"n_cells": len(rows), "regime_map": regime, "rf_on_vs_off": rfcmp, "mvea_consistency": cons,
               "mvea_consistency_summary": {"n": len(cons), "same_best_rule": sum(c["best_mvea"] == c["best_x4"] for c in cons),
                                            "mean_same_cfg_arms_of_5": float(np.mean([c["same_cfg_arms"] for c in cons])) if cons else None}},
              open(os.path.join(outdir, "results.json"), "w"), indent=1)
    try:
        figures(rows, outdir)
    except Exception as e:                      # figures are optional; the csv/json are the record
        print("figures failed:", e)
    print(f"{len(rows)} cells -> {outdir}/results.csv, results.json")


def figures(rows, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Ns = sorted({r["N"] for r in rows})
    areas = sorted({r["area"] for r in rows})
    motions = [m for m in ("static", "hashimoto", "fast") if any(r["motion"] == m for r in rows)]
    for metric, lab in (("gap_best_oracle.dJ8h", "best rule - oracle, RMST_8h (min)"),
                        ("gap_best_oracle.per_found", "per found mission (min)"),
                        ("gap_best_oracle.dpsi60_pct", "steep psi (60 min half-life) loss, %")):
        fig, axs = plt.subplots(1, len(motions), figsize=(4.2 * len(motions), 3.4), squeeze=False)
        vals = [r[metric] for r in rows if r["rf"] == "on" and r[metric] is not None]
        vmax = max(1.0, np.nanpercentile(np.abs(vals), 95)) if vals else 1.0
        for ax, mo in zip(axs[0], motions):
            M = np.full((len(areas), len(Ns)), np.nan)
            for i, a in enumerate(areas):
                for j, N in enumerate(Ns):
                    v = [r[metric] for r in rows if r["rf"] == "on" and r["motion"] == mo and r["area"] == a and r["N"] == N]
                    if v:
                        M[i, j] = np.nanmean(v)
            im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower", aspect="auto")
            for i in range(len(areas)):
                for j in range(len(Ns)):
                    if np.isfinite(M[i, j]):
                        ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8)
            ax.set_xticks(range(len(Ns)), Ns)
            ax.set_yticks(range(len(areas)), [f"{a}%" for a in areas])
            ax.set_xlabel("N")
            ax.set_title(mo)
        axs[0][0].set_ylabel("search area (ISRID)")
        fig.colorbar(im, ax=axs[0].tolist(), shrink=0.85, label=lab)
        fig.savefig(os.path.join(outdir, f"fig_regime_{metric.split('.')[-1]}.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for mo, mk in zip(motions, "os^"):
        x = [r["g.coverage"] for r in rows if r["rf"] == "on" and r["motion"] == mo]
        y = [r["gap_best_oracle.per_found"] for r in rows if r["rf"] == "on" and r["motion"] == mo]
        ax.scatter(x, y, marker=mk, s=14, alpha=0.7, label=mo)
    ax.set_xscale("log")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("coverage group N sweep H / A")
    ax.set_ylabel("per-found headroom (min)")
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(outdir, "fig_groups_coverage.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def parse_budget(s):
    b = {}
    for part in (s or "").split(","):
        if part:
            n, v = part.split("=")
            nt, ne = v.split("/")
            b[int(n)] = (int(nt), int(ne))
    return b


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "probe", "analyze"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--cells")
    ap.add_argument("--shapes")
    ap.add_argument("--eps", type=int, default=None)
    ap.add_argument("--budget", default="")
    a = ap.parse_args()
    if a.cmd == "run":
        run(os.path.expandvars(a.out), parse_cells(a.cells), parse_budget(a.budget))
    elif a.cmd == "probe":
        probe(os.path.expandvars(a.out), a.shapes, a.eps)
    else:
        analyze(a.args[0], a.args[1])
