"""MVE-D analysis (freeze/MVE-D.md): per-cell contrasts with a world-clustered (seed x episode) paired bootstrap.

usage: python -m optsearch.learn.mve_d_analyze RAW OUT_DIR
RAW/<cell>/{base.json, base_eval.npz, learn_<arm>_s<seed>.{json,npz}} as written by optsearch.learn.mve_d.
"""
import glob, json, os, sys, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np

H, RA, NB = 480, 1, 2000
MARGIN = 0.10          # H4 margin (fraction of J of the strongest baseline)
NONINF = -0.02
H10_KILL = 0.03
BIND_MIN = 5.0         # min: oracle twin of B* beats B* by >= 5 min with CI > 0 => comm-binding cell
PLATEAU = 0.01


def J(tau):
    t = tau[:, RA].astype(float)
    return np.where(t >= 0, np.minimum(t, H), H)


def metrics(tau):
    j = J(tau)
    f = tau[:, RA] >= 0
    return dict(J8h=j.mean(), p_found=f.mean(), t_found=j[f].mean() if f.any() else np.nan,
                psi30=np.where(f, 2.0 ** (-j / 30), 0).mean(), psi60=np.where(f, 2.0 ** (-j / 60), 0).mean(),
                psi120=np.where(f, 2.0 ** (-j / 120), 0).mean())


def boot(base_j, learn_js, rng, stat=lambda b, l: b.mean() - l.mean()):
    """Paired two-stage bootstrap: resample learner seeds, then episodes (worlds, shared across arms by CRN)."""
    n = len(base_j)
    S = len(learn_js)
    out = np.empty(NB)
    L = np.stack(learn_js)                       # (S, n)
    for b in range(NB):
        s = rng.integers(0, S, S)
        e = rng.integers(0, n, n)
        with np.errstate(all="ignore"):
            out[b] = stat(base_j[e], np.nanmean(L[s][:, e], 0))
    return out


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def plateaued(curve):
    c = np.asarray(curve, float)
    c = c[~np.isnan(c)]
    if len(c) < 20:
        return None
    q = len(c) // 4
    a, b = np.mean(c[-2 * q:-q]), np.mean(c[-q:])
    return bool((a - b) / a < PLATEAU)


def main(raw, out):
    rng = np.random.default_rng(0)
    z_tc = {}

    def load_base(c):
        d = os.path.join(raw, c)
        if os.path.isfile(os.path.join(d, "base.json")):
            parts = [("base.json", "base_eval.npz")]
        else:
            parts = [(f"base_{f}.json", f"base_eval_{f}.npz") for f in ("decoupled", "rule")
                     if os.path.isfile(os.path.join(d, f"base_{f}.json"))]
        bj, base = {"tune": {}}, {}
        for jf, zf in parts:
            j = json.load(open(os.path.join(d, jf)))
            bj["tune"].update(j["tune"])
            z = np.load(os.path.join(d, zf))
            base.update({k.split("|")[0]: z[k] for k in z.files if k.endswith("|tau")})
            z_tc.update({k.split("|")[0]: z[k] for k in z.files if k.endswith("|t_conf")})
        return bj, base

    cells = sorted(d for d in os.listdir(raw) if os.path.isfile(os.path.join(raw, d, "base.json")) or
                   os.path.isfile(os.path.join(raw, d, "base_rule.json")))
    rows = []
    for c in cells:
        bj, base = load_base(c)
        # strongest baseline selected on the TUNING block (final SH stage), never on eval
        tJ = {fam: bj["tune"][fam]["sh"][-1]["J_best"] for fam in bj["tune"]}
        bstar = min(tJ, key=tJ.get)
        row = dict(cell=c, strongest=bstar, tune_J=tJ, base={k: {m: float(v) for m, v in metrics(t).items()}
                                                            for k, t in base.items()})
        jb = J(base[bstar])
        jo = J(base[f"oracle_{bstar}"])
        d_or = boot(jb, [jo], rng)
        row["comm_headroom"] = dict(est=float(jb.mean() - jo.mean()), ci=ci(d_or))
        lat_ = lambda tau, tc: np.where(tc >= 0, J(tau) - tc, np.nan)
        lb, lo = lat_(base[bstar], z_tc[bstar]), lat_(base[f"oracle_{bstar}"], z_tc[f"oracle_{bstar}"])
        d_lat = boot(lb, [lo], rng, stat=lambda b, l: np.nanmean(b) - np.nanmean(l))
        row["comm_latency_headroom"] = dict(est=float(np.nanmean(lb) - np.nanmean(lo)), ci=ci(d_lat))
        row["binding"] = bool((row["comm_headroom"]["est"] >= BIND_MIN and row["comm_headroom"]["ci"][0] > 0) or
                              (row["comm_latency_headroom"]["est"] >= 10 and row["comm_latency_headroom"]["ci"][0] > 0))
        row["base_cond"] = {k: dict(lat_det=float(np.nanmean(lat_(base[k], z_tc[k]))),
                                    p30_det=float(np.nanmean(np.where(z_tc[k] >= 0, ((base[k][:, RA] >= 0) &
                                                  (J(base[k]) - z_tc[k] <= 30)).astype(float), np.nan))))
                            for k in base}
        for arm in ("dec", "cen"):
            fs = sorted(glob.glob(os.path.join(raw, c, f"learn_{arm}_s*.npz")))
            if not fs:
                continue
            L = [np.load(f) for f in fs]
            meta = [json.load(open(f[:-4] + ".json")) for f in fs]
            lj = [J(l["tau"]) for l in L]
            r = dict(n_seeds=len(L), seeds=[m["seed"] for m in meta],
                     J_seeds=[float(x.mean()) for x in lj], J_bc_seeds=[float(J(l["bc_tau"]).mean()) for l in L],
                     metrics={m: float(np.mean([metrics(l["tau"])[m] for l in L])) for m in metrics(L[0]["tau"])},
                     plateaued=[plateaued(l["curve"]) for l in L],
                     env_steps_per_s=float(np.mean([m["env_steps_per_s"] for m in meta])))
            for ref in sorted(set(tJ) | {bstar}):
                d = boot(J(base[ref]), lj, rng)
                rel = boot(J(base[ref]), lj, rng, stat=lambda b, l: (b.mean() - l.mean()) / b.mean())
                r[f"delta_vs_{ref}"] = dict(min=float(J(base[ref]).mean() - np.mean([x.mean() for x in lj])),
                                            ci_min=ci(d), rel=float(np.median(rel)), ci_rel=ci(rel))
            # secondary: per-found time and steep-psi value vs B*
            fb = base[bstar][:, RA] >= 0
            r["t_found_delta"] = float(metrics(base[bstar])["t_found"] - r["metrics"]["t_found"])
            r["psi60_rel_gain"] = float((r["metrics"]["psi60"] - metrics(base[bstar])["psi60"]) /
                                        max(metrics(base[bstar])["psi60"], 1e-9))
            prim = r[f"delta_vs_{bstar}"]
            r["H4_margin_met"] = bool(prim["rel"] >= MARGIN and prim["ci_min"][0] > 0)
            r["noninferior"] = bool(prim["ci_rel"][0] > NONINF)
            if "delta_vs_decoupled" in r:      # design v1 only
                dd = r["delta_vs_decoupled"]
                r["H10_support"] = bool(dd["rel"] >= MARGIN and dd["ci_min"][0] > 0)
                r["H10_kill_consistent"] = bool(dd["ci_rel"][1] < H10_KILL and
                                                all(p for p in r["plateaued"] if p is not None))
            # v2 secondaries: conditional-on-detection latency and P(dispatch <= 30 min | detected), learned - B*
            tcb = z_tc[bstar]
            lat = lambda tau, tc: np.where(tc >= 0, J(tau) - tc, np.nan)
            p30 = lambda tau, tc: np.where(tc >= 0, ((tau[:, RA] >= 0) & (J(tau) - tc <= 30)).astype(float), np.nan)
            for name, fn in (("lat_det", lat), ("p30_det", p30)):
                b = fn(base[bstar], tcb)
                ls = [fn(l["tau"], l["t_conf"]) for l in L]
                d = boot(b, ls, rng, stat=lambda bb, ll: np.nanmean(ll) - np.nanmean(bb))
                r[f"{name}_learned_minus_best"] = dict(est=float(np.nanmean([np.nanmean(x) for x in ls]) - np.nanmean(b)),
                                                       ci=ci(d))
            r["cond_means"] = dict(
                lat_det=float(np.nanmean([np.nanmean(np.where(l["t_conf"] >= 0, J(l["tau"]) - l["t_conf"], np.nan)) for l in L])),
                p30_det=float(np.nanmean([np.nanmean(np.where(l["t_conf"] >= 0, ((l["tau"][:, RA] >= 0) &
                              (J(l["tau"]) - l["t_conf"] <= 30)).astype(float), np.nan)) for l in L])))
            r["bc_minus_ppo_J"] = float(np.mean(r["J_bc_seeds"]) - np.mean(r["J_seeds"]))
            r["v2_signal"] = bool(prim["ci_min"][0] > 0 or r["lat_det_learned_minus_best"]["ci"][1] < 0)
            row[arm] = r
        rows.append(row)
    os.makedirs(out, exist_ok=True)
    json.dump(rows, open(os.path.join(out, "results.json"), "w"), indent=1, default=float)
    for r in rows:
        s = f"{r['cell']}: B*={r['strongest']} J={r['base'][r['strongest']]['J8h']:.1f} " \
            f"comm {r['comm_headroom']['est']:+.1f} {np.round(r['comm_headroom']['ci'], 1)}"
        for arm in ("dec", "cen"):
            if arm in r:
                p = r[arm][f"delta_vs_{r['strongest']}"]
                s += f" | {arm} n={r[arm]['n_seeds']} d={p['min']:+.1f} {np.round(p['ci_min'], 1)} ({100 * p['rel']:+.1f}%)"
        print(s)
    return rows


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
