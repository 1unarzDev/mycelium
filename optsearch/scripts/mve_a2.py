"""MVE-A2 (comm headroom on F0-0.2, audit-driven). Protocol: Docs/Research/optsearch/experiments/freeze/MVE-A2.md.

Differences from MVE-A (scripts/mve_a.py):
  * sim F0-0.2 with realism flags rf = (refix_canopy, imagery_dispatch, sublink) on/off and base variants;
  * oracle tuning parity: the oracle is tuned over the perfect-comm twins of ALL 20 rule configs (same search-layer
    params, all links up), instead of its own 4-config grid;
  * N in {16, 64, 128}; motion {hashimoto, fast}; area {75, 95}; base {clearing, canopy, forward};
  * search layer: 'greedy' (policies.baseline_policy); a non-myopic layer from optsearch/planners plugs in via LAYERS;
  * metrics add conditional-on-detection latency / P(dispatch within T | detected), per-found headroom, steep psi.
  * new seed blocks: tuning PRNGKey(11), eval PRNGKey(12); controls PRNGKey(13)/(14).

usage: python -m optsearch.scripts.mve_a2 run OUT [--areas 75] [--Ns 16,64] [--motions ...] [--bases ...] [--rf on,off]
          [--layers greedy] [--sites ...] [--controls-only] [--deadline HH:MM]
"""
import argparse, datetime as dt, json, os, time
import numpy as np
import jax

from optsearch.f0 import env as E
from optsearch.f0 import SIM_RELEASE
from optsearch.f0.policies import arm_grid, make_config, baseline_policy
from optsearch.f0.rollout import run_batch, stack
from optsearch.f0.world import build_world, control_world, SITES

H = 480
RA = (25, 50, 100, 200)
RULES = ("rtr", "sbd", "chain", "proid", "decoupled")
TUNE_KEY, EVAL_KEY = 11, 12
RF_ON = E.rf_flags(gate=1, refix=1, sublink=1)    # realism bundle (refix_canopy, imagery_dispatch, sublink) via named flags
RF_OFF = (False, False, False)
LAYERS = ("greedy", "rh")          # rh = optsearch/planners/rh_tour.py (W8), K=3, M=6


def budget(N):
    return (64, 384) if N <= 16 else ((32, 192) if N <= 64 else (32, 128))


def chunk_for(N, Rp):
    return int(max(4, min(4096, 4e9 // ((N + 1) * N * Rp * 4 * 8))))


RH_GRID = [dict(m=3, alt_s=0, gamma=1.0, free=False), dict(m=3, alt_s=1, gamma=1.0, free=False),
           dict(m=3, alt_s=0, gamma=1.0, free=True), dict(m=3, alt_s=0, gamma=0.5, free=True)]   # W8 README grid


def configs(w, N, layer="greedy"):
    """20 rule configs (5 arms x 4) and their 20 perfect-comm twins. layer 'rh': W8 receding-horizon tour layer;
    rtr/sbd/proid use the W8 4-point planner grid (gamma x altitude), chain/decoupled keep their relay grid with
    gamma = 0.5 + free altitude; cw = 0 (comm-agnostic search layer) everywhere (the oracle forces w = 1)."""
    cf = []
    for arm in RULES:
        for gi, g in enumerate(arm_grid(arm, w.mobile)):
            if layer == "greedy":
                pp, fl = make_config(arm, g, w, N, w.mobile)
                prm = pp
            else:
                from optsearch.planners import rh_tour as RT
                if arm in ("chain", "decoupled"):
                    pp, fl = make_config(arm, g, w, N, w.mobile)
                    prm = (pp, RT.plan_params(gamma=0.5, cw=0.0, T_dw=12.0, free_alt=True))
                else:
                    q = RH_GRID[gi]
                    pp, fl = make_config(arm, dict(m=q["m"], alt_s=q["alt_s"]), w, N, w.mobile)
                    prm = (pp, RT.plan_params(gamma=q["gamma"], cw=0.0, T_dw=12.0, free_alt=q["free"]))
            cf.append((arm, gi, prm, fl))
            cf.append(("oracle", f"{arm}{gi}", prm, E.Flags(perfect=np.asarray(True), sbd=np.asarray(False))))
    return cf


def batch_fn(layer):
    if layer == "greedy":
        return run_batch
    from optsearch.planners import rh_tour as RT
    return RT.run_batch


NESTED_BASE = 4096   # D0059 (SIM-4): future campaigns draw every N's keys as prefixes of ONE block of this size


def block_keys(root, n, nested=False):
    """Episode keys. nested=False: split(PRNGKey(root), n) (MVE-A/A2/X4 behaviour). jax's threefry split is
    counter-based, so this is ALREADY a prefix of any larger split of the same root (checked in test_f0_sim4);
    nested=True makes that explicit. Balance of a small block is NOT guaranteed: use f0.checks.balanced_keys
    (stratified by in-area start) or check I14 (SIM-4-largeN)."""
    if nested:
        return np.asarray(jax.random.split(jax.random.PRNGKey(root), max(NESTED_BASE, n)))[:n]
    return np.asarray(jax.random.split(jax.random.PRNGKey(root), n))


def J_of(tau, h=H):
    return np.where(tau < 0, h, np.minimum(tau, h)).astype(np.float64)


def run_cell(w, N, n_t, n_e, tune_key=TUNE_KEY, eval_key=EVAL_KEY, layer="greedy", nested=False, keys_t=None, keys_e=None,
             fields=None):
    S = E.to_static(w)
    ch = chunk_for(N, w.Rp)
    cf = configs(w, N, layer)
    run_batch = batch_fn(layer)
    kt = block_keys(tune_key, n_t, nested) if keys_t is None else np.asarray(keys_t)
    out = run_batch(S, N, np.concatenate([kt] * len(cf)), stack([c[3] for c in cf for _ in range(n_t)]),
                    stack([c[2] for c in cf for _ in range(n_t)]), H, chunk=ch)
    Jt = J_of(out["tau"]).reshape(len(cf), n_t, 4).mean(1)
    sel = {}
    for arm in RULES + ("oracle",):
        idx = [i for i, c in enumerate(cf) if c[0] == arm]
        sel[arm] = [idx[int(np.argmin(Jt[idx, r]))] for r in range(4)]
    best_rule = [min(RULES, key=lambda a: Jt[sel[a][r], r]) for r in range(4)]
    need = sorted({sel[a][r] for a in sel for r in range(4)})
    ke = block_keys(eval_key, n_e, nested) if keys_e is None else np.asarray(keys_e)
    oe = run_batch(S, N, np.concatenate([ke] * len(need)), stack([cf[i][3] for i in need for _ in range(n_e)]),
                   stack([cf[i][2] for i in need for _ in range(n_e)]), H, chunk=ch)
    ev = {}
    for j, i in enumerate(need):
        sl = slice(j * n_e, (j + 1) * n_e)
        ev[f"{cf[i][0]}:{cf[i][1]}"] = {f: oe[f][sl] for f in (fields or ("tau", "t_find", "t_conf", "nfd", "in_area0", "disp_n",
                                                               "disp_c", "disp_p", "conn_steps", "fly_steps")) if f in oe}
    selname = {a: [f"{cf[i][0]}:{cf[i][1]}" for i in sel[a]] for a in sel}
    tune = {"J_tune": {f"{c[0]}:{c[1]}": Jt[i].round(2).tolist() for i, c in enumerate(cf)}, "sel": selname}
    return tune, best_rule, ev, n_t * len(cf) + n_e * len(need)


def boot(fn, n, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    pt = fn(np.arange(n))
    bs = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return float(pt), [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]


def cond_stats(tau, tc, idx):
    tau, tc = tau[idx], tc[idx]
    found = tau >= 0
    tcen = np.where(found, np.minimum(tau, H), H)
    det = tc >= 0
    s = {"J8h": tcen.mean(), "J2h": np.minimum(tcen, 120).mean(), "pfound": found.mean(),
         "lat": (tcen[det] - tc[det]).mean() if det.any() else np.nan}
    for T in (15, 30, 60):
        s[f"pdel{T}"] = (found[det] & (tau[det] - tc[det] <= T)).mean() if det.any() else np.nan
    for hl in (30, 60, 120):
        s[f"psi{hl}"] = np.where(found, 2.0 ** (-tcen / hl), 0.0).mean()
    return s


def cell_summary(tune, best_rule, ev):
    rows = []
    for r in range(4):
        b = tune["sel"][best_rule[r]][r]
        o = tune["sel"]["oracle"][r]
        tb, cb = ev[b]["tau"][:, r].astype(float), ev[b]["t_conf"].astype(float)
        to, co = ev[o]["tau"][:, r].astype(float), ev[o]["t_conf"].astype(float)
        n = len(tb)
        row = {"r_a": RA[r], "best_rule": best_rule[r], "rule_cfg": b, "oracle_cfg": o}
        for k in ("J8h", "J2h"):
            row[f"Hcomm_{k}"], row[f"Hcomm_{k}_ci"] = boot(lambda i: cond_stats(tb, cb, i)[k] - cond_stats(to, co, i)[k], n)
        row["Hcomm_J8h_pct"] = 100 * row["Hcomm_J8h"] / max(cond_stats(tb, cb, np.arange(n))["J8h"], 1e-9)
        row["dlat"], row["dlat_ci"] = boot(lambda i: cond_stats(tb, cb, i)["lat"] - cond_stats(to, co, i)["lat"], n)
        for T in (15, 30, 60):
            row[f"dpdel{T}"], row[f"dpdel{T}_ci"] = boot(
                lambda i: cond_stats(to, co, i)[f"pdel{T}"] - cond_stats(tb, cb, i)[f"pdel{T}"], n)
        for hl in (30, 60, 120):
            row[f"dpsi{hl}_pct"], row[f"dpsi{hl}_pct_ci"] = boot(
                lambda i: 100 * (1 - cond_stats(tb, cb, i)[f"psi{hl}"] / max(cond_stats(to, co, i)[f"psi{hl}"], 1e-9)), n)
        so, sb = cond_stats(to, co, np.arange(n)), cond_stats(tb, cb, np.arange(n))
        row["per_found"] = (sb["J8h"] - so["J8h"]) / max(so["pfound"], 1e-9)
        row["arms"] = {"rule": sb, "oracle": so}
        row["J8h_by_arm"] = {a: float(J_of(ev[tune["sel"][a][r]]["tau"][:, r]).mean()) for a in RULES + ("oracle",)}
        row["sbd_effect"], row["sbd_effect_ci"] = boot(
            lambda i: J_of(ev[tune["sel"]["rtr"][r]]["tau"][i, r]).mean() - J_of(ev[tune["sel"]["sbd"][r]]["tau"][i, r]).mean(), n)
        row["I11"] = {a: [float(ev[tune["sel"][a][r]]["disp_c"][:, r].sum()), float(ev[tune["sel"][a][r]]["disp_n"][:, r].sum())]
                      for a in RULES + ("oracle",)}
        row["conn_frac_rule"] = float((ev[b]["conn_steps"] / np.maximum(ev[b]["fly_steps"], 1)).mean())
        rows.append(row)
    return rows


def all_cells(f):
    out = []
    for area in f["areas"]:
        for N in f["Ns"]:
            for motion in f["motions"]:
                for base in f["bases"]:
                    for rf in f["rf"]:
                        for layer in f["layers"]:
                            for site in f["sites"]:
                                out.append((site, area, motion, N, base, rf, layer))
    return out


def key_of(d):
    return (d["site"], d["area"], d["motion"], d["N"], d["base"], d["rf"], d["layer"])


def main(out, f, deadline):
    os.makedirs(os.path.join(out, "cells"), exist_ok=True)
    log = open(os.path.join(out, "run.log"), "a")
    resf = os.path.join(out, "cells.jsonl")
    if f["controls"]:
        for rfn in f["rf"]:
            cf_ = os.path.join(out, f"controls_rf{rfn}.json")
            if os.path.exists(cf_):
                continue
            rf = RF_ON if rfn == "on" else RF_OFF
            ctl = {}
            for kind in ("ridge", "open"):
                w = control_world(kind, motion="fast", rf=rf)
                tune, best, ev, _ = run_cell(w, 16, 64, 384, 13, 14)
                rows = cell_summary(tune, best, ev)
                r = 1
                Jd = {a: J_of(ev[tune["sel"][a][r]]["tau"][:, r]) for a in RULES + ("oracle",)}
                c = {"J": {a: float(v.mean()) for a, v in Jd.items()}}
                if kind == "ridge":
                    relay = min(("chain", "decoupled"), key=lambda a: Jd[a].mean())
                    c["relay_arm"] = relay
                    c["rtr_minus_relay"], c["ci"] = boot(lambda i: Jd["rtr"][i].mean() - Jd[relay][i].mean(), len(Jd["rtr"]))
                    c["pass"] = c["ci"][0] > 0
                else:
                    c["proid_minus_rtr"], c["ci_proid"] = boot(lambda i: Jd["proid"][i].mean() - Jd["rtr"][i].mean(), len(Jd["rtr"]))
                    c["oracle_minus_rtr"], c["ci_oracle"] = boot(lambda i: Jd["oracle"][i].mean() - Jd["rtr"][i].mean(), len(Jd["rtr"]))
                    c["pass"] = bool(c["ci_proid"][0] <= 0 <= c["ci_proid"][1] and c["ci_oracle"][0] <= 0 <= c["ci_oracle"][1])
                ctl[kind] = c
                print(f"control rf={rfn} {kind}: {json.dumps(c)}", file=log, flush=True)
            json.dump(ctl, open(cf_, "w"), indent=1)
        if f["controls_only"]:
            return
    for cell in all_cells(f):
        done = set()
        if os.path.exists(resf):
            done = {key_of(json.loads(l)) for l in open(resf)}
        if cell in done:
            continue
        if dt.datetime.now().strftime("%H:%M") >= deadline:
            print("deadline reached", file=log, flush=True)
            break
        site, area, motion, N, base, rfn, layer = cell
        if layer == "rh" and base not in ("clearing", "canopy"):
            import inspect
            from optsearch.planners import rh_tour as RT
            if "base_xy" not in inspect.getsource(RT):     # rh_tour 'home' assumed the base at the IPP (0, 0)
                print(f"skip {cell}: rh_tour does not yet use S.base_xy", file=log, flush=True)
                continue
        t0 = time.time()
        w = build_world(site, area, motion, base=base, rf=RF_ON if rfn == "on" else RF_OFF)
        n_t, n_e = budget(N)
        tune, best, ev, n_eps = run_cell(w, N, n_t, n_e, layer=layer)
        rows = cell_summary(tune, best, ev)
        secs = time.time() - t0
        rec = dict(site=site, cls=site[:2], area=area, motion=motion, N=N, base=base, rf=rfn, layer=layer,
                   sim_release=SIM_RELEASE, R=w.R, n_tune=n_t, n_eval=n_e, episodes=n_eps, secs=round(secs, 1),
                   tune_sel=tune["sel"], rows=rows)
        with open(resf, "a") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
        np.savez_compressed(os.path.join(out, "cells", f"{site}_{area}_{motion}_{N}_{base}_{rfn}_{layer}.npz"),
                            **{f"{k}|{ff}": v for k, d in ev.items() for ff, v in d.items()})
        r1 = rows[1]
        print(f"{site} {area} {motion} N{N} {base} rf={rfn} {layer}: {n_eps} eps {secs:.0f}s "
              f"Hcomm={r1['Hcomm_J8h']:+.1f} {np.round(r1['Hcomm_J8h_ci'], 1).tolist()} dlat={r1['dlat']:+.1f} "
              f"best={r1['best_rule']}", file=log, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("out")
    ap.add_argument("--areas", default="75,95")
    ap.add_argument("--Ns", default="16,64,128")
    ap.add_argument("--motions", default="hashimoto,fast")
    ap.add_argument("--bases", default="clearing,canopy,forward")
    ap.add_argument("--rf", default="on,off")
    ap.add_argument("--layers", default="greedy")
    ap.add_argument("--sites", default=",".join(SITES))
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--controls-only", action="store_true")
    ap.add_argument("--deadline", default="23:59")
    a = ap.parse_args()
    assert SIM_RELEASE == "F0-0.2", SIM_RELEASE
    f = dict(areas=[int(x) for x in a.areas.split(",")], Ns=[int(x) for x in a.Ns.split(",")],
             motions=a.motions.split(","), bases=a.bases.split(","), rf=a.rf.split(","), layers=a.layers.split(","),
             sites=a.sites.split(","), controls=a.controls or a.controls_only, controls_only=a.controls_only)
    main(a.out, f, a.deadline)
