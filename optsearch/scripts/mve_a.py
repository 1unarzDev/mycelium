"""MVE-A (P0 comm headroom) on F0. Protocol: Docs/Research/optsearch/experiments/freeze/MVE-A.md.

usage: python -m optsearch.scripts.mve_a run OUT [--deadline HH:MM] [--only-controls]
       python -m optsearch.scripts.mve_a analyze OUT
"""
import argparse, datetime as dt, json, os, sys, time
import numpy as np
import jax

from optsearch.f0 import env as E
from optsearch.f0.policies import ARMS, arm_grid, make_config
from optsearch.f0.rollout import run_batch, stack, tau_censored
from optsearch.f0.world import build_world, control_world, SITES

H = 480
H2 = 120
RA = (25, 50, 100, 200)
COMM_ARMS = ("rtr", "sbd", "chain", "proid", "decoupled")
TUNE_KEY, EVAL_KEY = 1, 2


BUDGET = [96, 384, 48, 192]          # frozen (freeze/MVE-A.md); --budget overrides for the post-hoc precision replicate
FILTER = {}


def budget(N):
    return (BUDGET[0], BUDGET[1]) if N <= 16 else (BUDGET[2], BUDGET[3])


def chunk_for(N, Rp):
    per = (N + 1) * N * Rp * 4 * 8
    return int(max(16, min(4096, 4e9 // per)))


def J_of(out, h=H):
    tau = out["tau"]
    return np.where(tau < 0, h, np.minimum(tau, h)).astype(np.float64)       # (B, 4)


def run_cell(w, N, n_t, n_e):
    S = E.to_static(w)
    ch = chunk_for(N, w.Rp)
    # ---- tuning ----
    cf = [(arm, gi, *make_config(arm, g, w, N, w.mobile)) for arm in ARMS for gi, g in enumerate(arm_grid(arm, w.mobile))]
    kt = np.asarray(jax.random.split(jax.random.PRNGKey(TUNE_KEY), n_t))
    K = np.concatenate([kt] * len(cf))
    out = run_batch(S, N, K, stack([c[3] for c in cf for _ in range(n_t)]),
                    stack([c[2] for c in cf for _ in range(n_t)]), H, chunk=ch)
    Jt = J_of(out).reshape(len(cf), n_t, 4).mean(1)                                # (cfg, r_a)
    tune = {}
    for arm in ARMS:
        idx = [i for i, c in enumerate(cf) if c[0] == arm]
        tune[arm] = {"J_tune": Jt[idx].round(2).tolist(), "sel": [int(cf[idx[int(np.argmin(Jt[idx, r]))]][1]) for r in range(4)]}
    best_rule = []
    for r in range(4):
        js = {a: Jt[[i for i, c in enumerate(cf) if c[0] == a and c[1] == tune[a]["sel"][r]][0], r] for a in COMM_ARMS}
        best_rule.append(min(js, key=js.get))
    # ---- evaluation (each distinct selected (arm, cfg) once, common random numbers) ----
    need = sorted({(a, tune[a]["sel"][r]) for a in ARMS for r in range(4)})
    ke = np.asarray(jax.random.split(jax.random.PRNGKey(EVAL_KEY), n_e))
    K = np.concatenate([ke] * len(need))
    cmap = {(c[0], c[1]): c for c in cf}
    oe = run_batch(S, N, K, stack([cmap[k][3] for k in need for _ in range(n_e)]),
                   stack([cmap[k][2] for k in need for _ in range(n_e)]), H, chunk=ch)
    ev = {}
    for i, k in enumerate(need):
        sl = slice(i * n_e, (i + 1) * n_e)
        ev[f"{k[0]}:{k[1]}"] = {f: oe[f][sl] for f in ("tau", "t_find", "t_conf", "nfd", "in_area0", "disp_n",
                                                       "disp_c", "disp_p", "conn_steps", "fly_steps", "n_cand")}
    return tune, best_rule, ev, n_t * len(cf) + n_e * len(need)


def boot_diff(a, b, n=2000, seed=0):
    """paired bootstrap CI of mean(a - b)."""
    rng = np.random.default_rng(seed)
    d = a - b
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def cell_summary(tune, best_rule, ev):
    rows = []
    for r in range(4):
        sel = {a: f"{a}:{tune[a]['sel'][r]}" for a in ARMS}
        row = {"r_a": RA[r], "best_rule": best_rule[r]}
        for h, nm in ((H, "8h"), (H2, "2h")):
            Jd = {a: J_of({"tau": ev[sel[a]]["tau"]}, h)[:, r] for a in ARMS}
            row[f"J_{nm}"] = {a: round(float(Jd[a].mean()), 2) for a in ARMS}
            b = Jd[best_rule[r]]
            row[f"Hcomm_{nm}"], row[f"Hcomm_{nm}_ci"] = boot_diff(b, Jd["oracle"])
            row[f"Hcomm_{nm}_pct"] = 100 * row[f"Hcomm_{nm}"] / max(b.mean(), 1e-9)
            row[f"sbd_effect_{nm}"], row[f"sbd_effect_{nm}_ci"] = boot_diff(Jd["rtr"], Jd["sbd"])
            # best simple rule picked on eval (optimistic for the rules -> conservative headroom), for reference
            row[f"Hcomm_{nm}_evalbest"] = float(min(Jd[a].mean() for a in COMM_ARMS) - Jd["oracle"].mean())
        e = ev[sel[best_rule[r]]]
        ok = (e["tau"][:, r] >= 0) & (e["t_conf"] >= 0)
        row["L_over_tau_best"] = float(np.mean((e["tau"][ok, r] - e["t_conf"][ok]) / e["tau"][ok, r])) if ok.any() else None
        eo = ev[sel["oracle"]]
        ok = (eo["tau"][:, r] >= 0) & (eo["t_conf"] >= 0)
        row["L_over_tau_oracle"] = float(np.mean((eo["tau"][ok, r] - eo["t_conf"][ok]) / eo["tau"][ok, r])) if ok.any() else None
        row["P8h"] = {a: float((ev[sel[a]]["tau"][:, r] >= 0).mean()) for a in ARMS}
        ia = ev[sel["oracle"]]["in_area0"]
        row["J_8h_inarea"] = {a: float(J_of({"tau": ev[sel[a]]["tau"]})[ia, r].mean()) for a in ARMS}
        row["I11"] = {a: [float(ev[sel[a]]["disp_c"][:, r].sum()), float(ev[sel[a]]["disp_n"][:, r].sum()),
                          float(ev[sel[a]]["disp_p"][:, r].sum())] for a in ARMS}
        row["false_dispatch_per_ep"] = {a: float(ev[sel[a]]["nfd"][:, r].mean()) for a in ARMS}
        row["conn_frac"] = {a: float((ev[sel[a]]["conn_steps"] / np.maximum(ev[sel[a]]["fly_steps"], 1)).mean()) for a in ARMS}
        row["sel_cfg"] = {a: tune[a]["sel"][r] for a in ARMS}
        rows.append(row)
    return rows


def cells():
    order = []
    for area in (75, 50, 95):
        for motion in ("hashimoto", "static", "fast"):
            for N in (16, 4, 64):
                if area == 95 and N == 64 and not FILTER.get("n64_95"):
                    continue
                for site in (FILTER.get("sites") or SITES):
                    if all(v is None or x in v for x, v in zip((area, motion, N), (FILTER.get("areas"), FILTER.get("motions"), FILTER.get("Ns")))):
                        order.append((site, area, motion, N))
    return order


def main_run(out, deadline, only_controls=False):
    os.makedirs(os.path.join(out, "cells"), exist_ok=True)
    log = open(os.path.join(out, "run.log"), "a")
    done = set()
    resf = os.path.join(out, "cells.jsonl")
    if os.path.exists(resf):
        for l in open(resf):
            d = json.loads(l)
            done.add((d["site"], d["area"], d["motion"], d["N"]))
    t_start = time.time()
    # ---- controls ----
    ctl_f = os.path.join(out, "controls.json")
    if not os.path.exists(ctl_f) and not FILTER.get("skip_controls"):
        ctl = {}
        for kind in ("ridge", "open"):
            w = control_world(kind, motion="fast")
            tune, best_rule, ev, n = run_cell(w, 16, 96, 384)
            rows = cell_summary(tune, best_rule, ev)
            r = 1
            sel = {a: f"{a}:{tune[a]['sel'][r]}" for a in ARMS}
            Jd = {a: J_of({"tau": ev[sel[a]]["tau"]})[:, r] for a in ARMS}
            c = {"J": {a: float(Jd[a].mean()) for a in ARMS}, "sel": {a: tune[a]["sel"][r] for a in ARMS}}
            if kind == "ridge":
                relay = min(("chain", "decoupled"), key=lambda a: Jd[a].mean())
                c["relay_arm"] = relay
                c["rtr_minus_relay"], c["ci"] = boot_diff(Jd["rtr"], Jd[relay])
                c["pass"] = c["ci"][0] > 0
            else:
                c["proid_minus_rtr"], c["ci_proid"] = boot_diff(Jd["proid"], Jd["rtr"])
                c["oracle_minus_rtr"], c["ci_oracle"] = boot_diff(Jd["oracle"], Jd["rtr"])
                c["pass"] = (c["ci_proid"][0] <= 0 <= c["ci_proid"][1]) and (c["ci_oracle"][0] <= 0 <= c["ci_oracle"][1])
            c["rows"] = rows
            ctl[kind] = c
            print(kind, json.dumps({k: v for k, v in c.items() if k != "rows"}), file=log, flush=True)
        json.dump(ctl, open(ctl_f, "w"), indent=1)
    if only_controls:
        return
    for (site, area, motion, N) in cells():
        if os.path.exists(resf):           # re-read: several workers may share one output directory
            for l in open(resf):
                d = json.loads(l)
                done.add((d["site"], d["area"], d["motion"], d["N"]))
        if (site, area, motion, N) in done:
            continue
        if dt.datetime.now().strftime("%H:%M") >= deadline:
            print("deadline reached; stopping", file=log, flush=True)
            break
        t0 = time.time()
        w = build_world(site, area, motion, link_penalty_db=FILTER.get("link_penalty") or 0.0)
        n_t, n_e = budget(N)
        tune, best_rule, ev, n_eps = run_cell(w, N, n_t, n_e)
        rows = cell_summary(tune, best_rule, ev)
        secs = time.time() - t0
        rec = dict(site=site, cls=site[:2], area=area, motion=motion, N=N, R=w.R, n_tune=n_t, n_eval=n_e,
                   episodes=n_eps, secs=round(secs, 1), ep_hours_per_min=round(n_eps * H / 60 / secs * 60, 1),
                   tune=tune, rows=rows)
        with open(resf, "a") as f:
            f.write(json.dumps(rec) + "\n")
        np.savez_compressed(os.path.join(out, "cells", f"{site}_{area}_{motion}_{N}.npz"),
                            **{f"{k}|{f}": v for k, d in ev.items() for f, v in d.items()})
        print(f"{site} {area} {motion} N{N}: {n_eps} eps {secs:.0f}s  Hcomm8h(r50)={rows[1]['Hcomm_8h']:.1f} "
              f"{rows[1]['Hcomm_8h_ci']} best={rows[1]['best_rule']}", file=log, flush=True)
    print(f"total {time.time() - t_start:.0f}s", file=log, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("out")
    ap.add_argument("--deadline", default="13:40")
    ap.add_argument("--only-controls", action="store_true")
    ap.add_argument("--budget", default=None, help="nt,ne,nt64,ne64 (post-hoc precision replicate)")
    ap.add_argument("--areas", default=None)
    ap.add_argument("--motions", default=None)
    ap.add_argument("--Ns", default=None)
    ap.add_argument("--skip-controls", action="store_true")
    ap.add_argument("--link-penalty", type=float, default=0.0)
    ap.add_argument("--sites", default=None)
    ap.add_argument("--n64-95", action="store_true", help="run the N=64 x 95%% cells (D0025: no dropped cells)")
    ap.add_argument("--endurance", type=float, default=None, help="post-hoc platform sensitivity (min)")
    a = ap.parse_args()
    if a.endurance:
        import dataclasses
        from optsearch.f0 import policies as PO
        E.P = dataclasses.replace(E.P, endurance=a.endurance)
        PO.P = E.P
    if a.budget:
        BUDGET[:] = [int(x) for x in a.budget.split(",")]
    FILTER.update(areas=[int(x) for x in a.areas.split(",")] if a.areas else None,
                  motions=a.motions.split(",") if a.motions else None,
                  Ns=[int(x) for x in a.Ns.split(",")] if a.Ns else None, skip_controls=a.skip_controls, link_penalty=a.link_penalty, n64_95=a.n64_95, sites=a.sites.split(",") if a.sites else None)
    if a.cmd == "run":
        main_run(a.out, a.deadline, a.only_controls)
