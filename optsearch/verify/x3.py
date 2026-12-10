"""X3-verify-001 driver. Protocol: Docs/Research/optsearch/experiments/freeze/X3-verify-001.md.

usage: python -m optsearch.verify.x3 run OUT [--Ns 16,64] [--sites ...] [--comms oracle,sbd,rtr]
       python -m optsearch.verify.x3 lam OUT [--Ns 16] [--lams 1,4.75,19,95]        (Λ_hum sensitivity)
Raw per-cell outputs: OUT/cells.jsonl (tuning tables) + OUT/cells/*.npz (eval episodes of the selected configs).
"""
import argparse, dataclasses, datetime as dt, json, os, time
import numpy as np
import jax
from optsearch.f0 import env as E
from optsearch.f0.params import F0Params
from optsearch.f0.policies import make_config
from optsearch.f0.world import build_world
from optsearch.verify import runner as VR
from optsearch.verify import policies as VP

H = 480
TUNE_KEY, EVAL_KEY = 31, 32
SITES = ("E5b_columbia", "E1a_smokies")
FIELDS = ("tau", "t_find", "t_conf", "nfd", "disp_n", "disp_c", "phase", "lost_neg", "lost_rel", "conf_looks",
          "hum_rej", "in_area0")


def budget(N):
    """(n_t per config, n_e per selected policy). N <= 16 and N = 64 as in the original freeze; N = 128 per addendum A1."""
    return (128, 1024) if N <= 16 else ((64, 512) if N <= 64 else (32, 384))


RELAY_CFG = {"chain": dict(fr=0.25, thr=0.5), "decoupled": dict(fr=0.125, beta=0.5)}   # addendum A1: relay layer fixed


def chunk(N, Rp=176):
    """vmap chunk. On rented boxes campaign.run patches mve_a2.chunk_for (OPTSEARCH_EP_BYTES / OPTSEARCH_CHUNK_GB);
    without the patch the original local sizes are kept. Episodes carry their own keys, so results do not depend on it."""
    import os
    if os.environ.get("OPTSEARCH_EP_BYTES") or os.environ.get("OPTSEARCH_CHUNK_SCALE"):
        from optsearch.scripts import mve_a2
        return mve_a2.chunk_for(N, Rp)
    return 512 if N <= 16 else (64 if N <= 64 else 16)


def grids():
    B = [dict(m=m, m_max=mm) for m, mm in ((1, 2), (1, 6), (2, 3), (2, 6), (3, 4), (3, 6), (4, 5), (4, 6))]
    D = [dict(mode=1, kappa=k, cue_tau=ct, cue_min=cm, reacq=True)
         for k in (0.0, 0.05) for ct in (30.0, 120.0) for cm in (0.05, 0.3)]
    Da = [dict(mode=1, kappa=k, m_cap=mc, reacq=False) for k in (0.0, 0.03, 0.06, 0.09) for mc in (4, 6)]
    T = [dict(d, assist=True) for d in D]
    return {"B": B, "D": D, "Da": Da, "T": T}


def build_cfgs(w, N, comm, pols):
    g = grids()
    out = []
    for pol in pols:
        if pol == "T" and comm == "oracle":
            continue
        for gi, c in enumerate(g[pol]):
            pp, fl = make_config(comm, dict(m=c.get("m", 3), alt_s=0, **RELAY_CFG.get(comm, {})), w, N, True)
            if pol == "B":
                pp = pp._replace(m=np.int32(c["m"]), m_max=np.int32(c["m_max"]))
                vp = VP.vparams(mode=0)
            else:
                vp = VP.vparams(**c)
            out.append((pol, gi, (pp, vp), fl))
    return out


def run_cell(w, N, comm, pols, n_t, n_e):
    S = E.to_static(w)
    cf = build_cfgs(w, N, comm, pols)
    kt = np.asarray(jax.random.split(jax.random.PRNGKey(TUNE_KEY), n_t))
    o = VR.run_batch(S, N, np.concatenate([kt] * len(cf)), VR.stack([c[3] for c in cf for _ in range(n_t)]),
                     VR.stack([c[2] for c in cf for _ in range(n_t)]), H, VP.policy, VP.init_vstate, chunk=chunk(N, w.Rp))
    J = np.where(o["tau"][:, 1] < 0, H, np.minimum(o["tau"][:, 1], H)).reshape(len(cf), n_t).mean(1)
    sel = {}
    for pol in pols:
        idx = [i for i, c in enumerate(cf) if c[0] == pol]
        if idx:
            sel[pol] = idx[int(np.argmin(J[idx]))]
    need = [sel[p] for p in sel]
    ke = np.asarray(jax.random.split(jax.random.PRNGKey(EVAL_KEY), n_e))
    oe = VR.run_batch(S, N, np.concatenate([ke] * len(need)), VR.stack([cf[i][3] for i in need for _ in range(n_e)]),
                      VR.stack([cf[i][2] for i in need for _ in range(n_e)]), H, VP.policy, VP.init_vstate,
                      chunk=chunk(N, w.Rp))
    ev = {}
    for j, (pol, i) in enumerate(sel.items()):
        sl = slice(j * n_e, (j + 1) * n_e)
        ev[pol] = {f: oe[f][sl] for f in FIELDS}
    tune = {"J_tune": {f"{c[0]}:{c[1]}": round(float(J[i]), 2) for i, c in enumerate(cf)},
            "sel": {p: f"{cf[i][0]}:{cf[i][1]}" for p, i in sel.items()},
            "sel_cfg": {p: grids()[p][cf[i][1]] for p, i in sel.items()}}
    return tune, ev, n_t * len(cf) + n_e * len(need)


def set_lambda(lam):
    """Rebind env.P for a Λ_hum sensitivity (h_true fixed at 0.95). Returns the previous P."""
    old = E.P
    hf = 0.95 / lam
    E.P = dataclasses.replace(old, h_false=hf)
    VR.P = E.P
    VR.make_runner.cache_clear()
    return old


def main(cmd, out, Ns, sites, comms, lams, deadline):
    os.makedirs(os.path.join(out, "cells"), exist_ok=True)
    log = open(os.path.join(out, "run.log"), "a")
    resf = os.path.join(out, "cells.jsonl")
    done = set()
    if os.path.exists(resf):
        done = {(d["site"], d["N"], d["comm"], d["lam"]) for d in map(json.loads, open(resf))}
    todo = []
    if cmd == "run":
        todo = [(s, N, c, 19.0, ("B", "D", "Da", "T")) for N in Ns for s in sites for c in comms]
    else:
        todo = [(s, N, c, lam, ("B", "D")) for N in Ns for lam in lams if lam != 19.0 for c in comms for s in sites]
    for site, N, comm, lam, pols in todo:
        if (site, N, comm, lam) in done:
            continue
        if dt.datetime.now().strftime("%H:%M") >= deadline:
            print("deadline reached", file=log, flush=True)
            break
        t0 = time.time()
        old = set_lambda(lam) if lam != 19.0 else None
        w = build_world(site, 75, "hashimoto")
        n_t, n_e = budget(N)
        tune, ev, neps = run_cell(w, N, comm, pols, n_t, n_e)
        if old is not None:
            E.P = old
            VR.P = old
            VR.make_runner.cache_clear()
        secs = time.time() - t0
        rec = dict(site=site, N=N, comm=comm, lam=lam, n_t=n_t, n_e=n_e, episodes=neps, secs=round(secs, 1), **tune)
        tag = f"{site}_{N}_{comm}_lam{lam:g}"
        np.savez_compressed(os.path.join(out, "cells", tag + ".npz"),
                            **{f"{p}|{f}": v for p, d in ev.items() for f, v in d.items()})
        with open(resf, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        Jm = {p: float(np.where(d["tau"][:, 1] < 0, H, np.minimum(d["tau"][:, 1], H)).mean()) for p, d in ev.items()}
        print(f"{tag}: {neps} eps {secs:.0f}s sel={tune['sel']} J=" + " ".join(f"{p}:{v:.1f}" for p, v in Jm.items()),
              file=log, flush=True)
        ncell = sum(1 for _ in open(resf))
        json.dump({"x3_cells_done": ncell, "x3_last_cell_secs": round(secs, 1)},
                  open(os.path.join(out, "x3.metrics.json"), "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "lam"])
    ap.add_argument("out")
    ap.add_argument("--Ns", default="16,64")
    ap.add_argument("--sites", default=",".join(SITES))
    ap.add_argument("--comms", default="oracle,sbd,rtr")      # any of oracle, rtr, sbd, chain, proid, decoupled
    ap.add_argument("--lams", default="1,4.75,95")
    ap.add_argument("--deadline", default="23:59")
    a = ap.parse_args()
    main(a.cmd, a.out, [int(x) for x in a.Ns.split(",")], a.sites.split(","), a.comms.split(","),
         [float(x) for x in a.lams.split(",")], a.deadline)
