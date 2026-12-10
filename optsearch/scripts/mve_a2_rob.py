"""MVE-A2 Addendum A2 driver (freeze/MVE-A2.md): robustness of the binding regime (D0058 item 2).

Arms per cell: rule baseline / +verified-ID gate (rf[4]) / +mast (rf[5]) / +both / oracle (perfect comm, no mast).
Each rule arm is tuned over the 20 rule configs in its own world; the oracle over the 20 perfect-comm twins (baseline
world). Seeds: f0.checks.balanced_keys (I14). Primary estimator: paired branch (Flags.branch: perfect comm from the
first true detection, identical pre-detection state).

usage: python -m optsearch.scripts.mve_a2_rob OUT --sites S --motions m --N 16 [--n-tune 64 --n-eval 2048]
"""
import argparse, json, os, time
import numpy as np
from optsearch.scripts import mve_a2 as M
from optsearch.f0 import env as E
from optsearch.f0.checks import balanced_keys, in_area_share
from optsearch.f0.policies import arm_grid, make_config
from optsearch.f0.rollout import run_batch, stack
from optsearch.f0.world import build_world

H = 480
VARIANTS = {"rule": (1, 1, 1, 0, 0, 0), "gate": (1, 1, 1, 0, 1, 0), "mast": (1, 1, 1, 0, 0, 1), "both": (1, 1, 1, 0, 1, 1)}
FIELDS = ("tau", "t_find", "t_conf", "in_area0", "nfd", "disp_n", "disp_c")


def J(t):
    return np.where(t < 0, H, np.minimum(t, H)).astype(float)


def rule_cfgs(w, N):
    out = []
    for arm in M.RULES:
        for gi, g in enumerate(arm_grid(arm, w.mobile)):
            pp, fl = make_config(arm, g, w, N, w.mobile)
            out.append((f"{arm}:{gi}", pp, fl))
    return out


def run(S, N, keys, cfgs, ch):
    B = len(keys)
    o = run_batch(S, N, np.concatenate([keys] * len(cfgs)), stack([c[2] for c in cfgs for _ in range(B)]),
                  stack([c[1] for c in cfgs for _ in range(B)]), H, chunk=ch)
    return [{f: o[f][i * B:(i + 1) * B] for f in FIELDS} for i in range(len(cfgs))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sites", required=True)
    ap.add_argument("--motions", default="hashimoto,fast")
    ap.add_argument("--N", type=int, default=16)
    ap.add_argument("--n-tune", type=int, default=64)
    ap.add_argument("--n-eval", type=int, default=2048)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "cells"), exist_ok=True)
    log = open(os.path.join(a.out, "run.log"), "a")
    N = a.N
    for site in a.sites.split(","):
        for motion in a.motions.split(","):
            t0 = time.time()
            wb = build_world(site, 75, motion, base="canopy", rf=VARIANTS["rule"])
            Sb = E.to_static(wb)
            kt = balanced_keys(Sb, wb.area_mass, 41, a.n_tune)
            ke = balanced_keys(Sb, wb.area_mass, 42, a.n_eval)
            ch = M.chunk_for(N, wb.Rp)
            rec = dict(site=site, cls=site[:2], area=75, motion=motion, N=N, base="canopy", sim_release=M.SIM_RELEASE,
                       n_tune=a.n_tune, n_eval=a.n_eval, in_share_eval=in_area_share(Sb, ke), area_mass=wb.area_mass,
                       chunk=ch, sel={}, J_tune={})
            arrays = {}
            # oracle: perfect-comm twins of the 20 rule configs, baseline world
            oc = [(f"oracle:{n}", pp, E.Flags(perfect=np.asarray(True), sbd=np.asarray(False))) for n, pp, fl in rule_cfgs(wb, N)]
            tr = run(Sb, N, kt, oc, ch)
            Jt = np.array([[J(r["tau"][:, ri]).mean() for ri in range(4)] for r in tr])
            osel = [int(np.argmin(Jt[:, ri])) for ri in range(4)]
            rec["sel"]["oracle"] = [oc[i][0] for i in osel]
            for i in sorted(set(osel)):
                arrays[oc[i][0]] = run(Sb, N, ke, [oc[i]], ch)[0]
            for vn, rf in VARIANTS.items():
                w = build_world(site, 75, motion, base="canopy", rf=rf)
                S = E.to_static(w)
                rc = rule_cfgs(w, N)
                tr = run(S, N, kt, rc, ch)
                Jt = np.array([[J(r["tau"][:, ri]).mean() for ri in range(4)] for r in tr])
                rsel = [int(np.argmin(Jt[:, ri])) for ri in range(4)]
                rec["sel"][vn] = [rc[i][0] for i in rsel]
                rec["J_tune"][vn] = Jt.round(2).tolist()
                for i in sorted(set(rsel)):
                    name, pp, fl = rc[i]
                    arrays[f"{vn}|{name}"] = run(S, N, ke, [rc[i]], ch)[0]
                    br = E.Flags(perfect=np.asarray(False), sbd=np.asarray(fl.sbd), branch=np.asarray(True))
                    arrays[f"{vn}|{name}|branch"] = run(S, N, ke, [(name, pp, br)], ch)[0]
            # quick summary at r_a = 50 (index 1)
            summ = {}
            o50 = arrays[rec["sel"]["oracle"][1]]
            for vn in VARIANTS:
                k = f"{vn}|{rec['sel'][vn][1]}"
                r, b = arrays[k], arrays[k + "|branch"]
                det = r["t_find"] >= 0
                assert np.array_equal(r["t_find"], b["t_find"]), "branch must share the pre-detection path"
                summ[vn] = {"dlat_P": float((J(r["tau"][:, 1]) - J(b["tau"][:, 1]))[det].mean()) if det.any() else None,
                            "J8h": float(J(r["tau"][:, 1]).mean())}
            summ["oracle_J8h"] = float(J(o50["tau"][:, 1]).mean())
            rec["summary_r50"] = summ
            rec["secs"] = round(time.time() - t0, 1)
            with open(os.path.join(a.out, "cells.jsonl"), "a") as f:
                f.write(json.dumps(rec, default=float) + "\n")
            np.savez_compressed(os.path.join(a.out, "cells", f"rob_{site}_{motion}_{N}.npz"),
                                **{f"{k}||{ff}": v for k, d in arrays.items() for ff, v in d.items()})
            print(f"{site} {motion} N{N}: {rec['secs']:.0f}s " + " ".join(f"{vn} dlatP={summ[vn]['dlat_P']}" for vn in VARIANTS),
                  file=log, flush=True)


if __name__ == "__main__":
    main()
