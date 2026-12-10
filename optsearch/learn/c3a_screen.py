"""C3a route-isolation headroom screen (HANDOFF_6H.md section 4 C3, G-MECH; rules only, F1).

Per (site, N) job, for each route WORLD (control, ii, iii, v, all; learn/c3_routes.py named configs) the 40 F1 rule
configs (claims.configs: 5 arms x 4 grid x 2 speeds) are tuned by two-stage successive halving on the cell's
objective, then the selected rule and its own perfect-link twin are evaluated on a fresh key block (CRN, paired):

    S_k = J(best rule) - J(perfect-link twin)       (minutes for RMST cells; psi-loss units + MIE for psi cells)

Route (i) needs no extra world: the control and all-routes worlds are re-scored, and their rules RE-SELECTED, on
psi_T = 120 from the same rollouts (cells 'i' and 'all'; 'all_rmst' = all-routes world under RMST for reference).
Keys: claims.keys(balanced prefix) with C3-only roots (tune 111 / eval 112; canary 117 / 118).

  python -m optsearch.learn.c3a_screen run OUT --site E5b_columbia --N 16 [--worlds control,ii,iii,v,all] [--scale 1]
  python -m optsearch.learn.c3a_screen jobs CAMP CODE_SHA WP_SHA F1P_SHA OUTDIR [--canary]   (writes json, no submit)
"""
import argparse, json, os, sys, time, resource
import numpy as np

from . import c3_routes as CR

H = 480
RA = 1                                   # r_a 50 m
ROOTS = {"main": (111, 112), "canary": (117, 118)}
SH = ((40, 64), (8, 512))                # (n_configs alive, tune episodes) per stage
N_EVAL = 1024
SITES = ("E5a_newriver", "E5b_columbia", "E2a_ncascades", "E2b_olympic")
NS = (4, 16)
WORLDS = ("control", "ii", "iii", "v", "all")
THR = {4: 130868.0, 16: 30280.0}         # cluster env-min/s (claims_submit S5 canary-2)
USD_H = 0.26


def progress(done, total, phase=""):
    d = {"done": int(done), "total": int(total), "phase": phase}
    print("RC-PROGRESS " + json.dumps(d), flush=True)
    rd = os.environ.get("CRANE_RUN_DIR")
    if rd:
        try:
            with open(os.path.join(rd, "progress.json.tmp"), "w") as f:
                json.dump(d, f)
            os.replace(os.path.join(rd, "progress.json.tmp"), os.path.join(rd, "progress.json"))
        except OSError:
            pass


def objectives(world):
    """(cell id, RouteCfg used for scoring) scored from one world's rollouts."""
    if world == "control":
        return [("control", CR.CONTROL), ("i", CR.cell_cfg("i"))]
    if world == "all":
        return [("all", CR.cell_cfg("all")), ("all_rmst", CR.RouteCfg(**{**CR.cell_cfg("all").as_dict(), "psi_T": None}))]
    return [(world, CR.cell_cfg(world))]


def boot(d, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return [float(d.mean())] + [float(np.percentile(bs, q)) for q in (2.5, 97.5, 5, 95)]


def screen_world(site, N, world, scale, roots, mobile, log, tick):
    from optsearch.f1 import claims as CL
    rc_w = CR.cell_cfg(world, mobile=mobile)
    out = {}
    with CR.fa_scope(rc_w):
        w, S = CR.build(site, rc_w)
        n1, n2, ne = (max(8, int(SH[0][1] * scale)), max(16, int(SH[1][1] * scale)), max(32, int(N_EVAL * scale)))
        kt = CL.keys(S, w.area_mass, roots[0], n2)
        ke = CL.keys(S, w.area_mass, roots[1], ne)
        cf = CL.configs(w, N)
        rules = [c for c in cf if not c[0].startswith("oracle")]
        byname = {c[0]: c for c in cf}
        t0 = time.time()
        r1 = CL.run(S, w, N, kt[:n1], rules)
        tick()
        objs = objectives(world)
        sel = {}
        stage2 = {}
        for cid, rc in objs:                                 # stage 1 -> top-8 per objective
            Jm = np.array([CR.J_obj(r["tau"], rc, RA).mean() for r in r1])
            sel[cid] = [rules[i][0] for i in np.argsort(Jm, kind="stable")[:SH[1][0]]]
        need2 = sorted(set(sum(sel.values(), [])))
        r2 = dict(zip(need2, CL.run(S, w, N, kt[:n2], [byname[k] for k in need2])))
        tick()
        best = {}
        for cid, rc in objs:
            Jm = {k: float(CR.J_obj(r2[k]["tau"], rc, RA).mean()) for k in sel[cid]}
            best[cid] = min(sel[cid], key=lambda k: (Jm[k], k))
            stage2[cid] = Jm
        twin = {cid: "oracle:" + "".join(b.split(":")[:2]) + ":" + b.split(":")[2] for cid, b in best.items()}
        needE = sorted(set(best.values()) | set(twin.values()))
        ev = dict(zip(needE, CL.run(S, w, N, ke, [byname[k] for k in needE])))
        tick()
        for cid, rc in objs:
            jr, jt = CR.J_obj(ev[best[cid]]["tau"], rc, RA), CR.J_obj(ev[twin[cid]]["tau"], rc, RA)
            o = dict(site=site, N=N, world=world, route_cfg=rc.as_dict(), routes_on=rc.routes_on(), rule=best[cid],
                     twin=twin[cid], J_rule=float(jr.mean()), J_twin=float(jt.mean()), S=boot(jr - jt),
                     n_eval=len(ke), n_tune=(n1, n2), stage2=stage2[cid])
            if rc.psi_T is not None:
                o["MIE_psi"] = CR.mie_psi(ev[best[cid]]["tau"][:, RA], rc)
                tr, tt = ev[best[cid]]["tau"][:, RA], ev[twin[cid]]["tau"][:, RA]
                o["S_rmst_min"] = boot(CR.J_obj(tr, CR.CONTROL) - CR.J_obj(tt, CR.CONTROL))
            fd = ev[best[cid]]["tau"][:, RA] >= 0
            o["p_found_rule"] = float(fd.mean())
            o["S_given_found_min"] = float((CR.J_obj(ev[best[cid]]["tau"], CR.CONTROL, RA)
                                            - CR.J_obj(ev[twin[cid]]["tau"], CR.CONTROL, RA))[fd].mean()) if fd.any() else None
            out[cid] = o
            log(f"{site} N{N} {cid}: rule {best[cid]} J {o['J_rule']:.3f} twin {o['J_twin']:.3f} "
                f"S {o['S'][0]:.3f} [{o['S'][1]:.3f}, {o['S'][2]:.3f}]")
        per = {k: {f: np.asarray(v[f]) for f in ("tau", "t_conf", "nfd") if f in v} for k, v in ev.items()}
        out["_raw"] = per
        out["_wall_s"] = time.time() - t0
    return out


def cmd_run(a):
    roots = ROOTS["canary" if a.canary else "main"]
    worlds = a.worlds.split(",")
    for wd in worlds:
        if wd not in WORLDS:
            raise SystemExit(f"unknown world {wd}")
    os.makedirs(a.out, exist_ok=True)
    log = lambda s: print(s, flush=True)
    n_tot = 3 * len(worlds)
    cnt = [0]

    def tick():
        cnt[0] += 1
        progress(cnt[0], n_tot, "screen")

    progress(0, n_tot, "start")
    res = dict(site=a.site, N=a.N, scale=a.scale, roots=roots, mobile=a.mobile, sh=SH, n_eval=N_EVAL, cells={})
    t0 = time.time()
    for wd in worlds:
        r = screen_world(a.site, a.N, wd, a.scale, roots, a.mobile, log, tick)
        raw = r.pop("_raw")
        res.setdefault("world_wall_s", {})[wd] = r.pop("_wall_s")
        res["cells"].update(r)
        np.savez_compressed(os.path.join(a.out, f"c3a_{a.site}_N{a.N}_{wd}.npz"),
                            **{f"{k}|{f}": v for k, d in raw.items() for f, v in d.items()})
    res["wall_s"] = time.time() - t0
    res["max_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    tag = f"c3a_{a.site}_N{a.N}"
    json.dump(res, open(os.path.join(a.out, f"{tag}.json"), "w"), indent=1, default=float)
    json.dump({f"S_{k}": v["S"][0] for k, v in res["cells"].items()},
              open(os.path.join(a.out, f"{tag}.metrics.json"), "w"), default=float)


def job_seconds(N, n_worlds=len(WORLDS), scale=1.0):
    ep = (SH[0][0] * SH[0][1] + 2 * SH[1][0] * SH[1][1] + 4 * N_EVAL) * scale   # stage-2 <= 2 objectives x 8
    return n_worlds * ep * H / THR[N] + 150 * n_worlds                          # + compile per world


def with_pip(j, pip=("optax",)):
    """ship.make_job has no pip option: insert the install before the module run (jobs.run_line's form)."""
    inst = (f"python3 -m pip install -q --no-cache-dir --break-system-packages {' '.join(pip)} "
            f"|| python3 -m pip install -q --no-cache-dir {' '.join(pip)}; ")
    r = j["spec"]["run"]
    assert r.count("python3 -m optsearch.campaign.run ") == 1
    j["spec"]["run"] = r.replace("python3 -m optsearch.campaign.run ", inst + "python3 -m optsearch.campaign.run ")
    return j


def test_job(camp, code, wp, f1p, est=1500):
    """The C3 phase-1 test job (learn/c3_test.py): golden + F1 L-del go/no-go + toy + screen determinism."""
    from optsearch.f1 import ship as SH_
    j = SH_.make_job(f"os.c3t.{camp}.000", camp, "optsearch.learn.c3_test $CRANE_RUN_DIR/artifacts", code, wp, f1p,
                     est_s=est, vram_gb=6, canary=True, purpose="optsearch C3 phase-1 tests (golden, L-del F1 go/no-go, "
                                                               "toy KL-PPO, C3a screen determinism); small cloud-ok")
    j["timeout_s"] = 3 * est
    j["spec"]["lineage"] = "os-c3-test"
    return with_pip(j)


def cmd_jobs(a):
    from optsearch.f1 import ship as SH_
    os.makedirs(a.outdir, exist_ok=True)
    mk = lambda jid, site, N, extra, est, canary: dict(SH_.make_job(
        jid, a.camp, f"optsearch.learn.c3a_screen run $CRANE_RUN_DIR/artifacts --site {site} --N {N}{extra}",
        a.code, a.wp, a.f1p, est_s=est, vram_gb=6, canary=canary,
        purpose=f"optsearch C3a route screen {site} N{N} (rules only; G-MECH)"), timeout_s=int(max(1800, 2 * est)))
    if a.canary:
        est = job_seconds(16, 1, 0.1)
        js = [mk(f"os.c3a.{a.camp}.canary", "E5b_columbia", 16, " --worlds ii --scale 0.1 --canary", est, True)]
        lin = "canary"
    else:
        js = [mk(f"os.c3a.{a.camp}.{s[:3]}.N{N}", s, N, "", job_seconds(N), False) for s in SITES for N in [int(x) for x in a.Ns.split(",")]]
        lin = "batch"
    for j in js:
        j["spec"]["lineage"] = "os-c3a"
    p = os.path.join(a.outdir, f"jobs_{a.camp}_{lin}.json")
    json.dump({"jobs": js}, open(p, "w"), indent=1)
    tot = sum(j["est_seconds"] for j in js)
    print(json.dumps(dict(path=p, n_jobs=len(js), est_box_h=tot / 3600, est_usd=tot / 3600 * USD_H)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "jobs"])
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--site", default="E5b_columbia")
    ap.add_argument("--N", type=int, default=16)
    ap.add_argument("--worlds", default=",".join(WORLDS))
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--mobile", default="fast")
    ap.add_argument("--canary", action="store_true")
    ap.add_argument("--Ns", default="4,16")                    # jobs: team sizes of the batch (D0136: 16 only)
    a = ap.parse_args()
    if a.cmd == "run":
        a.out = a.rest[0]
        cmd_run(a)
    else:
        a.camp, a.code, a.wp, a.f1p, a.outdir = a.rest[:5]
        cmd_jobs(a)


if __name__ == "__main__":
    main()
