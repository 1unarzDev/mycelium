"""S5 throughput / memory probe (plan section 6). Builds an F1 World with SYNTHETIC products of the real shapes on top
of a shipped WorldPack (values do not affect cost), then times rule rollouts (rtr arm) per (N, area).

  python -m optsearch.f1.perf OUT_DIR [--cells 16:75,64:75] [--B 64] [--site E2b_olympic]
Writes OUT_DIR/f1_perf.json (+ perf.metrics.json for campaign.run). Prints RC-PROGRESS heartbeats.
"""
import argparse, dataclasses, json, os, time
import numpy as np


def synthetic_world(site, area, motion="hashimoto", seed=0):
    from optsearch.f0 import world as W0
    from optsearch.f1 import world as W1
    from optsearch.f1.params import P1
    w0 = W0.build_world(site, area, motion, base="clearing", rf=(True, True, True))
    R, Rp, H = w0.R, w0.Rp, 480
    B = 16 * R
    Bp = W1._bp(B + 1)
    rng = np.random.default_rng(seed)
    S_ = P1.n_subj_samples
    kw = {f.name: getattr(w0, f.name) for f in dataclasses.fields(W0.World)}
    blk_reg = np.zeros(Bp, np.int32); blk_reg[:B] = np.repeat(np.arange(R), 16)
    valid = np.zeros(Bp, bool); valid[:B] = True
    reg_blk = np.full((Rp, 16), B, np.int32); reg_blk[:R] = np.arange(B).reshape(R, 16)
    i, j = np.divmod(np.arange(16), 4)
    bxy = np.full((Bp, 2), 1e3, np.float32)
    bxy[:B, 0] = (w0.reg_xy[:R, 0][:, None] - 0.375 + 0.25 * j[None]).ravel()
    bxy[:B, 1] = (w0.reg_xy[:R, 1][:, None] + 0.375 - 0.25 * i[None]).ravel()
    pp = np.repeat(w0.P_tab[:, :R], 16, axis=1) / 16.0
    ppub = np.zeros((H + 1, Bp + 1), np.float32); ppub[:, :B] = pp; ppub[:, Bp] = 1 - pp.sum(1)
    mot = {k: rng.normal(0, 0.1, (400, 400)).astype(np.float32) for k in ("gx", "gy", "rx", "ry")}
    mot.update(route=rng.uniform(0, 500, (400, 400)).astype(np.float32), veg=np.ones((400, 400), np.float32),
               barrier=np.zeros((400, 400), bool))
    return W1.World(**kw, lim=False, factors=tuple((f, True) for f in W1.FACTORS), nsub=16, Bp=Bp, blk_reg=blk_reg,
                    blk_valid=valid, blk_xy=bxy, reg_blk=reg_blk, q=rng.uniform(0, 0.6, (Bp, S_, 4)).astype(np.float32),
                    qw=np.full((Bp, S_), 1.0 / S_, np.float32), visb=np.full(Bp, 0.8, np.float32),
                    tsweep=np.array([[3.8, 1.8], [2.6, 1.2]], np.float32), ppub=ppub,
                    bdecay=np.full((H + 1, Bp), 0.999, np.float32),
                    pl_dd=rng.uniform(90, 140, (2, Bp, Bp)).astype(np.float16),
                    pl_db=rng.uniform(90, 140, (2, Bp, 16)).astype(np.float32), mapl=115.0, sig_r=5.3, sig_e=2.0,
                    sky=np.full((2, Bp), 0.9, np.float32), mot=mot, mot_scale=1.5, strat_mix=tuple(P1.strat_mix),
                    e_rel=np.array([1.1, 1.0, 1.2, 0.0], np.float32), climb_rel=0.1, h_bands=(60.0, 120.0))


def probe(out, cells, B, site, H=480):
    import jax
    from optsearch.f1 import env as E, rollout as RO, policies as PO
    res = {}
    for N, area in cells:
        w = synthetic_world(site, area)
        S = E.to_static(w)
        # memory-sized batch: measured compiled temporaries ~3x the copy-count array (M x N x Bp x 4 fp32) per episode
        # (CPU memory_analysis: 384 MB at N = 64 x 75 %); keep the batch under ~4 GB (os-f1-canary-1 OOM at B = 64)
        per_env = 3.0 * (N + 1) * N * w.Bp * 2 * 2          # 2 count classes, fp16
        Bn = int(max(2, min(B, 4e9 // per_env)))
        if Bn != B:
            print(f"N={N}: batch {B} -> {Bn} (est {per_env / 1e6:.0f} MB per episode)", flush=True)
        pp, fl = PO.make_config("rtr", PO.arm_grid("rtr", True)[0], w, N, True)
        keys = np.asarray(jax.random.split(jax.random.PRNGKey(1), Bn))
        fn = RO.make_runner(N, H)
        args = (S, keys, RO.stack([fl] * Bn), RO.stack([pp] * Bn))
        t0 = time.time()
        o = jax.block_until_ready(fn(*args))
        t_first = time.time() - t0
        t0 = time.time()
        o = jax.block_until_ready(fn(*args))
        t_run = time.time() - t0
        mem = None
        try:
            mem = jax.devices()[0].memory_stats().get("peak_bytes_in_use")
        except Exception:
            pass
        r = dict(N=N, area=area, B=Bn, Bp=int(w.Bp), compile_s=round(t_first - t_run, 1), run_s=round(t_run, 3),
                 env_min_per_s=Bn * H / t_run, drone_min_per_s=Bn * H * N / t_run, peak_bytes=mem, est_bytes_per_env=per_env,
                 device=str(jax.devices()[0]), finite=bool(np.isfinite(np.asarray(o["ret"])).all()))
        res[f"{N}:{area}"] = r
        print(json.dumps(r), flush=True)
        print(f'RC-PROGRESS {{"done": {len(res)}, "total": {len(cells)}}}', flush=True)
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "f1_perf.json"), "w"), indent=1)
    json.dump({f"thr_{k.replace(':', '_')}": v["env_min_per_s"] for k, v in res.items()},
              open(os.path.join(out, "perf.metrics.json"), "w"))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cells", default="16:75,64:75")
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--site", default="E2b_olympic")
    a = ap.parse_args()
    probe(a.out, [tuple(int(x) for x in c.split(":")) for c in a.cells.split(",")], a.B, a.site)
