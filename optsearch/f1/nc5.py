"""NC5: F0-limit equivalence (plan 5.4; review item 7). Paired episodes (same keys, same configs) of F0-0.2 and F1 in
F0-limit mode. Pass per cell: TOST on RMST_8h (r_a 50) within +-2 min (90 % CI of the paired mean difference inside
[-2, 2]) AND sup_t |P_F0(found by t) - P_F1(found by t)| <= 0.03. Also reports the share of bitwise-identical episodes.

  python -m optsearch.f1.nc5 OUT_DIR [--Ns 4,16] [--sites E2b_olympic,E5b_columbia] [--B 128]
Cells: site x N x {clearing gate off, canopy gate on (rf 1,1,1)} x arms {rtr, sbd}; motion hashimoto, area 75 %.
"""
import argparse, json, os, time
import numpy as np


def cell(site, N, base, rf, arm, B, H=480, seed=55):
    import jax
    from optsearch.f0 import env as E0, rollout as RO0, policies as PO0
    from optsearch.f0.world import build_world as bw0
    from optsearch.f1 import env as E1, rollout as RO1, policies as PO1
    from optsearch.f1.world import build_world as bw1
    w0 = bw0(site, 75, "hashimoto", base=base, rf=rf)
    w1 = bw1(site, 75, "hashimoto", base=base, rf=rf, f0limit=True)
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(seed), B))
    pp0, fl0 = PO0.make_config(arm, PO0.arm_grid(arm, True)[0], w0, N, True)
    pp1, fl1 = PO1.make_config(arm, PO1.arm_grid(arm, True)[0], w1, N, True)
    ch = max(1, min(B, int(2e8 // (N * N * w0.Rp * 40 + 1))))
    o0 = RO0.run_batch(E0.to_static(w0), N, keys, RO0.stack([fl0] * B), RO0.stack([pp0] * B), H, chunk=ch)
    o1 = RO1.run_batch(E1.to_static(w1), N, keys, RO1.stack([fl1] * B), RO1.stack([pp1] * B), H, chunk=ch)
    j0 = np.where(o0["tau"][:, 1] < 0, H, np.minimum(o0["tau"][:, 1], H)).astype(float)
    j1 = np.where(o1["tau"][:, 1] < 0, H, np.minimum(o1["tau"][:, 1], H)).astype(float)
    d = j1 - j0
    se = d.std(ddof=1) / np.sqrt(B) if B > 1 else 0.0
    lo, hi = d.mean() - 1.645 * se, d.mean() + 1.645 * se
    ts = np.arange(H + 1)
    P0 = (j0[None, :] <= ts[:, None]).mean(1)
    P1 = (j1[None, :] <= ts[:, None]).mean(1)
    sup = float(np.abs(P0 - P1).max())
    same = float(np.mean(np.all(o0["tau"] == o1["tau"], axis=1) & (o0["t_find"] == o1["t_find"])))
    return dict(site=site, N=N, base=base, rf=list(rf), arm=arm, B=B, d_mean=float(d.mean()), ci90=[float(lo), float(hi)],
                tost_pass=bool(lo > -2 and hi < 2), sup_dP=sup, sup_pass=sup <= 0.03, identical_share=same,
                pass_=bool(lo > -2 and hi < 2 and sup <= 0.03))


def main(out, Ns, sites, B):
    os.makedirs(out, exist_ok=True)
    rows = []
    for site in sites:
        for N in Ns:
            for base, rf in (("clearing", (False, False, False)), ("canopy", (True, True, True))):
                for arm in ("rtr", "sbd"):
                    t0 = time.time()
                    r = cell(site, N, base, rf, arm, B)
                    r["secs"] = round(time.time() - t0, 1)
                    rows.append(r)
                    print(json.dumps(r), flush=True)
                    print(f'RC-PROGRESS {{"done": {len(rows)}}}', flush=True)
                    json.dump(rows, open(os.path.join(out, "nc5.json"), "w"), indent=1)
    json.dump(dict(nc5_cells=len(rows), nc5_pass=sum(r["pass_"] for r in rows)),
              open(os.path.join(out, "nc5.metrics.json"), "w"))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--Ns", default="4,16")
    ap.add_argument("--sites", default="E2b_olympic,E5b_columbia")
    ap.add_argument("--B", type=int, default=128)
    a = ap.parse_args()
    main(a.out, [int(x) for x in a.Ns.split(",")], a.sites.split(","), a.B)
