"""X2 / H-G3-3: B2 with the F0 support kernel vs the best tuned rule and the perfect-comm oracle, in the bound's scope.

Restricted setting (both bound and rollouts): motion 'static', fa_rate = 0 (env.P and policies.P patched exactly as
tests/test_f0_invariants.py::test_I5 does), F0-0.2 rf = (on, on, on) (imagery gate on), 75 % area, r_a = 50 m.
Rollouts: scripts.mve_a2.run_cell (20 rule configs + 20 perfect-comm twins, tuning then paired evaluation).
usage: python -m optsearch.bound.f0_cert OUT.json SITE:BASE:N[,...] n_t n_e fw_iters
"""
import dataclasses, json, os, sys, time

import numpy as np

from optsearch.bound import f0_b2
from optsearch.f0.params import F0Params

RI = 1                                            # r_a = 50 m


def run(out, cells, n_t, n_e, iters):
    import jax
    from optsearch.f0 import env as E
    from optsearch.f0 import policies as PO
    from optsearch.f0.world import build_world
    from optsearch.scripts import mve_a2 as A2
    p0 = E.P
    p = dataclasses.replace(F0Params(), fa_rate=0.0)
    E.P, PO.P = p, p
    A2.chunk_for = lambda N, Rp: 16 if N <= 16 else 4
    rows = json.load(open(out)) if os.path.exists(out) else []
    done = {(r["site"], r["base"], r["N"]) for r in rows}
    for c in cells:
        site, base, N = c.split(":")
        N = int(N)
        if (site, base, N) in done:
            continue
        t0 = time.time()
        b = f0_b2.bound_cell(site, base, N, iters=iters)
        bcb = f0_b2.bound_cell(site, base, N, iters=iters, comm_blind=True)
        tb = time.time() - t0
        w = build_world(site, 75, "static", base=base, rf=(True, True, True))
        tune, best_rule, ev, neps = A2.run_cell(w, N, n_t, 16)
        sel = tune["sel"]
        br = best_rule[RI]
        # evaluation on the in-area stratum only (out-of-area subjects are never found: J = H exactly)
        from optsearch.f0.rollout import run_batch, stack
        import jax.numpy as jnp
        S = E.to_static(w)
        keys = np.asarray(jax.random.split(jax.random.PRNGKey(4242), 8 * n_e))

        def one(k):
            cell = jax.random.categorical(jax.random.split(k, 5)[0], S.prior_logit)
            return (cell < 1600) & (S.g2a_exact[jnp.minimum(cell, 1599)] >= 0)
        ia = np.asarray(jax.vmap(one)(jnp.asarray(keys)))
        ks = keys[ia][:n_e]
        cf = {f"{c[0]}:{c[1]}": c for c in A2.configs(w, N)}
        J = {}
        for name in [sel[br][RI], sel["oracle"][RI]]:
            c = cf[name]
            o = run_batch(S, N, ks, stack([c[3]] * n_e), stack([c[2]] * n_e), 480, chunk=16 if N <= 16 else 4)
            J[name] = A2.J_of(o["tau"][:, RI])
        jr, jo = J[sel[br][RI]], J[sel["oracle"][RI]]
        am = float(w.area_mass)
        H = 480
        b2_in = (b["B2"] - (1 - am) * H) / am
        se = lambda j: float(j.std(ddof=1) / np.sqrt(len(j)))
        full = lambda x: am * x + (1 - am) * H
        Jr = full(jr.mean())
        r = dict(site=site, base=base, N=N, area=75, motion="static", fa_rate=0.0, rf=[True, True, True], r_a=50,
                 n_t=n_t, n_in=n_e, best_rule=br, rule_cfg=sel[br][RI], oracle_cfg=sel["oracle"][RI], area_mass=am,
                 J_rule=Jr, J_rule_se=am * se(jr), J_oracle=full(jo.mean()), J_oracle_se=am * se(jo),
                 J_rule_in=float(jr.mean()), J_rule_in_se=se(jr), J_oracle_in=float(jo.mean()), J_oracle_in_se=se(jo),
                 B2=b["B2"], B2_in=b2_in, B2_fw_gap=b["fw_gap"], B2_commblind=bcb["B2"], kernel=b["kernel"],
                 eps_penalty=b["eps_penalty"], R=b["R"],
                 z_rule_vs_B2=(jr.mean() - b2_in) / se(jr), z_oracle_vs_B2=(jo.mean() - b2_in) / se(jo),
                 cert_gap_pct=100 * (Jr - b["B2"]) / Jr,
                 cert_gap_pct_ci=[100 * (full(jr.mean() + s_ * 1.96 * se(jr)) - b["B2"]) / full(jr.mean() + s_ * 1.96 * se(jr))
                                  for s_ in (-1, 1)],
                 tune_J=tune["J_tune"], secs_bound=tb, secs_total=time.time() - t0)
        rows.append(r)
        print({k: r[k] for k in ("site", "base", "N", "best_rule", "J_rule", "J_oracle", "B2", "J_rule_in",
                                 "J_oracle_in", "B2_in", "z_rule_vs_B2", "z_oracle_vs_B2", "cert_gap_pct", "secs_total")}, flush=True)
        json.dump(rows, open(out, "w"), indent=1)
    E.P, PO.P = p0, p0


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
