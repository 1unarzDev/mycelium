"""Large-sample validity check of the F0 B2 bound on the in-area stratum: J_in(policy) must be >= B2_in for every
policy in the restricted setting (static subject, fa_rate 0, rf on, r_a 50 m). The perfect-comm oracle twin of a rule
config shares F0's search physics, and B2 here equals the comm-blind bound, so it must lie above B2_in too.
usage: python -m optsearch.bound.f0_validity OUT.json SITE BASE N ARM GI n_in B2_in"""
import dataclasses, json, sys, time
import numpy as np


def main(out, site, base, N, arm, gi, n_in, b2_in):
    import jax, jax.numpy as jnp
    from optsearch.f0 import env as E
    from optsearch.f0 import policies as PO
    from optsearch.f0.params import F0Params
    from optsearch.f0.rollout import run_batch, stack
    from optsearch.f0.world import build_world
    p = dataclasses.replace(F0Params(), fa_rate=0.0)
    E.P, PO.P = p, p
    w = build_world(site, 75, "static", base=base, rf=(True, True, True))
    S = E.to_static(w)
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(777), 8 * n_in))

    def one(k):
        cell = jax.random.categorical(jax.random.split(k, 5)[0], S.prior_logit)
        return (cell < 1600) & (S.g2a_exact[jnp.minimum(cell, 1599)] >= 0)
    ia = np.asarray(jax.vmap(one)(jnp.asarray(keys)))
    ks = keys[ia][:n_in]
    pp, fl = PO.make_config(arm, PO.arm_grid(arm, False)[gi], w, N, False)
    res = {}
    for name, flg in (("rule", fl), ("oracle_twin", E.Flags(perfect=np.asarray(True), sbd=np.asarray(False)))):
        t0 = time.time()
        o = run_batch(S, N, ks, stack([flg] * n_in), stack([pp] * n_in), 480, chunk=16)
        J = np.where(o["tau"][:, 1] < 0, 480, np.minimum(o["tau"][:, 1], 480)).astype(float)
        assert o["in_area0"].all()
        res[name] = dict(J_in=float(J.mean()), se=float(J.std(ddof=1) / np.sqrt(n_in)), pfound=float((o["tau"][:, 1] >= 0).mean()),
                         t_find_mean=float(o["t_find"][o["t_find"] >= 0].mean()), secs=time.time() - t0)
        res[name]["z_vs_B2"] = (res[name]["J_in"] - b2_in) / res[name]["se"]
        print(name, res[name], flush=True)
    json.dump(dict(site=site, base=base, N=N, arm=arm, gi=gi, n_in=n_in, B2_in=b2_in, **res), open(out, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], a[3], int(a[4]), a[5], int(a[6]), int(a[7]), float(a[8]))
