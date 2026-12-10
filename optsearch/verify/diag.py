"""Quick diagnostic: phase decomposition of post-detection minutes for F0 baseline arms (no tuning)."""
import sys, time
import numpy as np
import jax
from optsearch.f0 import env as E
from optsearch.f0.policies import make_config, baseline_policy, init_pstate
from optsearch.f0.world import build_world
from optsearch.verify.runner import run_batch, stack, PHASES

H = 480


def main(site, N, n, arms=("oracle", "sbd", "rtr"), m=3, alt=0, seed=99):
    w = build_world(site, 75, "hashimoto")
    S = E.to_static(w)
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(seed), n))
    for arm in arms:
        pp, fl = make_config(arm, dict(m=m, alt_s=alt), w, N, True)
        t0 = time.time()
        o = run_batch(S, N, keys, stack([fl] * n), stack([pp] * n), H, baseline_policy, init_pstate, chunk=n)
        tau = o["tau"][:, 1]
        tc = o["t_conf"]
        det = tc >= 0
        L = np.where(tau < 0, H, np.minimum(tau, H)) - tc
        ph = o["phase"][det].mean(0)
        print(f"{site} N{N} {arm}: {time.time()-t0:.0f}s J={np.where(tau<0,H,tau).mean():.1f} det={det.mean():.2f} "
              f"found={np.mean(tau>=0):.2f} lat|det={L[det].mean():.1f} med={np.median(L[det]):.0f} "
              f"phases: " + " ".join(f"{p}={v:.1f}" for p, v in zip(PHASES, ph)) +
              f" | lost_neg={o['lost_neg'][det].mean():.2f} lost_rel={o['lost_rel'][det].mean():.2f} "
              f"conf_looks={o['conf_looks'].mean():.1f} hum_rej={o['hum_rej'][det].mean():.2f} nfd={o['nfd'][:,1].mean():.2f}"
              f" censored|det={np.mean(tau[det]<0):.2f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else ("oracle", "sbd", "rtr"))
