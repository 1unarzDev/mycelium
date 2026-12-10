"""Aggregate MVE-C run JSONs -> results.json + learning-curve png (+ printed table).
Usage: python -m optsearch.learn.mve_c_report RUN_DIR OUT_DIR"""
import glob, json, os, sys
import numpy as np


def tci(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return [float(x.mean())] * 2
    from math import sqrt
    try:
        from scipy.stats import t
        q = t.ppf(0.975, n - 1)
    except Exception:
        q = {4: 2.776, 3: 3.182, 2: 4.303}.get(n - 1, 2.0)
    h = q * x.std(ddof=1) / sqrt(n)
    return [float(x.mean() - h), float(x.mean() + h)]


def main(run, out):
    sweep = json.load(open(os.path.join(os.path.dirname(__file__), "../../../../Docs/Research/optsearch/experiments/MVE-B/sweep.json")))
    from .mve_c import CONFIGS
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(run, "c*_*.json")))]
    rows = []
    for r in runs:
        g = [s["gap_pct"] for s in r["seeds"]]
        b = sweep[CONFIGS[r["config"]]["row"]]
        best_base = min(b["comm_agnostic"], b["dedicated_relay"], b["comm_agnostic_return"], b["always_connected"])
        rm = [s["rmst"] for s in r["seeds"]]
        rows.append(dict(config=r["config"], arm=r["arm"], optimum=r["optimum"], rmst_seeds=rm,
                         gap_pct_seeds=g, gap_pct_mean=float(np.mean(g)), gap_pct_ci95=tci(g),
                         gap_pct_best_seed=float(np.min(g)),
                         mc_check=[(s["mc_mean"], s["mc_se"]) for s in r["seeds"]],
                         best_fixed_baseline=b["best_baseline"], best_fixed_baseline_rmst=best_base,
                         gap_vs_best_baseline_pct=float(100 * (np.mean(rm) - best_base) / best_base),
                         pass_5pct=bool(np.mean(g) <= 5.0), wall_s=r["wall_s"], env_steps_total=r["env_steps_total"],
                         env_steps_per_s=r["env_steps_per_s"]))
    json.dump(rows, open(os.path.join(out, "results.json"), "w"), indent=1)
    for row in rows:
        print(f"{row['config']} {row['arm']}: opt {row['optimum']:.3f} gap {row['gap_pct_mean']:.2f}% "
              f"CI [{row['gap_pct_ci95'][0]:.2f},{row['gap_pct_ci95'][1]:.2f}] seeds {np.round(row['gap_pct_seeds'],2)} "
              f"vs best fixed {row['gap_vs_best_baseline_pct']:+.2f}% pass {row['pass_5pct']}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cids = sorted({r["config"] for r in runs})
    fig, axs = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for ax, cid in zip(axs.ravel(), cids):
        for r in runs:
            if r["config"] != cid:
                continue
            c = np.asarray(r["curve"], float)
            x = np.asarray(r["curve_x"]) / 1e6
            col = "tab:blue" if r["arm"] == "CA" else "tab:orange"
            k = max(1, c.shape[1] // 100)
            sm = np.array([np.convolve(np.nan_to_num(ci, nan=np.nanmean(ci)), np.ones(k) / k, "valid") for ci in c])
            xs = x[k - 1:]
            for ci in sm:
                ax.plot(xs, ci, color=col, alpha=0.25, lw=0.8)
            ax.plot(xs, sm.mean(0), color=col, lw=1.8, label=f"{r['arm']} (train, stochastic)")
            ax.axhline(r["optimum"], color="k", ls="--", lw=1)
            ax.axhline(r["optimum"] * 1.05, color="gray", ls=":", lw=1)
        opt = [r for r in runs if r["config"] == cid][0]["optimum"]
        ax.set_title(f"{cid}: exact opt {opt:.2f} (dashed), +5% (dotted)", fontsize=9)
        ax.set_ylim(None, None)
        ax.set_xlabel("env steps per seed (M)")
        ax.set_ylabel("episode length = min(tau*, H)")
    axs.ravel()[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "learning_curves.png"), dpi=120)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
