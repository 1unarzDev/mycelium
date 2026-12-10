"""Train the distilled scorer (plan/distill.py) on expert data, holding out whole forests (W22 12-07).

For each dev forest f: train on the other forests' decisions (early stopping on a by-mission 15 % split of them) and
score f's decisions: top-1 agreement with the expert, and mean J regret (s, under the teacher's planning model) of the
learned argmax vs the expert's choice, next to the rule's (candidate 0) regret. The per-forest model
<out>/lofo_<forest>.npz is what the evaluation uses on missions in forest f (the scorer never saw that forest), and
<out>/all.npz is trained on every forest (deployment / held-out sets).

  python results/scripts/train_distill.py --data /data/optsearch/learn/r0/expert_r0.npz --out /data/optsearch/learn/r0/models
      [--lam 1.0] [--tau 0.0] [--epochs 150] [--hid 64,32]"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from optsearch.plan import distill as DL                            # noqa: E402


def load_roles(paths):
    """role decisions (gen_expert_data RX/RJ/Rchoice): alternatives keep (0) + single flips, J = mean over the role
    rollout's paired perturbations (NaN = not evaluated)."""
    zs = [z for z in (np.load(p, allow_pickle=False) for p in paths) if "RX" in z.files]
    K = max(z["RX"].shape[1] for z in zs)
    pad = lambda a, v: np.pad(a, [(0, 0), (0, K - a.shape[1])] + [(0, 0)] * (a.ndim - 2), constant_values=v)
    out = dict(X=np.concatenate([pad(z["RX"], 0) for z in zs]), J=np.concatenate([pad(z["RJ"], np.nan) for z in zs]),
               choice=np.concatenate([z["Rchoice"] for z in zs]).astype(int),
               seed=np.concatenate([z["Rseed"] for z in zs]), site=np.concatenate([z["Rsite"] for z in zs]))
    out["mask"] = np.isfinite(out["J"])
    keep = (out["mask"].sum(1) >= 2) & out["mask"][np.arange(len(out["choice"])), out["choice"]]
    out = {k: v[keep] for k, v in out.items()}
    out["J"] = np.where(out["mask"], out["J"], 0.0)
    print(f"role decisions {len(out['choice'])}, flips chosen {(out['choice'] > 0).sum()}")
    return out


def load(paths, target="raw"):
    """target 'raw': the teacher's J and choice; 'jit': J averaged with the jittered rollouts (Jj, gen --jit) and the
    choice = argmin of that denoised J (decisions without Jj keep the raw values)."""
    zs = [np.load(p, allow_pickle=False) for p in paths]
    K = max(z["X"].shape[1] for z in zs)
    out = {}
    for k in ("X", "J", "mask", "choice", "seed", "site"):
        parts = []
        for z in zs:
            a = z[k]
            if k in ("X", "J", "mask") and a.shape[1] < K:
                pad = [(0, 0), (0, K - a.shape[1])] + [(0, 0)] * (a.ndim - 2)
                a = np.pad(a, pad, constant_values=(np.nan if k == "J" else 0))
            parts.append(a)
        out[k] = np.concatenate(parts)
    if target == "jit":
        jj = []
        for z in zs:
            a = z["Jj"] if "Jj" in z.files else np.full(z["J"].shape + (1,), np.nan)
            jj.append(np.pad(a, [(0, 0), (0, K - a.shape[1]), (0, 0)], constant_values=np.nan))
        JK = max(a.shape[2] for a in jj)
        jj = np.concatenate([np.pad(a, [(0, 0), (0, 0), (0, JK - a.shape[2])], constant_values=np.nan) for a in jj])
        has = np.isfinite(jj).any(2) & out["mask"]
        Jd = np.where(has, np.nanmean(np.concatenate([out["J"][..., None], jj], 2), axis=2), out["J"])
        out["J_raw"], out["choice_raw"] = out["J"], out["choice"].copy()
        out["J"] = Jd
        dec = has.any(1)
        out["choice"] = np.where(dec, np.where(out["mask"], Jd, np.inf).argmin(1), out["choice"])
        print(f"denoised target on {dec.mean():.2f} of decisions; denoised argmin = teacher's choice "
              f"{(out['choice'][dec] == out['choice_raw'][dec]).mean():.3f}")
    keep = out["mask"].sum(1) >= 2
    out = {k: v[keep] for k, v in out.items()}
    out["J"] = np.where(out["mask"], out["J"], 0.0)
    out["choice"] = out["choice"].astype(int)
    return out


def split_val(seeds, rng, frac=0.15):
    u = np.unique(seeds)
    if len(u) < 2:                           # one mission (smoke): no split
        return np.zeros(len(seeds), bool)
    v = rng.choice(u, max(1, int(round(frac * len(u)))), replace=False)
    return np.isin(seeds, v)


def train(d, idx, a, seed=0, log=None):
    rng = np.random.default_rng(seed)
    iv = split_val(d["seed"][idx], rng)
    tr, va = idx[~iv], (idx[iv] if iv.any() else idx[~iv])
    return DL.learn_scorer(d["X"][tr], d["J"][tr], d["mask"][tr], d["choice"][tr], lam=a.lam, tau=a.tau,
                           epochs=a.epochs, lr=a.lr, hid=tuple(int(x) for x in a.hid.split(",")), seed=seed,
                           Xv=d["X"][va], Jv=d["J"][va], mv=d["mask"][va], cv=d["choice"][va], log=log,
                           weight=a.weight)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--hid", default="64,32")
    ap.add_argument("--target", default="raw", choices=["raw", "jit"])
    ap.add_argument("--suffix", default="", help="model file suffix, e.g. _connected (role scorer over that base)")
    ap.add_argument("--roles", action="store_true", help="train the relay <-> searcher scorer on the role decisions")
    ap.add_argument("--weight", action="store_true", help="weight decisions by their J spread (distill.decision_weight)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = load_roles(a.data) if a.roles else load(a.data, a.target)
    pre, feats = ("role_", DL.RFEATS) if a.roles else ("", DL.FEATS)
    sites = sorted(set(d["site"].tolist()))
    B = np.arange(len(d["choice"]))
    print(f"{len(B)} decisions, {len(np.unique(d['seed']))} missions, forests {sites}; P(expert = rule) "
          f"{(d['choice'] == 0).mean():.3f}; rule J regret {np.mean(d['J'][B, 0] - d['J'][B, d['choice']]):.1f} s")
    rep = dict(args=vars(a), forests={})
    t0 = time.time()
    for f in sites:
        te = np.nonzero(d["site"] == f)[0]
        tr = np.nonzero(d["site"] != f)[0]
        if len(tr) == 0:                     # a single forest (smoke): train and score on itself
            tr = te
        lg = []
        sc = train(d, tr, a, log=lg)
        ev = DL.evaluate(sc, d["X"][te], d["J"][te], d["mask"][te], d["choice"][te])
        ev["gap_closed"] = 1.0 - ev["regret"] / ev["rule_regret"] if ev["rule_regret"] > 0 else float("nan")
        rep["forests"][f] = dict(**ev, best_ep=min(lg, key=lambda r: r["regret"])["ep"] if lg else None)
        sc.save(os.path.join(a.out, f"{pre}lofo_{f}{a.suffix}.npz"), meta=dict(held_out=f, **vars(a)), feats=feats)
        print(f"  held-out {f:16s} n {ev['n']:5d}  agree {ev['agree']:.3f} (rule {ev['rule_agree']:.3f})  regret "
              f"{ev['regret']:7.1f} s (rule {ev['rule_regret']:7.1f})  gap closed {ev['gap_closed']:+.2f}", flush=True)
    sc = train(d, B, a)
    sc.save(os.path.join(a.out, f"{pre}all{a.suffix}.npz"), meta=dict(held_out=None, **vars(a)), feats=feats)
    ev = rep["forests"]
    w = np.array([e["n"] for e in ev.values()], float)
    agg = {k: float(np.average([e[k] for e in ev.values()], weights=w)) for k in ("agree", "regret", "rule_agree", "rule_regret")}
    agg["gap_closed"] = 1.0 - agg["regret"] / agg["rule_regret"] if agg["rule_regret"] > 0 else float("nan")
    rep["pooled"] = agg
    rep["wall_s"] = time.time() - t0
    json.dump(rep, open(os.path.join(a.out, f"{pre}train_report{a.suffix}.json"), "w"), indent=1)
    print(f"pooled held-out: agree {agg['agree']:.3f} (rule {agg['rule_agree']:.3f}), J regret {agg['regret']:.1f} s "
          f"(rule {agg['rule_regret']:.1f}), gap closed {agg['gap_closed']:+.2f}; {rep['wall_s']:.0f} s")


if __name__ == "__main__":
    main()
