"""Expert iteration, round 0: learn to rank the rollout planner's candidates from logged decisions.

Input: results/learn/expert_<round>.npz from gen_expert_data.py (per decision: candidate features X [K x F],
rollout costs J [K], expert choice). Model: linear listwise ranker s = X_std @ w, trained with cross-entropy between
softmax(s) and the soft target softmax(-(J - min J) / tau) (tau = per-decision J spread). Validation is split by
mission seed. Reports top-1 agreement with the expert and the regret (J of the ranker's pick - min J), relative to a
random pick. numpy only. Writes results/learn/ranker_r0.json (feature names, mean, sd, weights, metrics).

The ranker is meant to become the rollout's base policy / candidate generator (learning as part of the planner),
not to replace the rollout."""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))


def softmax(z, mask):
    z = np.where(mask, z, -1e9)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z) * mask
    return e / e.sum(1, keepdims=True)


def fit(X, J, mask, l2=1e-3, lr=0.05, iters=3000):
    n, K, F = X.shape
    spread = np.nanmax(np.where(mask, J, np.nan), 1) - np.nanmin(np.where(mask, J, np.nan), 1)
    tau = np.maximum(spread, 1e-3)[:, None] / 3.0
    Jm = np.where(mask, J, np.inf)
    T = softmax(-(Jm - Jm.min(1, keepdims=True)) / tau, mask)
    w = np.zeros(F)
    for _ in range(iters):
        P = softmax(X @ w, mask)
        g = np.einsum("nk,nkf->f", P - T, X) / n + l2 * w
        w -= lr * g
    return w


def evaluate(X, J, mask, w, rng):
    s = np.where(mask, X @ w, -np.inf)
    pick = s.argmax(1)
    Jm = np.where(mask, J, np.inf)
    best = Jm.argmin(1)
    jmin = Jm.min(1)
    reg = J[np.arange(len(J)), pick] - jmin
    rnd = np.array([rng.choice(np.nonzero(m)[0]) for m in mask])
    reg_r = J[np.arange(len(J)), rnd] - jmin
    return dict(top1=float((pick == best).mean()), regret_mean_s=float(reg.mean()), regret_random_s=float(reg_r.mean()),
                n=int(len(J)))


def main(path):
    from optsearch.plan.rollout import FEATS
    d = np.load(path)
    X, J, seed = d["X"].astype(float), d["J"].astype(float), d["seed"]
    mask = np.isfinite(J)
    mu = np.array([X[..., f][mask].mean() for f in range(X.shape[2])])
    sd = np.array([X[..., f][mask].std() + 1e-9 for f in range(X.shape[2])])
    Xs = np.where(mask[..., None], (X - mu) / sd, 0.0)
    useds = np.unique(seed)
    rng = np.random.default_rng(0)
    va = set(rng.choice(useds, max(1, len(useds) // 4), replace=False).tolist())
    tr_m = np.array([s not in va for s in seed])
    w = fit(Xs[tr_m], J[tr_m], mask[tr_m])
    res = dict(feats=FEATS, mu=mu.tolist(), sd=sd.tolist(), w=w.tolist(),
               train=evaluate(Xs[tr_m], J[tr_m], mask[tr_m], w, rng),
               val=evaluate(Xs[~tr_m], J[~tr_m], mask[~tr_m], w, rng), val_seeds=sorted(int(s) for s in va))
    out = os.path.join(os.path.dirname(path), "ranker_r0.json")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("train", "val")}, indent=1))
    print("weights:", {f: round(x, 3) for f, x in zip(FEATS, w)})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else
         os.path.join(os.path.dirname(__file__), "..", "learn", "expert_r0.npz"))
