"""Logistic fitting with cluster (sequence) bootstrap, and false-alarm summaries."""
import numpy as np
import pandas as pd


def irls(X, y, w=None, iters=50, ridge=1e-6):
    """Unpenalised (tiny ridge for stability) logistic regression by Newton/IRLS. X includes the intercept column."""
    n, k = X.shape
    w = np.ones(n) if w is None else w
    beta = np.zeros(k)
    for _ in range(iters):
        z = np.clip(X @ beta, -30, 30)
        p = 1 / (1 + np.exp(-z))
        W = w * p * (1 - p)
        H = X.T @ (X * W[:, None]) + ridge * np.eye(k)
        g = X.T @ (w * (y - p)) - ridge * beta
        step = np.linalg.solve(H, g)
        beta += step
        if np.max(np.abs(step)) < 1e-7:
            break
    return beta


def design(df, terms):
    """terms: list of column names or callables(name, fn). Returns X with intercept first and the names."""
    cols, names = [np.ones(len(df))], ["b0"]
    for t in terms:
        if isinstance(t, tuple):
            names.append(t[0])
            cols.append(np.asarray(t[1](df), float))
        else:
            names.append(t)
            cols.append(df[t].to_numpy(float))
    return np.column_stack(cols), names


def fit_logit(df, y, terms, cluster="seq", n_boot=200, seed=0):
    """Point fit + cluster bootstrap percentile CIs. Returns dict name -> (est, lo, hi) and the bootstrap matrix."""
    X, names = design(df, terms)
    yv = np.asarray(y, float)
    est = irls(X, yv)
    rng = np.random.default_rng(seed)
    groups = df[cluster].to_numpy()
    ug = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in ug}
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(ug, len(ug), replace=True)
        ii = np.concatenate([idx_by[g] for g in pick])
        boots.append(irls(X[ii], yv[ii]))
    B = np.array(boots)
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    return {n: (float(e), float(a), float(b)) for n, e, a, b in zip(names, est, lo, hi)}, B, names


def predict(coefs, df, terms):
    X, names = design(df, terms)
    beta = np.array([coefs[n][0] if isinstance(coefs[n], tuple) else coefs[n] for n in names])
    return 1 / (1 + np.exp(-(X @ beta)))


def fp_counts(img_df, thr):
    s = img_df["fp_scores"].fillna("").astype(str)
    return s.apply(lambda v: sum(float(x) >= thr for x in v.split(";") if x and x != "nan")).to_numpy()


def fa_summary(img_df, thr, cluster="seq", n_boot=500, seed=0):
    """FP per frame and per 1000 m^2 (where footprint known), with cluster-bootstrap CIs."""
    d = img_df.copy()
    d["nfp"] = fp_counts(d, thr)
    rng = np.random.default_rng(seed)
    g = d.groupby(cluster).agg(nfp=("nfp", "sum"), n=("nfp", "size"), area=("footprint_m2", "sum"))
    per_frame = g.nfp.sum() / g.n.sum()
    has_area = np.isfinite(g.area).all() and g.area.sum() > 0
    per_km = g.nfp.sum() / g.area.sum() * 1000 if has_area else np.nan
    bs_f, bs_a = [], []
    for _ in range(n_boot):
        s = g.iloc[rng.integers(0, len(g), len(g))]
        bs_f.append(s.nfp.sum() / s.n.sum())
        if has_area:
            bs_a.append(s.nfp.sum() / s.area.sum() * 1000)
    out = dict(fp_per_frame=float(per_frame), fp_per_frame_ci=[float(x) for x in np.percentile(bs_f, [2.5, 97.5])],
               frames=int(g.n.sum()), groups=int(len(g)))
    if has_area:
        out.update(fp_per_1000m2=float(per_km), fp_per_1000m2_ci=[float(x) for x in np.percentile(bs_a, [2.5, 97.5])])
    return out


def recall_ci(scores, groups, thr, n_boot=500, seed=0):
    d = pd.DataFrame(dict(y=(np.asarray(scores) >= thr).astype(float), g=np.asarray(groups)))
    agg = d.groupby("g").y.agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        s = agg.iloc[rng.integers(0, len(agg), len(agg))]
        bs.append(s["sum"].sum() / s["size"].sum())
    return float(agg["sum"].sum() / agg["size"].sum()), [float(x) for x in np.percentile(bs, [2.5, 97.5])]
