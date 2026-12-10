"""Burst-chain sweep summary (W20 12-07): reads results/final/<tag>/ckpt_*.jsonl of the eval_final run with the
burst_regimes.py regimes and writes results/validation/burst_sweep.json.

Per radio x case x policy, paired by seed against the module chain (case D3: 3.33 s, P(bad) 0.0164):
  d pos_T   blank missions (3 h, subject undetectable): POS of the flown passes
  d cost    real missions (s; T + c_loss lost + c_fd false dispatches)
  delivery  blank: mean / p90 detection -> base delivery over every chip (engine dlv_lat_*); real: first true chip
            detection -> delivery (lat_deliver_s), conditional on a delivered true chip
and per case the ranking ro_roles - rule (paired by seed): d pos_T and d cost with SE, flagged when the sign differs from
the D3 sign and either side is beyond 2 SE.

  python results/scripts/burst_analyse.py --tag burst [--dir results/final]"""
import argparse, glob, json, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = ["D2", "D3", "D10", "D30", "P005", "P05"]
DESC = {"D2": "2 s, P(bad) 0.016", "D3": "3.33 s, P(bad) 0.016 (module)", "D10": "10 s, P(bad) 0.016",
        "D30": "30 s, P(bad) 0.016", "P005": "3.33 s, P(bad) 0.005", "P05": "3.33 s, P(bad) 0.05"}


def ms(x):
    x = np.asarray([v for v in x if v is not None], float)
    if len(x) == 0:
        return None, None, 0
    return float(x.mean()), (float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None), len(x)


def paired(A, B, key):
    """mean, SE of B[key] - A[key] over seeds in both."""
    d = [B[s][key] - A[s][key] for s in A if s in B and A[s].get(key) is not None and B[s].get(key) is not None]
    return ms(d)


def r3(t):
    """mean, SE, n and the 95 % CI half-width (Student t, n - 1 df: n is small, 8 seeds per case)."""
    from scipy.stats import t as tdist
    m, s, n = t
    h = None if (s is None or n < 2) else float(tdist.ppf(0.975, n - 1) * s)
    return dict(mean=None if m is None else round(m, 5), se=None if s is None else round(s, 5), n=n,
                ci95=None if h is None else round(h, 5))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="burst")
    ap.add_argument("--dir", default=os.path.join(HERE, "..", "final"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "validation", "burst_sweep.json"))
    a = ap.parse_args()
    rows = []
    for f in glob.glob(os.path.join(a.dir, a.tag, "ckpt_*.jsonl")):
        for line in open(f):
            r = json.loads(line)["r"]
            if "error" not in r and r.get("regime", "").startswith("burst_"):
                rows.append(r)
    idx = {}
    for r in rows:
        _, radio, case = r["regime"].split("_")
        idx.setdefault((radio, case, r["pol"], r["kind"]), {})[r["seed"]] = r
    out = dict(cases=DESC, n_rows=len(rows), table={}, ranking={})
    for radio in ("halow", "lora"):
        for case in CASES:
            for pol in ("rule", "ro_roles"):
                B = idx.get((radio, case, pol, "blank"), {}); R = idx.get((radio, case, pol, "real"), {})
                B0 = idx.get((radio, "D3", pol, "blank"), {}); R0 = idx.get((radio, "D3", pol, "real"), {})
                if not B and not R:
                    continue
                out["table"][f"{radio}/{case}/{pol}"] = dict(
                    pos_T=r3(ms([r["pos_T"] for r in B.values()])),
                    cost_min=r3(ms([r["cost"] / 60 for r in R.values()])),
                    found=r3(ms([r["found"] for r in R.values()])),
                    d_pos_T=r3(paired(B0, B, "pos_T")),
                    d_cost_min=r3(tuple(None if v is None else (v / 60 if i < 2 else v)
                                        for i, v in enumerate(paired(R0, R, "cost")))),
                    dlv_mean_s=r3(ms([r.get("dlv_lat_mean_s") for r in B.values()])),
                    dlv_p90_s=r3(ms([r.get("dlv_lat_p90_s") for r in B.values()])),
                    d_dlv_mean_s=r3(paired(B0, B, "dlv_lat_mean_s")),
                    delivered=r3(ms([r.get("delivered") for r in B.values()])),
                    lat_true_s=r3(ms([r.get("lat_deliver_s") for r in R.values()])),
                    fd=r3(ms([r["false_dispatch"] for r in R.values()])),
                    lost=r3(ms([r["lost"] for r in R.values()])))
            rk = {}
            for kind, key, sc in (("blank", "pos_T", 1.0), ("real", "cost", 1 / 60)):
                A = idx.get((radio, case, "rule", kind), {}); Bq = idx.get((radio, case, "ro_roles", kind), {})
                m, s, n = paired(A, Bq, key)
                rk[key] = r3((None if m is None else m * sc, None if s is None else s * sc, n))
            out["ranking"][f"{radio}/{case}"] = rk
        base = out["ranking"].get(f"{radio}/D3")
        for case in CASES:
            rk = out["ranking"].get(f"{radio}/{case}")
            if not rk or not base:
                continue
            for key in ("pos_T", "cost"):
                m0, s0 = base[key]["mean"], base[key]["se"]; m1, s1 = rk[key]["mean"], rk[key]["se"]
                if None in (m0, m1, s0, s1):
                    continue
                rk[key]["flip"] = bool(np.sign(m0) != np.sign(m1) and (abs(m0) > 2 * s0 or abs(m1) > 2 * s1))
                rk[key]["sig"] = bool(abs(m1) > 2 * s1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{len(rows)} rows")
    f = lambda t, k=3: "-" if t["mean"] is None else (f"{t['mean']:.{k}f}" + (f"±{t['ci95']:.{k}f}" if t.get("ci95") else ""))
    for radio in ("halow", "lora"):
        print(f"== {radio}")
        print(f"{'case':6} {'pol':9} {'pos_T':>14} {'dPOS vs D3':>16} {'cost min':>14} {'dcost vs D3':>14} {'dlv mean s':>12} "
              f"{'d dlv':>12} {'p90':>7} {'true lat s':>12} {'FD':>5}")
        for case in CASES:
            for pol in ("rule", "ro_roles"):
                t = out["table"].get(f"{radio}/{case}/{pol}")
                if not t:
                    continue
                print(f"{case:6} {pol:9} {f(t['pos_T'], 4):>14} {f(t['d_pos_T'], 4):>16} {f(t['cost_min'], 1):>14} "
                      f"{f(t['d_cost_min'], 1):>14} {f(t['dlv_mean_s'], 1):>12} {f(t['d_dlv_mean_s'], 1):>12} "
                      f"{f(t['dlv_p90_s'], 0):>7} {f(t['lat_true_s'], 0):>12} {f(t['fd'], 1):>5}")
        print("   ro_roles - rule:")
        for case in CASES:
            rk = out["ranking"].get(f"{radio}/{case}")
            if rk:
                print(f"   {case:6} dPOS {f(rk['pos_T'], 4):>16} {'FLIP' if rk['pos_T'].get('flip') else '':5}"
                      f" dcost min {f(rk['cost'], 1):>14} {'FLIP' if rk['cost'].get('flip') else ''}")
