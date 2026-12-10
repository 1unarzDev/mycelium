"""One-world knob selection (W27, lead 12-07; DATA_BRIEF §0.1): per policy family, pick the knob set with the lowest
mean blank obj_act_rb (the paper's primary metric) on ONE common dev block, among candidates evaluated by eval_final
under --preset final (world v1.1, PIPE_FINAL, thr 0.25), and write <fam>_best.json in the results/tune/frozen format.

Inputs: eval_final ckpt files (any number; --ckpt, globs allowed). A row's candidate is (family, knob set):
  * W26's cross-eval pols '<fam>%<kset>' (kset = the family whose frozen shared knobs are used, or 'default');
  * plain '<fam>' rows take the knob set from the row's 'knobs' source string (e.g. frozen:mow_under:best_mean_prm
    from --frozen results/tune/w27_s1) or from --label FILE_SUBSTRING=NAME, matched against the ckpt path.
Only rows of --regime and --kind blank are used; per family only the seeds every candidate has (paired). Reports per
candidate mean ± 95 % CI (t, n - 1 df) of obj_act_rb, pos_act_T, obj_rb, pos_T, lost, false dispatches, and the paired
best − runner-up difference with its 95 % CI.

  python results/scripts/select_knobs.py --ckpt /root/w26b/results/final/w26_xknob_blank/ckpt_0of1.jsonl \
      --ckpt 'results/final/w27_mow_*/ckpt_*.jsonl' --label w27_mow_s1=stage1 --label w27_mow_def=default \
      --label w27_mow_v11=v11tune --regime core3x,mowx --out results/tune/frozen_v11sel"""
import argparse, glob, json, math, os, sys
from collections import defaultdict

import numpy as np

FAMS = ["rule", "connected", "rendezvous", "returnrule", "mow_under", "mow_above"]
METRICS = ("obj_act_rb", "pos_act_T", "obj_rb", "pos_T", "lost", "false_dispatch")
T975 = {n: v for n, v in [(10, 2.228), (20, 2.086), (30, 2.042), (40, 2.021), (47, 2.012), (60, 2.000), (120, 1.980)]}


def t975(df):
    for n in sorted(T975):
        if df <= n:
            return T975[n]
    return 1.96


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), float("nan")
    return float(x.mean()), float(t975(len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--label", action="append", default=[], help="PATH_SUBSTRING=NAME: knob-set name for plain rows")
    ap.add_argument("--regime", default="core3x,mowx", help="comma list of regimes to use (N3R1 blank)")
    ap.add_argument("--kind", default="blank")
    ap.add_argument("--key", default="obj_act_rb")
    ap.add_argument("--out", required=True)
    ap.add_argument("--incumbent", default=None, help="knob-set name that is kept unless the lowest-mean set beats it "
                    "paired and separated (95 %% CI of the difference excludes 0): edge checks (W27)")
    ap.add_argument("--block", default=None, help="expected seed range lo-hi (checked)")
    a = ap.parse_args()
    regs = set(a.regime.split(","))
    labels = [tuple(s.split("=", 1)) for s in a.label]
    rows = defaultdict(dict)            # (fam, kset) -> seed -> (row, prm, path)
    for pat in a.ckpt:
        for path in sorted(glob.glob(pat)):
            lab = next((n for sub, n in labels if sub in path), None)
            for line in open(path):
                rec = json.loads(line)
                r, k = rec["r"], json.loads(rec["k"])
                if r.get("kind") != a.kind or r.get("regime") not in regs:
                    continue
                pol = r["pol"]
                fam, ks = pol.split("%", 1) if "%" in pol else (pol, lab or r.get("knobs", "?"))
                if fam not in FAMS:
                    continue
                rows[(fam, ks)][r["seed"]] = (r, k.get("prm"), path, r.get("knobs"))
    os.makedirs(a.out, exist_ok=True)
    summary = {}
    for fam in FAMS:
        cands = sorted(ks for f, ks in rows if f == fam)
        if not cands:
            print(f"\n=== {fam}: no rows"); continue
        common = sorted(set.intersection(*[set(rows[(fam, ks)]) for ks in cands]))
        print(f"\n=== {fam}: {len(cands)} candidates, {len(common)} paired seeds"
              + (f" ({common[0]}..{common[-1]})" if common else "")
              + "; rows per candidate " + ", ".join(f"{ks} {len(rows[(fam, ks)])}" for ks in cands))
        if a.block and common:
            lo, hi = (int(x) for x in a.block.split("-"))
            assert lo <= common[0] and common[-1] <= hi, f"{fam}: seeds outside {a.block}"
        if len(common) < 2:
            continue
        res = {}
        for ks in cands:
            rr = [rows[(fam, ks)][s][0] for s in common]
            res[ks] = {m: [float(r[m]) if r.get(m) is not None else float("nan") for r in rr] for m in METRICS}
        order = sorted(cands, key=lambda ks: np.mean(res[ks][a.key]))
        best = order[0]
        kept = None
        if a.incumbent in cands and best != a.incumbent:
            d0 = np.array(res[best][a.key]) - np.array(res[a.incumbent][a.key])
            m0, h0 = ci(d0)
            if not m0 + h0 < 0:                  # not separated: incumbent stays
                kept = dict(lowest_mean=best, vs_incumbent=(m0, h0))
                best = a.incumbent
                order = [best] + [ks for ks in order if ks != best]
        for ks in order:
            line = "  ".join(f"{m} {ci(res[ks][m])[0]:.5g}±{ci(res[ks][m])[1]:.2g}" for m in METRICS)
            d = np.array(res[ks][a.key]) - np.array(res[best][a.key])
            dp = np.array(res[ks]["pos_act_T"]) - np.array(res[best]["pos_act_T"])
            print(f"  {'*' if ks == best else ' '} {ks:28s} {line}  | -best: d{a.key} {ci(d)[0]:+.0f}±{ci(d)[1]:.0f} "
                  f"dpos_act {ci(dp)[0]:+.4f}±{ci(dp)[1]:.4f}")
        ru = order[1] if len(order) > 1 else None
        diff = (np.array(res[best][a.key]) - np.array(res[ru][a.key])) if ru else None
        r0, prm, path, src = rows[(fam, best)][common[0]]
        out = dict(pol=fam, final_mean=prm, best_gen=None, best_mean_prm=prm,
                   best_mean_eval={m: ci(res[best][m])[0] for m in METRICS},
                   best_mean_eval_ci95={m: ci(res[best][m])[1] for m in METRICS},
                   selection=dict(knob_set=best, knobs_src=src, candidates=order, key=a.key, regime=sorted(regs),
                                  seeds=[common[0], common[-1]], n=len(common), source=path,
                                  runner_up=ru, best_minus_runner_up=(ci(diff) if ru else None),
                                  means={ks: ci(res[ks][a.key])[0] for ks in order},
                                  incumbent=a.incumbent, incumbent_kept_over=kept,
                                  note="W27 one-world selection: eval_final --preset final (v1.1, PIPE_FINAL, thr 0.25), "
                                       "blank, lowest mean obj_act_rb on the common block"),
                   team="N3R1", obj="obj_act_rb (blank)", tmax=int(r0.get("tmax", 10800)))
        json.dump(out, open(os.path.join(a.out, f"{fam}_best.json"), "w"), indent=1)
        summary[fam] = dict(best=best, runner_up=ru, n=len(common), best_minus_runner_up=out["selection"]["best_minus_runner_up"],
                            incumbent_kept_over=kept)
        if kept:
            print(f"  (lowest mean {kept['lowest_mean']} not separated from incumbent {a.incumbent}: "
                  f"{kept['vs_incumbent'][0]:+.0f} ± {kept['vs_incumbent'][1]:.0f}; incumbent kept)")
        if ru:
            m, h = ci(diff)
            print(f"  -> {fam}: {best} (best - runner-up {ru}: {m:+.0f} ± {h:.0f} s obj_act_rb, 95 % CI"
                  f"{'; NOT separated' if abs(m) < h else ''})")
    json.dump(summary, open(os.path.join(a.out, "selection_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
