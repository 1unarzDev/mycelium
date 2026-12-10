"""Dev headline R0 = best of the 24-config grid (12 patterns x m in {2, 3}) per condition (D0142).

  python -m optsearch.campaign.r0_dev_merge DEV_DIR M2_DIR OUT_DIR

DEV_DIR: fetched os-r0-sweep-002 (R0 tuned over 12 configs at m = 3, plus rules and ladder). M2_DIR: fetched
os-r0-m2-001 (R0 tuned over the same 12 patterns at m = 2, same tuning and evaluation keys 4101/4102). Selection uses
the TUNING block only: per condition, the R0 config with the lowest tuning J8h across both runs; its evaluation-block
arm replaces the dev record's 'sweep:*' arm (named 'sweep:<12*(m==3)+gi>' in the 24-grid order m=2 then m=3). Writes
one merged r0_*.json per condition to OUT_DIR (r0_score.py reads it unchanged) and OUT_DIR/merge_log.json.
R0o (ladder rung) keeps the dev pattern selection. Every dev condition must have its m = 2 twin (else it raises).
"""
import glob, json, os, sys


def recs(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "**", "r0_*.json"), recursive=True)):
        if os.path.basename(f).startswith("r0_mved_"):
            continue
        r = json.load(open(f))
        k = f"{r['site']}_{r['area']}_{r['motion']}_N{r['N']}"
        if k in out:
            print(f"duplicate {k}: keeping latest", file=sys.stderr)
            if os.path.getmtime(f) < os.path.getmtime(out[k][0]):
                continue
        out[k] = (f, r)
    return out


def main(dev_dir, m2_dir, out_dir):
    dev, m2 = recs(dev_dir), recs(m2_dir)
    miss = sorted(set(dev) - set(m2))
    if miss:
        raise SystemExit(f"{len(miss)} dev conditions without an m=2 re-tune: {miss[:5]}")
    os.makedirs(out_dir, exist_ok=True)
    log = {}
    for k, (f, d) in sorted(dev.items()):
        _, e = m2[k]
        assert e["seeds"] == d["seeds"] and e["n_tune"] == d["n_tune"] and e["n_eval"] == d["n_eval"], k
        j3, j2 = min(d["sweep_J_tune"]), min(e["sweep_J_tune"])
        old = next(a for a in d["arms"] if a.startswith("sweep:"))
        if j2 < j3:
            new = next(a for a in e["arms"] if a.startswith("sweep:"))
            gi = int(new.split(":")[1])
            arm, src = e["arms"][new], "m2"
        else:
            gi = int(old.split(":")[1]) + 12
            arm, src = d["arms"][old], "m3"
        arms = {f"sweep:{gi}": arm, **{a: v for a, v in d["arms"].items() if not a.startswith("sweep:")}}
        # sweep_sel follows the swapped-in arm (OP-305): the dev record's sweep_sel is the m=3 run's pattern, stale
        # whenever m=2 wins with a different pattern. Pattern index in the 12-point grid = gi % 12 for both sources.
        d = dict(d, arms=arms, sweep_sel=gi % 12, r0_grid="24 (12 patterns x m 2/3)", r0_source=src,
                 sweep_J_tune_24=e["sweep_J_tune"] + d["sweep_J_tune"])
        json.dump(d, open(os.path.join(out_dir, os.path.basename(f)), "w"))
        log[k] = {"src": src, "J_tune_m3": j3, "J_tune_m2": j2, "J8h_eval_sel": arm["J8h"]}
    json.dump(log, open(os.path.join(out_dir, "merge_log.json"), "w"), indent=1)
    n2 = sum(v["src"] == "m2" for v in log.values())
    print(f"{len(log)} conditions merged; m=2 selected in {n2}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
