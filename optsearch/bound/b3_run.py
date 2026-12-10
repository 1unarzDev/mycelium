"""X2-bound-002 toy sweep: B5 vs the exact optimum on the two-valley toy with observed persistent links.

usage: python -m optsearch.bound.b3_run OUT.json
Rows: pd = 1 (H = 12, 6-cell priors) x r x mode x false-alarm rate; pd = 0.6 (H = 10, 4-cell priors, exact counts);
single-cell rows that expose the probability kernel. 'valid' = bound <= optimum + 1e-7 (HiGHS tolerance 1e-9).
"""
import itertools
import json
import sys
import time

from optsearch.bound import b3_toy as T
from optsearch.bound.b3_lp import toy_bounds

T.PRIORS.update({"deep2": [0, 1, 6, 0, 1, 6], "mid2": [1, 4, 0, 1, 4, 0], "a3only": [0, 0, 1, 0, 0, 0]})
VALID = ("B5", "B5_cfg", "B5_noteam", "B2_min", "search_only")


def grid():
    for prior, r, mode, f in itertools.product(["deep", "mouth", "flat", "onevalley"], [0.6, 0.9], ["fresh", "static"],
                                               [0.0, 0.1]):
        yield dict(prior=prior, pd=1.0, r=r, mode=mode, f=f, H=12, q_fix=1.0)
    for prior, r in itertools.product(["deep", "flat"], [0.6, 0.9]):
        yield dict(prior=prior, pd=1.0, r=r, mode="fresh", f=0.0, H=12, q_fix=0.7)
    for prior, r, mode in itertools.product(["deep2", "mid2"], [0.6, 0.9], ["fresh", "static"]):
        yield dict(prior=prior, pd=0.6, r=r, mode=mode, f=0.0, H=10, q_fix=1.0)
    for r, mode in itertools.product([0.0, 0.6, 0.9, 0.97], ["fresh", "static"]):
        yield dict(prior="a3only", pd=1.0, r=r, mode=mode, f=0.0, H=12, q_fix=1.0)


def main(out):
    rows = []
    for cfg in grid():
        t0 = time.time()
        m = T.Toy(**cfg)
        opt = m.optimum()
        t1 = time.time()
        b = toy_bounds(m)
        row = dict(cfg, optimal=opt, bounds=b, secs_dp=t1 - t0, secs_lp=time.time() - t1,
                   valid={k: bool(v <= opt + 1e-7) for k, v in b.items()},
                   gap_pct={k: 100 * (opt - v) / opt for k, v in b.items()})
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("prior", "pd", "r", "mode", "f", "q_fix", "optimal")}),
              {k: round(v, 4) for k, v in b.items()}, [k for k, v in row["valid"].items() if not v], flush=True)
        json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
