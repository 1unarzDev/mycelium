"""G-SCHED carry check (report only; never changes the frozen verdict). Coordinator, after D0181 / counsel OP-113.

  python -m optsearch.learn.gsched_carry_check FETCH_DIR OUT_DIR CAMPAIGNS CODE_REF [RADIO]

Review v2 item 1 makes the clairvoyant arm's final stage a superset of the greedy arm's: ci3s carries the top 4 of its
own rerun of the greedy sub-grid, which contains ci3g's chosen point only if that rerun reproduces ci3g's stage-1 J
(same box at N16; separate jobs, possibly different GPU models, at N64). Per (site, N) this compares ci3s's
carried_cfg / carried_J with ci3g's cfg / J_tune, and clairs's with clairg's. A mismatch is reported next to the
verdict; nothing is re-run and nothing is excluded. Same input filters as learn/gsched_score.py (load).
"""
import json, os, sys

from .gsched_score import load, SITES

PAIRS = (("ci3s", "ci3g"), ("clairs", "clairg"))


def carried(r):
    h = [x for x in r.get("sh", []) if x.get("stage") == "sched"]
    return (h[0].get("carried_cfg"), h[0].get("carried_J")) if h else (None, None)


def main(fetch, out, camps, code, radio="f1"):
    os.makedirs(out, exist_ok=True)
    logs = []
    log = lambda s: (logs.append(s), print(s, flush=True))
    cells, bad = load(fetch, camps, code, log, radio)
    rows, n_mis = [], 0
    for N in (16, 64):
        for s in SITES:
            for a, g in PAIRS:
                if (s, N, a) not in cells or (s, N, g) not in cells:
                    rows.append(dict(site=s, N=N, arm=a, ref=g, status="missing"))
                    continue
                ra, rg = cells[(s, N, a)][0], cells[(s, N, g)][0]
                cc, cJ = carried(ra)
                cfg_ok = cc == rg["cfg"]
                J_ok = cJ is not None and abs(cJ - rg["J_tune"]) < 1e-9
                st = "match" if cfg_ok and J_ok else ("cfg_mismatch" if not cfg_ok else "J_mismatch")
                n_mis += st != "match"
                rows.append(dict(site=s, N=N, arm=a, ref=g, status=st, carried_J=cJ, ref_J_tune=rg["J_tune"],
                                 J_tune_arm=ra["J_tune"], arm_le_ref_tune=bool(ra["J_tune"] <= rg["J_tune"] + 1e-9)))
                log(f"N{N} {s} {a}<-{g}: {st}  carried_J {cJ}  ref J_tune {rg['J_tune']:.3f}  arm J_tune "
                    f"{ra['J_tune']:.3f}")
    res = dict(report_only=True, campaigns=camps, code_ref=code, radio=radio, n_mismatch=n_mis, rows=rows, log=logs)
    json.dump(res, open(os.path.join(out, "gsched_carry_check.json"), "w"), indent=1, default=float)
    log(f"carry check: {n_mis} mismatch(es) (report only; verdict unchanged)")


if __name__ == "__main__":
    main(*sys.argv[1:6])
