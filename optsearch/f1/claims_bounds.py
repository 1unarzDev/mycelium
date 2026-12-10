"""SIM-F1-claims bounds driver (prereg rev 3 section 2 (ii); frozen with the analysis). Local CPU.

  python -m optsearch.f1.claims_bounds RAW_DIR OUT_JSON [--kernel] [--heldout-token]

For every (ii)-scope row (cell id contains '|nofa') it rebuilds the cell's world from the row's own recorded settings
(base, N, rf, world kwargs: offset_obs_db, detect, factors, ...) and writes bounds.json keyed by the cell id without
the key block:
  B2, B2_in      the COMM-BLIND bound (delivery kernel D = 0) on the full / in-area-renormalised prior. GATING.
                 Valid for any policy in any link world (review rev3 MF1: the support kernel's eps argument does not
                 survive the per-block endpoint field against adaptive policies).
  B2_kernel      the support-kernel bound (eps = 1e-13, x256 penalty), nominal link worlds only, with --kernel.
                 SENSITIVITY ONLY.
  U_curve        search-only curve bound for I16 (independent of the kernel).
hum_delay cells share the bound of their undelayed twin (the delay only adds latency).
"""
import glob, json, os, sys


def cells(raw):
    out = {}
    for f in sorted(glob.glob(os.path.join(raw, "**", "rows_*.jsonl"), recursive=True)):
        for l in open(f):
            r = json.loads(l)
            if "|nofa" in r["cell_id"] and r.get("key_block") != "canary":
                out.setdefault(r["cell_id"].split("#")[0], r)
    return out


def world_kwargs(rec):
    wk = dict(rec.get("world") or {})
    wk.pop("hum_delay", None)
    if "factors" in wk and isinstance(wk["factors"], dict):
        wk["factors"] = {k: bool(v) for k, v in wk["factors"].items()}
    return wk


def main(raw, out, kernel=False):
    from optsearch.f1 import bound as BD
    res = json.load(open(out)) if os.path.exists(out) else {}
    if True:                                       # B2 has no false alarms by construction (f1/bound.py scope)
        for key, rec in sorted(cells(raw).items()):
            if key in res:
                continue
            twin = key.split("|hum")[0]
            if twin != key and twin in res:
                res[key] = dict(res[twin], shared_with=twin)
                continue
            kw = dict(site=rec["site"], base=rec["base"], N=rec["N"], rf=tuple(rec["rf"]), **world_kwargs(rec))
            b = BD.bound_cell(comm_blind=True, **kw)
            bi = BD.bound_cell(comm_blind=True, in_area=True, **kw)
            r = dict(B2=b["B2"], B2_in=bi["B2"], fw_gap=b["fw_gap"], fw_gap_in=bi["fw_gap"], U_curve=b["U_curve"],
                     bound="comm-blind", world=world_kwargs(rec))
            if kernel and BD.links_nominal(**world_kwargs(rec)):
                k = BD.bound_cell(**kw)
                r.update(B2_kernel=k["B2"], kernel_eps_penalty=k["eps_penalty"], kernel_info=str(k["kernel"])[:300])
            res[key] = r
            json.dump(res, open(out, "w"), indent=1, default=float)
            print(f'RC-PROGRESS {{"bound": "{key}"}}', flush=True)
    json.dump(res, open(out, "w"), indent=1, default=float)
    return res


if __name__ == "__main__":
    if "--heldout-token" in sys.argv:
        os.environ.setdefault("OPTSEARCH_EVAL_TOKEN", "D0096")
    main(sys.argv[1], sys.argv[2], kernel="--kernel" in sys.argv)
