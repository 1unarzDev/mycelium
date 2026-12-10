"""W30 (audit item 7): v1.1 coordinate sweep of the comms families' own knobs (connected, rendezvous, returnrule) on one
common dev block, everything else as --preset final (PIPE_FINAL incl. report_sched, thr 0.25), shared knobs fixed at the
selected set (results/tune/frozen_v11sel/<fam>_best.json best_mean_prm, = returnrule's shared set). Each candidate is the
family's current knobs with ONE own knob changed (coordinate sweep, incumbent included); jobs are eval_final jobs (same
world, policy constructor and row), so select_knobs-style paired comparison applies.
  python results/scripts/w30_ownknob.py --seeds 640000:48 --procs 56 --out results/final/w30_ownknob/ckpt.jsonl
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_final as EF                                              # noqa: E402

SWEEP = {   # own knobs per family; ranges widened at the edges (lead 12-07: eps to 0.8, p_r down to 0.5)
    "connected": {"eps": [0.3, 0.65, 0.8], "replace_s": [120.0, 600.0]},
    "rendezvous": {"p_r": [0.5, 0.75], "T": [300.0, 1200.0]},
    "returnrule": {"alpha": [0.75, 3.0], "w_det": [0.0, 0.4]},
}


def candidates(fdir):
    out = []
    for fam, ks in SWEEP.items():
        base = dict(json.load(open(os.path.join(fdir, f"{fam}_best.json")))["best_mean_prm"])
        out.append((fam, "incumbent", base))
        for k, vals in ks.items():
            for v in vals:
                out.append((fam, f"{k}={v:g}", {**base, k: float(v)}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", default=os.path.join(HERE, "..", "tune", "frozen_v11sel"))
    ap.add_argument("--seeds", default="640000:48")
    ap.add_argument("--regime", default="core3")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="comma list of families")
    ap.add_argument("--cands", default="", help="extension candidates only, e.g. connected:eps=0.9,connected:eps=0.95")
    a = ap.parse_args()
    EF.PIPE = dict(EF.PIPE_FINAL)
    cfg = EF.regime_cfg(a.regime, EF.REGIMES)
    cfg = {k: v for k, v in cfg.items() if k not in ("pols", "modes")}
    s0, n = a.seeds.split(":")
    seeds = [int(s0) + k for k in range(int(n))]
    jobs = []
    cands = candidates(a.frozen)
    if a.cands:                                          # extension (lead 12-07: connected eps 0.9 / 0.95)
        base = {f: p for f, l, p in cands if l == "incumbent"}
        cands = []
        for c in a.cands.split(","):
            fam, kvs = c.split(":")                      # several knobs: k1=v1+k2=v2 (combination)
            kv = [x.split("=") for x in kvs.split("+")]
            cands.append((fam, "+".join(f"{k}={float(v):g}" for k, v in kv), {**base[fam], **{k: float(v) for k, v in kv}}))
    for fam, label, prm in cands:
        if a.only and fam not in a.only.split(","):
            continue
        prm = {**prm, "thr": float(EF.PIPE["thr"])}
        for s in seeds:
            jobs.append(dict(kind="blank", cfg=cfg, seed=s, pol=fam, prm=prm, src=f"w30own:{fam}:{label}",
                             pipe=EF.PIPE))
    rank = {sd: k for k, sd in enumerate(seeds)}
    jobs.sort(key=lambda j: (rank[j["seed"]] // 12, j["seed"], j["src"]))   # complete paired seed blocks first
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    print(f"[w30_ownknob] {len(jobs)} jobs", file=sys.stderr, flush=True)
    from _pool import pmap
    pmap(EF.job_fn, jobs, procs=a.procs, ckpt=a.out)


if __name__ == "__main__":
    main()
