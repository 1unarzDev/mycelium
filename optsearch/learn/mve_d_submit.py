"""Size and submit the MVE-D batch through optsearch/campaign (after the canary is valid).

  python -m optsearch.learn.mve_d_submit plan  CANARY_METRICS.json [--price 0.25]   # per-job est, cost, fit table
  python -m optsearch.learn.mve_d_submit batch CANARY_METRICS.json --only base,learn:E1a_75h_N16,... [--dry-run]
Jobs: base (one per cell) and learn (one per cell x arm x seed). est_s from the canary's measured rates (+20 %).
The worker refuses est > 240 min; such jobs are listed as NOT SUBMITTABLE (no chaining across jobs exists).
"""
import argparse, json, os
import numpy as np
from . import mve_d as D

RAW = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch")
CAMP = os.environ.get("MVED_CAMPAIGN", "os-mve-d-10")
WP_HASH = "6928e114953d6aac94db5cdd29b61acd69efec5933ec488aaf688fb9d03a11f0"
SHAPE = {c: f"E5b_{c.split('_')[1]}_{c.split('_')[2]}" for c in D.CELLS}    # canary probed the E5b shapes


SPLIT = True    # base split per rule arm (--family; in snapshot 2c16c3f6)


def jobs_list():
    out = []
    for c in D.CELLS:
        if SPLIT:
            out.append(("base", c, "decoupled", None))
            out.append(("base", c, "rule", None))
        else:
            out.append(("base", c, "all", None))
        for arm in ("dec", "cen"):
            for s in range(5):
                out.append(("learn", c, arm, s))
    for s in range(5, 10):
        out.append(("learn", "E5b_75h_N64", "dec", s))
    return out


def est_s(kind, cell, m):
    sh = SHAPE[cell]
    ppo, rule = m.get(f"{sh}_ppo_sps"), m.get(f"{sh}_rule_sps")
    if not ppo or not rule:
        return None
    N = D.CELLS[cell][3]
    if kind == "base":      # one rule arm (family) per job if SPLIT, else both
        f = 1 if SPLIT else 2
        s = f * (sum(c * e for c, e in D.SH_STAGES) * D.H / rule + 2 * D.n_eval(N) * D.H / rule)
    else:
        s = (D.PPO_STEPS + D.BC_STEPS) / ppo + 16 * 64 * D.H / rule + 2 * D.n_eval(N) * D.H / (ppo * 2)
    return 1.2 * s + 180


def plan(a):
    m = json.load(open(a.metrics))
    rows, tot, fit = [], 0.0, 0.0
    for kind, c, arm, s in jobs_list():
        e = est_s(kind, c, m)
        rows.append((kind, c, arm, s, e))
        if e:
            tot += e
            fit += e if e <= 240 * 60 else 0
    for r in rows:
        print(f"{r[0]:5s} {r[1]:12s} {r[2] or '':3s} {'' if r[3] is None else r[3]:>2} "
              f"{'?' if r[4] is None else round(r[4] / 3600, 2):>6} h {'' if (r[4] or 0) <= 14400 else 'NOT SUBMITTABLE (>240 min)'}")
    print(f"total {tot / 3600:.0f} GPU-h = ${tot / 3600 * a.price:.0f}; submittable part {fit / 3600:.0f} GPU-h = "
          f"${fit / 3600 * a.price:.0f}")


def batch(a):
    from optsearch.campaign import jobs as J
    snap = json.load(open(os.path.join(RAW, CAMP, "snap.json")))
    m = json.load(open(a.metrics))
    sel = a.only.split(",") if a.only else None
    js = []
    for kind, c, arm, s in jobs_list():
        key = f"{kind}:{c}" + (f":{arm}" if arm else "") + (f":{s}" if s is not None else "")
        if sel and not any(key.startswith(x) for x in sel):
            continue
        e = est_s(kind, c, m)
        if e is None or e > 240 * 60:
            print("skip (not submittable):", key, e)
            continue
        if kind == "learn":
            print("learner jobs go through mve_d_chain start (seed chaining):", key)
            continue
        cmd = f"optsearch.learn.mve_d base $CRANE_RUN_DIR/artifacts --cell {c}" + (f" --family {arm}" if SPLIT else "")
        jid = f"os.mved2.base.{c}" + (f".{arm}" if SPLIT else "")
        vram = 8
        js.append(J.make_job(jid, CAMP, cmd, snap["code"], snap["data"], est_s=e, vram_gb=vram, pip=("optax",),
                             purpose="optsearch MVE-D (W5)", lineage="os-mve-d", wp_hash=WP_HASH))
    print(len(js), "jobs")
    if not a.dry_run and js:
        print(J.submit(js, os.path.join(RAW, CAMP, "jobs_batch.json")))


# ------------------------------------------------------------------------------ design v2 (freeze amendment 1)
def submit_v2(metrics_path, dry=False, vram=8, skip_base=True):
    """5 rule-tuning jobs (one per v2 cell) + 50 learner chains (5 cells x {dec, cen} x seeds 0-4), segment 1 each.
    Learner segments: est = min(1.2 x measured full run, 225 min); longer runs continue as chains (mve_d_chain tick)."""
    from optsearch.campaign import jobs as J
    from . import mve_d_chain as C
    m = json.load(open(metrics_path))
    snap = json.load(open(os.path.join(RAW, CAMP, "snap.json")))
    sh = [k for k in m if k.endswith("_ppo_sps")][0][:-len("_ppo_sps")]
    ppo, rule = m[f"{sh}_ppo_sps"], m[f"{sh}_rule_sps"]
    js, chains = [], {}
    for c in ([] if skip_base else D.CELLS_V2):     # r2: rule arms already done in os-mve-d-6 (same base code)
        N = D.CELLS[c][3]
        e = 1.2 * (sum(a * b for a, b in D.SH_STAGES) * D.H / rule + 2 * D.n_eval(N) * D.H / rule) + 300
        js.append(J.make_job(f"os.mved10.base.{c}", CAMP, f"optsearch.learn.mve_d base $CRANE_RUN_DIR/artifacts --cell {c}",
                             snap["code"], snap["data"], est_s=min(e, 14000), vram_gb=vram, pip=("optax",),
                             purpose="optsearch MVE-D v2 (W5) rule tuning", lineage="os-mve-d", wp_hash=WP_HASH))
    full = 1.2 * (D.PPO_STEPS + D.BC_STEPS) / ppo + 600
    est_seg = int(min(full, C.SEG_EST_S))
    for c in D.CELLS_V2:
        for arm in ("dec", "cen"):
            for s in range(5):
                j = C.seg_job(CAMP, snap, c, arm, s, 1, est_s=est_seg, vram_gb=vram)
                js.append(j)
                chains[f"{c}.{arm}.s{s}"] = dict(cell=c, arm=arm, seed=s, vram_gb=vram, extra="", tag="", est_s=est_seg,
                                                 done=False, segments=[dict(k=1, job=j["job_id"], dataset=None)])
    n_seg = max(1, int(np.ceil(full / (C.SEG_BUDGET_S))))
    print(f"{len(js)} jobs; learner full run {full / 3600:.2f} h at {ppo:.0f} env-steps/s -> ~{n_seg} segment(s)/seed; "
          f"rule jobs: {'reused from os-mve-d-6' if skip_base else 'submitted'}")
    if dry:
        return
    print(J.submit(js, os.path.join(RAW, CAMP, "jobs_batch_v2.json")))
    reg = C.load(CAMP)
    reg.update(chains)
    C.save(CAMP, reg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "batch", "v2"])
    ap.add_argument("metrics")
    ap.add_argument("--price", type=float, default=0.25)
    ap.add_argument("--only", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.cmd == "v2":
        submit_v2(a.metrics, a.dry_run)
    else:
        {"plan": plan, "batch": batch}[a.cmd](a)


