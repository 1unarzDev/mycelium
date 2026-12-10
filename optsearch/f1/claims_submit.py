"""Submit SIM-F1-claims jobs (prereg rev 3.1 section 6; job list = claims.job_manifest()).

  python -m optsearch.f1.claims_submit est                         per-job episode-model estimate (no submission)
  python -m optsearch.f1.claims_submit canary CAMP CODE WP HO F1P  canary job (reserved keys 97/98, largest shapes)
  python -m optsearch.f1.claims_submit batch CAMP CODE WP HO F1P RATIO OVH_S
        RATIO = canary wall / model per cell, OVH_S = measured per-job overhead (s); est_s and the hard timeout_s
        (2 x the canary-scaled job estimate, >= 30 min) are set per job.
Held-out sites read G3's held-out WorldPack repo and set --heldout (OPTSEARCH_EVAL_TOKEN=D0096).
"""
import json, os, sys
from optsearch.f1 import claims as CL

THR = {4: 130868.0, 16: 30280.0, 64: 3111.0}       # S5 env-min/s (canary-2, rtr)
NEED_FULL, NEED_RULE = 8, 6
STATE = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch/f1_claims")


def job_seconds(block, site):
    """Episode-model seconds of one (block, site) job (same walk as the prereg's cost table)."""
    tot = [0.0]

    class Fake(CL.Cell):
        def __init__(self):
            self.site, self.block, self.dry, self.done, self.oracle_store = site, block, False, set(), {}
        def get_oracle(self, key):
            return self.oracle_store.get(key)
        def run_cell(self, cid, N, motion, base, rf, oracle_key=None, reuse_oracle=None, extra=None, gating=False,
                     blocks=("A",), p1=None, need_oracle=False, check_oracle=False, **wkw):
            if need_oracle and reuse_oracle is None:
                return None
            for b in blocks:
                n_t, n_e = (CL.GATING if gating else CL.REPORT)[N]
                ro = reuse_oracle is not None
                ep = (40 if ro else 80) * n_t + (NEED_RULE if ro else NEED_FULL) * n_e
                tot[0] += ep * 480.0 / THR[N]
            if oracle_key is not None:
                self.oracle_store[oracle_key] = ("x", {})

    if block == "f0":
        for N, m, base, rf in CL.F0_CELLS:
            n_t, n_e = CL.GATING[N]
            tot[0] += (40 * n_t + NEED_FULL * n_e) * 480.0 / THR[N] / 5
        return tot[0]
    old = CL.nofa, CL.restore
    CL.nofa, CL.restore = (lambda: None), (lambda p0: None)
    try:
        CL.BLOCKS[block](Fake())
    finally:
        CL.nofa, CL.restore = old
    return tot[0]


def mk(jid, camp, block, site, code, wp, ho, f1p, est_s, timeout_s=None, canary=False):
    from optsearch.f1 import ship as SH
    held = site in CL.HELDOUT
    cmd = f"optsearch.f1.claims $CRANE_RUN_DIR/artifacts --site {site} --block {block}" + (" --heldout" if held else "")
    j = SH.make_job(jid, camp, cmd, code, ho if held else wp, f1p, heldout=held, est_s=est_s, vram_gb=6, canary=canary,
                    purpose=f"optsearch SIM-F1-claims {block} {site} (exploratory; prereg rev 3.1, D0120)")
    if timeout_s:
        j["timeout_s"] = int(timeout_s)
    return j


def canary(camp, code, wp, ho, f1p):
    from optsearch.campaign import jobs as J
    est = job_seconds("canary", "E2b_olympic")
    j = mk(f"os.f1c.{camp}.canary", camp, "canary", "E2b_olympic", code, wp, ho, f1p, est_s=max(600, 2 * est),
           timeout_s=max(3600, 6 * est), canary=True)
    os.makedirs(STATE, exist_ok=True)
    return J.submit([j], os.path.join(STATE, f"jobs_{camp}_canary.json")), est


def batch(camp, code, wp, ho, f1p, ratio, ovh_s, skip=("canary",)):
    from optsearch.campaign import jobs as J
    js, tot = [], 0.0
    for i, (b, s) in enumerate(CL.job_manifest()):
        if b in skip:
            continue
        e = job_seconds(b, s) * ratio + ovh_s
        tot += e
        js.append(mk(f"os.f1c.{camp}.{i:03d}.{b}.{s[:3]}", camp, b, s, code, wp, ho, f1p, est_s=e,
                     timeout_s=max(1800, 2 * e)))
    os.makedirs(STATE, exist_ok=True)
    out = J.submit(js, os.path.join(STATE, f"jobs_{camp}_batch.json"))
    return out, len(js), tot


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "est":
        tot = 0.0
        for b, s in CL.job_manifest():
            e = job_seconds(b, s); tot += e
            print(f"{b:7s} {s:18s} {e / 60:7.1f} min")
        print(f"total {tot / 3600:.2f} job-h  ${tot / 3600 * 0.26:.2f}")
    elif cmd == "canary":
        print(canary(*sys.argv[2:7]))
    elif cmd == "batch":
        a = sys.argv[2:]
        print(batch(*a[:5], float(a[5]), float(a[6])))
