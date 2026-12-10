"""W30 diagnostic: where do searchers' seconds go? (evaluation only; observes the engine before every step, no RNG.)
Per mission (eval_final job, same world / policy / pipeline), every alive-drone second is put in one bucket by the
drone's state at the start of the step: dead, ground (on the pad / swapping / pack wait), vert:<plan family> (vertical
transit), <plan family> (search_under, search_above, xfer_blk, xfer_confirm, confirm, report, rtb, failsafe, relay,
noplan) with ':arr' when the plan's waypoints are done (hovering at the end, e.g. a report leg waiting on its bytes).
Also: chip-seconds held (sum over drones of len(held) per s), seconds holding >= 1 chip out of base contact,
responder choices, lead confirms started.
  python results/scripts/w30_timeacct.py --regimes-json R.json --regimes a,b --pol rule --frozen DIR --seeds 645000:4 \
      --procs 8 --out OUT.jsonl
"""
import argparse, collections, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_final as EF                                              # noqa: E402

ACC = {}


def fam(tag):
    if tag.startswith("blk"):
        return "search_under" if tag.endswith("u") else "search_above"
    if tag.startswith("xferblk"):
        return "xfer_blk"
    if tag.startswith("xferconfirm"):
        return "xfer_confirm"
    if tag.startswith("confirm"):
        return "confirm"
    for k in ("report", "rtb", "failsafe", "relay"):
        if tag.startswith(k):
            return k
    return tag or "untagged"


def install():
    from optsearch.sim import engine as E
    from optsearch.plan import respond as RS
    if getattr(E.World, "_w30", False):
        return
    run0 = E.World.run
    choose0 = RS.Responder.choose

    def choose(self, i, pkt, n):
        r = choose0(self, i, pkt, n)
        ACC["choice"][r[0]] += 1
        return r

    def run(self, policy, decide_every=10):
        ACC.clear()
        ACC.update(t=collections.Counter(), choice=collections.Counter(), chip_s=0.0, held_nc_s=0.0, held_s=0.0,
                   held_c_s=0.0)
        step0 = self.step

        def step():
            t = ACC["t"]
            lc = self.know[self.N].last_contact
            for i, d in enumerate(self.drones):
                if self.team[i].role != "searcher" and not (getattr(self, "role_now", None) and self.role_now[i] == "searcher"):
                    continue
                if not d.alive:
                    k = "dead"
                elif self.t < d.swap_until or d.band == "ground":
                    k = "ground"
                elif d.plan is None:
                    k = "noplan"
                else:
                    k = fam(d.plan.tag)
                    if d.transit_s > 0:
                        k = "vert:" + k
                    elif d.wp_i >= len(d.plan.wps):
                        k += ":arr"
                t[k] += 1
                if d.alive and d.held:
                    ACC["chip_s"] += len(d.held)
                    ACC["held_s"] += 1
                    if lc[i] < self.t - 4:
                        ACC["held_nc_s"] += 1
                    else:
                        ACC["held_c_s"] += 1
            step0()
        self.step = step
        try:
            return run0(self, policy, decide_every)
        finally:
            del self.step

    E.World.run = run
    RS.Responder.choose = choose
    E.World._w30 = True


def job(j):
    install()
    r = EF.job_fn(j)
    r["acct"] = dict(t=dict(ACC.get("t", {})), choice=dict(ACC.get("choice", {})),
                     **{k: ACC.get(k) for k in ("chip_s", "held_s", "held_nc_s", "held_c_s")})
    r.pop("pos_curve", None); r.pop("cov_course", None)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes-json", required=True)
    ap.add_argument("--regimes", required=True)
    ap.add_argument("--pol", default="rule")
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--seeds", required=True, help="seed0:n")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report-sched", action="store_true", help="PIPE key report_sched=True (respond.REPORT_SCHED)")
    a = ap.parse_args()
    EF.PIPE = dict(EF.PIPE_FINAL)
    if a.report_sched:
        EF.PIPE["report_sched"] = True
    EF.FROZEN = (os.path.abspath(a.frozen), "best_mean_prm", False)
    EF.BLOCK = None
    regs = dict(EF.REGIMES); regs.update(json.load(open(a.regimes_json)))
    s0, n = a.seeds.split(":")
    seeds = [int(s0) + k for k in range(int(n))]
    jobs = EF.build_jobs(regs, a.regimes.split(","), [a.pol], seeds, True, ["blank"], False)
    from _pool import pmap
    pmap(job, jobs, procs=a.procs, ckpt=a.out)


if __name__ == "__main__":
    main()
