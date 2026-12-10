"""Seed chaining for MVE-D learner runs longer than one job (the worker refuses est > 240 min).

A chain = one (cell, arm, seed). Segment k is an ordinary campaign job running `optsearch.learn.mve_d learn ...
--wall_budget_s B`; when its budget is spent it exports the full checkpoint (params, optimiser, env states, key) as
<90 MB parts under artifacts/<cell>/chain/ and exits 0 with chain_done = 0. The relay (this module, run on the
submitting host) fetches those parts, pushes them as a dataset (`research dataset push`), and submits segment k+1
with spec.datasets = [id] and `--resume_from $CRANE_DATASETS_DIR/<id>/data`. The last segment evaluates and writes
learn_<arm>_s<seed>.{json,npz}. Resume is bitwise-equivalent to an uninterrupted run (tests/test_learn_chain.py).

  python -m optsearch.learn.mve_d_chain start --cell C --arm dec --seed 0 [--est_s 12600]
  python -m optsearch.learn.mve_d_chain tick            # advance every chain (idempotent; safe to run from cron)
  python -m optsearch.learn.mve_d_chain loop --every 600
  python -m optsearch.learn.mve_d_chain show
Registry: ~/.cache/drones-runs/2026-12/optsearch/<campaign>/chains.json. Uses the admin token for artifact listing and
dataset push (read at run time, never printed), as optsearch.campaign.fetch does.
"""
import argparse, json, os, re, subprocess, time, urllib.parse

from optsearch.campaign import jobs as J
from optsearch.campaign import fetch as FE

RAW = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch")
RESEARCH = os.path.expanduser("~/research-cluster/bin/research")
WP_HASH = "6928e114953d6aac94db5cdd29b61acd69efec5933ec488aaf688fb9d03a11f0"
SEG_BUDGET_S = 200 * 60          # learner stops and exports before this; job est = budget + eval/compile margin
SEG_EST_S = 225 * 60


def reg_path(camp):
    return os.path.join(RAW, camp, "chains.json")


def load(camp):
    p = reg_path(camp)
    return json.load(open(p)) if os.path.exists(p) else {}


def save(camp, r):
    os.makedirs(os.path.dirname(reg_path(camp)), exist_ok=True)
    json.dump(r, open(reg_path(camp) + ".tmp", "w"), indent=1)
    os.replace(reg_path(camp) + ".tmp", reg_path(camp))


def seg_job(camp, snap, cell, arm, seed, k, dataset=None, est_s=SEG_EST_S, vram_gb=8, extra="", tag=""):
    cmd = (f"optsearch.learn.mve_d learn $CRANE_RUN_DIR/artifacts --cell {cell} --arm {arm} --seed {seed} "
           f"--wall_budget_s {SEG_BUDGET_S}")
    if dataset:
        cmd += f" --resume_from $CRANE_DATASETS_DIR/{dataset}/data"
    cmd += f" {extra}" if extra else ""
    jid = f"os.{camp.replace('os-', '').replace('-', '')}.learn{tag}.{cell}.{arm}.s{seed}.k{k}"
    j = J.make_job(jid, camp, cmd, snap["code"], snap["data"], est_s=est_s, vram_gb=vram_gb, pip=("optax",),
                   purpose="optsearch MVE-D (W5) learner chain segment", lineage="os-mve-d", wp_hash=WP_HASH)
    if dataset:
        j["spec"]["datasets"] = [dataset]
    return j


def job_state(jid):
    out = subprocess.run([RESEARCH, "status", "-p", "drones", jid], capture_output=True, text=True).stdout
    for l in out.splitlines():
        p = l.split()
        if len(p) >= 2 and p[1].endswith(jid):
            return p[0]
    return None


def fetch_job(jid, dst):
    tok = FE.token()
    arts = FE.get("/v1/artifacts?" + urllib.parse.urlencode({"job": f"drones/{jid}"}), tok).get("artifacts", [])
    for art in arts:
        name = art["name"]
        rel = name.split("artifacts/", 1)[1] if "artifacts/" in name else os.path.basename(name)
        p = os.path.join(dst, rel)
        if os.path.exists(p) and os.path.getsize(p) == art.get("size", -1):
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "wb").write(FE.get("/v1/artifact/" + urllib.parse.quote(art["key"], safe=""), tok, raw=True))
    return dst


def push_dataset(src, name):
    env = dict(os.environ)
    if "RC_ADMIN_TOKEN" not in env:
        env["RC_ADMIN_TOKEN"] = FE.token()
    r = subprocess.run([RESEARCH, "dataset", "push", src, "--domain", "optsearch", "--name", name,
                        "--note", "MVE-D learner chain checkpoint"], capture_output=True, text=True, env=env)
    out = r.stdout + r.stderr
    m = re.findall(r"(ds-[A-Za-z0-9_.-]+)", out)
    if r.returncode or not m:
        raise SystemExit(f"dataset push failed: {out[-800:]}")
    return m[-1]


def cmd_start(a):
    snap = json.load(open(os.path.join(RAW, a.campaign, "snap.json")))
    r = load(a.campaign)
    cid = f"{a.tag}{a.cell}.{a.arm}.s{a.seed}"
    if cid in r:
        print("exists:", cid)
        return
    j = seg_job(a.campaign, snap, a.cell, a.arm, a.seed, 1, est_s=a.est_s, vram_gb=a.vram_gb, extra=a.extra, tag=a.tag)
    J.submit([j], os.path.join(RAW, a.campaign, f"jobs_chain_{cid}_k1.json"))
    r[cid] = dict(cell=a.cell, arm=a.arm, seed=a.seed, vram_gb=a.vram_gb, extra=a.extra, tag=a.tag, est_s=a.est_s,
                  done=False,
                  segments=[dict(k=1, job=j["job_id"], dataset=None)])
    save(a.campaign, r)
    print("started", cid, j["job_id"])


def tick(camp):
    snap = json.load(open(os.path.join(RAW, camp, "snap.json")))
    r = load(camp)
    for cid, c in r.items():
        if c["done"] or c.get("broken"):
            continue
        seg = c["segments"][-1]
        st = job_state(seg["job"])
        if st in ("failed", "dead", "cancelled"):
            c["broken"] = f"segment {seg['k']} {st}"
            print(cid, "BROKEN:", c["broken"])
            continue
        if st != "done":
            continue
        d = fetch_job(seg["job"], os.path.join(RAW, camp, seg["job"]))
        mf = os.path.join(d, c["cell"], f"chain_{c['arm']}_s{c['seed']}.metrics.json")
        if not os.path.exists(mf):
            c["broken"] = f"segment {seg['k']} done without chain metrics"
            continue
        m = json.load(open(mf))
        seg["metrics"] = m
        if m["chain_done"]:
            c["done"] = True
            print(cid, "DONE after", seg["k"], "segments")
            continue
        k = seg["k"] + 1
        ds = push_dataset(os.path.join(d, c["cell"], "chain"), f"mved1-{cid.replace('.', '-')}-k{seg['k']}")
        j = seg_job(camp, snap, c["cell"], c["arm"], c["seed"], k, dataset=ds, vram_gb=c.get("vram_gb", 8),
                    est_s=c.get("est_s", SEG_EST_S), extra=c.get("extra", ""), tag=c.get("tag", ""))
        J.submit([j], os.path.join(RAW, camp, f"jobs_chain_{cid}_k{k}.json"))
        c["segments"].append(dict(k=k, job=j["job_id"], dataset=ds))
        print(cid, f"segment {k} submitted (ppo {m['ppo_done']}/{m['n_updates']}) from {ds}")
    save(camp, r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["start", "tick", "loop", "show"])
    ap.add_argument("--campaign", default="os-mve-d-10")
    ap.add_argument("--cell")
    ap.add_argument("--arm", default="dec")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--est_s", type=int, default=SEG_EST_S)
    ap.add_argument("--vram_gb", type=int, default=8)
    ap.add_argument("--every", type=int, default=600)
    ap.add_argument("--extra", default="")      # extra learner args (chain test: small budgets, --max_updates_job)
    ap.add_argument("--tag", default="")        # job-id / chain-id prefix (e.g. 'test')
    a = ap.parse_args()
    if a.cmd == "start":
        cmd_start(a)
    elif a.cmd == "tick":
        tick(a.campaign)
    elif a.cmd == "show":
        for cid, c in load(a.campaign).items():
            print(cid, "done" if c["done"] else c.get("broken", "running"), [s["k"] for s in c["segments"]])
    else:
        while True:
            try:
                tick(a.campaign)
            except Exception as e:      # keep relaying; failures are visible in the log and in `show`
                print("tick error:", repr(e)[:300], flush=True)
            if all(c["done"] or c.get("broken") for c in load(a.campaign).values()):
                break
            time.sleep(a.every)


if __name__ == "__main__":
    main()
