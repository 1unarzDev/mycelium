"""B1: #20 glimpse / lost-link family. Writes results/b1_s20.csv (one row per seed x response)."""
import csv, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from _pool import pmap, _site

RESP = ["continue", "confirm", "climb", "return", "planner"]


def job(a):
    sid, seed, resp = a
    from optsearch.sim import scenarios as SC
    s = _site(sid)
    w, plan = SC.glimpse_lostlink(s, seed); w.routes = plan
    r = w.run(SC.Planner20() if resp == "planner" else SC.Respond20(resp), decide_every=2)
    tdet = next((e[0] for e in w.events if e[1] == "det" and e[3]), "")
    return dict(site=sid, seed=seed, resp=resp, found=int(r["found"]), T=r["T"], tdet=tdet, lost=r["lost"],
                aborts=r.get("aborts", 0), subj_r=round(w.scn["subj_r"]), pl_subj=round(w.scn["pl_subj"], 1))


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    sites = sys.argv[2].split(",") if len(sys.argv) > 2 else ["E1a_smokies"]
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    ck = os.path.join(os.path.dirname(__file__), "..", "b1_s20.ckpt.jsonl")
    rows = pmap(job, [(sid, sd, r) for sid in sites for sd in range(n) for r in RESP], procs=procs, ckpt=ck)
    out = os.path.join(os.path.dirname(__file__), "..", "b1_s20.csv")
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("wrote", out, len(rows))
