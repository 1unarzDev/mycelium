"""Fetch a campaign's artifacts into ~/.cache/drones-runs/2026-12/optsearch/<campaign>/.

  python -m optsearch.campaign.fetch CAMPAIGN [--out DIR] [--all-states]

Lists the campaign's done jobs (`research status`), then each job's raw artifacts (GET /v1/artifacts?job=...) and
downloads the ones not yet present to <out>/<job-local-id>/<artifact path>. Also saves metrics.json/summary.json and
command.log. Idempotent. Artifacts expire 14 days after upload, so fetch soon after a campaign lands.

Token: listing artifacts needs the coordinator's admin token; it is read at run time from
~/.config/crane-cluster/secrets.env (ADMIN_TOKEN=..., owner-authorised for this) and never printed or stored.
"""
import argparse, json, os, subprocess, urllib.parse, urllib.request

URL = os.environ.get("RC_URL", "https://research.lunarz.dev")
RESEARCH = os.path.expanduser("~/research-cluster/bin/research")
ROOT = os.path.expanduser("~/.cache/drones-runs/2026-12/optsearch")


def token():
    if os.environ.get("RC_ADMIN_TOKEN"):
        return os.environ["RC_ADMIN_TOKEN"]
    for l in open(os.path.expanduser("~/.config/crane-cluster/secrets.env")):
        if l.startswith("ADMIN_TOKEN="):
            return l.split("=", 1)[1].strip().strip('"')
    raise SystemExit("no admin token")


def get(path, tok, raw=False):
    req = urllib.request.Request(URL + path, headers={"authorization": f"Bearer {tok}", "user-agent": "research-cli/2"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read() if raw else json.load(r)


def fetch(campaign, out=None, states=("done",)):
    out = out or os.path.join(ROOT, campaign)
    st = subprocess.run([RESEARCH, "status", "-p", "drones", "--campaign", campaign], capture_output=True,
                        text=True).stdout.splitlines()
    jobs = [l.split()[1] for l in st if l.split() and l.split()[0] in states]
    tok = token()
    n = 0
    for j in jobs:
        jl = j.split("/", 1)[-1]
        arts = get("/v1/artifacts?" + urllib.parse.urlencode({"job": j}), tok).get("artifacts", [])
        for art in arts:
            name = art["name"]
            rel = name.split("artifacts/", 1)[1] if "artifacts/" in name else os.path.basename(name)
            dst = os.path.join(out, jl, rel)
            if os.path.exists(dst) and os.path.getsize(dst) == art.get("size", -1):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            data = get("/v1/artifact/" + urllib.parse.quote(art["key"], safe=""), tok, raw=True)
            open(dst, "wb").write(data)
            n += 1
        ren = os.path.join(out, jl, "renamed.json")             # undo campaign/run.py's upload-safe renames
        if os.path.exists(ren):
            for new, orig in json.load(open(ren)).items():
                src, dst = os.path.join(out, jl, new), os.path.join(out, jl, orig)
                if os.path.exists(src) and not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    os.replace(src, dst)
    print(f"{len(jobs)} jobs ({'/'.join(states)}); {n} files fetched to {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("campaign")
    ap.add_argument("--out")
    ap.add_argument("--all-states", action="store_true", help="also failed/dead jobs (their logs)")
    a = ap.parse_args()
    fetch(a.campaign, a.out, ("done", "failed", "dead") if a.all_states else ("done",))
