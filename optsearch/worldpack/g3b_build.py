"""G3b held-out site build on a rented CPU box (D0121; G3b.md section 2 step 2, section 7.2). One job = one site.

  python3 -m optsearch.worldpack.g3b_build run SITE ARTIFACT_DIR [--reuse-pack NPZ --reuse-sha SHA256]
  python3 -I g3b_build.py step {osm,fetch,build,validity,products} SITE [PBF ...]      (internal, one process each)

Steps (each in its own process, HOME pointed at a job-private dir so the frozen worldpack modules' ~/.cache paths are
private to the job):
  1. Geofabrik state extracts (box-shared cache, file lock, md5-checked, atomic rename);
  2. osm_extract.extract (D0076 IPP rule, frozen osm_extract.py) -> raw/osm/SITE;
  3. fetch.fetch (Copernicus GLO-30 DEM + ESA WorldCover windows; OSM already present, no Overpass);
  4. build.build with OPTSEARCH_WP_OUTDIR=worldpacks_g3b (frozen build.py);
  5. validity: heldout_validity.integrity + bench B1 / B5 (flat range, ITM error summary) for this site; only
     pass/fail is printed;
  6. F1 terrain/canopy products, area 75 (f1/products/build.py with skip_links=True): USGS 3DEP DTM + Meta/WRI CHM.
FIREWALL (G3b.md section 6.1 / D0121): no ITM link table, no F1 link losses (skip_links), staged forward/remote base
POSITIONS only (no staged-base link tables are computed), no link / contact / isolation / degree feature, no simulator
episode. No canopy, landscape or link number is printed; the product step's own log lines are replaced by counters.
Job outcome: exit 0 with a site verdict (built / no_ipp / validity_fail / build_fail) so a bad site never trips the
batch; non-zero only for box problems (the cluster retries those).
"""
import fcntl, hashlib, json, os, shutil, subprocess, sys, threading, time, traceback, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent                      # .../Tools/ForestSearch/optsearch/worldpack
TFS = HERE.parents[1]                                       # .../Tools/ForestSearch
DATA = HERE / "g3b_data"
FROZEN_SHA = "3d1d8cf183a6b2ff71ca798a7d73f6f171932f517034dd4d14c1a54aa9d4f512"
EVAL_TOKEN = "D0121"                                        # I7 guard: orchestrator decision authorising this build
UA = "optsearch-worldpack/0.1 (research geodata fetch; generic client)"
RUNS_REL = ".cache/drones-runs/2026-12/optsearch"           # sites.ROOT_RUNS under the job-private HOME
# products: 3 h = 2x the slowest seen (os-g3b-build-1: E1m_allegheny still in products after 90 min); job total < 240 min
STEP_TIMEOUT = {"osm": 2700, "fetch": 1500, "build": 2700, "validity": 1500, "products": 10800, "collect": 1200}
STALL_S = int(os.environ.get("G3B_STALL_S", "900"))        # no CPU progress and no log growth for this long = stalled
STATUS_CODE = {"built": 1, "no_ipp": 2, "validity_fail": 3, "build_fail": 4}
# the local optsearch venv's versions (the 15 F1 sites and the G3 packs were built with these); installed into a
# box-shared venv so the shared system Python of a pooled CPU box is never changed
PIP = ("numpy==2.5.5", "scipy==1.18.1", "rasterio==1.5.2", "pyproj==3.8.0", "osmium==4.3.2", "itmlogic==1.2",
       "requests==2.34.2")


# ------------------------------------------------------------------------------------------------ site list
def sites():
    f = DATA / "g3b_sites_frozen.json"
    got = hashlib.sha256(f.read_bytes()).hexdigest()
    if got != FROZEN_SHA:
        raise SystemExit(f"g3b_sites_frozen.json sha {got} != frozen {FROZEN_SHA}")
    F = json.loads(f.read_text())
    out = {}
    for s in F["primaries"]:
        out[s["id"]] = dict(id=s["id"], cls=s["cls"], region=s["region"], approx=tuple(s["approx"]),
                            geofabrik=list(s["geofabrik"]), role="primary")
    for cls, lst in F["alternates"].items():
        for i, s in enumerate(lst):
            out[s["id"]] = dict(id=s["id"], cls=cls, region=s["region"], approx=tuple(s["approx"]),
                                geofabrik=list(s["geofabrik"]), role=f"alternate {cls} #{i + 1}")
    return out


def staged_positions_only(site, kind, z, meta, ax, ay, cache_dir=None):
    """Base POSITION of f0.world.staged_base_links (identical selection code), without its link tables.
    The F1 products build uses only the position (bxy_k, _, _); p_out / p_in are returned as None."""
    import numpy as np
    o = meta["outer"]
    ipp = np.array(meta["ipp_utm"])
    n = o["n"]
    xs = (np.arange(n) + 0.5) * o["res"] + o["x0"] - ipp[0]
    ys = o["y0"] - (np.arange(n) + 0.5) * o["res"] - ipp[1]
    X, Y = np.meshgrid(xs, ys)
    d = np.hypot(X, Y)
    if kind == "remote":
        m = (z["dist_road"] < 50) & (d >= 3000) & (d <= 6000) & ~z["water"]
        if not m.any():
            m = (d >= 3000) & (d <= 6000) & ~z["water"]
        k = np.argmin(np.where(m, z["dem"], np.inf))
    else:
        m = (np.minimum(z["dist_trail"], z["dist_road"]) < 300) & (d >= 1500) & (d <= 3500) & ~z["water"]
        k = np.argmax(np.where(m, z["dem"], -np.inf))
    bxy = np.array([X.flat[k], Y.flat[k]])
    return (bxy / 1000.0).astype(np.float32), None, None


# ------------------------------------------------------------------------------------------------ steps (child)
def step(name, sid, extra):
    S = sites()[sid]
    runs = Path(os.path.expanduser("~")) / RUNS_REL
    sys.path.insert(0, str(TFS))
    sys.path.insert(0, str(HERE))                           # worldpack modules first (Tools/ForestSearch has links.py etc.)
    if name == "osm":
        import osm_extract as OE
        try:
            OE.extract(S, [Path(p) for p in extra])
        except RuntimeError as e:
            if "no trailhead near" in str(e):
                print("NO_IPP", sid, flush=True)
                sys.exit(10)
            raise
    elif name == "fetch":
        import fetch as FE
        FE.fetch(S)
    elif name == "build":
        os.environ["OPTSEARCH_WP_OUTDIR"] = "worldpacks_g3b"
        import build as BD
        assert BD.OUT == runs / "worldpacks_g3b", BD.OUT
        BD.build(S, log=lambda m: print(m, flush=True))
    elif name == "validity":
        validity(sid, runs, Path(extra[0]))
    elif name == "products":
        products(sid, runs)
    elif name == "collect":
        collect(sid, runs, Path(extra[0]))
    else:
        raise SystemExit(f"unknown step {name}")


def validity(sid, runs, out_json):
    """heldout_validity's per-site checks (integrity, B1, B5) with outdir worldpacks_g3b; no manifest written.
    heldout_validity.py is imported unchanged: its import-time assert wants OUTDIR=worldpacks_heldout, but build (and
    so build.OUT) is imported first with worldpacks_g3b, and only the integrity() function is used."""
    import numpy as np
    os.environ["OPTSEARCH_WP_OUTDIR"] = "worldpacks_g3b"
    import build as BD
    assert BD.OUT == runs / "worldpacks_g3b"
    os.environ["OPTSEARCH_WP_OUTDIR"] = "worldpacks_heldout"
    import heldout_validity as HV
    os.environ["OPTSEARCH_WP_OUTDIR"] = "worldpacks_g3b"
    from bench import QS, b5_flat, itm_spot, radial_quantiles, sha256
    ref = json.loads((DATA / "ref_shapes_E6b.json").read_text())
    ref_shapes = {k: tuple(v) for k, v in ref["shapes"].items()}
    f = BD.OUT / f"{sid}.npz"
    z = np.load(f)
    meta = json.loads(str(z["meta_json"]))
    oot = float(z["prior_out_of_tile_mass"])
    tgt = np.array(meta["prior"]["rings_km"]) * 1000
    q_full = radial_quantiles(z["prior"] * (1 - oot), meta["outer"], QS, total=1.0)
    q_trunc = radial_quantiles(z["prior"], meta["outer"], QS)
    rel = (q_full - tgt) / tgt
    itm = itm_spot(z, meta)
    itm_s = {g: {k: v for k, v in d.items() if k not in ("links", "frac_ours_los")} for g, d in itm.items()}
    integ = HV.integrity(z, meta, ref_shapes)
    b1_pass = bool(np.all(np.abs(rel) <= 0.05))
    rec = dict(
        site=sid, cls=meta["cls"], set="G3b", outdir="worldpacks_g3b",
        scope="build validity only: B1, B5 (flat range + ITM error summary), file integrity (heldout_validity.py "
              "functions, unchanged). No link/connectivity/degree statistic, no landscape summary, no figure.",
        ipp=dict(name=meta["ipp"]["name"], lat=meta["ipp"]["lat"], lon=meta["ipp"]["lon"],
                 osm_id=meta["ipp"].get("osm_id"), snap_m=meta["ipp"].get("snap_m"), source=meta["ipp"].get("source")),
        prior_table=meta["prior"]["table"], near_share_target=meta["prior"]["near_share"],
        b1=dict(target_m=tgt.tolist(), q_full_m=q_full.round(0).tolist(), rel_err_full=rel.round(4).tolist(),
                max_abs_rel_err=float(np.max(np.abs(rel))), pass_full=b1_pass,
                q_truncated_renorm_m=q_trunc.round(0).tolist(), out_of_tile_mass=oot),
        b5_flat=b5_flat(), b5_itm_spot=itm_s, integrity=integ, npz_sha256=sha256(f),
        ref_shapes=dict(source=ref["source"], sha256=ref["sha256"]),
        heldout_validity_sha256=hashlib.sha256((HERE / "heldout_validity.py").read_bytes()).hexdigest(),
        bench_sha256=hashlib.sha256((HERE / "bench.py").read_bytes()).hexdigest(),
        valid=bool(integ["all_pass"] and b1_pass))
    Path(out_json).write_text(json.dumps(rec, indent=1))
    print(sid, "B1", "pass" if b1_pass else "FAIL", "integrity", "pass" if integ["all_pass"] else "FAIL", flush=True)
    if not rec["valid"]:
        sys.exit(11)


def products(sid, runs):
    os.environ["OPTSEARCH_EVAL_TOKEN"] = EVAL_TOKEN
    from optsearch.f0 import world as W0
    W0.WP_DIR = str(runs / "worldpacks_g3b")
    W0.staged_base_links = staged_positions_only            # positions only: no staged-base link tables
    from optsearch.f1.products import build as BU, data as DA
    assert BU.F1P_DIR.startswith(str(runs)) and DA.F1_RAW.startswith(str(runs)), (BU.F1P_DIR, DA.F1_RAW)
    n = [0]
    t0 = time.time()
    import numpy as np
    from optsearch.f1.params import P1
    z = W0._load(sid)
    meta = json.loads(str(z["meta_json"]))
    w75 = W0.build_world(sid, 75, "static")
    hw = float(np.ceil((np.abs(w75.reg_xy[:w75.R]).max() + 0.5 + P1.box_margin_km) * 10) / 10)   # as BU.build
    DA.fetch_dtm(sid, meta, hw)
    print(f"products: DTM fetched ({time.time() - t0:.0f}s)", flush=True)
    DA.fetch_chm(sid, meta, hw, log=lambda m: print(f"products: CHM {m.split(':', 1)[-1].strip()} ({time.time() - t0:.0f}s)",
                                                      flush=True))   # 'row k/n' lines only; BU.build reuses the cache

    def log(_m):                                            # the product log carries canopy numbers: count only
        n[0] += 1
        print(f"products: stage {n[0]} done ({time.time() - t0:.0f}s)", flush=True)
    man = BU.build(sid, 75, skip_links=True, log=log)
    print(f"products: wrote {sid}_a75.npz (skip_links={man['skip_links']}, {time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------------ job (parent)
def mem_limit_gb():
    lim = None
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(p).read().strip()
            if v.isdigit() and int(v) < 1 << 50:
                lim = int(v) / 2 ** 30
                break
        except OSError:
            pass
    tot = None
    try:
        for l in open("/proc/meminfo"):
            if l.startswith("MemTotal:"):
                tot = int(l.split()[1]) / 2 ** 20
    except OSError:
        pass
    vals = [v for v in (lim, tot) if v]
    return min(vals) if vals else 16.0


def mem_available_gb():
    try:
        for l in open("/proc/meminfo"):
            if l.startswith("MemAvailable:"):
                return int(l.split()[1]) / 2 ** 20
    except OSError:
        return None
    return None


class Job:
    def __init__(self, sid, art):
        self.sid, self.art = sid, Path(art)
        self.art.mkdir(parents=True, exist_ok=True)
        rd = Path(os.environ.get("CRANE_RUN_DIR", str(self.art.parent)))
        self.home = rd / "g3b_home"
        self.runs = self.home / RUNS_REL
        ws = Path("/workspace")
        self.shared = (ws if ws.is_dir() and os.access(ws, os.W_OK) else Path("/tmp")) / "g3b_shared"
        (self.shared / "geofabrik").mkdir(parents=True, exist_ok=True)
        (self.shared / "locks").mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        self.cur = "start"
        self.k = 0
        self.total = 8
        self.fine = 0                                       # bumps whenever real work is seen (see heartbeat)
        self.sig = None
        self.child = None
        self.dl_bytes = 0
        self.rec = dict(site=sid, steps={}, peak_rss_mb={}, host=os.uname().nodename, mem_limit_gb=round(mem_limit_gb(), 1),
                        cpus=os.cpu_count(), started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        self.py = sys.executable
        self.stop = threading.Event()
        threading.Thread(target=self.heartbeat, daemon=True).start()

    def say(self, **kw):
        print("RC-PROGRESS " + json.dumps(dict(done=self.k * 1000 + min(self.fine, 999), total=self.total * 1000,
                                               step=self.cur, site=self.sid, s=round(time.time() - self.t0), **kw)),
              flush=True)

    def signal(self):
        """Evidence of work since the last beat: the running step's log size and CPU time, this job's download bytes,
        and the size of any Geofabrik download in progress on the box (another job's, when this one waits on it)."""
        sig = [self.dl_bytes]
        c = self.child
        if c is not None:
            try:
                sig.append((c[1].stat().st_size, int(sum(int(x) for x in open(f"/proc/{c[0]}/stat").read()
                                                         .rsplit(")", 1)[1].split()[11:13]) / os.sysconf("SC_CLK_TCK") / 5)))
            except (OSError, ValueError):
                pass
        try:
            sig.append(sorted((f.name, f.stat().st_size >> 22) for f in (self.shared / "geofabrik").glob("*.part")))
        except OSError:
            pass
        return sig

    def heartbeat(self):
        while not self.stop.wait(60):
            sig = self.signal()
            if sig != self.sig:
                self.fine += 1
                self.sig = sig
            self.say(beat=1)

    # ---- heavy-step slots: the worker admits one job per core; these steps need GBs, so jobs share a box-wide
    # ---- semaphore sized by memory (G3B_PEAK_GB per heavy step, measured on the canary)
    def heavy(self):
        peak = float(os.environ.get("G3B_PEAK_GB", "4"))
        n = max(1, int((mem_limit_gb() - 2) // peak))
        t0 = time.time()
        while True:
            for i in range(n):
                fh = open(self.shared / "locks" / f"heavy{i}.lock", "w")
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    fh.close()
                    continue
                avail = mem_available_gb()                  # pooled boxes also run other projects' jobs
                if avail is None or avail >= peak or time.time() - t0 > 600:
                    return fh
                fh.close()
                break
            self.say(waiting_heavy_slot=n)
            time.sleep(20)

    def geofabrik(self, st):
        from urllib.error import URLError
        path = {"norcal": "north-america/us/california/norcal-latest.osm.pbf",
                "socal": "north-america/us/california/socal-latest.osm.pbf"}.get(st, f"north-america/us/{st}-latest.osm.pbf")
        url = "https://download.geofabrik.de/" + path
        f = self.shared / "geofabrik" / f"{st}.osm.pbf"
        with open(str(f) + ".lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)                  # one download per state per box; others wait, then reuse
            if f.exists() and Path(str(f) + ".md5ok").exists():
                return f, json.loads(Path(str(f) + ".md5ok").read_text())
            last = None
            for attempt in range(4):
                try:
                    req = urllib.request.Request(url + ".md5", headers={"User-Agent": UA})
                    with urllib.request.urlopen(req, timeout=120) as r:
                        want = r.read().decode().split()[0]
                    part = Path(str(f) + ".part")
                    h = hashlib.md5()
                    req = urllib.request.Request(url, headers={"User-Agent": UA})
                    with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as out:
                        while True:
                            b = r.read(1 << 20)
                            if not b:
                                break
                            h.update(b)
                            out.write(b)
                            self.dl_bytes += len(b)
                    if h.hexdigest() != want:
                        raise IOError(f"md5 mismatch for {st}")
                    os.replace(part, f)
                    info = dict(state=st, url=url, md5=want, bytes=f.stat().st_size,
                                fetched=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                    Path(str(f) + ".md5ok").write_text(json.dumps(info))
                    return f, info
                except (URLError, IOError, OSError) as e:
                    last = repr(e)[:300]
                    time.sleep(30 * (attempt + 1))
            raise RuntimeError(f"geofabrik {st} failed: {last}")

    def run_step(self, name, args, tries=1):
        """Runs `g3b_build.py step NAME SITE ARGS` in its own process with a stall watchdog. Returns rc."""
        log = self.art / f"{self.sid}.{name}.log"
        env = dict(os.environ, HOME=str(self.home), PYTHONDONTWRITEBYTECODE="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
        env.pop("OPTSEARCH_WP_OUTDIR", None)
        rc = None
        for attempt in range(tries):
            self.cur = name if attempt == 0 else f"{name} (retry {attempt})"
            self.say(start=1)
            t = time.time()
            with open(log, "a") as fh:
                fh.write(f"== {name} attempt {attempt + 1} {time.strftime('%H:%M:%S')}\n")
                fh.flush()
                p = subprocess.Popen([str(self.py), "-I", str(Path(__file__).resolve()), "step", name, self.sid, *args],
                                     stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(self.home))
                self.child = (p.pid, log)
                self.fine = 0
                last_cpu, last_size, last_move, hwm = -1.0, -1, time.time(), 0
                rc = None
                while True:
                    try:
                        pid, status, ru = os.wait4(p.pid, os.WNOHANG)
                    except ChildProcessError:               # already reaped elsewhere: treat as killed
                        rc, p.returncode = -9, -9
                        break
                    if pid:                                 # reaped here, so ru is this child's own rusage
                        rc = os.waitstatus_to_exitcode(status)
                        p.returncode = rc
                        hwm = max(hwm, ru.ru_maxrss // 1024)
                        break
                    time.sleep(2 if time.time() - t < 60 else 10)
                    try:
                        st = open(f"/proc/{p.pid}/stat").read().rsplit(")", 1)[1].split()
                        cpu = (int(st[11]) + int(st[12])) / os.sysconf("SC_CLK_TCK")
                        for l in open(f"/proc/{p.pid}/status"):
                            if l.startswith("VmHWM:"):
                                hwm = max(hwm, int(l.split()[1]) // 1024)
                    except (OSError, IndexError, ValueError):
                        cpu = last_cpu
                    size = log.stat().st_size
                    if cpu > last_cpu + 1.0 or size != last_size:
                        last_cpu, last_size, last_move = cpu, size, time.time()
                    if time.time() - last_move > STALL_S:
                        fh.write(f"!! watchdog: no CPU progress or output for {STALL_S}s; killed\n")
                        os.kill(p.pid, 9)                   # not p.kill(): Popen.send_signal polls and reaps the child
                    if time.time() - t > STEP_TIMEOUT[name]:
                        fh.write(f"!! watchdog: step over {STEP_TIMEOUT[name]}s; killed\n")
                        os.kill(p.pid, 9)                   # not p.kill(): Popen.send_signal polls and reaps the child
            self.child = None
            self.rec["steps"].setdefault(name, []).append(dict(rc=rc, s=round(time.time() - t, 1)))
            self.rec["peak_rss_mb"][name] = max(self.rec["peak_rss_mb"].get(name, 0), hwm)
            self.say(end=1, rc=rc, peak_rss_mb=hwm)
            if rc in (0, 10, 11):
                return rc
            if attempt + 1 < tries:
                time.sleep(30 * (attempt + 1))
        return rc

    def do_collect(self):
        rc = self.run_step("collect", [str(self.art)], tries=2)
        f = self.art / f"{self.sid}.f1raw.json"
        self.rec["f1_raw"] = json.loads(f.read_text()) if f.exists() else None
        if rc != 0:
            raise RuntimeError(f"collect step rc {rc}")

    def verdict(self, status, why=""):
        self.rec.update(status=status, why=why, secs=round(time.time() - self.t0, 1),
                        finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        (self.art / f"{self.sid}.status.json").write_text(json.dumps(self.rec, indent=1))
        m = {"ok": 1, "status_code": STATUS_CODE[status], "secs": self.rec["secs"]}
        for k, v in self.rec["steps"].items():
            m[f"s_{k}"] = sum(x["s"] for x in v)
        for k, v in self.rec["peak_rss_mb"].items():
            m[f"rss_mb_{k}"] = v
        (self.art / f"{self.sid}.metrics.json").write_text(json.dumps(m))
        rd = os.environ.get("CRANE_RUN_DIR")
        if rd:
            m.update(site=self.sid, status=status)
            json.dump(m, open(os.path.join(rd, "metrics.json"), "w"), indent=1)
        self.stop.set()
        self.cur = "done"
        self.k = self.total
        self.say(status=status)

def collect(sid, runs, art):
    """Pack, raw source records, products, DTM and CHM (compressed, parts <= 90 MB) into the artifact dir."""
    import numpy as np
    shutil.copy2(runs / "worldpacks_g3b" / f"{sid}.npz", art / f"{sid}.npz")
    for sub in ("osm", "copdem", "worldcover"):
        for f in ("ipp.json", "sources.json"):
            p = runs / "raw" / sub / sid / f
            if p.exists():
                shutil.copy2(p, art / f"{sid}.{sub}.{f}")
    fp = runs / "f1_products"
    for f in (f"{sid}_a75.npz", f"{sid}_a75.json"):
        if (fp / f).exists():
            shutil.copy2(fp / f, art / f)
    raw = runs / "f1_raw" / sid
    files = {}
    for f in sorted(raw.glob("dtm_*.npy")):
        shutil.copy2(f, art / f"{sid}.{f.name}")
        files[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    for f in sorted(raw.glob("chm_*.npy")):
        a = np.load(f, mmap_mode="r")
        files[f.name] = dict(shape=list(a.shape), dtype=str(a.dtype), parts=[])
        k = 1
        while True:
            rows = int(np.ceil(a.shape[0] / k))
            outs = []
            for i in range(k):
                o = art / f"{sid}.{f.stem}.part{i + 1}of{k}.npz"
                np.savez_compressed(o, chm=np.asarray(a[i * rows:(i + 1) * rows]), row0=np.int64(i * rows))
                outs.append(o)
            if max(o.stat().st_size for o in outs) <= 90 * 2 ** 20 or k >= 16:
                break
            for o in outs:
                o.unlink()
            k *= 2
        files[f.name]["parts"] = [o.name for o in outs]
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
        files[f.name]["npy_sha256"] = h.hexdigest()
        del a
    for f in sorted(raw.glob("chm_*.done.json")):
        shutil.copy2(f, art / f"{sid}.{f.name}")
    (art / f"{sid}.f1raw.json").write_text(json.dumps(files, indent=1))
    print("collected", len(list(art.iterdir())), "files", flush=True)


def ensure_venv(shared):
    v = shared / "venv"
    py = v / "bin" / "python"
    spec = " ".join(PIP)
    with open(shared / "venv.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)                      # one install per box; other jobs wait and reuse it
        ok = v / ".ok"
        if ok.exists() and ok.read_text() == spec and py.exists():
            return py
        shutil.rmtree(v, ignore_errors=True)
        subprocess.run([sys.executable, "-m", "venv", str(v)], check=True, timeout=600)
        subprocess.run([str(py), "-m", "pip", "install", "-q", "--no-cache-dir", "--disable-pip-version-check", *PIP],
                       check=True, timeout=1500)
        ok.write_text(spec)
    return py


def run(sid, art, reuse=None, reuse_sha=None):
    S = sites()
    if sid not in S:
        raise SystemExit(f"{sid} not in the frozen G3b list")
    J = Job(sid, art)
    J.rec.update(cls=S[sid]["cls"], role=S[sid]["role"], frozen_sites_sha256=FROZEN_SHA,
                 code_sha256={f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
                              for f in ("sites.py", "fetch.py", "osm_extract.py", "build.py", "grid.py", "linkmodel.py",
                                        "heldout_validity.py", "bench.py", "g3b_build.py")},
                 f1_code_sha256={f: hashlib.sha256((TFS / "optsearch/f1/products" / f).read_bytes()).hexdigest()
                                 for f in ("build.py", "data.py", "detect.py", "terrain.py", "links.py", "horizon.py",
                                           "energy.py")})
    J.home.mkdir(parents=True, exist_ok=True)
    try:
        J.cur = "venv"
        J.say(start=1)
        t = time.time()
        J.py = ensure_venv(J.shared)
        J.rec["steps"]["venv"] = [dict(rc=0, s=round(time.time() - t, 1))]
        J.rec["pip"] = list(PIP)
        if reuse:
            J.cur = "reuse-pack"
            src = Path(reuse)
            for _ in range(36):                             # pushed inputs may arrive up to ~6 min after boot
                if src.exists():
                    break
                J.say(waiting_input=str(src))
                time.sleep(10)
            got = hashlib.sha256(src.read_bytes()).hexdigest()
            if reuse_sha and got != reuse_sha:
                raise SystemExit(f"reused pack sha {got} != {reuse_sha}")
            (J.runs / "worldpacks_g3b").mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, J.runs / "worldpacks_g3b" / f"{sid}.npz")
            J.rec["reused_pack"] = dict(src=str(src), sha256=got)
            J.k = 4
        else:
            J.cur = "geofabrik"
            J.say(start=1)
            t = time.time()
            pbfs, infos = [], []
            for st in S[sid]["geofabrik"]:
                f, info = J.geofabrik(st)
                pbfs.append(str(f))
                infos.append(info)
            J.rec["geofabrik"] = infos
            J.rec["steps"]["geofabrik"] = [dict(rc=0, s=round(time.time() - t, 1))]
            J.k = 1
            with J.heavy():
                rc = J.run_step("osm", pbfs, tries=2)
            if rc == 10:
                return J.verdict("no_ipp", "D0076 rule: no named trailhead / trail parking / recreation access within 8 km")
            if rc != 0:
                return J.verdict("build_fail", f"osm step rc {rc}")
            J.k = 2
            rc = J.run_step("fetch", [], tries=3)
            if rc != 0:
                return J.verdict("build_fail", f"fetch step rc {rc}")
            J.k = 3
            with J.heavy():
                rc = J.run_step("build", [], tries=1)
            if rc != 0:                                     # e.g. a truncated DEM window (E2i_lassen, build-1):
                for sub in ("copdem", "worldcover"):         # drop the raster downloads, fetch again, rebuild once
                    shutil.rmtree(J.runs / "raw" / sub / sid, ignore_errors=True)
                rc = J.run_step("fetch", [], tries=3)
                if rc == 0:
                    with J.heavy():
                        rc = J.run_step("build", [], tries=1)
            if rc != 0:
                return J.verdict("build_fail", f"build step rc {rc}")
            J.k = 4
        with J.heavy():
            rc = J.run_step("validity", [str(J.art / f"{sid}.validity.json")], tries=2)
        J.k = 5
        if rc == 11:                                        # no products for an invalid site (it is substituted)
            J.do_collect()
            return J.verdict("validity_fail", "validity check failed (integrity or B1); see validity.json")
        if rc != 0:
            return J.verdict("build_fail", f"validity step rc {rc}")
        with J.heavy():                                     # held through collect: bounds CHM copies on disk
            rc = J.run_step("products", [], tries=3)
            J.k = 6
            J.do_collect()
        J.k = 7
        if rc != 0:
            return J.verdict("build_fail", f"products step rc {rc}")
        return J.verdict("built")
    except Exception as e:                                  # any error: a build_fail verdict WITH logs (a non-zero
        J.rec["error"] = traceback.format_exc()[-3000:]     # exit uploads no artifacts); resubmitted by hand
        print("ERROR", repr(e)[:500], flush=True)
        try:
            return J.verdict("build_fail", f"exception: {repr(e)[:300]}")
        except Exception:
            pass
        J.rec["error"] = traceback.format_exc()[-3000:]
        (J.art / f"{sid}.status.json").write_text(json.dumps(J.rec, indent=1))
        print("ERROR", repr(e)[:500], flush=True)
        raise
    finally:
        J.stop.set()
        shutil.rmtree(J.home, ignore_errors=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "step":
        step(a[1], a[2], a[3:])
    elif a and a[0] == "run":
        reuse = a[a.index("--reuse-pack") + 1] if "--reuse-pack" in a else None
        rsha = a[a.index("--reuse-sha") + 1] if "--reuse-sha" in a else None
        run(a[1], a[2], reuse, rsha)
    else:
        raise SystemExit(__doc__)
