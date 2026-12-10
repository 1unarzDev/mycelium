"""Builds results/dashboard.html from results/*.csv / *.json (make dashboard). Self-contained HTML, inline SVG."""
import csv, json, os, html, datetime
import numpy as np

R = os.path.dirname(os.path.abspath(__file__))


def rd_csv(name):
    p = os.path.join(R, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def rd_json(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def esc(s):
    return html.escape(str(s))


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    g = np.random.default_rng(seed)
    m = g.choice(x, (n, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def bars(rows, key, fmt, vmax, unit=""):
    """horizontal bar chart with CI whiskers. rows: [(label, mean, lo, hi)]"""
    W, rowh, left, right = 520, 30, 150, 70
    H = rowh * len(rows) + 28
    sx = lambda v: left + (W - left - right) * (v / vmax)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(key)}" class="chart">']
    for t in np.linspace(0, vmax, 5):
        x = sx(t)
        out.append(f'<line x1="{x:.1f}" y1="4" x2="{x:.1f}" y2="{H-22}" class="grid"/>')
        out.append(f'<text x="{x:.1f}" y="{H-6}" class="tick" text-anchor="middle">{fmt(t)}{unit}</text>')
    for i, (lab, m, lo, hi) in enumerate(rows):
        y = 8 + i * rowh
        out.append(f'<text x="{left-10}" y="{y+15}" class="lab" text-anchor="end">{esc(lab)}</text>')
        out.append(f'<rect x="{left}" y="{y+4}" width="{max(sx(m)-left,0):.1f}" height="16" rx="2" class="bar"/>')
        if not np.isnan(lo):
            out.append(f'<line x1="{sx(lo):.1f}" y1="{y+12}" x2="{sx(hi):.1f}" y2="{y+12}" class="ci"/>')
        out.append(f'<text x="{sx(max(m, hi if not np.isnan(hi) else m))+6:.1f}" y="{y+16}" class="val">{fmt(m)}{unit}</text>')
    out.append("</svg>")
    return "".join(out)


def link_chart(sites, kind):
    W, H, l, r, t, b = 520, 230, 46, 16, 12, 34
    dists = [50, 100, 200, 300, 400, 600, 800, 1000, 1500, 2000]
    xmax = 2000
    sx = lambda d: l + (W - l - r) * d / xmax
    sy = lambda p: t + (H - t - b) * (1 - p)
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="link reliability {esc(kind)}">']
    for p in (0, 0.25, 0.5, 0.75, 1):
        out.append(f'<line x1="{l}" x2="{W-r}" y1="{sy(p):.1f}" y2="{sy(p):.1f}" class="grid"/>')
        out.append(f'<text x="{l-6}" y="{sy(p)+4:.1f}" class="tick" text-anchor="end">{p:.2f}</text>')
    for d in (0, 500, 1000, 1500, 2000):
        out.append(f'<text x="{sx(d):.1f}" y="{H-14}" class="tick" text-anchor="middle">{d}</text>')
    out.append(f'<text x="{(l+W-r)/2:.0f}" y="{H-1}" class="tick" text-anchor="middle">distance (m)</text>')
    if kind == "searcher-searcher":     # measured LoRa forest range band (Bianco 2023: 589-676 m)
        out.append(f'<rect x="{sx(589):.1f}" y="{t}" width="{sx(676)-sx(589):.1f}" height="{H-t-b}" class="band"/>')
        out.append(f'<text x="{sx(632):.1f}" y="{t+11}" class="tick" text-anchor="middle">LoRa measured</text>')
    for radio, cls in (("halow", "s1"), ("lora", "s2")):
        for s in sites:
            L = s.get("links", {}).get(kind)
            if not L:
                continue
            pts = " ".join(f"{sx(d):.1f},{sy(L[str(d)][radio] if str(d) in L else L[d][radio]):.1f}" for d in dists)
            out.append(f'<polyline points="{pts}" class="line {cls}"><title>{esc(s["site"])} {radio}</title></polyline>')
    out.append("</svg>")
    return "".join(out)


def main():
    b1 = rd_csv("b1_s20.csv")
    b2 = rd_csv("b2_team_v1.csv")
    wc = rd_json("world_checks.json")
    fa = rd_csv("fa_check.csv")
    dc = [json.loads(l)["r"] for l in open(os.path.join(R, "det_check.ckpt.jsonl"))] if os.path.exists(os.path.join(R, "det_check.ckpt.jsonl")) else []
    dj = rd_json(os.path.join("detector", "det_model_v1.json"))
    det_fitted = os.path.exists(os.path.join(R, "detector", "det_model_v1.json"))
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    # ---- B1
    b1_html = '<p class="empty">No B1 results yet. Run <code>make b1</code>.</p>'
    if b1:
        resps = [r for r in ["continue", "confirm", "climb", "return", "planner"] if any(a["resp"] == r for a in b1)]
        names = {"continue": "Continue (save evidence)", "confirm": "Slow down + confirm", "climb": "Climb to transmit",
                 "return": "Return to transmit", "planner": "Planner (Bayesian responder)"}
        rows_fg, rows_lat, trs = [], [], []
        for rp in resps:
            x = [a for a in b1 if a["resp"] == rp]
            g = [a for a in x if a["tdet"] != ""]
            fg = boot_ci([int(a["found"]) for a in g])
            lat = [float(a["T"]) - float(a["tdet"]) for a in g if a["found"] == "1"]
            lm = float(np.median(lat)) if lat else np.nan
            rows_fg.append((names[rp], *fg))
            rows_lat.append((names[rp], lm, np.nan, np.nan))
            trs.append(f"<tr><td>{names[rp]}</td><td>{len(x)}</td><td>{len(g)/len(x):.2f}</td>"
                       f"<td>{np.mean([int(a['found']) for a in x]):.2f}</td><td>{fg[0]:.2f} <span class='muted'>[{fg[1]:.2f}, {fg[2]:.2f}]</span></td>"
                       f"<td>{lm:.0f} s</td><td>{np.mean([int(a['lost']) for a in x]):.2f}</td></tr>")
        b1_html = (f'<div class="pair"><figure><figcaption>Found, given a glimpse (95 % bootstrap CI)</figcaption>'
                   f'{bars(rows_fg, "found given glimpse", lambda v: f"{v:.2f}", 1.0)}</figure>'
                   f'<figure><figcaption>Glimpse to actionable, median (found missions)</figcaption>'
                   f'{bars(rows_lat, "latency", lambda v: f"{v:.0f}", max(r[1] for r in rows_lat)*1.25, " s")}</figure></div>'
                   '<div class="tablewrap"><table><thead><tr><th>Response</th><th>Missions</th><th>P(glimpse)</th><th>P(found)</th>'
                   '<th>P(found | glimpse)</th><th>Latency</th><th>Drones lost</th></tr></thead><tbody>'
                   + "".join(trs) + "</tbody></table></div>")

    # ---- B2
    b2_html = '<p class="empty">B2 is running or not yet run.</p>'
    if b2:
        pols = list(dict.fromkeys(a["policy"] for a in b2))
        blocks = []
        for cfg in sorted(set((a["thr"], a["ipp_km"]) for a in b2)):
            trs = []
            for p in pols:
                x = [a for a in b2 if a["policy"] == p and (a["thr"], a["ipp_km"]) == cfg]
                if not x:
                    continue
                f = boot_ci([int(a["found"]) for a in x])
                trs.append(f"<tr><td>{esc(p)}</td><td>{len(x)}</td><td>{f[0]:.2f} <span class='muted'>[{f[1]:.2f}, {f[2]:.2f}]</span></td>"
                           f"<td>{np.mean([float(a['believed_pod']) for a in x]):.3f}</td>"
                           f"<td>{np.mean([float(a['cost']) for a in x]) / 60:.0f}</td><td>{np.mean([int(a['lost']) for a in x]):.2f}</td>"
                           f"<td>{np.mean([float(a['km_under']) for a in x]):.0f} / {np.mean([float(a['km_above']) for a in x]):.0f}</td>"
                           f"<td>{np.mean([int(a['dets_false']) for a in x]):.0f}</td><td>{np.mean([int(a['backlog']) for a in x]):.0f}</td></tr>")
            blocks.append(f'<h3>Detector threshold {cfg[0]}, base {float(cfg[1]):.1f} km from the last known point</h3>'
                          '<div class="tablewrap"><table><thead><tr><th>Policy</th><th>Missions</th><th>P(found, 3 h)</th>'
                          '<th>Believed searched</th><th>Cost (min)</th><th>Lost</th><th>km under / above</th>'
                          '<th>False chips</th><th>Backlog at end</th></tr></thead><tbody>' + "".join(trs) + "</tbody></table></div>")
        b2_html = ('<p class="lede">Cost = time to a human-confirmed find (3 h if not found) + 600 s per drone lost. '
                   '"Believed searched" is the base’s own estimate of probability mass cleared. Comms baselines '
                   '(connected / rendezvous / returnrule) run at default settings, not yet tuned.</p>' + "".join(blocks))

    # ---- world checks
    wc_html = '<p class="empty">Run <code>make checks</code>.</p>'
    tiles = ""
    if wc:
        A, B = wc["airframe"]["A"], wc["airframe"]["B"]
        sites = [s for s in wc["sites"] if "error" not in s and s.get("links")]
        vs = [s["vsafe_p10_50_90"][1] for s in sites]
        tiles = (f'<div class="tiles">'
                 f'<div class="tile"><span class="k">Hover endurance, A / B</span><span class="v">{A["endurance_hover_min"]:.1f} / {B["endurance_hover_min"]:.1f} min</span><span class="s">target 14.5 / 21.8 (datasheet arithmetic)</span></div>'
                 f'<div class="tile"><span class="k">Hover power, A</span><span class="v">{A["P_hover_W"]:.0f} W</span><span class="s">1–3 m/s costs ≈ hover power</span></div>'
                 f'<div class="tile"><span class="k">Braking-rule safe speed, forest median</span><span class="v">{min(vs):.1f}–{max(vs):.1f} m/s</span><span class="s">measured flights 1.4–2.9 m/s (ForVis)</span></div>'
                 f'<div class="tile"><span class="k">Latency, detector on / off</span><span class="v">{wc["latency"]["det_on"]*1000:.0f} / {wc["latency"]["det_off"]*1000:.0f} ms</span><span class="s">owner #21: load raises latency</span></div>'
                 '</div>')
        trs = "".join(f"<tr><td>{esc(s['site'])}</td><td>{s['forest_share']:.2f}</td><td>{s['stems_ha_p50']:.0f}</td>"
                      f"<td>{s['vsafe_p10_50_90'][0]:.1f} / {s['vsafe_p10_50_90'][1]:.1f} / {s['vsafe_p10_50_90'][2]:.1f}</td>"
                      f"<td>{s['vis_above_p50']:.2f}</td></tr>" for s in sites)
        missing = [s["site"] for s in wc["sites"] if "error" in s]
        wc_html = ('<div class="pair"><figure><figcaption>Searcher ↔ searcher, both 5 m under canopy: P(link up)</figcaption>'
                   + link_chart(sites, "searcher-searcher") + '</figure><figure><figcaption>Searcher under canopy → relay 15 m above canopy</figcaption>'
                   + link_chart(sites, "searcher-relay") + '</figure></div>'
                   '<p class="legend"><span class="sw s1"></span>HaLow (MM8108) <span class="sw s2"></span>LoRa (SX1262), one line per dev site</p>'
                   '<div class="tablewrap"><table><thead><tr><th>Site</th><th>Forest share</th><th>Stems/ha (median)</th>'
                   '<th>v_safe p10 / p50 / p90 (m/s)</th><th>Visible fraction from above</th></tr></thead><tbody>' + trs + "</tbody></table></div>"
                   + (f'<p class="muted">No CHM on disk for: {esc(", ".join(missing))}.</p>' if missing else ""))

    # ---- detector
    det_html = '<p class="empty">Detector fit pending.</p>'
    if dj:
        trs = []
        for m in ("thermal", "rgb"):
            for st in dj["site_spread"][m]:
                if "1280" in st["site"] or "1920" in st["site"]:
                    continue
                trs.append(f"<tr><td>{m}</td><td>{esc(st['site'])}</td><td>{st['persons']}</td>"
                           f"<td>{st['recall']:.2f}</td><td>{st['fa_per_frame']:.3f}</td></tr>")
        det_html = ('<p class="lede">YOLO11s at threshold 0.25, one frame per look, 640-px input. Thermal fine-tuned on HIT-UAV, '
                    'tested on data it never saw (AOS, WiSARD). RGB is off-the-shelf COCO weights. Thermal is the above-canopy '
                    'sensor: off-the-shelf RGB almost never fires on people seen from above.</p>'
                    '<div class="tablewrap"><table><thead><tr><th>Camera</th><th>Test set</th><th>People</th><th>Recall / frame</th>'
                    '<th>False alarms / frame</th></tr></thead><tbody>' + "".join(trs) + "</tbody></table></div>")

    # ---- false-alarm load
    fa_html = '<p class="empty">Not run yet.</p>'
    if fa:
        groups = {}
        for a in fa:
            groups.setdefault((a["thr"], a["prio"], a["persist"]), []).append(a)
        trs = "".join(
            f"<tr><td>{k[0]}</td><td>{'P(true)' if k[1] == 'True' else 'first in, first out'}</td><td>{k[2]}</td><td>{len(v)}</td>"
            f"<td>{np.mean([int(a['dets_false']) for a in v]):.0f}</td><td>{np.mean([int(a['backlog']) for a in v]):.0f}</td>"
            f"<td>{np.mean([int(a['fd']) for a in v]):.1f}</td><td>{np.mean([a['found'] == 'True' for a in v]):.2f}</td></tr>"
            for k, v in groups.items())
        fa_html = ('<p class="lede">One reviewer clears about 144 chips an hour (25 s each). False chips reaching the base in a 1 h, '
                   '3-searcher mission (rollout + relay, E1a, seeds 1001–1003, onboard 2-hit confirmation within 5 looks):</p>'
                   '<div class="tablewrap"><table><thead><tr><th>Threshold</th><th>Review order</th><th>P_PERSIST</th><th>Missions</th>'
                   '<th>False chips / h</th><th>Backlog at 1 h</th><th>False dispatches</th><th>Found</th></tr></thead><tbody>'
                   + trs + '</tbody></table></div>')
    if dc:
        groups = {}
        for a in dc:
            groups.setdefault((a["thr"], a["pol"]), []).append(a)
        trs = "".join(
            f"<tr><td>{k[0]}</td><td>{esc(k[1])}</td><td>{len(v)}</td><td>{np.mean([a['found'] for a in v]):.2f}</td>"
            f"<td>{np.mean([a['believed_pod'] for a in v]):.2f}</td><td>{np.mean([a['dets_true'] for a in v]):.1f}</td>"
            f"<td>{np.mean([a['dets_false'] for a in v]):.0f}</td><td>{np.mean([a['km_u'] for a in v]):.1f} / {np.mean([a['km_a'] for a in v]):.1f}</td></tr>"
            for k, v in groups.items())
        fa_html += ('<p class="lede">After widening the tracker window to the in-view time (15 looks), 1 h, seeds 1000–1005. '
                    '"Believed searched" is the base’s own estimate of probability mass cleared; compare it with the found rate.</p>'
                    '<div class="tablewrap"><table><thead><tr><th>Threshold</th><th>Policy</th><th>Missions</th><th>Found, 1 h</th>'
                    '<th>Believed searched</th><th>True chips</th><th>False chips</th><th>km under / above</th></tr></thead><tbody>'
                    + trs + '</tbody></table></div>')

    # ---- calibration (planner vs truth, one pass)
    cal = rd_csv("calib_pod.csv")
    cal_html = '<p class="empty">No calibration run yet (<code>results/scripts/calib_pod.py</code>).</p>'
    if cal:
        trs = []
        for (b, o, th) in dict.fromkeys((a["band"], a["off"], a["thermal"]) for a in cal):
            x = [a for a in cal if (a["band"], a["off"], a["thermal"]) == (b, o, th)]
            t = np.mean([int(a["found"]) for a in x]); se = 1.96 * (max(t * (1 - t), 1e-4) / len(x)) ** 0.5
            m = np.mean([float(a["model"]) for a in x]); lg = np.mean([float(a["log"]) for a in x])
            ok = abs(m - t) <= max(se, 0.01)
            off = f"U(0, {-float(o):.0f} m)" if float(o) < 0 else f"{float(o):.0f} m"
            trs.append(f"<tr><td>{b}</td><td>{off}</td><td>{th}</td><td>{len(x)}</td><td>{t:.3f} <span class='muted'>± {se:.3f}</span></td>"
                       f"<td>{m:.3f}</td><td>{lg:.3f}</td><td>{'within CI' if ok else '<b>outside CI</b>'}</td></tr>")
        cal_html = ('<p class="lede">One straight pass past a planted, stationary person in a forest cell. Truth is the engine (ray geometry, per-stand crown extinction, correlated looks, 2-hit tracker). '
                    'Model is the planner’s lateral pass POD; log is what the team’s belief credits (cell-averaged, so compare it on the random-offset rows). Calm day, forced contrast class.</p>'
                    '<div class="tablewrap"><table><thead><tr><th>Band</th><th>Offset</th><th>Contrast</th><th>Passes</th><th>Truth</th><th>Model</th><th>Log</th><th>Model vs truth</th></tr></thead><tbody>'
                    + "".join(trs) + "</tbody></table></div>")

    # ---- tuning progress (equal-budget CMA-ES)
    tdir = os.path.join(R, "tune", "frozen")
    tune_html = '<p class="empty">Tuning not started (<code>results/scripts/tune_rule.py</code>).</p>'
    if os.path.isdir(tdir):
        trs = []
        for pol in ["rule", "connected", "rendezvous", "returnrule", "mow_under", "mow_above"]:
            f = os.path.join(tdir, f"{pol}.jsonl")
            if not os.path.exists(f):
                continue
            H = [json.loads(l) for l in open(f)]
            if not H:
                continue
            d0 = H[0].get("default_eval") or {}
            last = H[-1]["mean_eval"]; best = min(H, key=lambda h: h["mean_eval"]["cost"])
            trs.append(f"<tr><td>{pol}</td><td>{len(H)}</td><td>{d0.get('cost', float('nan')) / 60:.0f} min · {d0.get('found', float('nan')):.2f}</td>"
                       f"<td>{last['cost'] / 60:.0f} min · {last['found']:.2f} · {last['lost']:.2f}</td>"
                       f"<td>{best['mean_eval']['cost'] / 60:.0f} min (gen {best['gen']})</td><td>{H[-1]['sigma']:.3f}</td></tr>")
        if trs:
            tune_html = ('<p class="lede">Each family gets the same budget: generations × 13 candidates × the same seed block per generation (new block each generation), '
                         'over 6 dev forests, base at the IPP or 1.5 km away, conditions drawn per mission. Cost = minutes to a human-confirmed find (3 h cap) + 10 min per drone lost. '
                         'Per-generation numbers are noisy (48 missions); the final comparison is a separate held-out-seed evaluation.</p>'
                         '<div class="tablewrap"><table><thead><tr><th>Family</th><th>Generations</th><th>Hand-set (gen 0): cost · found</th>'
                         '<th>Current mean: cost · found · lost</th><th>Best mean so far</th><th>σ</th></tr></thead><tbody>' + "".join(trs) + "</tbody></table></div>")


    # ---- push status
    st = rd_json("status.json")
    push_html = '<p class="empty">No status file.</p>'
    if st:
        trs = "".join(f"<tr><td>{esc(a)}</td><td style='white-space:normal'>{esc(b)}</td><td>{esc(c)}</td></tr>" for a, b, c in st["milestones"])
        push_html = (f'<p class="lede">Status as of {esc(st["updated"])}. {esc(st.get("spend", ""))}</p>'
                     '<div class="tablewrap"><table><thead><tr><th>Item</th><th>What</th><th>State</th></tr></thead><tbody>' + trs + '</tbody></table></div>')

    # ---- headroom (n4: team size, radio oracles, relay vs searcher)
    n4 = rd_csv(os.path.join("diag", "n4.csv"))
    head_html = '<p class="empty">No headroom run.</p>'
    if n4:
        cells = list(dict.fromkeys(a["cell"] for a in n4))
        by = {c: {a["seed"]: a for a in n4 if a["cell"] == c} for c in cells}
        ref = "N4R0:real:1"
        rows, trs = [], []
        for c in cells:
            x = list(by[c].values())
            pos = np.array([float(a["pos_T"]) for a in x]); f = np.array([int(a["found"]) for a in x])
            d = ""
            if c != ref and ref in by:
                common = sorted(set(by[c]) & set(by[ref]))
                dd = np.array([float(by[c][k]["pos_T"]) - float(by[ref][k]["pos_T"]) for k in common])
                d = f"{dd.mean():+.4f} <span class='muted'>± {1.96 * dd.std(ddof=1) / len(dd) ** .5:.4f}</span>"
            lab = c.replace(":1", "").replace("R0", "+0").replace("R2", "+2").replace("N", "")
            rows.append((lab, pos.mean(), pos.mean() - 1.96 * pos.std(ddof=1) / len(pos) ** .5, pos.mean() + 1.96 * pos.std(ddof=1) / len(pos) ** .5))
            trs.append(f"<tr><td>{esc(lab)}</td><td>{len(x)}</td><td>{pos.mean():.3f}</td><td>{d}</td><td>{f.mean():.3f}</td>"
                       f"<td>{np.mean([int(a['lost']) for a in x]):.2f}</td></tr>")
        head_html = ('<p class="lede">Hand-set rule, 3 h, 6 dev forests, paired seeds. POS = probability mass the flown passes '
                     'actually cleared under the true prior (low variance); found is the noisy end metric. "perfect" and "none" are radio '
                     'oracles for diagnosis only. Links barely bind: 12–15 min packs make every drone a data mule, so planning gain must '
                     'come from allocation.</p>'
                     f'<figure><figcaption>Final POS by team and radio (95 % CI)</figcaption>{bars(rows, "POS", lambda v: f"{v:.3f}", max(r[3] for r in rows) * 1.15)}</figure>'
                     '<div class="tablewrap"><table><thead><tr><th>Team : radio</th><th>Missions</th><th>POS</th><th>POS − 4+0 real (paired)</th>'
                     '<th>Found</th><th>Lost</th></tr></thead><tbody>' + "".join(trs) + '</tbody></table></div>')

    # ---- regime sweep (blank missions)
    import glob
    sw = []
    for f in sorted(glob.glob(os.path.join(R, "diag", "sweep_*of*.csv"))):
        sw += list(csv.DictReader(open(f)))
    sweep_html = '<p class="empty">Regime sweep running on the rented box (team 2–16 searchers, 3 and 6 h, six policies, 96 seeds); results land here.</p>'
    if sw:
        pols = list(dict.fromkeys(a["pol"] for a in sw))
        regs = sorted(set((a["team"], a["hours"]) for a in sw), key=lambda t: (float(t[1]), t[0]))
        hdr = "".join(f"<th>{esc(p)}</th>" for p in pols)
        trs = []
        for rg in regs:
            ref = {a["seed"]: float(a["pos_T"]) for a in sw if (a["team"], a["hours"]) == rg and a["pol"] == "rule"}
            tds = []
            for p in pols:
                x = {a["seed"]: float(a["pos_T"]) for a in sw if (a["team"], a["hours"]) == rg and a["pol"] == p}
                if not x:
                    tds.append("<td>–</td>"); continue
                m = np.mean(list(x.values()))
                ks = sorted(set(x) & set(ref))
                if p != "rule" and len(ks) > 2:
                    dd = np.array([x[k] - ref[k] for k in ks])
                    tds.append(f"<td>{m:.3f} <span class='muted'>{dd.mean():+.3f}±{1.96 * dd.std(ddof=1) / len(ks) ** .5:.3f}</span></td>")
                else:
                    tds.append(f"<td>{m:.3f} <span class='muted'>n {len(x)}</span></td>")
            trs.append(f"<tr><td>{esc(rg[0])}, {float(rg[1]):.0f} h</td>" + "".join(tds) + "</tr>")
        sweep_html = ('<p class="lede">Blank missions (no subject, so no early stop): final POS of the flown passes under the true prior. '
                      'Grey = paired difference vs the rule ± 95 %. Policies at default settings (untuned), so this chooses regimes, not winners.</p>'
                      f'<div class="tablewrap"><table><thead><tr><th>Team, horizon</th>{hdr}</tr></thead><tbody>' + "".join(trs) + '</tbody></table></div>')

    det_pill = ('<span class="pill ok">detector fitted</span>' if det_fitted else
                '<span class="pill warn">detector: placeholder coefficients, numbers not reportable</span>')
    page = f"""<title>optsearch Dev Board</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Sans+Condensed:wght@500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: one reading column; status strip, then component checks, then benchmarks. Instrument-panel restraint. */
:root {{
  --bg: #f3f5f2; --panel: #ffffff; --fg: #18211c; --muted: #5d6b63; --line: #d9dfd9;
  --accent: #1f6b52; --accent2: #b5651d; --band: rgba(181,101,29,.12);
  --ok: #2c7a4b; --warn: #a15c07; --warnbg: #fbecd6; --okbg: #dcefe2;
  --f-head: "IBM Plex Sans Condensed", "Arial Narrow", sans-serif;
  --f-body: "IBM Plex Sans", system-ui, sans-serif; --f-mono: "IBM Plex Mono", ui-monospace, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg: #121815; --panel: #19211d; --fg: #e3ebe5; --muted: #93a39a; --line: #2c3832;
  --accent: #5cc29a; --accent2: #e3a35f; --band: rgba(227,163,95,.14);
  --ok: #6fd39a; --warn: #f0b562; --warnbg: #3a2b14; --okbg: #183427; color-scheme: dark; }} }}
:root[data-theme="dark"] {{
  --bg: #121815; --panel: #19211d; --fg: #e3ebe5; --muted: #93a39a; --line: #2c3832;
  --accent: #5cc29a; --accent2: #e3a35f; --band: rgba(227,163,95,.14);
  --ok: #6fd39a; --warn: #f0b562; --warnbg: #3a2b14; --okbg: #183427; color-scheme: dark; }}
body {{ background: var(--bg); color: var(--fg); font-family: var(--f-body); font-size: 15px; line-height: 1.5; }}
.wrap {{ max-width: 1080px; margin: 0 auto; padding-block: 28px 56px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  display: grid; gap: 28px; }}
header {{ display: grid; gap: 10px; }}
h1 {{ font-family: var(--f-head); font-weight: 600; font-size: 1.9rem; margin: 0; letter-spacing: .01em; text-wrap: balance; }}
h2 {{ font-family: var(--f-head); font-weight: 600; font-size: 1.25rem; margin: 0; }}
h3 {{ font-family: var(--f-head); font-weight: 500; font-size: 1rem; margin: 8px 0 0; color: var(--muted); }}
.sub {{ color: var(--muted); max-width: 70ch; margin: 0; }}
.status {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.pill {{ font-family: var(--f-mono); font-size: .78rem; padding: 3px 9px; border-radius: 999px; border: 1px solid var(--line); }}
.pill.warn {{ background: var(--warnbg); color: var(--warn); border-color: transparent; }}
.pill.ok {{ background: var(--okbg); color: var(--ok); border-color: transparent; }}
section {{ background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: 20px; display: grid; gap: 14px; min-width: 0; }}
.eyebrow {{ font-family: var(--f-mono); font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); }}
.lede {{ margin: 0; max-width: 72ch; }}
.tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
.tile {{ display: grid; gap: 2px; padding: 12px 14px; border-left: 3px solid var(--accent); background: var(--bg); }}
.tile .k {{ font-size: .8rem; color: var(--muted); }}
.tile .v {{ font-family: var(--f-mono); font-size: 1.2rem; font-variant-numeric: tabular-nums; }}
.tile .s {{ font-size: .78rem; color: var(--muted); }}
.pair {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 18px; }}
figure {{ margin: 0; min-width: 0; }}
figcaption {{ font-size: .85rem; color: var(--muted); margin-bottom: 6px; }}
.chart {{ width: 100%; height: auto; display: block; }}
.chart .grid {{ stroke: var(--line); stroke-width: 1; }}
.chart .tick {{ fill: var(--muted); font: 11px var(--f-mono); }}
.chart .lab {{ fill: var(--fg); font: 12px var(--f-body); }}
.chart .val {{ fill: var(--fg); font: 12px var(--f-mono); }}
.chart .bar {{ fill: var(--accent); }}
.chart .ci {{ stroke: var(--fg); stroke-width: 1.5; }}
.chart .band {{ fill: var(--band); }}
.chart .line {{ fill: none; stroke-width: 1.6; opacity: .8; }}
.chart .s1 {{ stroke: var(--accent); }} .chart .s2 {{ stroke: var(--accent2); }}
.legend {{ font-size: .82rem; color: var(--muted); margin: 0; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
.sw {{ display: inline-block; width: 16px; height: 3px; }} .sw.s1 {{ background: var(--accent); }} .sw.s2 {{ background: var(--accent2); }}
.tablewrap {{ overflow-x: auto; }}
table {{ border-collapse: collapse; width: 100%; font-size: .88rem; font-variant-numeric: tabular-nums; }}
th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }}
th {{ font-weight: 500; color: var(--muted); font-size: .8rem; }}
td:not(:first-child) {{ font-family: var(--f-mono); font-size: .84rem; }}
.muted {{ color: var(--muted); }}
.empty {{ color: var(--muted); font-style: italic; margin: 0; }}
code {{ font-family: var(--f-mono); font-size: .85em; }}
ul.plain {{ margin: 0; padding-left: 18px; display: grid; gap: 4px; max-width: 80ch; }}
</style>
<div class="wrap">
<header>
  <div class="eyebrow">optsearch · world finish → paper-world-v1 · updated {now}</div>
  <h1>GPS-denied searchers under the canopy, relays above it</h1>
  <p class="sub">Development numbers on the six forest dev sites, for engineering decisions. Paper numbers will come from held-out forests after the last change.</p>
  <div class="status">{det_pill}<span class="pill">airframe A from datasheets</span><span class="pill">radio: HaLow MM8108 / LoRa SX1262</span><span class="pill">hazard from Karhunen 2025 foliage contacts</span><span class="pill">prior vs YOSAR fixed</span><span class="pill">crown κ 0.12 /m (AOS-calibrated)</span><span class="pill">world settled 12-06: conditions, logistics, wind</span><span class="pill">belief calibrated vs truth</span></div>
</header>
<section>
  <div class="eyebrow">Push · world freeze, method, paper</div>
  <h2>Where tonight stands</h2>
  {push_html}
</section>
<section>
  <div class="eyebrow">Headroom · what limits the team</div>
  <h2>Team size, radio oracles, relay versus searcher</h2>
  {head_html}
</section>
<section>
  <div class="eyebrow">Regime sweep · where policies separate</div>
  <h2>Difficulty sweep</h2>
  {sweep_html}
</section>
<section>
  <div class="eyebrow">World · component checks against measured targets</div>
  <h2>Platform, flight and radio</h2>
  {tiles}
  {wc_html}
</section>
<section>
  <div class="eyebrow">Belief · calibration harness</div>
  <h2>Does the planner believe what the world does?</h2>
  {cal_html}
</section>
<section>
  <div class="eyebrow">Detection · det_model_v1 (public imagery, held-out tests)</div>
  <h2>What the camera actually sees</h2>
  {det_html}
</section>
<section>
  <div class="eyebrow">Review load · detection-aware search</div>
  <h2>False alarms against one human reviewer</h2>
  {fa_html}
</section>
<section>
  <div class="eyebrow">Benchmark B1 · owner #20</div>
  <h2>Weak glimpse, then lost link</h2>
  <p class="lede">Two searchers fly separate under-canopy routes. One passes a concealed person at a spot with no link to the base. The four fixed responses each trade delivery speed against evidence quality (human review passes one chip 69 % of the time). The planner chooses per glimpse from P(real), predicted links and expected chips.</p>
  <p class="muted">det_model_v1 with track confirmation and per-pass look correlation, 100 seeds per arm (crown κ 0.25, before recalibration).</p>
  {b1_html}
</section>
<section>
  <div class="eyebrow">Benchmark B2 · team search</div>
  <h2>3 searchers + 1 relay or anchor, 3 hours</h2>
  {b2_html}
</section>
<section>
  <div class="eyebrow">Tuned rule · redirect step 4</div>
  <h2>Equal-budget tuning of the rule and every baseline</h2>
  {tune_html}
</section>
<section>
  <div class="eyebrow">Known gaps</div>
  <h2>What is not yet real</h2>
  <ul class="plain">
    <li>Loss/abort hazard now from Karhunen 2025 (2e-3 /m at 2 m/s, lost share 0.083); held-out forests being built for finals.</li>
    <li>B2 table above is the pre-settlement world (no conditions, logistics or wind; old look log) with 24 seeds: it cannot rank policies. Tuned, settled-world evaluation with ≥ 200 seeds replaces it.</li>
    <li>RGB false-alarm persistence (0.1) is assumed; thermal is measured on AOS sequences.</li>
    <li>Loss hazard level, climb hazard (2.5e-3/transit) and crash share (0.3) have no direct source; swept.</li>
    <li>Responsive-to-drone subjects: base share 0 (no data); swept to 0.44.</li>
    <li>Wind uses a Weibull fitted to ERA5's global land share; per-site ERA5 is better. Thermal contrast class edges (5 K / 2 K) and sunlit crown excess are unsourced; swept.</li>
    <li>Rollout's internal model ignores waits for charged packs and uses a constant cost-to-go past 30 min (learned value is the distillation step).</li>
    <li>Stem density uses Reineke's rule with an assumed relative density; understorey density has no source.</li>
  </ul>
</section>
</div>
"""
    out = os.path.join(R, "dashboard.html")
    open(out, "w").write(page)
    print("wrote", out)


if __name__ == "__main__":
    main()
