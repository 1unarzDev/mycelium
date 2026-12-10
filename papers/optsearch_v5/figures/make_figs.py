"""Figures and result values for papers/optsearch_v5.

Reads result CSVs from the repo and writes PDFs into this directory, plus ../results_values.tex (\\defresult{key}{value})
when held-out final results exist. Run from anywhere:

    ~/.cache/optsearch-venv/bin/python papers/optsearch_v5/figures/make_figs.py [--source auto|final|dev]

Sources
  final : results/final/*.csv   (eval_final.py, held-out forests after the method freeze). Writes results_values.tex.
  dev   : results/diag/*.csv    (diag_value.py, development forests). Figures only, stamped "DEVELOPMENT DATA";
          values go to figures/dev_values.tex, which main.tex never loads (pipeline test only).
  auto  : final if results/final has mission rows, else dev.
Always: results/calib_pod.csv -> calib.pdf.

Expected mission-row schema (the diag_value.py schema; eval_final.py is expected to keep it):
  cell or policy, seed, site, remote, found, T, lost, false_dispatch, t_det, [p_out], [pos_T], [etd_rb], [bound]
`cell` is "<team>:<comm>:<fa>[:opts]" (diag) or a policy name (final). Keys are documented in ../results_keys.md.
"""
import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(PAPER))
H = 10800.0

# categorical slots (validated reference palette, light mode), fixed order
C = C_ = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.size": 8, "font.family": "STIXGeneral", "mathtext.fontset": "stix", "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 1.5,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
COLW = 3.45  # IEEE column width in inches


def read_rows(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            for r in csv.DictReader(f):
                r["_file"] = os.path.basename(p)
                rows.append(r)
    return rows


def fnum(x, default=float("nan")):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def group(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[r.get(key) or r.get("cell") or r.get("policy")].append(r)
    return g


def pfound_adj(r):
    """found x (1 - p_out) when p_out is recorded (SOURCES: P(found) reported x (1 - p_out))."""
    return int(r["found"]) * (1.0 - fnum(r.get("p_out"), 0.0))


def prop_ci(v):
    v = np.asarray(v, float)
    n = len(v)
    m = v.mean()
    se = math.sqrt(max(m * (1 - m), 1e-12) / n) if set(np.unique(v)) <= {0.0, 1.0} else v.std(ddof=1) / math.sqrt(n)
    return m, 1.96 * se, n


def paired(a_rows, b_rows, f):
    """paired difference mean(f(a) - f(b)) over common (site, seed); 95 % CI = mean +/- 1.96 paired SE (W17 method)."""
    ka = {(r["site"], r["seed"]): f(r) for r in a_rows}
    kb = {(r["site"], r["seed"]): f(r) for r in b_rows}
    common = sorted(set(ka) & set(kb))
    if len(common) < 2:
        return None
    d = np.array([ka[k] - kb[k] for k in common])
    se = d.std(ddof=1) / math.sqrt(len(d))
    return d.mean(), d.mean() - 1.96 * se, d.mean() + 1.96 * se, len(d)


def stamp(ax, dev):
    if dev:
        ax.text(1.0, 1.01, "DEVELOPMENT DATA (dev forests, hand-set rule)", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=5.5, color="#cc1111", fontweight="bold")


def team_order(label):
    """sort teams by (searchers + relays, relays, extra options)."""
    head = label.split()[0]
    try:
        ns, nr = (int(x) for x in head.split("+"))
    except ValueError:
        return (99, 0, label)
    return (ns + nr, nr, label)


# ------------------------------------------------------------------------------------------------ figures
def fig_pfound(groups, out, dev, labels=None):
    fig, ax = plt.subplots(figsize=(COLW, 2.2))
    t = np.linspace(0, H, 361)
    for k, (name, rows) in enumerate(groups.items()):
        if k >= len(C):
            break
        T = np.array([fnum(r["T"]) if int(r["found"]) else np.inf for r in rows])
        w = np.array([1.0 - fnum(r.get("p_out"), 0.0) for r in rows])
        y = np.array([(w * (T <= x)).sum() / len(rows) for x in t])
        ax.step(t / 3600, y, where="post", color=C[k], label=(labels or {}).get(name, name))
    bnd = [r for rows in groups.values() for r in rows if r.get("bound") not in (None, "")]
    if bnd:
        ax.axhline(np.mean([fnum(r["bound"]) for r in bnd]), color=INK2, ls="--", lw=1, label="coverage bound")
    ax.set_xlabel("search clock $t$ (h)")
    ax.set_ylabel("$P$(found by $t$)")
    ax.set_xlim(0, H / 3600)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=6, loc="upper left", ncol=1)
    stamp(ax, dev)
    fig.savefig(out)
    plt.close(fig)


def fig_brackets(teams, out, dev):
    """teams: {team label: {arm: rows}} with arms in ARMS."""
    arms = [("real", "real radio"), ("perfect", "perfect comms"), ("none", "no comms"), ("fa0", "no false alarms")]
    fig, ax = plt.subplots(figsize=(COLW, 2.2))
    tl = sorted((t for t in teams if len(teams[t]) >= 2), key=team_order)
    wbar = 0.8 / len(arms)
    for a, (arm, lab) in enumerate(arms):
        xs, ys, es = [], [], []
        for i, team in enumerate(tl):
            rows = teams[team].get(arm)
            if not rows:
                continue
            m, e, n = prop_ci([pfound_adj(r) for r in rows])
            xs.append(i - 0.4 + wbar * (a + 0.5)); ys.append(m); es.append(e)
        if xs:
            ax.bar(xs, ys, width=wbar * 0.9, color=C[a], label=lab, zorder=2)
            ax.errorbar(xs, ys, yerr=es, fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5, zorder=3)
    ax.set_xticks(range(len(tl)))
    ax.set_xticklabels([t.replace(" ", "\n", 1) + f"\nn={max(len(v) for v in teams[t].values())}" for t in tl],
                       fontsize=6.5)
    ax.set_ylabel("$P$(found within 3 h)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=6, ncol=2, loc="upper left")
    stamp(ax, dev)
    fig.savefig(out)
    plt.close(fig)


def fig_regime(teams, out, dev):
    """bracket widths with paired bootstrap CIs per regime: perfect - none, perfect - real."""
    f = pfound_adj
    items = []
    for team in sorted(teams, key=team_order):
        arms = teams[team]
        for (a, b, lab, col) in [("perfect", "none", "perfect $-$ none", C[0]), ("perfect", "real", "perfect $-$ real", C[1])]:
            if arms.get(a) and arms.get(b):
                d = paired(arms[a], arms[b], f)
                if d:
                    items.append((team, lab, col, d))
    fig, ax = plt.subplots(figsize=(COLW, 0.35 + 0.22 * max(len(items), 1)))
    ylab = []
    for i, (team, lab, col, (m, lo, hi, n)) in enumerate(items):
        ax.plot([lo, hi], [i, i], color=col, lw=1.5)
        ax.plot([m], [i], "o", color=col, ms=4.5, mec="white", mew=0.8)
        ylab.append(f"{team}: {lab} (n={n})")
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels(ylab, fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel("bracket width, $\\Delta P$(found within 3 h), paired 95 % CI")
    ax.grid(axis="y", visible=False)
    stamp(ax, dev)
    fig.savefig(out)
    plt.close(fig)


def fig_calib(path, out):
    rows = read_rows([path])
    g = defaultdict(list)
    for r in rows:
        g[(r["band"], r["thermal"], fnum(r["off"]))].append(r)
    fig, axs = plt.subplots(1, 2, figsize=(COLW, 1.75), sharey=True)
    for ax, band in zip(axs, ["under", "above"]):
        for k, th in enumerate(["good", "poor"]):
            offs = sorted(o for (b, t, o) in g if b == band and t == th and o >= 0)
            if not offs:
                continue
            tr = [prop_ci([int(r["found"]) for r in g[(band, th, o)]]) for o in offs]
            mo = [np.mean([fnum(r["model"]) for r in g[(band, th, o)]]) for o in offs]
            ax.errorbar(offs, [x[0] for x in tr], yerr=[x[1] for x in tr], fmt="o", ms=3.5, color=C[k],
                        elinewidth=0.8, capsize=1.5, label=f"truth, {th} contrast")
            ax.plot(offs, mo, "-", color=C[k], lw=1.0, alpha=0.8, label=f"planner model, {th}")
        ax.set_title(f"{band} canopy", fontsize=7.5)
        ax.set_xlabel("lateral offset (m)")
    axs[0].set_ylabel("$P$(confirmed track), one pass")
    axs[0].set_ylim(-0.03, 1.05)
    axs[1].legend(fontsize=5.5, loc="upper right")
    fig.savefig(out)
    plt.close(fig)


def calib_table(path, out, dev=True):
    """LaTeX rows for Table II (planner vs truth) from results/calib_pod.csv. Negative offsets = U(0, |off|)."""
    g = defaultdict(list)
    for r in read_rows([path]):
        g[(r["band"], r["thermal"], fnum(r["off"]))].append(r)
    wrap = (lambda x: f"\\devnum{{{x}}}") if dev else (lambda x: x)

    def row(band, th, off, label, log=False):
        rs = g.get((band, th, off))
        if not rs:
            return ""
        m, e, n = prop_ci([int(r["found"]) for r in rs])
        mo = np.mean([fnum(r["model"]) for r in rs])
        lg = wrap(f"{np.mean([fnum(r['log']) for r in rs]):.3f}") if log else "--"
        return f"{band} & {label} & {wrap(f'{m:.3f} $\\pm$ {e:.3f}')} & {wrap(f'{mo:.3f}')} & {lg} \\\\\n"
    s = ""
    for off in (0.0, 5.0, 10.0, 20.0):
        s += row("under", "good", off, f"{off:.0f}\\,m")
    s += row("under", "poor", 10.0, "10\\,m, poor contrast")
    s += row("under", "good", -45.0, "U(0, 45\\,m)", log=True)
    s += row("under", "poor", -45.0, "U(0, 45\\,m), poor", log=True)
    for off in (0.0, 5.0, 10.0):
        s += row("above", "good", off, f"{off:.0f}\\,m")
    s += row("above", "good", -20.0, "U(0, 20\\,m)", log=True)
    poor = [k for k in g if k[0] == "above" and k[1] == "poor"]
    if poor:
        mx = max(prop_ci([int(r["found"]) for r in g[k]])[0] for k in poor)
        mm = max(np.mean([fnum(r["model"]) for r in g[k]]) for k in poor)
        s += f"above & any, poor contrast & {wrap(f'$\\le$ {mx:.3f}')} & {wrap(f'$\\le$ {mm:.3f}')} & -- \\\\\n"
    n = len(next(iter(g.values())))
    with open(out, "w") as f:
        f.write(f"% generated by make_figs.py from results/calib_pod.csv ({n} passes per row)\n"
                "\\begin{tabular}{@{}llccc@{}}\n\\toprule\n"
                "band & offset & truth $\\pm$ 95\\% & model & belief \\\\\n\\midrule\n"
                + s + "\\bottomrule\n\\end{tabular}\n")


# ------------------------------------------------------------------------------------------------ values
POLICIES = ["ro_roles", "rule", "connected", "rendezvous", "returnrule", "mow_under", "mow_above"]
LABELS = {"ro_roles": "rollout over roles", "rule": "GreedyRate", "connected": "Connected", "rendezvous": "Rendezvous",
          "returnrule": "ReturnRule", "mow_under": "mow under", "mow_above": "mow above"}


def set_method(base):
    """the finals' method is ro_roles@<base> (ro_roles when the base is the rule): curves in that order."""
    global POLICIES
    m = "ro_roles" if base == "rule" else f"ro_roles@{base}"
    LABELS[m] = "rollout over roles"
    POLICIES = [m] + [p for p in ["rule", "connected", "rendezvous", "returnrule", "mow_under", "mow_above"]]


def fmt_p(m, e):
    return f"{m:.3f} $\\pm$ {e:.3f}"


def load_final(tagdir):
    """eval_final.py outputs: missions.csv, table.csv, curves.json, summary.json, config_*.json."""
    D = dict(dir=tagdir)
    D["missions"] = read_rows([os.path.join(tagdir, "missions.csv")])
    for r in D["missions"]:
        r["policy"] = r.get("pol")
    D["table"] = read_rows([os.path.join(tagdir, "table.csv")]) if os.path.exists(os.path.join(tagdir, "table.csv")) else []
    D["curves"] = json.load(open(os.path.join(tagdir, "curves.json"))) if os.path.exists(os.path.join(tagdir, "curves.json")) else {}
    D["summary"] = json.load(open(os.path.join(tagdir, "summary.json"))) if os.path.exists(os.path.join(tagdir, "summary.json")) else {}
    D["regimes"] = {}
    for c in sorted(glob.glob(os.path.join(tagdir, "config_*.json"))):
        D["regimes"].update(json.load(open(c)).get("regimes", {}))
    return D


def tget(table, regime, pol, metric):
    for r in table:
        if r["regime"] == regime and r["policy"] == pol and r["metric"] == metric:
            return r
    return None


def values_from_final(D, regime, ref="rule"):
    """\\defresult values for the main table (one regime). CI = +/- 1.96 SE; paired differences vs ref from table.csv
    (eval_final's paired SE over common seeds); rollout - best baseline recomputed from missions.csv the same way."""
    out = {}
    real = [r for r in D["missions"] if r["kind"] == "real" and r["regime"] == regime]
    g = group(real, "policy")
    out["eval.n_heldout_sites"] = str(len({r["site"] for r in real}))
    out["eval.n_seeds"] = str(len({r["seed"] for r in real}))

    def ms(pol, metric, scale=1.0, nd=3, ci=True):
        r = tget(D["table"], regime, pol, metric)
        if not r or r["mean"] in ("", "None"):
            return None
        m = float(r["mean"]) * scale
        if ci and r["se"] not in ("", "None"):
            return f"{m:.{nd}f} $\\pm$ {1.96 * float(r['se']) * scale:.{nd}f}"
        return f"{m:.{nd}f}"
    summ = D["summary"].get("summary", {}).get(regime, {})
    for p in POLICIES:
        if p not in g and not tget(D["table"], regime, p, "found_uncond"):
            continue
        for key, val in ((f"main.{p}.pfound", ms(p, "found_uncond")), (f"main.{p}.rmst", ms(p, "T_min", nd=1, ci=False)),
                         (f"main.{p}.tact", ms(p, "t_actionable_min_given_found", nd=1, ci=False)),
                         (f"main.{p}.lost", ms(p, "lost_real", nd=2, ci=False)),
                         (f"main.{p}.fd", ms(p, "false_dispatch", nd=1, ci=False))):
            if val is not None:
                out[key] = val
        lat = [fnum(r["t_actionable"]) - fnum(r["t_first_true_det"]) for r in g.get(p, [])
               if r.get("found") == "1" and r.get("t_actionable") not in (None, "", "None")
               and r.get("t_first_true_det") not in (None, "", "None")]
        if lat:
            out[f"main.{p}.lat"] = f"{np.median(lat):.0f}"
        pb = summ.get(p, {}).get("pos_over_bound_ratio_of_means")
        if pb is not None:
            out[f"main.{p}.posb"] = f"{pb:.2f}"
    for p, tag in (("rollout", "rollout_rule"),):
        for metric, key, nd in (("found_uncond", "pfound", 3), ("T_min", "rmst", 1)):
            r = tget(D["table"], regime, p, metric)
            if r and r.get("ref_diff") not in (None, "", "None") and r.get("ref_diff_se") not in (None, "", "None"):
                m, se = float(r["ref_diff"]), float(r["ref_diff_se"])
                out[f"diff.{tag}.{key}"] = f"{m:+.{nd}f} [{m - 1.96 * se:+.{nd}f}, {m + 1.96 * se:+.{nd}f}]"
    base = [p for p in ("connected", "rendezvous", "returnrule") if p in g]
    if "rollout" in g and base:
        best = max(base, key=lambda p: np.mean([pfound_adj(r) for r in g[p]]))
        out["main.best_baseline.name"] = {"connected": "Connected", "rendezvous": "Rendezvous", "returnrule": "ReturnRule"}[best]
        if f"main.{best}.pfound" in out:
            out["main.best_baseline.pfound"] = out[f"main.{best}.pfound"]
        for f, key, nd in ((pfound_adj, "pfound", 3), (lambda r: min(fnum(r["T"]), H) / 60, "rmst", 1)):
            d = paired(g["rollout"], g[best], f)
            if d:
                out[f"diff.rollout_best.{key}"] = f"{d[0]:+.{nd}f} [{d[1]:+.{nd}f}, {d[2]:+.{nd}f}]"
    return out


def final_teams(D):
    """oracle-bracket arms from regimes whose config sets comm (perfect / none / real), grouped by the rest of the
    config; arm rows are real missions (unconditional P(found) via pfound_adj)."""
    groups = defaultdict(dict)
    for rn, cfg in D["regimes"].items():
        key = json.dumps({k: v for k, v in cfg.items() if k not in ("comm", "name")}, sort_keys=True)
        groups[key][cfg.get("comm", "real")] = rn
    teams = {}
    for key, arms in groups.items():
        if len(arms) < 2:
            continue
        cfg = json.loads(key)
        ns, nr, na = (int(x or 0) for x in __import__("re").fullmatch(r"N(\d+)R(\d+)(?:A(\d+))?", cfg["team"]).groups())
        label = f"{ns}+{nr}" + (f"+{na}A" if na else "")
        if cfg.get("radio") == "lora":
            label += " LoRa"
        if isinstance(cfg.get("base"), list):
            label += f" base {cfg['base'][0] / 1000:.1f} km"
        teams[label] = {}
        for comm, rn in arms.items():
            rows = [r for r in D["missions"] if r["kind"] == "real" and r["regime"] == rn and r.get("pol") == "rule"]
            if rows:
                teams[label][comm] = rows
    return {t: a for t, a in teams.items() if len(a) >= 2}


def fig_pos_final(D, regime, out):
    """(a) blank-mission POS(t) per policy with the coverage bound; (b) unconditional P(found by t) (real)."""
    C = D["curves"].get(regime, {})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COLW, 1.9))
    for k, p in enumerate(POLICIES):
        cp = C.get("policies", {}).get(p)
        if not cp:
            continue
        if cp.get("pos_mean") and C.get("t"):
            a1.plot(np.array(C["t"][:len(cp["pos_mean"])]) / 3600, cp["pos_mean"], color=C_[k % len(C_)], lw=1.2,
                    label=LABELS.get(p, p))
        if cp.get("pfound_uncond_by_t"):
            a2.step(np.array(cp["t_real"]) / 3600, cp["pfound_uncond_by_t"], where="post", color=C_[k % len(C_)], lw=1.2)
    if C.get("bound_mean") and C.get("t"):
        a1.plot(np.array(C["t"][:len(C["bound_mean"])]) / 3600, C["bound_mean"], color=INK2, ls="--", lw=1,
                label="coverage bound")
    a1.set_ylabel("POS($t$), blank missions"); a2.set_ylabel("$P$(found by $t$)")
    for ax in (a1, a2):
        ax.set_xlabel("search clock $t$ (h)"); ax.set_ylim(bottom=0); ax.set_xlim(left=0)
    a1.legend(fontsize=5, loc="upper left")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(out)
    plt.close(fig)


def write_values(vals, path, header):
    with open(path, "w") as f:
        f.write(f"% generated by figures/make_figs.py — {header}. Do not edit by hand.\n")
        for k in sorted(vals):
            f.write(f"\\defresult{{{k}}}{{{vals[k]}}}\n")


# ------------------------------------------------------------------------------------------------ dev wiring
def dev_teams(diag):
    """oracle-bracket arms per team from diag_value.py cells (team:comm:fa[:opts])."""
    teams = defaultdict(dict)
    for cell, rows in group(diag, "cell").items():
        parts = cell.split(":")
        tm, comm, fa = parts[0], parts[1], parts[2]
        opts = parts[3] if len(parts) > 3 else ""
        label = {"N3": "3+1", "N12": "12+2"}.get(tm)
        if label is None:
            ns, nr = tm[1:].split("R")
            label = f"{ns}+{nr}"
        if opts:
            label += " " + opts.replace("far", "base 3 km").replace("+lora", ", LoRa")
            if "lora" in opts:
                continue  # one radio per bracket row; LoRa shown only in the final regime map
        arm = "fa0" if fa == "0" else comm
        teams[label][arm] = rows
    return dict(teams)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="auto", choices=["auto", "final", "dev"])
    ap.add_argument("--tag", default="final", help="results/final/<tag>/ written by eval_final.py")
    ap.add_argument("--final-dir", default=None, help="explicit eval_final output directory (overrides --tag)")
    ap.add_argument("--regime", default="fin_N3R1", help="regime for the main table and curves")
    ap.add_argument("--ref", default="rule", help="reference policy of the paired differences")
    ap.add_argument("--base", default="rule", help="base family B of the method ro_roles@B (paper_keys.py)")
    ap.add_argument("--fleet-dir", default=os.path.join(REPO, "results/fleet/study"), help="fleet_analyse.py output")
    ap.add_argument("--stress-dir", default=None, help="stress_suite.py held-out output dir (summary.json, rows.jsonl)")
    ap.add_argument("--calib-final", action="store_true",
                    help="print calibration rows as final (after the F7 re-run on the frozen world)")
    a = ap.parse_args()
    tagdir = os.path.join(REPO, "results/final", a.tag) if not a.final_dir else a.final_dir
    have_final = os.path.exists(os.path.join(tagdir, "missions.csv"))
    src = a.source if a.source != "auto" else ("final" if have_final else "dev")
    made = []

    calib = os.path.join(REPO, "results/calib_pod.csv")
    if os.path.exists(calib):
        fig_calib(calib, os.path.join(HERE, "calib.pdf")); made.append("calib.pdf")
        calib_table(calib, os.path.join(HERE, "calib_table.tex"), dev=not a.calib_final); made.append("calib_table.tex")

    if src == "final":
        if not have_final:
            raise SystemExit(f"no {tagdir}/missions.csv")
        D = load_final(tagdir)
        set_method(a.base)
        fig_pos_final(D, a.regime, os.path.join(HERE, "pfound_t.pdf")); made.append("pfound_t.pdf")
        t = final_teams(D)
        if t:
            fig_brackets(t, os.path.join(HERE, "brackets.pdf"), dev=False)
            fig_regime(t, os.path.join(HERE, "regime.pdf"), dev=False); made += ["brackets.pdf", "regime.pdf"]
        else:
            print("note: no oracle regimes (comm perfect/none) in this tag; brackets/regime figures not redrawn")
        try:
            vals = values_from_final(D, a.regime, a.ref)
        except Exception as e:                       # legacy keys (old main table); the paper now uses paper_keys
            print(f"note: legacy values_from_final skipped ({e})")
            vals = {}
        import paper_keys as PK                      # every \\TBD key of main.tex (results_keys.md)
        vals.update(PK.all_keys(tagdir, a.base, a.fleet_dir, a.stress_dir))
        write_values(vals, os.path.join(PAPER, "results_values.tex"),
                     f"held-out final results, {tagdir}, base {a.base}")
        made.append("../results_values.tex")
    else:
        diag = read_rows(sorted(glob.glob(os.path.join(REPO, "results/diag/*.csv"))))
        diag = [r for r in diag if r.get("cell", "").count(":") >= 2]
        teams = dev_teams(diag)
        # P(found by t) only from batches on the fixed (YOSAR-validated) prior: rows that record p_out
        real = {t: teams[t]["real"] for t in sorted(teams, key=team_order)
                if "real" in teams[t] and "base 3 km" not in t and teams[t]["real"][0].get("p_out") not in (None, "")}
        labels = {t: f"{t}, real radio" for t in real}
        fig_pfound(real, os.path.join(HERE, "pfound_t.pdf"), dev=True, labels=labels); made.append("pfound_t.pdf")
        # absolute P(found) bars only from fixed-prior batches (rows record p_out); old-prior batches enter the
        # regime map as paired differences only (lead, 12-06: old-prior absolute levels are not usable)
        fixed = {t: {a: r for a, r in arms.items() if r[0].get("p_out") not in (None, "")} for t, arms in teams.items()}
        fixed = {t: arms for t, arms in fixed.items() if arms}
        fig_brackets(fixed, os.path.join(HERE, "brackets.pdf"), dev=True)
        fig_regime(teams, os.path.join(HERE, "regime.pdf"), dev=True); made += ["brackets.pdf", "regime.pdf"]
        dv = {}
        for t, arms in teams.items():
            for arm, rows in arms.items():
                m, e, n = prop_ci([pfound_adj(r) for r in rows])
                dv[f"dev.{t}.{arm}.pfound"] = f"{fmt_p(m, e)} (n={n})"
        write_values(dv, os.path.join(HERE, "dev_values.tex"), "DEVELOPMENT diag numbers, never loaded by main.tex")
        made.append("dev_values.tex")
    print(f"source={src}; wrote: " + ", ".join(made))


if __name__ == "__main__":
    main()
