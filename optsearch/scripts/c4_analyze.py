"""C4 scoring (HANDOFF_6H §4 C4; D0140). Host-side, numpy only.

  python -m optsearch.scripts.c4_analyze RAW_DIR OUT_DIR

RAW_DIR = fetched os-c4-canary-1 (canary + wave job dirs). Writes to OUT_DIR:
  fig_a_dRMST_vs_R0.csv   profile x N: mean paired dRMST_8h (best rule - R0, min) over the 4 dev sites, bootstrap 95 % CI
                          (episodes resampled within site), cells where best rule beats R0 (point / CI-excludes-0)
  fig_b_contact.csv       profile x N: time-in-contact fraction (conn_steps / fly_steps) of the best rule, R0, R1
  fig_c_heldout.csv       motion x N: RMST_8h on the 7 G3 held-out sites for universal / terrain-conditioned / per-site
                          configs (rule layer, EXPLORATORY), with paired CI vs per-site
  verdict.json            summary numbers
"""
import glob, json, os, sys, csv
import numpy as np

H, RI, B = 480, 1, 2000
DEV_CLS = {"E1": ["E1"], "E2": ["E2"], "E5": ["E5"], "E6": ["E6"], "E3": ["E1", "E2", "E5"]}   # E3 -> temperate group


def tcen(tau):
    t = tau[:, RI].astype(float)
    return np.where(t >= 0, np.minimum(t, H), H)


def profile(m):
    return m[:-3] if m.endswith(("_tm", "_dm")) else m


def boot_mean(blocks, rng):
    """blocks: list of per-site paired-difference arrays; mean of site means, CI by resampling episodes in each site."""
    pt = np.mean([b.mean() for b in blocks])
    bs = [np.mean([b[rng.integers(0, len(b), len(b))].mean() for b in blocks]) for _ in range(B)]
    return float(pt), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def load(raw, prefix):
    out = []
    for f in sorted(glob.glob(os.path.join(raw, "*", prefix + "_*.json"))):
        r = json.load(open(f))
        z = np.load(f[:-5] + ".npz")
        out.append((r, z))
    return out


def main(raw, out):
    rng = np.random.default_rng(0)
    os.makedirs(out, exist_ok=True)
    dev = {}
    for r, z in load(raw, "c4"):
        dev.setdefault((r["site"], r["motion"], r["N"]), (r, z))          # canary + wave duplicate: first wins
    ho = {(r["site"], r["motion"], r["N"]): (r, z) for r, z in load(raw, "c4ho")}
    # (a) + (b)
    A, Bc, cells = [], [], []
    keys = sorted({(profile(m), N) for (_, m, N) in dev}, key=lambda k: (k[0], k[1]))
    for prof, N in keys:
        rows = [(s, dev[(s, m, n)]) for (s, m, n) in dev if profile(m) == prof and n == N]
        diffs, tw, ch, cf = [], [], [], {"best": [], "R0": [], "R1": [], "twin": []}
        for s, (r, z) in rows:
            a = r["arms"]
            d = tcen(z[a["best_rule"] + "|tau"]) - tcen(z[a["R0"] + "|tau"])
            diffs.append(d)
            tw.append(tcen(z[a["twin_best"] + "|tau"]) - tcen(z[a["best_rule"] + "|tau"]))
            ch.append(tcen(z[a["chain"] + "|tau"]) - tcen(z[a["R0"] + "|tau"]))
            lo_hi = boot_mean([d], rng)
            cells.append(dict(site=s, motion=r["motion"], N=N, dRMST=lo_hi[0], lo=lo_hi[1], hi=lo_hi[2],
                              R0=r["stats"][a["R0"]]["J8h"], best=r["stats"][a["best_rule"]]["J8h"],
                              R1=r["stats"][a["R1"]]["J8h"], best_rule=a["best_rule"]))
            for k, arm in (("best", a["best_rule"]), ("R0", a["R0"]), ("R1", a["R1"]), ("twin", a["twin_best"])):
                cf[k].append(r["stats"][arm]["conn_frac"])
        m, lo, hi = boot_mean(diffs, rng)
        mc, loc, hic = boot_mean(ch, rng)
        mt, lot, hit = boot_mean(tw, rng)
        cc = [c for c in cells if profile(c["motion"]) == prof and c["N"] == N]
        A.append(dict(profile=prof, N=N, sites=len(rows), dRMST_best_minus_R0=round(m, 2), lo=round(lo, 2),
                      hi=round(hi, 2), dRMST_chain_minus_R0=round(mc, 2), chain_lo=round(loc, 2), chain_hi=round(hic, 2),
                      dRMST_twin_minus_best=round(mt, 2), twin_lo=round(lot, 2), twin_hi=round(hit, 2),
                      cells_best_beats_R0=sum(c["dRMST"] < 0 for c in cc), cells_sig=sum(c["hi"] < 0 for c in cc),
                      R0_RMST=round(np.mean([c["R0"] for c in cc]), 1), best_RMST=round(np.mean([c["best"] for c in cc]), 1),
                      R1_RMST=round(np.mean([c["R1"] for c in cc]), 1)))
        Bc.append(dict(profile=prof, N=N, **{f"contact_{k}": round(float(np.mean(v)), 3) for k, v in cf.items()}))
    # (c) held-out config selection (rule layer, exploratory)
    C = []
    for (prof, N) in sorted({(profile(m), N) for (_, m, N) in ho}):
        devc = [(s, r) for (s, m, n), (r, _) in dev.items() if profile(m) == prof and n == N]
        if not devc:
            continue
        names = [k for k in devc[0][1]["J_tune"] if not k.startswith("oracle")]
        Jt = {s: np.array([r["J_tune"][k][RI] for k in names]) for s, r in devc}
        uni = names[int(np.argmin(np.mean(list(Jt.values()), axis=0)))]
        pol = {"universal": [], "conditioned": [], "specific": []}
        picks = {}
        for (s, m, n), (r, z) in ho.items():
            if profile(m) != prof or n != N:
                continue
            grp = [x for x in Jt if x[:2] in DEV_CLS[s[:2]]]
            con = names[int(np.argmin(np.mean([Jt[x] for x in grp], axis=0)))]
            spe = r["configs"][int(np.argmin(r["J_tune"]))]
            picks[s] = dict(universal=uni, conditioned=con, specific=spe)
            for k, c in picks[s].items():
                pol[k].append(tcen(z[c + "|tau"]))
        row = dict(profile=prof, N=N, sites=len(pol["specific"]))
        for k in pol:
            row[f"{k}_RMST"] = round(float(np.mean([x.mean() for x in pol[k]])), 2)
        for k in ("universal", "conditioned"):
            m, lo, hi = boot_mean([a - b for a, b in zip(pol[k], pol["specific"])], rng)
            row[f"{k}_minus_specific"], row[f"{k}_lo"], row[f"{k}_hi"] = round(m, 2), round(lo, 2), round(hi, 2)
        m, lo, hi = boot_mean([a - b for a, b in zip(pol["universal"], pol["conditioned"])], rng)
        row["universal_minus_conditioned"], row["uc_lo"], row["uc_hi"] = round(m, 2), round(lo, 2), round(hi, 2)
        row["picks"] = json.dumps(picks)
        C.append(row)
    for nm, rows in (("fig_a_dRMST_vs_R0.csv", A), ("fig_b_contact.csv", Bc), ("fig_c_heldout.csv", C),
                     ("cells_dev.csv", cells)):
        if rows:
            with open(os.path.join(out, nm), "w", newline="") as f:
                w = csv.DictWriter(f, list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    v = dict(n_dev_cells=len(dev), n_ho_cells=len(ho),
             frac_cells_best_beats_R0=round(np.mean([c["dRMST"] < 0 for c in cells]), 3),
             frac_cells_best_beats_R0_sig=round(np.mean([c["hi"] < 0 for c in cells]), 3),
             a=A, b=Bc, c=[{k: v for k, v in r.items() if k != "picks"} for r in C])
    json.dump(v, open(os.path.join(out, "verdict.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v[k] for k in ("n_dev_cells", "n_ho_cells", "frac_cells_best_beats_R0",
                                        "frac_cells_best_beats_R0_sig")}))
    for r in A:
        print("A", r["profile"], r["N"], r["dRMST_best_minus_R0"], (r["lo"], r["hi"]), r["cells_best_beats_R0"],
              r["cells_sig"], "R0", r["R0_RMST"], "best", r["best_RMST"], "twin-best", r["dRMST_twin_minus_best"])
    for r in Bc:
        print("B", r)
    for r in C:
        print("C", {k: v for k, v in r.items() if k != "picks"})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
