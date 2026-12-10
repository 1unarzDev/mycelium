"""results/scripts/analyse_final.py on synthetic rows (W28): pairing, bootstrap CI, imputation, re-scoring, end to end; W31: complete blocks, failed reruns,
cross-regime contrasts, better team, cluster bootstrap, Holm, verdicts, c_fd re-score, delivery."""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "results", "scripts"))
import analyse_final as AF                                            # noqa: E402

SITES = ["s0", "s1", "s2", "s3"]


def rows(n=40, gain=0.01, drop=()):
    rng = np.random.default_rng(1)
    out = []
    for k in range(n):
        seed = 650000 + k
        base_pos = rng.uniform(0.02, 0.1)
        for pol, pos in (("rule", base_pos), ("rule_r", base_pos + gain), ("hover", 0.0), ("mow_under", base_pos - 0.02)):
            if (pol, seed) in drop:
                continue
            lost = int(pol == "rule_r" and k % 10 == 0)
            etd = 10800 * (1 - pos / 2)
            obj = etd + 86400 * (1 - pos) + 600 * lost
            com = dict(regime="R", pol=pol, seed=seed, site=SITES[seed % 4], set="dev", lost=lost, false_dispatch=0,
                       c_loss_s=600.0, v_miss_s=86400.0)
            out.append(dict(com, kind="blank", obj_act_rb=obj, etd_act_rb=etd, pos_act_T=pos, pos_T=pos, obj_rb=obj))
            out.append(dict(com, kind="real", found=int(rng.random() < pos * 5), cost=10800.0, t_actionable=None))
    return out


def test_paired_and_rescore():
    A = AF.analyse(rows(), [], None, ["rule_r-rule", "hover-mow_under"], "rule_r", B=2000)
    G = A["regimes"]["R"]["dev"]
    p = G["contrasts"]["rule_r-rule"]["obj_act_rb_min"]
    # obj diff = -(10800/2 + 86400) * gain / 60 + 600 * (lost share 0.1) / 60
    exp = (-(5400 + 86400) * 0.01 + 60) / 60
    assert abs(p["diff"] - exp) < 1e-6 and p["lo"] <= p["diff"] <= p["hi"] and p["n"] == 40
    assert p["sites_won"] == 4 and p["n_sites"] == 4
    assert G["felt"]["rule_r-rule"]["minutes_earlier"] == -p["diff"]
    # V_MISS 6 h, c_loss 0: diff = -(5400 + 21600) * 0.01 / 60
    q = G["rescore"]["cl0_vm6h"]["contrasts"]["rule_r-rule"]
    assert abs(q["diff"] - (-(5400 + 21600) * 0.01 / 60)) < 1e-6
    h = G["contrasts"]["hover-mow_under"]["obj_act_rb_min"]
    assert h["diff"] > 0 and h["ci_excludes_0"]


def test_incomplete_block_dropped_and_failed_rerun_imputed():
    # a missing job (no row, no error) leaves its block of 12 out: 40 seeds -> blocks 12/12/12/4, block 0 dropped
    A = AF.analyse(rows(drop={("rule_r", 650003)}), [], None, ["rule_r-rule"], "rule_r", B=500)
    p = A["regimes"]["R"]["dev"]["contrasts"]["rule_r-rule"]["obj_act_rb_min"]
    assert p["n"] == 28 and p["imputed"] == {"rule_r": 0, "rule": 0}
    st = A["batches"]["batch"]["kinds"]["blank"]
    assert A["batches"]["batch"]["planned_seeds"] == 40
    assert st["analysed_seeds"] == 28 and st["blocks_complete"] == 3 and st["blocks"] == 4 and st["missing_jobs"] == 1
    # an error that failed its rerun keeps the block and takes the arm's worst observed score
    err = dict(kind="blank", regime="R", pol="rule_r", seed=650003, error="boom", failed_rerun=True)
    A = AF.analyse(rows(drop={("rule_r", 650003)}), [err], None, ["rule_r-rule"], "rule_r", B=500)
    G = A["regimes"]["R"]["dev"]
    p = G["contrasts"]["rule_r-rule"]["obj_act_rb_min"]
    assert p["n"] == 40 and p["imputed"] == {"rule_r": 1, "rule": 0}
    assert G["failures"]["rule_r"]["failed_rerun_blank"] == 1
    assert A["batches"]["batch"]["kinds"]["blank"]["failed_rerun"] == 1
    full = [r for r in rows(drop={("rule_r", 650003)}) if r["kind"] == "blank" and r["pol"] == "rule_r"]
    worst = max(r["obj_act_rb"] for r in full) / 60
    d3 = [r["obj_act_rb"] for r in rows() if r["kind"] == "blank" and r["pol"] == "rule" and r["seed"] == 650003][0] / 60
    ok = AF.analyse(rows(drop={("rule_r", 650003)}), [err], None, ["rule_r-rule"], "rule_r", B=200, impute=False)
    p39 = ok["regimes"]["R"]["dev"]["contrasts"]["rule_r-rule"]["obj_act_rb_min"]
    assert p39["n"] == 39 and abs(p["diff"] * 40 - (p39["diff"] * 39 + (worst - d3))) < 1e-6
    # --no-impute drops it from the pairs
    B = AF.analyse(rows(drop={("rule_r", 650003)}), [err], None, ["rule_r-rule"], "rule_r", B=500, impute=False)
    assert B["regimes"]["R"]["dev"]["contrasts"]["rule_r-rule"]["obj_act_rb_min"]["n"] == 39
    # an error not yet rerun is pending: its block is left out
    C = AF.analyse(rows(drop={("rule_r", 650003)}), [dict(err, failed_rerun=False)], None, ["rule_r-rule"], "rule_r",
                   B=500)
    assert C["regimes"]["R"]["dev"]["contrasts"]["rule_r-rule"]["obj_act_rb_min"]["n"] == 28
    assert C["batches"]["batch"]["kinds"]["blank"]["pending_errors"] == 1


def two_regimes(n=48, gap=0.01, fd=0):
    """regime N3R1 (rule_r, rule, connected) and N4R0 (rule, connected); 12 sites, site effect large."""
    rng = np.random.default_rng(3)
    site_eff = {f"f{i}": rng.normal(0, 0.03) for i in range(12)}
    out = []
    for k in range(n):
        seed = 1000000 + k
        site = f"f{seed % 12}"
        base = 0.08 + site_eff[site]
        arms = {("N3R1", "rule_r"): base + gap + 0.5 * site_eff[site] + rng.normal(0, 0.002), ("N3R1", "rule"): base,
                ("N3R1", "connected"): base - 0.02, ("N4R0", "rule"): base + gap / 2, ("N4R0", "connected"): base - 0.01}
        for (rn, pol), pos in arms.items():
            nfd = fd if pol == "rule_r" else 0
            obj = 10800 * (1 - pos / 2) + 86400 * (1 - pos) + 60 * nfd
            com = dict(regime=rn, pol=pol, seed=seed, site=site, set="A", lost=0, false_dispatch=nfd, c_loss_s=600.0,
                       v_miss_s=86400.0, c_fd_s=60.0)
            out.append(dict(com, kind="blank", obj_act_rb=obj, etd_act_rb=10800 * (1 - pos / 2), pos_act_T=pos,
                            pos_T=pos, obj_rb=obj))
            found = int(k % 3 == 0)
            out.append(dict(com, kind="real", found=found, cost=5000.0, tmax=10800,
                            t_actionable=(3000.0 + (600 if pol == "connected" else 0) if found else None),
                            lat_deliver_s=(120.0 if found else None), lat_actionable_s=(400.0 if found else None)))
    return out


def test_cross_regime_pairing_best_team_and_cluster():
    specs = [("O1", "rule_r@N3R1 - connected@N3R1"), ("O1", "rule_r@N3R1 - connected@N4R0"),
             ("O1", "rule_r@N3R1 - connected@{N3R1|N4R0}"), ("O2", "rule_r@N3R1 - rule@N4R0")]
    A = AF.analyse(two_regimes(), [], None, specs, "rule_r", B=2000)
    P = A["plan"]["A"]
    e = P["rule_r@N3R1 - rule@N4R0"]
    p = e["metrics"]["obj_act_rb_min"]
    assert p["n"] == 48 and p["site_mismatch"] == 0 and p["p"] is not None
    # seed-matched across regimes: the mean diff equals the difference of per-seed values
    R = {(r["regime"], r["pol"], r["seed"]): r["obj_act_rb"] for r in two_regimes() if r["kind"] == "blank"}
    exp = np.mean([R[("N3R1", "rule_r", s)] - R[("N4R0", "rule", s)] for s in range(1000000, 1000048)]) / 60
    assert abs(p["diff"] - exp) < 1e-9
    # forest-level CI (site effects in the difference) is wider than the seed CI
    assert p["cl_lo"] is not None and (p["cl_hi"] - p["cl_lo"]) > (p["hi"] - p["lo"])
    # better team: connected@N4R0 has the higher POS -> lower obj_act -> chosen
    b = P["rule_r@N3R1 - connected@{N3R1|N4R0}"]
    assert b["resolved"] == "rule_r@N3R1 - connected@N4R0" and set(b["team_means"]) == {"N3R1", "N4R0"}
    assert b["team_means"]["N4R0"] < b["team_means"]["N3R1"]
    assert abs(b["metrics"]["obj_act_rb_min"]["diff"] - P["rule_r@N3R1 - connected@N4R0"]["metrics"]
               ["obj_act_rb_min"]["diff"]) < 1e-9
    # O1 comms: verdict and Holm across the O1 family
    for s in ("rule_r@N3R1 - connected@N3R1", "rule_r@N3R1 - connected@N4R0"):
        assert P[s]["verdict"] == AF.verdict(P[s]["metrics"]["obj_act_rb_min"]["hi"])
        assert P[s]["p_holm"] >= P[s]["metrics"]["obj_act_rb_min"]["p"]
    assert "p_holm" not in e and "verdict" not in e
    # real t_actionable on the comms contrast: connected is 600 s later when found (both found on the same seeds)
    t = P["rule_r@N3R1 - connected@N3R1"]["metrics"]["t_act_min_found"]
    assert abs(t["diff"] - (-10.0)) < 1e-9 and t["n"] == 16


def test_verdict_holm_and_constants():
    assert AF.DELTA_MIN == 5.0
    assert AF.verdict(-0.1) == "better" and AF.verdict(4.9) == "not worse" and AF.verdict(5.0) == "not distinguishable"
    assert AF.verdict(None) is None
    adj = AF.holm([0.01, 0.04, None, 0.03])
    assert adj[2] is None and abs(adj[0] - 0.03) < 1e-12 and abs(adj[3] - 0.06) < 1e-12 and abs(adj[1] - 0.06) < 1e-12
    specs = dict(AF.FINAL_CONTRASTS)
    assert AF.PRIMARY_CONTRAST in [s for _, s in AF.FINAL_CONTRASTS]
    assert sum(1 for f, _ in AF.FINAL_CONTRASTS if f == "O1") == 15 and "O2" in specs and "O4" in specs
    assert ("O4", "rule@fin_lora_N4R0 - rule@fin_lora_N4R0_p") in AF.FINAL_CONTRASTS
    assert AF.parse_spec("rl@rule@fin_N3R1 - rule@fin_N4R0", []) == (("rl@rule", ("fin_N3R1",)), ("rule", ("fin_N4R0",)))
    assert AF.parse_spec("ro_roles@{a|b} - rule", ["a", "b"]) == (("rule_r", ("a", "b")), ("rule", ("a", "b")))
    assert AF.parse_spec("rule_r-rule", ["R"]) == (("rule_r", None), ("rule", None))


def test_rescore_c_fd_and_delivery():
    A = AF.analyse(two_regimes(fd=2), [], None, [("O2", "rule_r@N3R1 - rule@N3R1")], "rule_r", B=500)
    e = A["plan"]["A"]["rule_r@N3R1 - rule@N3R1"]
    d60 = e["rescore"]["fd60"]["diff"]
    assert abs(d60 - e["metrics"]["obj_act_rb_min"]["diff"]) < 1e-9
    assert abs(e["rescore"]["fd0"]["diff"] - (d60 - 2 * 60 / 60)) < 1e-9
    assert abs(e["rescore"]["fd300"]["diff"] - (d60 + 2 * 240 / 60)) < 1e-9
    D = A["regimes"]["N3R1"]["A"]["delivery"]
    assert D["rule"]["lat_deliver_s"]["mean"] == 120.0 and D["connected"]["t_actionable_found_s"]["mean"] == 3600.0
    assert D["rule"]["n_real"] == 48 and len(D["rule"]["missions"]) == 48
    assert abs(D["rule"]["t_actionable_cens_s"]["mean"] - (16 * 3000 + 32 * 10800) / 48) < 1e-9
    assert D["rule"]["blank_primary"]["mean"] is not None


def test_load_batch_retried_and_blocks(tmp_path):
    """ckpt + config + retried.jsonl: the planned jobs come from the config, a retried error is a failed rerun."""
    rr = [r for r in two_regimes(24) if r["kind"] == "blank"]
    plan_pols = {"N3R1": ["rule_r", "rule", "connected"], "N4R0": ["rule", "connected"]}
    # seed 1000013 rule_r: error that failed its rerun; seed 1000002 rule@N4R0: error not yet rerun
    lines, retried = [], []
    for r in rr:
        k = json.dumps(dict(kind=r["kind"], regime=r["regime"], pol=r["pol"], seed=r["seed"]), sort_keys=True)
        if (r["pol"], r["regime"], r["seed"]) == ("rule_r", "N3R1", 1000013):
            lines.append(dict(k=k, r=dict(kind="blank", regime="N3R1", pol="rule_r", seed=1000013, error="x")))
            retried.append(dict(k=k))
        elif (r["pol"], r["regime"], r["seed"]) == ("rule", "N4R0", 1000002):
            lines.append(dict(k=k, r=dict(kind="blank", regime="N4R0", pol="rule", seed=1000002, error="x")))
        else:
            lines.append(dict(k=k, r=r))
    (tmp_path / "ckpt_0of1.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    (tmp_path / "retried.jsonl").write_text("".join(json.dumps(x) + "\n" for x in retried))
    cfg = dict(argv=["eval_final.py", "--modes", "blank"], pols=["rule"], seeds=[1000000, 1000023],
               regimes={rn: dict(team=rn, pols=ps) for rn, ps in plan_pols.items()})
    (tmp_path / "config_0of1.json").write_text(json.dumps(cfg))
    b = AF.load_batch(str(tmp_path))
    assert b["plan"] == {(rn, p, "blank") for rn, ps in plan_pols.items() for p in ps}
    assert [e["failed_rerun"] for e in sorted(b["errs"], key=lambda e: e["seed"])] == [False, True]
    A = AF.main(["--dir", str(tmp_path), "--boot", "300", "--contrasts", "rule_r@N3R1 - rule@N4R0"])
    st = A["batches"][tmp_path.name]["kinds"]["blank"]
    assert st["analysed_seeds"] == 12 and st["blocks_complete"] == 1 and st["pending_errors"] == 1
    assert st["failed_rerun"] == 1
    p = A["plan"]["A"]["rule_r@N3R1 - rule@N4R0"]["metrics"]["obj_act_rb_min"]
    assert p["n"] == 12 and p["imputed"] == {"rule_r@N3R1": 1, "rule@N4R0": 0}
    assert "Batches" in (tmp_path / "analysis" / "tables.md").read_text()
    A2 = AF.main(["--dir", str(tmp_path), "--boot", "300", "--errors-final", "--contrasts", "rule_r@N3R1 - rule@N4R0"])
    assert A2["batches"][tmp_path.name]["kinds"]["blank"]["analysed_seeds"] == 24


def test_end_to_end_csv(tmp_path):
    rr = rows(12)
    keys = sorted({k for r in rr for k in r})
    with open(tmp_path / "missions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rr)
    A = AF.main(["--dir", str(tmp_path), "--boot", "300"])
    assert (tmp_path / "analysis" / "analysis.json").exists() and (tmp_path / "analysis" / "tables.md").exists()
    assert A["primary"] == "obj_act_rb_min" and "hover-mow_under" in A["contrasts"]
    assert A["regimes"]["R"]["dev"]["estimand"]["order_pos_act_T"][0] == "rule_r"
