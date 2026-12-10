"""RESULTS v2 partial tables (lead 12-07): fin_lora / fin_real stopped at the money hard stop with no complete seed block, so each
contrast is paired on the seeds both arms completed (no imputation), 95 % seed bootstrap (4000, seed 1).
Usage: python results/scripts/v2_partial.py > results/final/method-v1-2026-12-07/v2_partial_tables.txt"""
import json, collections, random, statistics as st


def load(t):
    R = collections.defaultdict(dict)
    for l in open(f"results/final/{t}/ckpt_0of1.jsonl"):
        r = json.loads(l)["r"]; R[(r["regime"], r["pol"])][r["seed"]] = r
    return R


def boot(d, B=4000):
    random.seed(1); n = len(d); m = sorted(st.mean(random.choices(d, k=n)) for _ in range(B))
    return st.mean(d), m[int(.025 * B)], m[int(.975 * B)]


def c(R, a, b, key, scale=1):
    s = sorted(set(R[a]) & set(R[b])); d = [(R[a][x][key] - R[b][x][key]) * scale for x in s]
    mu, lo, hi = boot(d); return f"{mu:+.4g} [{lo:+.4g}, {hi:+.4g}] (n {len(s)})"


L = load("fin_lora")
print("## LoRa O4: real − perfect (obj_act min; POS per 1000)")
for reg in ("fin_lora_N3R1", "fin_lora_N4R0"):
    for p in sorted({k[1] for k in L if k[0] == reg}):
        print(f"| {p}@{reg[9:]} | {c(L, (reg, p), (reg + '_p', p), 'obj_act_rb', 1 / 60)} | {c(L, (reg, p), (reg + '_p', p), 'pos_act_T', 1000)} |")
print("## LoRa, real radio: rule_r − baselines")
for b in [("fin_lora_N3R1", x) for x in ("rule", "connected", "rendezvous", "returnrule", "mow_under")] + \
         [("fin_lora_N4R0", x) for x in ("rule", "rendezvous", "returnrule")]:
    print(f"| rule_r@N3R1 − {b[1]}@{b[0][9:]} | {c(L, ('fin_lora_N3R1', 'rule_r'), b, 'obj_act_rb', 1 / 60)} | {c(L, ('fin_lora_N3R1', 'rule_r'), b, 'pos_act_T', 1000)} |")
R = load("fin_real")
print("## Real missions (cross-check): found rate and real t_actionable")
for k in sorted(R):
    v = list(R[k].values()); f = [r.get("found", 0) for r in v]
    print(f"| {k[1]}@{k[0][4:]} | n {len(v)} | found {st.mean(f):.3f} |")
for b in [("fin_N3R1", x) for x in ("rule", "mow_under", "mow_above", "connected", "rendezvous", "returnrule")] + \
         [("fin_N4R0", x) for x in ("rule", "mow_under", "returnrule", "rendezvous")]:
    print(f"| found: rule_r − {b[1]}@{b[0][4:]} | {c(R, ('fin_N3R1', 'rule_r'), b, 'found', 1)} |")
