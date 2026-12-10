"""Markdown tables for MVE-A summary from analyze outputs. usage: mve_a_tables.py ANALYZE_DIR [label]"""
import csv, json, sys, collections

d = sys.argv[1]
rows = json.load(open(f"{d}/results_class.json"))
dec = {(r["cls"], int(r["area"]), r["motion"], int(r["N"]), int(r["r_a"])): r for r in csv.DictReader(open(f"{d}/decomposition.csv"))}


def tab(area, motion, H="8h", ras=(25, 50, 100, 200)):
    print(f"\n| class | N | " + " | ".join(f"r_a={r} m" for r in ras) + " | J(best) @50 m | search / delivery part @50 m | best rules @50 m |")
    print("|---|---|" + "---|" * len(ras) + "---|---|---|")
    for c in ("E1", "E2", "E5", "E6"):
        for N in (4, 16, 64):
            rr = {r["r_a"]: r for r in rows if r["cls"] == c and r["N"] == N and r["area"] == area and r["motion"] == motion and r["H"] == H}
            if not rr:
                continue
            cells = [f"{rr[r]['Hcomm']:+.1f} [{rr[r]['ci'][0]:+.1f}, {rr[r]['ci'][1]:+.1f}] ({rr[r]['pct']:+.1f} %)" for r in ras]
            dd = dec.get((c, area, motion, N, 50))
            dp = f"{float(dd['search_part']):+.1f} / {float(dd['delivery_part']):+.1f}" if dd and H == "8h" else ""
            print(f"| {c} | {N} | " + " | ".join(cells) + f" | {rr[50]['J_best']:.0f} | {dp} | {', '.join(rr[50]['best_rules'])} |")


def sbd(area, motion):
    print(f"\n| class | N | side-channel effect J(rtr) − J(sbd), r_a = 25 m | r_a = 50 m |")
    print("|---|---|---|---|")
    for c in ("E1", "E2", "E5", "E6"):
        for N in (4, 16, 64):
            rr = {r["r_a"]: r for r in rows if r["cls"] == c and r["N"] == N and r["area"] == area and r["motion"] == motion and r["H"] == "8h"}
            if rr:
                print(f"| {c} | {N} | {rr[25]['sbd_effect']:+.1f} [{rr[25]['sbd_ci'][0]:+.1f}, {rr[25]['sbd_ci'][1]:+.1f}] | {rr[50]['sbd_effect']:+.1f} [{rr[50]['sbd_ci'][0]:+.1f}, {rr[50]['sbd_ci'][1]:+.1f}] |")


def overview(H="8h"):
    print(f"\n| area | motion | N | E1 | E2 | E5 | E6 |  (H_comm min at r_a = 50 m, {H})")
    print("|---|---|---|---|---|---|---|")
    for area in (50, 75, 95):
        for m in ("static", "hashimoto", "fast"):
            for N in (4, 16, 64):
                rr = {r["cls"]: r for r in rows if r["N"] == N and r["area"] == area and r["motion"] == m and r["r_a"] == 50 and r["H"] == H}
                if rr:
                    print(f"| {area} | {m} | {N} | " + " | ".join(
                        (f"{rr[c]['Hcomm']:+.1f} [{rr[c]['ci'][0]:+.0f},{rr[c]['ci'][1]:+.0f}]" if c in rr else "–") for c in ("E1", "E2", "E5", "E6")) + " |")


def best_counts():
    cnt = collections.Counter()
    for r in rows:
        if r["H"] == "8h":
            cnt.update(r["best_rules"])
    print("\nbest-rule counts (site x cell x r_a, 8 h):", dict(cnt))


if __name__ == "__main__":
    which = sys.argv[2] if len(sys.argv) > 2 else "all"
    if which in ("all", "go"):
        tab(75, "hashimoto")
    if which in ("all", "go2h"):
        tab(75, "hashimoto", "2h")
    if which in ("all", "fast"):
        tab(75, "fast")
    if which in ("all", "static"):
        tab(75, "static")
    if which in ("all", "sbd"):
        sbd(75, "hashimoto")
    if which in ("all", "overview"):
        overview()
    if which in ("all", "counts"):
        best_counts()
