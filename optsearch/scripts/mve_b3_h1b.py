"""MVE-B3.1 + B3.3 (freeze/MVE-B3.md): relay-arm decoupled planner on M2/M124, and H1(b) post-detection structure.

usage:
  python -m optsearch.scripts.mve_b3_h1b collect OUTDIR        # per config: relay arm (B3.1) + regret rows (B3.3)
  python -m optsearch.scripts.mve_b3_h1b fit OUTDIR            # depth<=2 cost-sensitive trees on train priors
  python -m optsearch.scripts.mve_b3_h1b exec OUTDIR           # execute rules on held-out configs
"""
import csv, json, os, sys, time
import numpy as np

from optsearch.scripts.mve_b2 import configs, make
from optsearch.exact.t11 import JOINT, MOVES, CUE, detection_mode, pdel_mesh, best_relay
from optsearch.exact.t11_baselines import decoupled_relay_fast, Plan, mask_decoupled, features

TRAIN = ("near", "far")
FEATS = ["c", "is_fix", "age", "q_direct", "q_mesh", "q_relay", "d_team", "at_target", "t_left", "mob", "d_base"]
HCLS = ["to_target", "to_base", "other"]
TCLS = ["toward_base", "hold", "away"]
MECHS = ("M124", "M2", "M1")
ONLY = tuple(os.environ.get("B3_MECHS", "M124,M2,M1").split(","))


def feat(m, st, t):
    a, b = st[1], st[2]
    pos = (a, b)
    if st[0] == 2:
        j = st[3]
        hs = [x for x, g in ((0, st[5]), (1, st[6])) if g >= 0]
        h = hs[0] if hs else (0 if abs(a - j) <= abs(b - j) else 1)
        tgt, c, isfix = j, 1.0, 1
        age = st[5 + h] if hs else 9
        mob = st[4]
    else:
        post = m.post(st[3])
        cues = [x for x, cc in enumerate(st[3]) if cc[CUE]]
        tgt = max(cues, key=lambda x: post[x]) + 1
        h = 0 if abs(a - tgt) <= abs(b - tgt) else 1
        c, isfix, age, mob = float(post[tgt - 1]), 0, 0, 0
    o = 1 - h
    f = dict(c=c, is_fix=isfix, age=age, q_direct=float(m.rho_b[pos[h]]), q_mesh=float(pdel_mesh(m, pos[h], pos[o])),
             q_relay=float(best_relay(m, pos[h])[1]), d_team=abs(pos[h] - pos[o]), at_target=int(pos[h] == tgt),
             t_left=m.H - t, mob=mob, d_base=pos[h])
    return f, h, tgt


def classes(m, st, h, tgt):
    """holder class and teammate class index for each of the 9 joint actions."""
    pos = (st[1], st[2])
    hc, tc = np.zeros(9, int), np.zeros(9, int)
    for a, (ia, ib) in enumerate(JOINT):
        mv = (ia, ib)
        nh = min(max(pos[h] + MOVES[mv[h]], 0), m.K)
        no = min(max(pos[1 - h] + MOVES[mv[1 - h]], 0), m.K)
        if nh == tgt or abs(nh - tgt) < abs(pos[h] - tgt):
            hc[a] = 0
        elif nh < pos[h]:
            hc[a] = 1
        else:
            hc[a] = 2
        tc[a] = 0 if no < pos[1 - h] else (1 if no == pos[1 - h] else 2)
    return hc, tc


def collect(out):
    rel_path = f"{out}/decrelay_M2_M124.jsonl"
    rel_done = {json.loads(l)["cid"] for l in open(rel_path)} if os.path.exists(rel_path) else set()
    rows_path = f"{out}/h1b_rows.csv"
    rows_done = set()
    if os.path.exists(rows_path):
        rows_done = {int(r["cid"]) for r in csv.DictReader(open(rows_path))}
    fr = open(rel_path, "a")
    fa = open(rows_path, "a", newline="")
    keys = ["cid", "t", "w"] + FEATS + [f"rh_{k}" for k in HCLS] + [f"rt_{k}" for k in TCLS]
    wr = csv.DictWriter(fa, keys)
    if fa.tell() == 0:
        wr.writeheader()
    cfgs = [c for c in configs() if c["mech"] in MECHS and c["mech"] in ONLY]
    cfgs.sort(key=lambda c: (MECHS.index(c["mech"]), c.get("f", 0) != 0.1, c["cid"]))
    for c in cfgs:
        need_rel = c["mech"] in ("M2", "M124") and c["cid"] not in rel_done
        if not need_rel and c["cid"] in rows_done:
            continue
        t0 = time.time()
        m = make(c)
        if need_rel:
            v, arg = decoupled_relay_fast(m)
            fr.write(json.dumps(dict(cid=c["cid"], mech=c["mech"], decoupled_relay=v, decoupled_relay_arg=arg)) + "\n")
            fr.flush()
        if c["cid"] not in rows_done:
            V = [None] * (m.H + 1)
            V[m.H] = np.zeros(len(m.layers[m.H]))
            A, Qs = [None] * m.H, [None] * m.H
            for t in range(m.H - 1, -1, -1):
                Q = m.q_layer(t, V[t + 1])
                A[t] = Q.argmin(1)
                V[t] = Q.min(1)
                Qs[t] = Q
            occ = m.occupancy(A)
            n = 0
            for t in range(m.H):
                for i, st in enumerate(m.layers[t]):
                    w = occ[t][i]
                    if w < 1e-5 or not detection_mode(st):
                        continue
                    f, h, tgt = feat(m, st, t)
                    hc, tc = classes(m, st, h, tgt)
                    q, v = Qs[t][i], V[t][i]
                    row = dict(cid=c["cid"], t=t, w=w, **f)
                    for k in range(3):
                        row[f"rh_{HCLS[k]}"] = float(q[hc == k].min() - v) if (hc == k).any() else 10.0
                        row[f"rt_{TCLS[k]}"] = float(q[tc == k].min() - v) if (tc == k).any() else 10.0
                    wr.writerow(row)
                    n += 1
            fa.flush()
        print(c["cid"], c["mech"], "rel" if need_rel else "-", f"{time.time()-t0:.0f}s", flush=True)
        del m
    print("COLLECT DONE", flush=True)


# ---------------- cost-sensitive depth<=2 tree ----------------
def leaf(R, w):
    cost = (w[:, None] * R).sum(0)
    k = int(cost.argmin())
    return k, float(cost[k])


def best_split(X, R, w, min_w):
    bestc, best = leaf(R, w)[1], None
    for fi in range(X.shape[1]):
        vals = np.unique(np.quantile(X[:, fi], np.linspace(0.02, 0.98, 25)))
        for th in vals:
            L = X[:, fi] <= th
            if w[L].sum() < min_w or w[~L].sum() < min_w:
                continue
            c = leaf(R[L], w[L])[1] + leaf(R[~L], w[~L])[1]
            if c < bestc - 1e-12:
                bestc, best = c, (fi, float(th))
    return best, bestc


def fit_tree(X, R, w, depth=2):
    min_w = 0.02 * w.sum()
    node = {"leaf": HCLS[0]}

    def grow(idx, d):
        k, c = leaf(R[idx], w[idx])
        if d == 0:
            return {"leaf": int(k), "cost": c}
        sp, c2 = best_split(X[idx], R[idx], w[idx], min_w)
        if sp is None:
            return {"leaf": int(k), "cost": c}
        fi, th = sp
        L = idx[X[idx, fi] <= th]
        Rr = idx[X[idx, fi] > th]
        return {"feat": FEATS[fi], "th": th, "le": grow(L, d - 1), "gt": grow(Rr, d - 1)}
    return grow(np.arange(len(w)), depth)


def apply_tree(tree, f):
    while "leaf" not in tree:
        tree = tree["le"] if f[tree["feat"]] <= tree["th"] else tree["gt"]
    return tree["leaf"]


def fit(out):
    cfg = {c["cid"]: c for c in configs()}
    rows = list(csv.DictReader(open(f"{out}/h1b_rows.csv")))
    res = {}
    for scope, mechs in (("cue_mechs", ("M2", "M124")), ("M1", ("M1",))):
        sel = [r for r in rows if cfg[int(r["cid"])]["mech"] in mechs]
        tr = [r for r in sel if cfg[int(r["cid"])]["prior"] in TRAIN]
        te = [r for r in sel if cfg[int(r["cid"])]["prior"] not in TRAIN]
        if not tr or not te:
            continue
        out_s = {}
        for role, cls in (("holder", HCLS), ("teammate", TCLS)):
            pre = "rh_" if role == "holder" else "rt_"
            mk = lambda rr: (np.array([[float(r[f]) for f in FEATS] for r in rr]),
                             np.minimum(np.array([[float(r[pre + k]) for k in cls] for r in rr]), 10.0),
                             np.array([float(r["w"]) for r in rr]))
            Xtr, Rtr, wtr = mk(tr)
            Xte, Rte, wte = mk(te)
            trees = {d: fit_tree(Xtr, Rtr, wtr, d) for d in (0, 1, 2)}

            def ev(tree, X, R, w):
                k = np.array([apply_tree(tree, dict(zip(FEATS, x))) for x in X])
                return float((w * R[np.arange(len(w)), k]).sum() / w.sum())
            out_s[role] = {f"depth{d}": dict(tree=trees[d], train_regret_per_state=ev(trees[d], Xtr, Rtr, wtr),
                                             test_regret_per_state=ev(trees[d], Xte, Rte, wte)) for d in trees}
            out_s[role]["n_train_states"], out_s[role]["n_test_states"] = len(tr), len(te)
            out_s[role]["test_oracle_class_regret"] = float((wte * Rte.min(1)).sum() / wte.sum())
        res[scope] = out_s
    json.dump(res, open(f"{out}/h1b_trees.json", "w"), indent=1)
    print(json.dumps({s: {r: {d: (res[s][r][d]["tree"], round(res[s][r][d]["test_regret_per_state"], 4))
                              for d in ("depth1", "depth2")} for r in ("holder", "teammate")} for s in res}, indent=1))


def exec_rules(out):
    cfg = configs()
    trees = json.load(open(f"{out}/h1b_trees.json"))
    b2 = {}
    import glob
    for fn in glob.glob(os.path.join(os.path.dirname(out.rstrip("/")), "..", "MVE-B2", "results", "rows_*.jsonl")):
        for l in open(fn):
            r = json.loads(l)
            b2[r["cid"]] = r
    path = f"{out}/h1b_exec.jsonl"
    done = {json.loads(l)["cid"] for l in open(path)} if os.path.exists(path) else set()
    fh = open(path, "a")
    test = [c for c in cfg if c["mech"] in MECHS and c["mech"] in ONLY and c["prior"] not in TRAIN]
    test.sort(key=lambda c: (MECHS.index(c["mech"]), c.get("f", 0) != 0.1, c["cid"]))
    for c in test:
        if c["cid"] in done:
            continue
        t0 = time.time()
        scope = "M1" if c["mech"] == "M1" else "cue_mechs"
        th = trees[scope]["holder"]["depth2"]["tree"]
        tt = trees[scope]["teammate"]["depth2"]["tree"]
        m = make(c)
        g, qk = b2[c["cid"]]["decoupled_arg"][:2]
        pl = Plan(m, g, qk)
        base = mask_decoupled(m, pl, "opt")
        features(m)
        rule_rows = {}
        for t in range(m.H):
            idx = np.nonzero(m._feats[t]["det"])[0]
            hr, fr_ = [], []
            for i in idx:
                st = m.layers[t][i]
                f, h, tgt = feat(m, st, t)
                hc, tc = classes(m, st, h, tgt)
                kh, kt = apply_tree(th, f), apply_tree(tt, f)
                a1 = hc == kh
                if not a1.any():
                    a1 = np.ones(9, bool)
                a2 = a1 & (tc == kt)
                if not a2.any():
                    a2 = a1
                hr.append(a1)
                fr_.append(a2)
            rule_rows[t] = (idx, np.array(hr).reshape(-1, 9), np.array(fr_).reshape(-1, 9))

        def mk(which):
            def f(t):
                M = base(t).copy()
                idx, a1, a2 = rule_rows[t]
                if len(idx):
                    M[idx] = a1 if which == 1 else a2
                return M
            return f
        res = dict(cid=c["cid"], mech=c["mech"], optimal=m.value(m.solve()[0]),
                   dec_optpost=m.value(m.solve(base)[0]),
                   dec_rule_holder=m.value(m.solve(mk(1))[0]), dec_rule_full=m.value(m.solve(mk(2))[0]),
                   dec_str=m.value(m.solve(mask_decoupled(m, pl, "str"))[0]),
                   dec_proid=min(m.value(m.solve(mask_decoupled(m, pl, "proid", tp))[0]) for tp in (0.0, 0.3, 0.6)))
        res["secs"] = time.time() - t0
        fh.write(json.dumps(res) + "\n")
        fh.flush()
        print(c["cid"], c["mech"], {k: round(v, 4) for k, v in res.items() if isinstance(v, float)}, flush=True)
        del m
    print("EXEC DONE", flush=True)


if __name__ == "__main__":
    mode, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    {"collect": collect, "fit": fit, "exec": exec_rules}[mode](out)
