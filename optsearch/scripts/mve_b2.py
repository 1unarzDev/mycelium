"""MVE-B2 sweep (freeze: Docs/Research/optsearch/experiments/freeze/MVE-B2.md).

usage: python -m optsearch.scripts.mve_b2 OUTDIR SHARD NSHARDS
Writes OUTDIR/rows_<shard>.jsonl (one row per config) and OUTDIR/actionmap_<shard>.csv (reach-weighted states).
"""
import itertools, json, os, sys, time
import numpy as np

from optsearch.exact.t11 import T11, JOINT, MOVES, CUE, CA, CB, N, NB, detection_mode, pdel_mesh
from optsearch.exact.t11_baselines import evaluate_all

PRIORS = {
    "near": lambda K: np.exp(-np.arange(1, K + 1) / 2.0),
    "flat": lambda K: np.ones(K),
    "far": lambda K: np.exp(np.arange(1, K + 1) / 2.0),
    "bimodal": lambda K: np.r_[3, [1.0] * (K - 2), 3.0] if K > 2 else np.ones(K),
}


def link_vecs(K, ridge, shadow):
    rb = np.r_[1.0, [0.95 if c <= ridge else shadow for c in range(1, K + 1)]]
    rd = np.r_[1.0, .95, .8, .4, .1, 0, 0, 0][:K + 1]
    return rb, rd


def configs():
    out = []
    base = list(itertools.product(PRIORS, [2, 3], [0.0, 0.2]))
    for pr, ridge, sh in base:
        out.append(dict(mech="M0", K=5, H=16, prior=pr, ridge=ridge, shadow=sh, pd=1.0, m=1))
        for phi, mu in itertools.product([0.3, 1.0], [0.1, 0.3]):
            out.append(dict(mech="M1", K=5, H=16, prior=pr, ridge=ridge, shadow=sh, pd=0.9, m=2, phi_mob=phi, mu=mu))
        for eps in [0.0, 0.02]:
            out.append(dict(mech="M3", K=4, H=14, prior=pr, ridge=ridge, shadow=sh, pd=1.0, m=1, eps=eps,
                            neg_delivery=True, elim=True))
            out.append(dict(mech="M3ctl", K=4, H=14, prior=pr, ridge=ridge, shadow=sh, pd=1.0, m=1, eps=eps,
                            neg_delivery=False, elim=True))
        for sb, beta in itertools.product([0.3, 0.9], [0.8, 0.95]):
            out.append(dict(mech="M4", K=5, H=16, prior=pr, ridge=ridge, shadow=sh, pd=1.0, m=1, s_beyond=sb,
                            beta_s=beta))
        if ridge == 2:  # pre-data amendment: M2-containing configs at K=4, H=12, m=1, ridge 2 only (tractability)
            for pd, f, dfa in itertools.product([0.6, 0.9], [0.02, 0.1], [2, 6]):
                out.append(dict(mech="M2", K=4, H=12, prior=pr, ridge=ridge, shadow=sh, pd=pd, m=1, f=f, delta_fa=dfa))
            for sb, beta in itertools.product([0.3, 0.9], [0.8, 0.95]):
                out.append(dict(mech="M124", K=4, H=12, prior=pr, ridge=ridge, shadow=sh, pd=0.9, m=1, f=0.1,
                                delta_fa=6, phi_mob=0.3, mu=0.3, s_beyond=sb, beta_s=beta))
    for i, c in enumerate(out):
        c["cid"] = i
    return out


def posthoc_configs():
    """Post-hoc controls (labelled post-hoc; not in the freeze): M1 with phi_mob = 0 isolates pd < 1 from mobility."""
    out = []
    for i, (pr, ridge, sh) in enumerate(itertools.product(PRIORS, [2, 3], [0.0, 0.2])):
        out.append(dict(mech="M1ctl_static", K=5, H=16, prior=pr, ridge=ridge, shadow=sh, pd=0.9, m=2, phi_mob=0.0,
                        mu=0.0, cid=1000 + i, posthoc=True))
    return out


def make(c):
    K = c["K"]
    rb, rd = link_vecs(K, c["ridge"], c["shadow"])
    kw = {k: c[k] for k in ("pd", "m", "f", "delta_fa", "phi_mob", "mu", "neg_delivery", "elim", "beta_s") if k in c}
    if "s_beyond" in c:
        kw["s"] = np.r_[1.0, [0.9 if x <= c["ridge"] else c["s_beyond"] for x in range(1, K + 1)]]
    return T11(K=K, H=c["H"], p=PRIORS[c["prior"]](K), eps=c.get("eps", 0.1), rho_b=rb, rho_d=rd, **kw).build()


def cls(x, x2, target):
    if x2 == x:
        return "hold"
    return "toward" if abs(x2 - target) < abs(x - target) else "away"


def action_map(m, A, dec_mask, cid, occ_min=1e-4):
    """Reach-weighted decision states under the optimal policy with index features (R7 split)."""
    occ = m.occupancy(A)
    rows = []
    agg = {"pre_w": 0.0, "pre_disagree_w": 0.0, "post_w": 0.0}
    for t in range(m.H):
        M = dec_mask(t)
        for i, st in enumerate(m.layers[t]):
            w = occ[t][i]
            if w < occ_min:
                continue
            act = A[t][i]
            ia, ib = JOINT[act]
            a, b = st[1], st[2]
            a2, b2 = min(max(a + MOVES[ia], 0), m.K), min(max(b + MOVES[ib], 0), m.K)
            det = detection_mode(st)
            qA, qB = pdel_mesh(m, a, b), pdel_mesh(m, b, a)
            if st[0] == 1:
                post = m.post(st[3])
                g = max([post[x - 1] * m.pd for x in {max(a - 1, 1), a, min(a + 1, m.K), max(b - 1, 1), b,
                                                       min(b + 1, m.K)} if x >= 1], default=0.0)
                u_neg = float(sum(m.p[j] for j, c in enumerate(st[3]) if c[N] > c[NB]))
            else:
                g, u_neg = 0.0, 0.0
            row = dict(cid=cid, t=t, w=w, phase="post" if det else "pre", a=a, b=b, qA=qA, qB=qB, g=g, u_neg=u_neg)
            if not det:
                agg["pre_w"] += w
                agree = bool(M[i, act])
                agg["pre_disagree_w"] += w * (not agree)
                row.update(agree_dec=agree, actA=cls(a, a2, 0), actB=cls(b, b2, 0))
            else:
                agg["post_w"] += w
                if st[0] == 2:
                    j = st[3]
                    hs = [x for x, gg in ((0, st[5]), (1, st[6])) if gg >= 0]
                    h = hs[0] if hs else (0 if abs(a - j) <= abs(b - j) else 1)
                    u = m.stal(st[4], st[5 + h]) if hs else 0.0
                    kind = "fix"
                    tgt = j
                else:
                    cues = [x for x, c in enumerate(st[3]) if c[CUE]]
                    post = m.post(st[3])
                    jj = max(cues, key=lambda x: post[x]) + 1
                    h = 0 if abs(a - jj) <= abs(b - jj) else 1
                    u = float(post[jj - 1])
                    kind = "cue"
                    tgt = jj
                pos, pos2 = (a, b), (a2, b2)
                row.update(kind=kind, holder=h, u=u, q=(qA, qB)[h],
                           holder_vs_base=cls(pos[h], pos2[h], 0), holder_vs_tgt=cls(pos[h], pos2[h], tgt),
                           other_vs_base=cls(pos[1 - h], pos2[1 - h], 0), other_pos=pos[1 - h])
            rows.append(row)
    agg["pre_disagree_frac"] = agg["pre_disagree_w"] / max(agg["pre_w"], 1e-12)
    return rows, agg


def main():
    out, shard = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    cfgs = configs()
    # queues: 'cheap' = M0/M1/M3/M4 then M2 f=0.02; 'real' = M124 then M2 f=0.1 (realistic first)
    cheap = [c for c in cfgs if c["mech"] not in ("M2", "M124")]
    real = [c for c in cfgs if c["mech"] == "M124"] + [c for c in cfgs if c["mech"] == "M2" and c["f"] == 0.1]
    rest = [c for c in cfgs if c["mech"] == "M2" and c["f"] == 0.02]
    queues = {"cheap": cheap + rest, "real": real, "real0": real[0::2], "real1": real[1::2], "rest": rest,
              "posthoc": posthoc_configs()}
    mine = queues[shard]
    import glob
    done = set()
    for fn in glob.glob(f"{out}/rows_*.jsonl"):
        for line in open(fn):
            done.add(json.loads(line)["cid"])
    fr = open(f"{out}/rows_{shard}.jsonl", "a")
    import csv
    fa = open(f"{out}/actionmap_{shard}.csv", "a", newline="")
    wr = None
    for c in mine:
        if c["cid"] in done:
            continue
        t0 = time.time()
        m = make(c)
        m.index = None
        r = evaluate_all(m)
        V, A = r.pop("_policy")
        dm = r.pop("_dec_mask")
        r.pop("_plan")
        rows, agg = action_map(m, A, dm, c["cid"])
        r.update(c)
        r.update(agg)
        r["n_states"] = int(sum(len(L) for L in m.layers))
        r["secs"] = time.time() - t0
        r = {k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()}
        fr.write(json.dumps(r, default=str) + "\n")
        fr.flush()
        keys = ["cid", "t", "w", "phase", "a", "b", "qA", "qB", "g", "u_neg", "agree_dec", "actA", "actB", "kind",
                "holder", "u", "q", "holder_vs_base", "holder_vs_tgt", "other_vs_base", "other_pos"]
        if wr is None:
            wr = csv.DictWriter(fa, keys)
            if fa.tell() == 0:
                wr.writeheader()
        for row in rows:
            wr.writerow({k: row.get(k, "") for k in keys})
        fa.flush()
        print(f"cid {c['cid']} {c['mech']} gap {r['gap_pct']:.2f}% ({r['best_comparator']}) {r['secs']:.0f}s",
              flush=True)


if __name__ == "__main__":
    main()
