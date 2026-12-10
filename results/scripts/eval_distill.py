"""Distilled planner vs teacher vs rule on paired dev seeds (W22 12-07).

Policies (all on the same rule knobs: --prm best_mean_prm, else tune_rule defaults; same missions per seed):
  rule_x      the rule (GreedyRate, responder, above-canopy transit)
  ro_xcraq    the teacher (rollout, review-queue model, role rollout)
  distilled   plan.distill.Distilled: learned argmax over the teacher's candidates, no rollout, fixed roles
  distilled_r Distilled with the teacher's role rollout kept (roles=True)
  rule_r      control: the rule's blocks with the teacher's role rollout (Distilled with an infinite margin)
  distilled_g / distilled_rg   Distilled leaving the rule's block only if the learned margin > 0.3
  ro_lb       plan.distill.LearnedBaseRollout: ro_xcraq with the learned scorer as its in-model base (expert iteration 1)
The learned policies use the leave-one-forest-out model of the mission's forest (<models>/lofo_<forest>.npz): the
scorer never saw the forest it is evaluated in.

Missions run through w16_diag.mission (same harness and metrics as W16's rollout studies: blank, World default
clutter, 3+1, 3 h; forest (k // 2) % 6, base 1.5 km from the IPP for odd seeds), plus obj_act_rb / pos_act_T from
the engine result and policy wall time (all decide() calls, so the teacher's role rollout is counted).

  python results/scripts/eval_distill.py --models /data/optsearch/learn/r0/models --seeds 48 --procs 8 \
      --pols rule_x,ro_xcraq,distilled --out results/learn/eval_r0.jsonl [--prm results/tune/frozen/rule_best.json]
  python results/scripts/eval_distill.py --report results/learn/eval_r0.jsonl"""
import argparse, json, math, os, sys, time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from _pool import pmap                                              # noqa: E402
import w16_diag as W                                                # noqa: E402

MINE = {"distilled": dict(cls="Distilled", roles=False), "distilled_r": dict(cls="Distilled", roles=True),
        "ro_lb": dict(cls="LearnedBaseRollout"),
        "rule_r": dict(cls="Distilled", roles=True, delta=1e18),
        "distilled_rl": dict(cls="Distilled", roles=True, role_model=True),           # no rollout at all
        "rule_rl": dict(cls="Distilled", roles=True, delta=1e18, role_model=True),       # control: rule blocks + the teacher's role rollout
        "distilled_g": dict(cls="Distilled", roles=False, delta=0.3), "distilled_rg": dict(cls="Distilled", roles=True, delta=0.3)}
ORDER = ["rule_x", "ro_xcraq", "ro_xcraqe", "rule_r", "rule_rl", "distilled_rl", "distilled", "distilled_r", "distilled_g", "distilled_rg", "ro_lb"]
_CUR = {}
TEACHER_KW = json.loads(os.environ.get("W22_TEACHER_KW", "{}"))   # extra RolloutPlanner kwargs for the learned / role
                                                                 # policies (their role rollout), e.g. abort_e_back
_ORIG_MAKE = W.make_pol
FAMS = ("connected", "returnrule", "rendezvous")


def make_pol(pol, kw=None):
    from optsearch.plan import distill as DL, rollout as RO
    kw = dict(kw or {})
    mdl = kw.pop("_model", None)
    base = pol.split(":")[0]                  # 'name:tag' = the same policy with another model set (--models)
    fam = base.split("@")[1] if "@" in base else None
    if fam is not None or base in FAMS:        # comms-baseline family: the base, ro_roles@fam, rl@fam (learned roles)
        prm = kw.pop("_prm", {})
        if base in FAMS:
            P = DL.make_base(base, prm)
        elif base.startswith("ro_roles@"):
            P = RO.role_over(fam, prm)
        elif base.startswith("rl@"):
            path = mdl.format(site=_CUR["site"])
            rm = os.path.join(os.path.dirname(path), "role_" + os.path.basename(path).replace(".npz", f"_{fam}.npz"))
            if not os.path.exists(rm):
                rm = os.path.join(os.path.dirname(path), f"role_all_{fam}.npz")
            _CUR["model"] = rm
            P = DL.LearnedRoleOver(DL.make_base(fam, prm), rm, **{**DL._shared_kw(prm), **TEACHER_KW})
        else:
            raise ValueError(pol)
    elif base in MINE:
        prm = kw.pop("_prm", {})
        spec = dict(MINE[base]); cls = getattr(DL, spec.pop("cls"))
        path = mdl.format(site=_CUR["site"])
        if not os.path.exists(path):         # forest absent from the training data (tiny runs only): all-forest model
            path = os.path.join(os.path.dirname(path), "all.npz")
        _CUR["model"] = path
        if spec.get("role_model"):           # learned relay <-> searcher scorer next to the block scorer
            spec["role_model"] = os.path.join(os.path.dirname(path), "role_" + os.path.basename(path))
        P = cls(model=path, **{**prm, **RO.VARIANTS["ro_xcraq"], **TEACHER_KW, **spec, **kw})
    else:
        P = _ORIG_MAKE(pol, kw)
    real = P.decide
    P._pol_t = [0.0]

    def timed(w):
        t0 = time.perf_counter()
        real(w)
        P._pol_t[0] += time.perf_counter() - t0
    P.decide = timed
    _CUR["P"] = P
    return P


def job(a):
    from optsearch.sim import engine as E
    W.make_pol = make_pol
    import _pool
    keep = int(os.environ.get("OPTSEARCH_KEEP_SITES", "1"))       # per-worker site caches kept (RAM)
    sid_now = a[2]
    for k in [k for k in _pool._SITE if k != sid_now][:max(len(_pool._SITE) - keep + (sid_now not in _pool._SITE), 0)]:
        _pool._SITE.pop(k)
    if not getattr(E.World, "_w22_wrapped", False):
        orig = E.World.result

        def result(self):
            r = orig(self)
            _CUR["res"] = r
            return r
        E.World.result = result
        E.World._w22_wrapped = True
    from optsearch.plan import respond as RS
    from optsearch.belief import grid as GR
    a = list(a); kw = dict(a[6])
    RS.LEAD_VALUE = bool(kw.pop("_lead_value", False))     # pipeline flags, same for every policy (P_TRUE_MODEL and
    GR.RECHECK_REJECTED = False                             # reviewer memory: w16_diag.mission's 'ptrue' / 'mem')
    a[6] = kw; a = tuple(a)
    _CUR["site"] = a[2]
    _CUR["model"] = None
    out = W.mission(a)
    r, P = _CUR["res"], _CUR["P"]
    rf = getattr(P, "role_flips", None)
    if not rf and hasattr(P, "role_log"):                 # role rollout: chosen flips in its log
        rf = [(q["t"], q["chosen"], P.role.get(q["chosen"])) for q in P.role_log if q.get("chosen") is not None]
    out.update(role_flips=len(rf or []), role_flip_t=[float(x[0]) for x in (rf or [])][:5], model=os.path.basename(_CUR["model"]) if _CUR.get("model") else None, obj_act_rb=float(r.get("obj_act_rb", float("nan"))), pos_act_T=float(r.get("pos_act_T", float("nan"))),
               pol_s=float(P._pol_t[0]), choice_hist=np.bincount(getattr(P, "choice_log", []) or [0], minlength=8).tolist()
               if hasattr(P, "choice_log") else None)
    return out


def paired(rows, a, b, key):
    A = {(r["seed"]): r[key] for r in rows if r["pol"] == a}
    B = {(r["seed"]): r[key] for r in rows if r["pol"] == b}
    s = sorted(set(A) & set(B))
    d = np.array([A[k] - B[k] for k in s], float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return float("nan"), float("nan"), len(d)
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d))), len(d)


def report(path, ref="ro_xcraq"):
    """all rows in <path>.ckpt.jsonl (every run into this file, e.g. several model sets) else <path>."""
    ck = path + ".ckpt.jsonl"
    rows = [json.loads(l)["r"] for l in open(ck)] if os.path.exists(ck) else [json.loads(l) for l in open(path)]
    pols = sorted({r["pol"] for r in rows}, key=lambda p: (ORDER.index(p.split(":")[0]) if p.split(":")[0] in ORDER
                                                          else 99, p))
    out = dict(path=path, n={p: sum(r["pol"] == p for r in rows) for p in pols}, mean={}, paired={}, forest={})
    print(f"{path}: n per policy {out['n']}")
    print(f"{'policy':12s} {'POS':>8s} {'obj_rb':>9s} {'obj_act':>9s} {'s/decision':>10s} {'policy s/mission':>16s} {'lost':>5s}")
    for p in pols:
        rr = [r for r in rows if r["pol"] == p]
        m = {k: float(np.nanmean([r[k] for r in rr])) for k in ("pos_T", "obj_rb", "obj_act_rb", "dec_mean", "pol_s", "lost")}
        out["mean"][p] = m
        print(f"{p:12s} {m['pos_T']:8.4f} {m['obj_rb']:9.0f} {m['obj_act_rb']:9.0f} {m['dec_mean']:10.4f} {m['pol_s']:16.1f} {m['lost']:5.2f}")
    print("paired differences (row - column policy), mean +- SE over seeds:")
    for p in pols:
        for q in ("rule_x", ref):
            if p == q or q not in pols or p == "rule_x":
                continue
            res = {k: paired(rows, p, q, k) for k in ("pos_T", "obj_rb", "obj_act_rb")}
            out["paired"][f"{p}-{q}"] = res
            print(f"  {p:11s} - {q:9s} n {res['pos_T'][2]:3d}  dPOS {res['pos_T'][0]:+.4f} +- {res['pos_T'][1]:.4f}   "
                  f"dobj_rb {res['obj_rb'][0]:+7.0f} +- {res['obj_rb'][1]:5.0f}   dobj_act {res['obj_act_rb'][0]:+7.0f} +- {res['obj_act_rb'][1]:5.0f}")
    print("per forest dPOS (mean over seeds; SE):")
    sites = sorted({r["site"] for r in rows})
    for p in pols:
        for q in ("rule_x", ref):
            if p == q or q not in pols or p == "rule_x":
                continue
            line = []
            for s in sites:
                m, se, n = paired([r for r in rows if r["site"] == s], p, q, "pos_T")
                out["forest"].setdefault(f"{p}-{q}", {})[s] = (m, se, n)
                line.append(f"{s.split('_')[1][:6]} {m:+.4f}({se:.4f})")
            print(f"  {p:11s} - {q:9s} " + "  ".join(line))
    json.dump(out, open(path.replace(".jsonl", "") + "_report.json", "w"), indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pols", default="rule_x,ro_xcraq,distilled")
    ap.add_argument("--models", default=None, help="dir with lofo_<forest>.npz")
    ap.add_argument("--model-file", default="lofo_{site}.npz")
    ap.add_argument("--seeds", type=int, default=48)
    ap.add_argument("--seed0", type=int, default=620000)
    ap.add_argument("--tmax", type=int, default=10800)
    ap.add_argument("--team", default="3:1")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--prm", default=None)
    ap.add_argument("--prm-key", default="best_mean_prm")
    ap.add_argument("--prm-map", default=None, help="fam=path,... knobs for a comms family's arms (fam, ro_roles@fam, "
                    "rl@fam); other arms take --prm")
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", default=None)
    ap.add_argument("--ref", default="ro_xcraq", help="teacher policy name for the paired table")
    ap.add_argument("--ptrue", default="v2", help="respond.P_TRUE_MODEL (finals pipeline: v2)")
    ap.add_argument("--lead-value", type=int, default=1, help="respond.LEAD_VALUE (finals pipeline: on)")
    a = ap.parse_args()
    if a.report:
        return report(a.report, a.ref)
    kw = {"ptrue": a.ptrue, "_lead_value": a.lead_value}
    if a.prm:
        kw["_prm"] = json.load(open(a.prm))[a.prm_key]
    if a.models:
        kw["_model"] = os.path.join(os.path.abspath(a.models), a.model_file)
    pmap_ = dict(x.split("=", 1) for x in a.prm_map.split(",")) if a.prm_map else {}   # family -> rule_best-like json

    def kw_for(p):
        b = p.split(":")[0]
        fam = b.split("@")[1] if "@" in b else (b if b in FAMS else None)
        k = dict(kw)
        if fam is not None and fam in pmap_:
            k["_prm"] = json.load(open(pmap_[fam]))[a.prm_key]
        if not (b in MINE or b.startswith("rl@")):
            k.pop("_model", None)             # rows that do not depend on the models
        return k
    jobs = [(p, a.team, W.SITES[(k // 2) % 6], a.seed0 + k, a.tmax, True, kw_for(p))
            for k in range(a.seeds) for p in a.pols.split(",")]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows = pmap(job, jobs, procs=a.procs, ckpt=a.out + ".ckpt.jsonl")
    with open(a.out, "w") as f:
        for r in rows:
            r.pop("chips", None)
            f.write(json.dumps(r) + "\n")
    report(a.out, a.ref)


if __name__ == "__main__":
    main()
