"""CI-3 confirm layer for the G-COMMS F1 rule ladder (counsel OP-150; experiments/G-COMMS/CHANGES.md "CI-3 port").

The G0 Bayes stopping rule (learn/g0_confirm.py, CIParams.mode 3, bayes_table) as a tunable confirm-layer option shared by
the rule, twin, branch, clair and adapt arms of campaign/gcomms.py, plus the env keep_cue flag (rf[3]).

  confirm spec (gcomms run --confirm SPEC): comma list of confirm variants; every config of the rule / twin / branch /
  clair arms is crossed with every variant (adapt inherits the rule's selected variant):
    rule          the rule's own confirm layer (config unchanged: name, PolicyParams; bitwise the default)
    ci3:C:CL      CI-3 with look cost C and release cost C_L (bayes_table(C, CL), C_F = 10), e.g. ci3:1:50
    ci3           the whole G0 CI-3 grid (6 c x 5 C_L = 30 variants)
  e.g. --confirm ci3:1:50 replaces the confirm layer; --confirm rule,ci3:1:50,ci3:2:150 lets successive halving pick.
  A CI variant's config is (name + "|ci3:C:CL", (PolicyParams, CIParams), Flags[, mode]); the PolicyParams are the rule
  config's own (G0's with_ci leaves them unchanged for ci3), so the rule's delivery layer is shared.
  keep_cue (gcomms run --keep-cue): world rf[3] = True (G0's env: a negative look no longer drops the candidate unless
  llr < -6.2, and a hit no longer books search effort). Off (default) = RF_ON.

Defaults (confirm None, keep_cue off) never reach this module's CI branch: every helper falls through to the original
call (baseline_policy / init_pstate / f1.rollout.make_runner) at trace time, so the default jaxprs are unchanged.

  python -m optsearch.campaign.run optsearch.campaign.gcomms_ci test OUT --old-src DIR [--keys 32]
    (1) T0 golden: gcomms' DUMP (f1 rule / twin configs, rule policy) old-vs-old control and old-vs-new, bitwise;
    (2) default-off gcomms outputs: run_cfgs (rule, twin, branch), run_clair (modes 0-2, 4, 5), run_adapt (all modes)
        and arm_configs names, pre-edit gcomms vs edited gcomms, bitwise (radio tier sik and t0);
    (3) CI-3 golden: CI-3 inside the ladder (run_cfgs, run_clair mode 0, run_adapt mode 0) == g0_confirm's runner on
        the same S / keys / configs / batch shape, bitwise, in the G0 world (hpair_f1, keep_cue on) and in a gcomms
        world (sik, keep_cue on); reported: == g0_confirm.rollouts as called by G0; non-vacuity (CI-3 != rule,
        keep_cue on != off).
"""
import argparse, functools, json, os, subprocess, sys
import numpy as np


# ------------------------------------------------------------------------------------------------------- spec
def _ci3(c, CL):
    return _ci3_cached(float(c), float(CL))


@functools.lru_cache(maxsize=None)
def _ci3_cached(c, CL):
    from optsearch.learn import g0_confirm as G0
    return G0.ci_from("ci3", dict(c=c, C_L=CL))


def _g(x):
    return f"{x:g}"


def parse_confirm(spec):
    """spec -> [(tag, CIParams | None)]; None = the rule's own confirm layer."""
    from optsearch.learn import g0_confirm as G0
    out = []
    for tok in spec.split(","):
        p = tok.strip().split(":")
        if p == ["rule"]:
            out.append(("rule", None))
        elif p == ["ci3"]:
            out += [(f"ci3:{_g(c)}:{_g(CL)}", _ci3(c, CL)) for c in G0.GRID["ci3"]["c"] for CL in G0.GRID["ci3"]["CL"]]
        elif p[0] == "ci3" and len(p) == 3:
            out.append((f"ci3:{_g(float(p[1]))}:{_g(float(p[2]))}", _ci3(float(p[1]), float(p[2]))))
        else:
            raise ValueError(f"confirm variant {tok!r}: rule | ci3 | ci3:C:CL")
    tags = [t for t, _ in out]
    assert len(set(tags)) == len(tags), f"duplicate confirm variants {tags}"
    return out


def expand(cfgs, variants):
    """cross configs (name, pp, fl, *rest) with confirm variants; the 'rule' variant keeps the config unchanged."""
    return [c if ci is None else (f"{c[0]}|{tag}", (c[1], ci)) + tuple(c[2:]) for c in cfgs for tag, ci in variants]


# ------------------------------------------------------------------------------------------------------- policy
def is_ci(prm):
    """(PolicyParams, CIParams) pair (plain tuple) vs PolicyParams (NamedTuple); a trace-time (pytree-structure) test."""
    return isinstance(prm, tuple) and not hasattr(prm, "_fields")


def init_ps(N, prm):
    from optsearch.f1.policies import init_pstate
    if not is_ci(prm):
        return init_pstate(N)
    from optsearch.learn.g0_confirm import init_cistate
    return (init_pstate(N), init_cistate(N))


def policy(prm, S, obs, ps, st):
    """baseline_policy for plain configs; g0_confirm.ci_policy (truth = st.c.true & st.c.active, as G0's runner;
    read by mode 4 only, diagnostics otherwise) for CI configs."""
    from optsearch.f1.policies import baseline_policy
    if not is_ci(prm):
        return baseline_policy(prm, S, obs, ps)
    from optsearch.learn.g0_confirm import ci_policy
    return ci_policy(prm, S, obs, ps, st.c.true & st.c.active)


def f1_runner(N, H, cf):
    """run_cfgs' runner: f1.rollout.make_runner (plain configs) or g0_confirm.make_runner (CI configs)."""
    if is_ci(cf[0][1]):
        from optsearch.learn.g0_confirm import make_runner
        return make_runner(N, H)
    from optsearch.f1.rollout import make_runner
    return make_runner(N, H)


def grouped(run):
    """decorator for gcomms run_cfgs / run_clair / run_adapt (S, w, N, ks, cf, ...): a config list holding both plain
    and CI configs (different pytree structures, not stackable) runs as one call per structure, results back in config
    order. A homogeneous list is a single pass-through call (the default path)."""
    @functools.wraps(run)
    def wrapped(S, w, N, ks, cf, *a, **k):
        key = lambda c: (is_ci(c[1]),) + ((tuple(np.shape(c[1][1].tab)),) if is_ci(c[1]) else ())
        groups = {}
        for i, c in enumerate(cf):
            groups.setdefault(key(c), []).append(i)
        if len(groups) <= 1:
            return run(S, w, N, ks, cf, *a, **k)
        out = [None] * len(cf)
        for idx in groups.values():
            for i, r in zip(idx, run(S, w, N, ks, [cf[i] for i in idx], *a, **k)):
                out[i] = r
        return out
    return wrapped


# ------------------------------------------------------------------------------------------------------- test job
DEF = r'''
import sys, numpy as np, jax
from optsearch.campaign.run import repoint
repoint()
from optsearch.campaign import gcomms as G
out, n = sys.argv[1], int(sys.argv[2])
ks = np.asarray(jax.random.split(jax.random.PRNGKey(7350), n))
res, names = {}, {}
for tier in ("sik", "t0"):
    w, S = G.world("E2b_olympic", tier, "chip")
    arms = G.arm_configs(w, 4)
    for a in ("rule", "twin", "branch", "clair", "chain", "rtr", "r0"):
        names[f"{tier}|{a}"] = [c[0] for c in arms[a]]
    rule = {c[0]: c for c in arms["rule"]}
    sel = [rule["rtr:0:s1"], rule["sbd:1:s1"], rule["chain:1:s1"]]
    jobs = [("rule", G.run_cfgs, sel), ("twin", G.run_cfgs, [c for c in arms["twin"] if c[0] == "oracle:rtr0:s1"]),
            ("branch", G.run_cfgs, [c for c in arms["branch"] if c[0] == "branch:rtr:0:s1"])]
    md = (0, 1, 2, 4, 5) if tier != "t0" else (0,)
    jobs.append(("clair", G.run_clair, [(f"clair{m}:" + c[0], c[1], c[2], m) for m in md for c in sel[:2]]))
    if tier != "t0":
        jobs.append(("adapt", G.run_adapt, [(f"adapt{m}:" + sel[0][0], sel[0][1], sel[0][2], m) for m in G.ADAPT_MODES]))
    for a, fn, cf in jobs:
        for c, r in zip(cf, fn(S, w, 4, ks, cf)):
            for f, v in r.items():
                res[f"{tier}|{a}|{c[0]}|{f}"] = v
np.savez(out, names=np.asarray(repr(sorted(names.items()))), **res)
print("dumped", len(res), "arrays", flush=True)
'''


def _sub(src, script, *args):
    xf = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true").strip()
    env = dict(os.environ, PYTHONPATH=src, XLA_FLAGS=xf)
    r = subprocess.run([sys.executable, "-c", script, *map(str, args)], env=env, capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-3000:], flush=True)
    if r.returncode:
        raise SystemExit(f"subprocess failed ({src})")


def _cmp(x, y):
    return sorted(set(x.files) ^ set(y.files)) + [k for k in x.files if k in y.files and not np.array_equal(x[k], y[k])]


def ci3_golden(m, n):
    """CI-3 inside the ladder == g0_confirm's runner, same S / keys / configs / batch shape (bitwise)."""
    import jax
    from optsearch.campaign import gcomms as G
    from optsearch.learn import g0_confirm as G0, hpair_f1 as HF
    from optsearch.f1 import claims as CL
    from optsearch.f1.rollout import stack
    ks = np.asarray(jax.random.split(jax.random.PRNGKey(7351), n))
    var = parse_confirm("ci3:1:50,ci3:0.25:500")
    FL = ("tau", "t_find", "t_conf", "t_deliv", "nfd", "conn_steps", "fly_steps")
    ok, n_cmp, bad, ext = True, 0, [], {}
    for wtag, N in (("g0", 16), ("sik_kc", 4)):
        if wtag == "g0":
            w, S = HF.world("E2b_olympic")                       # G0's env (base clearing, keep_cue on)
            rules = [c for c in CL.configs(w, N) if not c[0].startswith("oracle")]
        else:
            w, S = G.world("E2b_olympic", "sik", "chip", keep_cue=True)
            rules = G.arm_configs(w, N)["rule"]
        rule = {c[0]: c for c in rules}
        base = [rule["rtr:0:s1"], rule["sbd:1:s1"]]
        ci = expand(base, var)                                   # 4 CI-3 configs
        ch = CL.chunk(N, w)
        rep = lambda cf: (np.concatenate([ks] * len(cf)), stack([c[2] for c in cf for _ in range(n)]),
                          stack([c[1] for c in cf for _ in range(n)]))
        K, fl, pr = rep(ci)
        ref = G._split(G._exec(G0.make_runner(N, G.H), S, K, fl, pr, ch), n, len(ci))   # G0's runner, ladder batching
        got = {"run_cfgs": G.run_cfgs(S, w, N, ks, ci),
               "clair0": G.run_clair(S, w, N, ks, [(f"clair0:{c[0]}", c[1], c[2], 0) for c in ci])}
        if S.radio is not None:
            got["adapt0"] = G.run_adapt(S, w, N, ks, [(f"adapt0:{c[0]}", c[1], c[2], 0) for c in ci])
        for path, rs in got.items():
            for c, r0, r1 in zip(ci, ref, rs):
                for f in [f for f in FL if f in r0 or f in r1]:
                    n_cmp += 1
                    if f not in r0 or f not in r1 or not np.array_equal(r0[f], r1[f]):
                        ok = False
                        bad.append(f"{wtag}|{path}|{c[0]}|{f}")
        # reported: g0_confirm.rollouts exactly as G0 calls it (its own batch shape)
        tau_r, _ = G0.rollouts(S, w, N, ci, ks)
        ext[f"{wtag}_rollouts_tau_equal"] = int(all(np.array_equal(tau_r[i], ref[i]["tau"]) for i in range(len(ci))))
        # non-vacuity: CI-3 changes the outcome vs the rule's own confirm layer; mixed list through grouped()
        mix = G.run_cfgs(S, w, N, ks, [base[0], ci[0], base[1]])
        ext[f"{wtag}_grouped_equal"] = int(np.array_equal(mix[1]["tau"], ref[0]["tau"]))
        ext[f"{wtag}_ci3_differs_from_rule"] = int(any(not np.array_equal(ref[2 * i]["tau"], mix[2 * i]["tau"])
                                                     for i in range(2)))
        J = lambda r: round(float(G.J(r["tau"][:, G.RI]).mean()), 1)
        ext[f"{wtag}_J8h"] = {"rule": [J(r) for r in (mix[0], mix[2])], "ci3": [J(r) for r in ref]}
        G.progress()
    # keep_cue on vs off (env flag) changes the rule's outcome; CI-3 also runs under keep_cue off
    w0, S0 = G.world("E2b_olympic", "sik", "chip")
    w1, S1 = G.world("E2b_olympic", "sik", "chip", keep_cue=True)
    r0 = {c[0]: c for c in G.arm_configs(w0, 4)["rule"]}["rtr:0:s1"]
    a, b = G.run_cfgs(S0, w0, 4, ks, [r0])[0], G.run_cfgs(S1, w1, 4, ks, [r0])[0]
    ext["keep_cue_changes_rule"] = int(not np.array_equal(a["tau"], b["tau"]))
    cko = G.run_cfgs(S0, w0, 4, ks, expand([r0], var[:1]))[0]
    ext["ci3_kc_off_runs"] = int(cko["tau"].shape == a["tau"].shape)
    names = [c[0] for c in G.arm_configs(w1, 4, confirm="rule,ci3:1:50")["clair"]][:3]
    ext["confirm_names_sample"] = names
    m.update(ci3_golden_ok=int(ok), ci3_n_compared=n_cmp, ci3_mismatch=bad[:12], **ext)
    return ok and ext["g0_ci3_differs_from_rule"] and ext["sik_kc_ci3_differs_from_rule"] \
        and ext["g0_grouped_equal"] and ext["sik_kc_grouped_equal"]


def cmd_test(a):
    from optsearch.campaign import gcomms as G
    os.makedirs(a.out, exist_ok=True)
    new_src = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    G._prog[1] = 7
    m = {}
    # (1) T0 golden (gcomms DUMP): old, old control, new
    p = {k: os.path.join(a.out, f"{k}.npz") for k in ("t0_old", "t0_ctl", "t0_new", "d_old", "d_ctl", "d_new")}
    for k, src in (("t0_old", a.old_src), ("t0_ctl", a.old_src), ("t0_new", new_src)):
        _sub(src, G.DUMP, p[k], a.keys, "default")
        G.progress()
    x, c, y = (np.load(p[k]) for k in ("t0_old", "t0_ctl", "t0_new"))
    ctl, bad = _cmp(x, c), _cmp(x, y)
    m.update(t0_golden_ok=int(not ctl and not bad and len(x.files) > 0), t0_n_arrays=len(x.files),
             t0_mismatch=bad[:8], t0_control_mismatch=ctl[:8])
    # (2) default-off gcomms outputs: pre-edit vs edited gcomms
    for k, src in (("d_old", a.old_src), ("d_ctl", a.old_src), ("d_new", new_src)):
        _sub(src, DEF, p[k], a.keys)
    G.progress()
    x, c, y = (np.load(p[k]) for k in ("d_old", "d_ctl", "d_new"))
    ctl, bad = _cmp(x, c), _cmp(x, y)
    m.update(default_off_ok=int(not ctl and not bad and len(x.files) > 1), default_n_arrays=len(x.files),
             default_mismatch=bad[:8], default_control_mismatch=ctl[:8])
    for k in ("t0_ctl", "d_ctl"):
        os.remove(p[k])
    json.dump(m, open(os.path.join(a.out, "gcomms_ci_test.metrics.json"), "w"), indent=1, default=str)
    # (3) CI-3 golden (this process, edited code)
    m["ci3_ok"] = int(bool(ci3_golden(m, a.keys)))
    m["golden_ok"] = int(m["t0_golden_ok"] and m["default_off_ok"] and m["ci3_ok"])
    G.progress()
    json.dump(m, open(os.path.join(a.out, "gcomms_ci_test.metrics.json"), "w"), indent=1, default=str)
    print("gcomms_ci test:", json.dumps(m, default=str), flush=True)
    if not m["golden_ok"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("test"); t.add_argument("out"); t.add_argument("--old-src", required=True)
    t.add_argument("--keys", type=int, default=32)
    a = ap.parse_args()
    {"test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
