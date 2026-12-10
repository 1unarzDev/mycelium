"""G3 confirmatory drivers (Docs/Research/optsearch/experiments/freeze/G3.md, sections 4-9; W3 section 8 items 2-9).

Every runner is opt-in code on top of F0-0.2 with defaults unchanged. Held-out packs are read only through
f0.world (WP_DIR repointed with --wp); nothing here prints link statistics.

  keys     --wp DIR --sites S,..  OUT.json      key blocks (roots 61-65, pool 16384, n 2048) + stratified prefixes,
                                                 I14 per prefix, sha256 per (site, root, n).  [G3 step 4 only]
  hg31     OUT --site S [--wp DIR] [--Ns 4,16,64] [--bases canopy,canopy+mast,clearing,forward] [--motions ...]
                 [--gates on,off] [--explore]   H-G3-1 cells (conditional estimator, g3_analyze schema)
  v1       OUT --site S [--wp DIR]               V1 positive control (fixed oracle config, root 63)
  hg32     OUT --site S [--wp DIR]               H-G3-2 contact cells (rule-only tuning, 30-min contact bins)
  hg33     OUT --cells S:base:N,.. [--wp DIR]    H-G3-3 (W7 B2 bound vs rule / oracle, root 61/62 keys)
  hg34     OUT --cells S:motion:base:rule:role,.. [--wp DIR]   H-G3-4 (Bk vs Da, rf[3] on, root 61 tune / 64 eval)
  fwdcache --wp DIR --bases-dir DIR --sites S,..  forward-base link cache via world.py (no output of link values)
  export   OUT_inputs.json --raw DIR [--wp DIR] [--near E2c_rainier,E5d_redriver]   inputs.json for g3_analyze
"""
import argparse, glob, json, os, sys, time
from optsearch.f0 import env as E
import numpy as np

H = 480
RIS = (1, 3)                              # r_a 50, 200 (indices into P.r_a_m)
RA = (25, 50, 100, 200)
POOL, NBLOCK = 16384, 2048
ROOT_TUNE, ROOT_EVAL, ROOT_V1, ROOT_HG34, ROOT_EXPL = 61, 62, 63, 64, 65
BUDGET31 = {4: (64, 2048), 16: (64, 2048), 64: (32, 1024)}
BUDGET32 = {4: (64, 2048), 8: (64, 2048), 16: (64, 2048), 32: (32, 1024), 64: (32, 1024), 128: (32, 512)}
FIELDS = ("tau", "t_find", "t_conf", "nfd", "in_area0", "conn_steps", "fly_steps", "conn_bins", "fly_bins")
NEAR_SITES = ("E2c_rainier", "E5d_redriver")

# --tier (D0088): which simulator tier the runners use. "f0" (default) resolves exactly the modules this file imported
# before the flag existed, so F0 behaviour is unchanged (tests/test_g3_tier.py). "f1" resolves optsearch.f1.* (F1
# fidelity tier, design/f1_build_plan.md); hg33/hg34/fwdcache/rugged stay F0-only.
TIER = "f0"


def tier_mod(name, tier=None):
    import importlib
    return importlib.import_module(f"optsearch.{tier or TIER}.{name}")


def _f0_only(what):
    if TIER != "f0":
        raise SystemExit(f"{what} is F0-only; --tier {TIER} is not supported for it")


# ------------------------------------------------------------------ setup
def setup(wp=None, bases_dir=None, log_bins=True):
    W, RO = tier_mod("world"), tier_mod("rollout")
    if wp:
        W.WP_DIR = os.path.expanduser(wp)
    if bases_dir:
        d = list(W.staged_base_links.__defaults__)
        d[-1] = os.path.expanduser(bases_dir)
        W.staged_base_links.__defaults__ = tuple(d)
    RO.LOG_BINS = log_bins
    # campaign.run patches f0.rollout.run_batch with a heartbeat AFTER patch_chunk has imported scripts.mve_a2, which
    # keeps the unpatched name; rebind so the guard's stall detector sees progress during run_cell batches.
    from optsearch.scripts import mve_a2 as A2
    A2.run_batch = RO.run_batch
    if TIER != "f0":            # scripts.mve_a2 binds F0 names at import; point them at the selected tier
        E_ = tier_mod("env")
        PO_ = tier_mod("policies")
        A2.E, A2.build_world, A2.stack = E_, W.build_world, RO.stack
        A2.make_config, A2.arm_grid, A2.baseline_policy = PO_.make_config, PO_.arm_grid, PO_.baseline_policy
    return W


def site_static(site):
    E = tier_mod("env")
    build_world = tier_mod("world").build_world
    w = build_world(site, 75, "static")
    return E.to_static(w), float(w.area_mass)


KEYFILE = None          # G3 confirmatory runs: frozen key arrays (g3_keys.npz, hashes in g3_keys.json); never regenerated
_KEYS = {}


def frozen_block(site, root, n):
    import hashlib
    if not _KEYS:
        z = np.load(KEYFILE)
        H_ = json.load(open(KEYFILE[:-4] + ".json"))["keys"]
        for k in z.files:
            a = z[k]
            assert hashlib.sha256(np.ascontiguousarray(a.astype(np.uint32)).tobytes()).hexdigest() == H_[k]["sha256"], k
            _KEYS[k] = a
    return _KEYS[f"{site}|{root}|{n}"]


def heartbeat(msg=""):
    print(f'RC-PROGRESS {{"g3": "{msg}"}}', flush=True)


def block(site, root, n, S_m=None):
    """Stratified prefix of size n of the site's balanced 2048-key block for `root` (G3 section 6). With KEYFILE set,
    the frozen arrays are used (hash-checked)."""
    if KEYFILE:
        return frozen_block(site, root, n)
    C = tier_mod("checks")
    balanced_keys, stratified_prefix = C.balanced_keys, C.stratified_prefix
    S, m = S_m or site_static(site)
    b = balanced_keys(S, m, root, NBLOCK, pool=POOL)
    return b if n == NBLOCK else stratified_prefix(S, m, b, n)


def i14_record(S, m, keys):
    C = tier_mod("checks")
    in_area_share, i14_ok = C.in_area_share, C.i14_ok
    sh = in_area_share(S, keys)
    ok, z = i14_ok(sh, m, len(keys))
    return dict(n=len(keys), share=sh, area_mass=m, z=float(z), ok=bool(ok))


def J(t):
    return np.where(t < 0, H, np.minimum(t, H)).astype(float)


def cond_lat(tau, tc):
    det = tc >= 0
    return float((J(tau) - tc)[det].mean()) if det.any() else np.nan


def paired_ci(fn, n, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    pt = fn(np.arange(n))
    bs = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return float(pt), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))


def cell_row(key, rule, orc, ri):
    """g3_analyze hg31 schema: dlat (conditional estimator) and Hc = J8h rule - oracle, paired over the same keys."""
    n = len(rule["tau"])
    dl = paired_ci(lambda i: cond_lat(rule["tau"][i, ri], rule["t_conf"][i]) - cond_lat(orc["tau"][i, ri], orc["t_conf"][i]), n)
    hc = paired_ci(lambda i: J(rule["tau"][i, ri]).mean() - J(orc["tau"][i, ri]).mean(), n)
    return dict(key, r_a=RA[ri], dlat=dl[0], dlat_lo=dl[1], dlat_hi=dl[2], Hc=hc[0], Hc_lo=hc[1], Hc_hi=hc[2])


def save_npz(path, ev):
    """int32 for every counter (G3 8.1): never narrower than the env's int32."""
    out = {}
    for k, d in ev.items():
        for f, v in d.items():
            v = np.asarray(v)
            out[f"{k}|{f}"] = v.astype(np.int32) if v.dtype.kind in "iu" else v
    np.savez_compressed(path, **out)


# ------------------------------------------------------------------ H-G3-1
def rule_only_cell(w, N, kt, ke, layer="greedy"):
    """20 rule configs (no oracle twins): tuning on kt, evaluation of the selected config per r_a on ke."""
    from optsearch.scripts import mve_a2 as A2
    E = tier_mod("env")
    S = E.to_static(w)
    ch = A2.chunk_for(N, w.Rp)
    cf = [c for c in A2.configs(w, N, layer) if c[0] != "oracle"]
    rb = A2.batch_fn(layer)
    nt = len(kt)
    o = rb(S, N, np.concatenate([kt] * len(cf)), A2.stack([c[3] for c in cf for _ in range(nt)]),
           A2.stack([c[2] for c in cf for _ in range(nt)]), H, chunk=ch)
    Jt = A2.J_of(o["tau"]).reshape(len(cf), nt, 4).mean(1)
    sel = [int(np.argmin(Jt[:, r])) for r in range(4)]
    need = sorted(set(sel))
    ne = len(ke)
    oe = rb(S, N, np.concatenate([ke] * len(need)), A2.stack([cf[i][3] for i in need for _ in range(ne)]),
            A2.stack([cf[i][2] for i in need for _ in range(ne)]), H, chunk=ch)
    ev = {f"{cf[i][0]}:{cf[i][1]}": {f: oe[f][j * ne:(j + 1) * ne] for f in FIELDS if f in oe} for j, i in enumerate(need)}
    return {"sel": [f"{cf[i][0]}:{cf[i][1]}" for i in sel], "J_tune": Jt.round(2).tolist()}, ev


def hg31_site(out, site, Ns=(4, 16, 64), bases=("canopy", "canopy+mast", "clearing", "forward"),
              motions=("hashimoto", "fast"), gates=(1, 0), explore=False, keys_override=None):
    from optsearch.scripts import mve_a2 as A2
    E = tier_mod("env")
    build_world = tier_mod("world").build_world
    os.makedirs(os.path.join(out, "cells"), exist_ok=True)
    rowsf = os.path.join(out, "hg31_rows.jsonl")
    done = {json.loads(l)["cell_id"] for l in open(rowsf)} if os.path.exists(rowsf) else set()
    Sm = site_static(site)
    oracle_store = {}
    for N in Ns:
        n_t, n_e = BUDGET31[N]
        kt, ke = keys_override or (block(site, ROOT_TUNE, n_t, Sm), block(site, ROOT_EVAL, n_e, Sm))
        for motion in motions:
            for gate in gates:
                g = bool(gate)
                for base in sorted(bases, key=lambda b: b == "canopy+mast"):       # canopy before its mast twin
                    mast = int(base == "canopy+mast")
                    b0 = "canopy" if mast else base
                    cid = f"{site}|{b0}|{mast}|{N}|{motion}|{gate}"
                    if cid in done and not (b0 == "canopy" and not mast):
                        continue
                    t0 = time.time()
                    rf = E.rf_flags(gate=g, refix=g, sublink=g, mast=bool(mast))   # G3 'gate' = the whole realism bundle
                    w = build_world(site, 75, motion, base=b0, rf=rf)
                    if not mast:
                        tune, best, ev, neps = A2.run_cell(w, N, len(kt), len(ke), keys_t=kt, keys_e=ke, fields=FIELDS)
                        rsel = [tune["sel"][best[r]][r] for r in range(4)]
                        osel = tune["sel"]["oracle"]
                        if b0 == "canopy":
                            oracle_store[(N, motion, gate)] = (osel, {k: ev[k] for k in set(osel)})
                    else:
                        osel, oev = oracle_store[(N, motion, gate)]
                        tune, ev = rule_only_cell(w, N, kt, ke)
                        rsel = tune["sel"]
                        ev.update(oev)
                    key = dict(site=site, base=b0, mast=mast, N=N, motion=motion, gate=gate)
                    rows = [cell_row(key, ev[rsel[ri]], ev[osel[ri]], ri) for ri in RIS]
                    rec = dict(cell_id=cid, rows=rows, rule_sel=rsel, oracle_sel=osel, n_t=len(kt), n_e=len(ke),
                               secs=round(time.time() - t0, 1),
                               contact_best_r50=float((ev[rsel[1]]["conn_steps"] / np.maximum(ev[rsel[1]]["fly_steps"], 1)).mean()))
                    if explore and g and b0 == "canopy" and not mast and N == 16:
                        rec["explore"] = explore_arms(site, motion, N, kt, ke, w, rsel, ev, osel)
                    save_npz(os.path.join(out, "cells", cid.replace("|", "_") + ".npz"), ev)
                    heartbeat(cid)
                    if cid not in done:
                        with open(rowsf, "a") as f:
                            f.write(json.dumps(rec, default=float) + "\n")
                    done.add(cid)


def explore_arms(site, motion, N, kt, ke, w, rsel, ev, osel):
    """G3 section 8.4 (exploratory): paired-branch sensitivity of the best rule (Flags.branch) and the gate-alone arm
    rf = (1, 0, 1), both on the canopy gate-on N = 16 cell."""
    from optsearch.scripts import mve_a2 as A2
    E = tier_mod("env")
    build_world = tier_mod("world").build_world
    run_batch, stack = tier_mod("rollout").run_batch, tier_mod("rollout").stack
    S = E.to_static(w)
    cf = {f"{c[0]}:{c[1]}": c for c in A2.configs(w, N)}
    c = cf[rsel[1]]
    br = E.Flags(perfect=np.asarray(False), sbd=np.asarray(c[3].sbd), branch=np.asarray(True))
    ob = run_batch(S, N, ke, stack([br] * len(ke)), stack([c[2]] * len(ke)), H, chunk=A2.chunk_for(N, w.Rp))
    r = ev[rsel[1]]
    det = r["t_find"] >= 0
    assert np.array_equal(r["t_find"], ob["t_find"])
    dP = paired_ci(lambda i: float((J(r["tau"][i, 1]) - J(ob["tau"][i, 1]))[det[i]].mean()), len(ke))
    dC = cell_row({}, r, ev[osel[1]], 1)
    # NOTE (MVE-A2 A3.1): rf = (1, 0, 1) in env order is (refix on, imagery gate OFF, sublink on), i.e. the bundle
    # WITHOUT the gate. It was mislabelled 'gate_alone' in G3-confirm/exploratory.json; the key is kept for
    # reproducibility, and the true gate-only arm is E.rf_flags(gate=1).
    wg = build_world(site, 75, motion, base="canopy", rf=E.rf_flags(refix=1, sublink=1))      # = (1, 0, 1): bundle WITHOUT the gate
    tune, best, evg, _ = A2.run_cell(wg, N, len(kt), len(ke), keys_t=kt, keys_e=ke, fields=FIELDS)
    gate_alone = cell_row({}, evg[tune["sel"][best[1]][1]], evg[tune["sel"]["oracle"][1]], 1)
    return dict(paired_dlat=dP, conditional_dlat=[dC["dlat"], dC["dlat_lo"], dC["dlat_hi"]],
                paired_vs_conditional_abs=abs(dP[0] - dC["dlat"]), gate_alone_rf101=gate_alone)


# ------------------------------------------------------------------ V1 and H-G3-2
V1_CFG = ("rtr", 0)     # fixed oracle config: perfect-comm twin of rtr:0 (m = 2, alt 60 m)


def v1_site(out, site, Ns=(16, 64, 128), n=1024, motion="hashimoto"):
    E = tier_mod("env")
    make_config, arm_grid = tier_mod("policies").make_config, tier_mod("policies").arm_grid
    run_batch, stack = tier_mod("rollout").run_batch, tier_mod("rollout").stack
    build_world = tier_mod("world").build_world
    from optsearch.scripts import mve_a2 as A2
    Sm = site_static(site)
    ke = block(site, ROOT_V1, n, Sm)
    res = {}
    for N in Ns:
        w = build_world(site, 75, motion, base="clearing", rf=E.rf_flags(gate=1, refix=1, sublink=1))
        S = E.to_static(w)
        pp, _ = make_config(V1_CFG[0], arm_grid(V1_CFG[0], w.mobile)[V1_CFG[1]], w, N, w.mobile)
        fl = E.Flags(perfect=np.asarray(True), sbd=np.asarray(False))
        o = run_batch(S, N, ke, stack([fl] * n), stack([pp] * n), H, chunk=A2.chunk_for(N, w.Rp))
        f = o["tau"][:, 1] >= 0
        ia = o["in_area0"].astype(bool)
        res[N] = dict(P8h=float(f.mean()), P8h_se=float(f.std() / np.sqrt(n)), P8h_in=float(f[ia].mean()),
                      P8h_in_se=float(f[ia].std() / np.sqrt(ia.sum())))
    ok_p = all(res[b]["P8h"] >= res[a]["P8h"] - 1.96 * np.hypot(res[a]["P8h_se"], res[b]["P8h_se"]) for a, b in zip(Ns, Ns[1:]))
    ok_i15 = all(res[b]["P8h_in"] >= res[a]["P8h_in"] - 1.96 * np.hypot(res[a]["P8h_in_se"], res[b]["P8h_in_se"]) for a, b in zip(Ns, Ns[1:]))
    rec = dict(site=site, V1=bool(ok_p and ok_i15), I15=bool(ok_i15), P_nondecreasing=bool(ok_p), byN=res, root=ROOT_V1, n=n,
               cfg=f"oracle twin of {V1_CFG[0]}:{V1_CFG[1]}", motion=motion)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "v1.jsonl"), "a") as fh:
        fh.write(json.dumps(rec, default=float) + "\n")
    return rec


def hg32_site(out, site, Ns=(4, 8, 16, 32, 64, 128), motions=("hashimoto", "static"), hg31_dir=None, v1_ok=None):
    """Rule-only tuning (20 configs, root 61), evaluation root 62; c = time in contact (conn/fly) of the best rule
    (r_a 50 selection); 30-min contact bins. Hashimoto N 4/16/64 reuse the H-G3-1 clearing gate-on cells if present.
    N = 128 runs only if V1 passed for the site (v1_ok)."""
    build_world = tier_mod("world").build_world
    os.makedirs(os.path.join(out, "cells"), exist_ok=True)
    rowsf = os.path.join(out, "hg32_rows.jsonl")
    done = {(json.loads(l)["motion"], json.loads(l)["N"]) for l in open(rowsf)} if os.path.exists(rowsf) else set()
    Sm = site_static(site)
    for motion in motions:
        for N in Ns:
            if (motion, N) in done or (N >= 128 and not v1_ok):
                continue
            src = None
            if hg31_dir and motion == "hashimoto" and N in BUDGET31:
                p = os.path.join(hg31_dir, "cells", f"{site}_clearing_0_{N}_hashimoto_1.npz")
                rp = os.path.join(hg31_dir, "hg31_rows.jsonl")
                if os.path.exists(p) and os.path.exists(rp):
                    rec31 = [json.loads(l) for l in open(rp) if json.loads(l)["cell_id"] == f"{site}|clearing|0|{N}|hashimoto|1"]
                    if rec31:
                        z = np.load(p)
                        k = rec31[0]["rule_sel"][1]
                        ev = {f: z[f"{k}|{f}"] for f in FIELDS if f"{k}|{f}" in z.files}
                        src = "hg31"
            if src is None:
                n_t, n_e = BUDGET32[N]
                w = build_world(site, 75, motion, base="clearing", rf=E.rf_flags(gate=1, refix=1, sublink=1))
                tune, evs = rule_only_cell(w, N, block(site, ROOT_TUNE, n_t, Sm), block(site, ROOT_EVAL, n_e, Sm))
                ev = evs[tune["sel"][1]]
                save_npz(os.path.join(out, "cells", f"{site}_{motion}_{N}.npz"), {tune["sel"][1]: ev})
                src = "hg32"
            c = float((ev["conn_steps"] / np.maximum(ev["fly_steps"], 1)).mean())
            bins = (np.asarray(ev["conn_bins"]).sum(0) / np.maximum(np.asarray(ev["fly_bins"]).sum(0), 1)).tolist() if "conn_bins" in ev else None
            with open(rowsf, "a") as fh:
                fh.write(json.dumps(dict(site=site, motion=motion, N=N, c=c, c_bins_30min=bins, source=src)) + "\n")


# ------------------------------------------------------------------ H-G3-3
def hg33_cells(out, cells, iters=200):
    """W7's B2 bound (bound.f0_b2) vs the best tuned rule and the oracle in the bound's scope (static, f = 0, imagery
    gate, r_a 50), with G3 keys: tuning = root-61 prefix, evaluation = in-area stratum of the root-62 block."""
    _f0_only("hg33_cells")
    import dataclasses
    from optsearch.bound import f0_b2
    from optsearch.f0 import env as E, policies as PO
    from optsearch.f0.params import F0Params
    from optsearch.f0.checks import in_area_mask
    from optsearch.f0.rollout import run_batch, stack
    from optsearch.f0.world import build_world
    from optsearch.scripts import mve_a2 as A2
    p0 = E.P
    E.P = PO.P = dataclasses.replace(F0Params(), fa_rate=0.0)
    rows = []
    try:
        for c in cells:
            site, base, N = c.split(":")
            N = int(N)
            Sm = site_static(site)
            b = f0_b2.bound_cell(site, base, N, iters=iters)
            w = build_world(site, 75, "static", base=base, rf=E.rf_flags(gate=1, refix=1, sublink=1))
            S = E.to_static(w)
            n_t, n_e = BUDGET31.get(N, (32, 1024))
            kt = block(site, ROOT_TUNE, n_t, Sm)
            ke_full = block(site, ROOT_EVAL, NBLOCK, Sm)
            ks = ke_full[in_area_mask(S, ke_full)][: n_e // 2]
            fn = A2.run_cell.__wrapped__ if hasattr(A2.run_cell, "__wrapped__") else A2.run_cell
            tune, best, ev, _ = fn(w, N, len(kt), 16, keys_t=kt, keys_e=ks[:16])
            br = best[1]
            cf = {f"{x[0]}:{x[1]}": x for x in A2.configs(w, N)}
            Jm = {}
            for name in (tune["sel"][br][1], tune["sel"]["oracle"][1]):
                x = cf[name]
                o = run_batch(S, N, ks, stack([x[3]] * len(ks)), stack([x[2]] * len(ks)), H, chunk=A2.chunk_for(N, w.Rp))
                Jm[name] = J(o["tau"][:, 1])
            am = float(w.area_mass)
            full = lambda x: am * x + (1 - am) * H
            se = lambda j: float(j.std(ddof=1) / np.sqrt(len(j)))
            jr, jo = Jm[tune["sel"][br][1]], Jm[tune["sel"]["oracle"][1]]
            Jr = full(jr.mean())
            gap = lambda x: 100 * (full(x) - b["B2"]) / full(x)
            rows.append(dict(site=site, N=N, base=base, gap_pct=gap(jr.mean()), gap_lo=gap(jr.mean() - 1.96 * se(jr)),
                             gap_hi=gap(jr.mean() + 1.96 * se(jr)), J_rule=Jr, J_rule_se=am * se(jr), J_oracle=full(jo.mean()),
                             J_oracle_se=am * se(jo), B2=b["B2"], best_rule=br, n_in=len(ks)))
            os.makedirs(out, exist_ok=True)
            json.dump(rows, open(os.path.join(out, "hg33_cells.json"), "w"), indent=1, default=float)
    finally:
        E.P = PO.P = p0
    return rows


# ------------------------------------------------------------------ H-G3-4
def hg34_cells(out, cells, n_t=256, n_e=2048):
    """X3 A2 protocol (verify.a2) on G3-selected cells: rf = (1,1,1,1,0,0) keep-cue on, N from the cell, comm arms
    oracle + the cell's best comm rule; Bk / D / Da 8-config grids; tuning = root-61 prefix (n_t), evaluation = the
    fresh root-64 block. Emits the hg34 schema (site, role, gap_bk, dDa, dDa_lo, dDa_hi)."""
    _f0_only("hg34_cells")
    from optsearch.f0 import env as E
    from optsearch.f0.policies import make_config
    from optsearch.f0.world import build_world
    from optsearch.verify import runner as VR, policies as VP, x3, analyze as AN
    from optsearch.verify.a2 import POLS
    rng = np.random.default_rng(1)
    rows = []
    g = x3.grids()
    for cdef in cells:
        site, motion, base, rule, role, N = cdef
        N = int(N)
        Sm = site_static(site)
        kt = block(site, ROOT_TUNE, n_t, Sm)
        ke = block(site, ROOT_HG34, n_e, Sm)
        w = build_world(site, 75, motion, base=base, rf=E.rf_flags(gate=1, refix=1, sublink=1, keep_cue=1))
        S = E.to_static(w)
        evs = {}
        for comm in ("oracle", rule):
            cf = []
            for lab, gname in POLS.items():
                for gi, c in enumerate(g[gname]):
                    pp, fl = make_config(comm, dict(m=c.get("m", 3), alt_s=0, **x3.RELAY_CFG.get(comm, {})), w, N, True)
                    if gname == "B":
                        pp = pp._replace(m=np.int32(c["m"]), m_max=np.int32(c["m_max"]))
                        vp = VP.vparams(mode=0)
                    else:
                        vp = VP.vparams(**c)
                    cf.append((lab, gi, (pp, vp), fl))
            heartbeat(f"hg34 {site} {comm} tune")
            o = VR.run_batch(S, N, np.concatenate([kt] * len(cf)), VR.stack([c[3] for c in cf for _ in range(n_t)]),
                             VR.stack([c[2] for c in cf for _ in range(n_t)]), H, VP.policy, VP.init_vstate, chunk=x3.chunk(N, w.Rp))
            Jt = J(o["tau"][:, 1]).reshape(len(cf), n_t).mean(1)
            sel = {lab: [j for j, c in enumerate(cf) if c[0] == lab][int(np.argmin(Jt[[j for j, c in enumerate(cf) if c[0] == lab]]))]
                   for lab in POLS}
            need = list(sel.values())
            heartbeat(f"hg34 {site} {comm} eval")
            oe = VR.run_batch(S, N, np.concatenate([ke] * len(need)), VR.stack([cf[j][3] for j in need for _ in range(n_e)]),
                              VR.stack([cf[j][2] for j in need for _ in range(n_e)]), H, VP.policy, VP.init_vstate, chunk=x3.chunk(N, w.Rp))
            evs[comm] = {("B" if lab == "Bk" else lab): {f: oe[f][k * n_e:(k + 1) * n_e] for f in x3.FIELDS} for k, lab in enumerate(sel)}
        b, o_ = evs[rule], evs["oracle"]
        gap = AN.stats(b["B"], np.arange(n_e))["lat"] - AN.stats(o_["B"], np.arange(n_e))["lat"]
        da = AN.boot_all([(b["Da"], b["B"])], rng, 1000)["lat"]
        rows.append(dict(site=site, role=role, gap_bk=float(gap), dDa=float(da[0]), dDa_lo=float(da[1][0]), dDa_hi=float(da[1][1]),
                         cell=list(cdef)))
        os.makedirs(out, exist_ok=True)
        json.dump(rows, open(os.path.join(out, "hg34_cells.json"), "w"), indent=1, default=float)
    return rows


# ------------------------------------------------------------------ forward-base cache, export
def fwdcache(sites):
    """Compute f0_bases/<site>_forward.npz through world.build_world (G3 8.8). Prints only file names."""
    _f0_only("fwdcache")
    from optsearch.f0.world import build_world
    for s in sites:
        build_world(s, 75, "static", base="forward")
        print("forward cache:", s)


def rugged(sites, thr=20.0):
    """G3 H-G3-3 slope rule: 75 %-area mean region slope >= 20 deg (frozen pack arrays, read via world.py)."""
    from optsearch.f0 import world as W
    out = []
    for s in sites:
        w = W.build_world(s, 75, "static")
        z = W._load(s)
        if float(np.mean(z["reg_slope"][w.area_grid])) >= thr:
            out.append(s)
    return out


def export(out, raw, near=NEAR_SITES, sites=None):
    hg31 = [r for f in glob.glob(os.path.join(raw, "**", "hg31_rows.jsonl"), recursive=True)
            for l in open(f) for r in json.loads(l)["rows"]]
    hg32 = [dict(site=r["site"], motion=r["motion"], N=r["N"], c=r["c"]) for f in glob.glob(os.path.join(raw, "**", "hg32_rows.jsonl"), recursive=True)
            for l in open(f) for r in [json.loads(l)]]
    hg33 = [r for f in glob.glob(os.path.join(raw, "**", "hg33_cells.json"), recursive=True) for r in json.load(open(f))]
    hg34 = [{k: r[k] for k in ("site", "role", "gap_bk", "dDa", "dDa_lo", "dDa_hi")}
            for f in glob.glob(os.path.join(raw, "**", "hg34_cells.json"), recursive=True) for r in json.load(open(f))]
    v1 = {}
    for f in glob.glob(os.path.join(raw, "**", "v1.jsonl"), recursive=True):
        for l in open(f):
            r = json.loads(l)
            v1[r["site"]] = bool(r["V1"])
    sites = sites or sorted({r["site"] for r in hg31} | {r["site"] for r in hg32})
    inputs = dict(hg31=hg31, hg32=hg32, hg33=hg33, hg34=hg34, v1=v1, near_sites=list(near), rugged_sites=rugged(sites))
    json.dump(inputs, open(out, "w"), indent=1, default=float)
    return inputs


def keys_dump(out, sites):
    from optsearch.f0.checks import key_hash
    rec = {}
    for s in sites:
        S, m = site_static(s)
        for root in (ROOT_TUNE, ROOT_EVAL, ROOT_V1, ROOT_HG34, ROOT_EXPL):
            for n in sorted({NBLOCK, 1024, 512, 256, 64, 32}):
                k = block(s, root, n, (S, m))
                rec[f"{s}|{root}|{n}"] = dict(sha256=key_hash(k), i14=i14_record(S, m, k))
    json.dump(rec, open(out, "w"), indent=1)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--wp")
    ap.add_argument("--bases-dir")
    ap.add_argument("--site")
    ap.add_argument("--sites")
    ap.add_argument("--Ns")
    ap.add_argument("--bases")
    ap.add_argument("--motions")
    ap.add_argument("--gates", default="on,off")
    ap.add_argument("--explore", action="store_true")
    ap.add_argument("--cells")
    ap.add_argument("--raw")
    ap.add_argument("--hg31-dir")
    ap.add_argument("--keys", help="frozen key file (g3_keys.npz); default: the copy shipped with this module")
    ap.add_argument("--v1-ok", action="store_true", help="canary probe only: run N >= 128 hg32 cells without V1")
    ap.add_argument("--tier", default="f0", choices=("f0", "f1"), help="simulator tier (D0088); default f0 = unchanged")
    a = ap.parse_args()
    TIER = a.tier
    setup(a.wp or os.environ.get("OPTSEARCH_WP_DIR"), a.bases_dir or os.environ.get("OPTSEARCH_BASES_DIR"))
    KEYFILE = a.keys or os.path.join(os.path.dirname(os.path.abspath(__file__)), "g3_keys.npz")
    if a.cmd == "hg31":
        kw = {}
        if a.Ns: kw["Ns"] = tuple(int(x) for x in a.Ns.split(","))
        if a.bases: kw["bases"] = tuple(a.bases.split(","))
        if a.motions: kw["motions"] = tuple(a.motions.split(","))
        kw["gates"] = tuple(1 if x == "on" else 0 for x in a.gates.split(","))
        hg31_site(a.out, a.site, explore=a.explore, **kw)
    elif a.cmd == "v1":
        v1_site(a.out, a.site)
    elif a.cmd == "hg32":
        v1 = [json.loads(l) for l in open(os.path.join(a.out, "v1.jsonl"))] if os.path.exists(os.path.join(a.out, "v1.jsonl")) else []
        hg32_site(a.out, a.site, Ns=tuple(int(x) for x in a.Ns.split(",")) if a.Ns else (4, 8, 16, 32, 64, 128),
                  motions=tuple(a.motions.split(",")) if a.motions else ("hashimoto", "static"), hg31_dir=a.hg31_dir,
                  v1_ok=a.v1_ok or any(r["site"] == a.site and r["V1"] for r in v1))
    elif a.cmd == "hg33":
        hg33_cells(a.out, a.cells.split(","))
    elif a.cmd == "hg34":
        hg34_cells(a.out, [tuple(c.split(":")) for c in a.cells.split(",")])
    elif a.cmd == "fwdcache":
        fwdcache(a.sites.split(","))
    elif a.cmd == "export":
        export(a.out, a.raw)
    elif a.cmd == "keys":
        keys_dump(a.out, a.sites.split(","))
