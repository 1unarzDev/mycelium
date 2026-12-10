"""OP-144 dwell / speed follow-on: unit tests + flags-off bitwise + report-only smoke (one tiny GPU job, det flag).

  python -m optsearch.campaign.run optsearch.f1.dwell_test test OUT --old-src DIR [--keys 32] [--smoke-keys 64]

U1  bytes per pass proportional to 1/speed at fixed geometry (_dwell_tc, 3 speeds x 3 closest approaches; a pass
    split over two steps sums to the same chord time).
U2  zero relative speed returns F1's contact time exactly (the rate-limited layer only), inside or outside R.
G0  flags off = the pre-change snapshot, bitwise (old src vs new src, plus an old-vs-old control), for
    (a) no radio (T0 golden: mesh N4 / N16, hw N4; 5 rules + twin) and (b) the current G-COMMS layer (5-vector radio:
    sik chip, lora9 frame; same arms, incl. t_img / img_wait / img_unl).
G1  new src only: the extended radio vector with dwell_on = 0 equals the 5-vector layer bitwise; spdx = [1, 1] equals
    no spdx bitwise.
S   report only: footprint radii per tier (E2b, E5a), and rtr:0:s1 at N16 under dwell on, k in {1, 1.5, 2}
    (sik chip, lora9 frame): J, P(found), img_wait, chip-after-cue lag.
"""
import argparse, json, math, os, subprocess, sys, time
import numpy as np

_prog = [0, 1]


def progress(stage=""):
    _prog[0] += 1
    print(f'RC-PROGRESS {{"done": {_prog[0]}, "total": {max(_prog[1], _prog[0])}, "stage": "{stage}"}}', flush=True)


DUMP = r'''
import os, sys, numpy as np, jax
from optsearch.campaign.run import repoint
repoint()
from optsearch.f1 import env as E
from optsearch.f1.world import build_world
from optsearch.f1.claims import configs
from optsearch.f1.rollout import run_batch, stack
out, n, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
keys = np.asarray(jax.random.split(jax.random.PRNGKey(7350), n))
RF = (True, True, True, False, False, False)
res = {}
if mode == "default":
    plan = (("mesh", 4, None), ("mesh", 16, None), ("hw", 4, None))
else:                                               # current G-COMMS layer: 5-vector radio, tier band / MAPL
    plan = (("sik", 4, "chip"), ("lora9", 16, "frame"))
for arm, N, pl in plan:
    if pl is None:
        w = build_world("E2b_olympic", 75, "static", base="d200", rf=RF, arm=arm)
        S = E.to_static(w)
    else:
        from optsearch.f1 import radio as RD
        w = build_world("E2b_olympic", 75, "static", base="d200", rf=RF, **RD.world_kwargs(arm))
        S = E.to_static(w)._replace(radio=RD.static_radio(arm, pl))
        if mode in ("dwell0", "spdx1"):
            S = RD.with_dwell(S, arm, pl, k=1.0, dwell=False) if mode == "dwell0" else \
                S._replace(spdx=np.asarray([1.0, 1.0], np.float32))
    cf = {c[0]: c for c in configs(w, N)}
    for nm in ("rtr:0:s1", "sbd:1:s1", "decoupled:1:s0", "chain:1:s1", "oracle:rtr0:s1"):
        c = cf[nm]
        o = run_batch(S, N, keys, stack([c[2]] * n), stack([c[1]] * n), 480, chunk=n)
        for k, v in o.items():
            res[f"{arm}|{N}|{nm}|{k}"] = v
np.savez(out, **res)
print("dumped", len(res), "arrays", flush=True)
'''


def _dump(src, out, n, mode):
    xf = os.environ.get("XLA_FLAGS", "")
    if "--xla_gpu_deterministic_ops=true" not in xf:
        xf = (xf + " --xla_gpu_deterministic_ops=true").strip()
    env = dict(os.environ, PYTHONPATH=src, XLA_FLAGS=xf)
    r = subprocess.run([sys.executable, "-c", DUMP, out, str(n), mode], env=env, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-2500:], flush=True)
    if r.returncode:
        raise SystemExit(f"dump failed ({src}, {mode})")
    progress(f"dump {mode}")


def _cmp(a, b):
    x, y = np.load(a), np.load(b)
    keys = sorted(set(x.files) | set(y.files))
    bad = [k for k in keys if k not in x.files or k not in y.files or not np.array_equal(x[k], y[k])]
    return dict(n_arrays=len(keys), n_mismatch=len(bad), first=bad[:5])


def unit_tests():
    import jax.numpy as jnp
    from optsearch.f1.env import _dwell_tc
    from optsearch.f1 import radio as RD
    dt = 60.0
    R = 0.3                                                      # km
    out = {}
    rows, ok1 = [], True
    g = RD.TIERS["sik"].g_Bps
    for b in (0.0, 0.1, 0.2):
        chord = 2 * math.sqrt(R * R - b * b)                     # km
        bv = []
        for v in (15.0, 22.5, 30.0):                             # m/s; L = v dt km per step (>= chord for these)
            L = v * dt / 1000.0
            p_rel = jnp.asarray([[L / 2, b]], jnp.float32)       # symmetric pass, closest approach at mid-step
            d_rel = jnp.asarray([[L, 0.0]], jnp.float32)
            t_in = float(_dwell_tc(p_rel, d_rel, jnp.asarray([dt]), jnp.asarray([R]), dt, jnp.asarray([dt]))[0])
            byt = g * t_in
            bv.append(byt * v)
            exp_t = chord * 1000.0 / v
            rows.append(dict(b_km=b, v_mps=v, t_in_s=round(t_in, 4), expect_s=round(exp_t, 4), bytes=round(byt, 1)))
            ok1 &= abs(t_in - exp_t) <= 1e-4 * exp_t + 1e-4
        ok1 &= (max(bv) - min(bv)) <= 1e-4 * max(bv)             # bytes x speed constant -> bytes proportional to 1/v
    # a pass split over two steps (closest approach exactly at the step boundary) sums to the same chord time
    v, b = 15.0, 0.1
    L = v * dt / 1000.0
    s1 = float(_dwell_tc(jnp.asarray([[0.0, b]]), jnp.asarray([[L, 0.0]]), jnp.asarray([dt]), jnp.asarray([R]), dt,
                         jnp.asarray([dt]))[0])
    s2 = float(_dwell_tc(jnp.asarray([[L, b]]), jnp.asarray([[L, 0.0]]), jnp.asarray([dt]), jnp.asarray([R]), dt,
                         jnp.asarray([dt]))[0])
    exp_t = 2 * math.sqrt(R * R - b * b) * 1000.0 / v
    ok1 &= abs(s1 + s2 - exp_t) <= 1e-3 * exp_t
    out["U1_bytes_inverse_speed"] = bool(ok1)
    out["U1_rows"] = rows
    out["U1_split_pass_s"] = [round(s1, 4), round(s2, 4), round(exp_t, 4)]
    # U2: zero relative motion -> tc exactly (bitwise), inside and outside the footprint, both tc values
    rng = np.random.default_rng(1)
    p = jnp.asarray(rng.uniform(-1, 1, (64, 2)), jnp.float32)
    Rr = jnp.asarray(rng.uniform(0.05, 0.8, 64), jnp.float32)
    tc = jnp.asarray(np.where(rng.random(64) < 0.5, 60.0, 30.0), jnp.float32)
    for tau in (0.0, 60.0):
        o = _dwell_tc(p, jnp.zeros((64, 2), jnp.float32), jnp.full(64, tau, jnp.float32), Rr, dt, tc)
        out[f"U2_zero_speed_tau{int(tau)}_bitwise"] = bool(np.array_equal(np.asarray(o), np.asarray(tc)))
    out["U2_zero_speed_rate_limited"] = bool(out["U2_zero_speed_tau0_bitwise"] and out["U2_zero_speed_tau60_bitwise"])
    return out


def smoke(n):
    import jax
    from optsearch.campaign.run import repoint
    repoint()
    from optsearch.f1 import env as E, radio as RD
    from optsearch.f1.world import build_world
    from optsearch.f1.claims import configs
    from optsearch.f1.rollout import run_batch, stack
    RF = (True, True, True, False, False, False)
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(7350), n))
    rep = {"footprints_km": {}, "speed_vec": {str(k): RD.speed_vec(k).tolist() for k in RD.SPEED_K}, "runs": {}}
    for site in ("E2b_olympic", "E5a_newriver"):
        for tier in ("espnow", "sik", "lora9"):
            w = build_world(site, 75, "static", base="d200", rf=RF, **RD.world_kwargs(tier))
            S = E.to_static(w)
            rep["footprints_km"][f"{site}|{tier}"] = [round(x, 3) for x in RD.footprints(S)]
            if site != "E2b_olympic" or tier == "espnow":
                continue
            pl = "chip" if tier == "sik" else "frame"
            cf = {c[0]: c for c in configs(w, 16)}["rtr:0:s1"]
            base5 = S._replace(radio=RD.static_radio(tier, pl))
            for tag, S2 in [("5vec", base5)] + [(f"dwell_k{k}", RD.with_dwell(base5, tier, pl, k=k)) for k in RD.SPEED_K]:
                o = run_batch(S2, 16, keys, stack([cf[2]] * n), stack([cf[1]] * n), 480, chunk=n)
                tau = np.asarray(o["tau"])[:, 1]
                J = np.where(tau < 0, 480, np.minimum(tau, 480))
                ti, td = np.asarray(o["t_img"]), np.asarray(o["t_deliv"])
                g = (ti >= 0) & (td >= 0)
                rep["runs"][f"{tier}-{pl}|N16|rtr:0:s1|{tag}"] = dict(
                    J=round(float(J.mean()), 2), P_found=round(float(np.mean(tau >= 0)), 3),
                    img_wait=round(float(np.mean(np.asarray(o["img_wait"]))), 2),
                    lag_img_minus_cue=round(float(np.mean((ti - td)[g])), 2) if g.any() else None, n=int(n))
            progress(f"smoke {tier}")
    return rep


def cmd_test(a):
    os.makedirs(a.out, exist_ok=True)
    new_src = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    _prog[1] = 12
    m = {"xla_flags": os.environ.get("XLA_FLAGS", "")}
    m.update(unit_tests())
    progress("unit")
    f = lambda nm: os.path.join(a.out, nm)
    for mode in ("default", "radio"):
        _dump(a.old_src, f(f"old_{mode}.npz"), a.keys, mode)
        _dump(a.old_src, f(f"old2_{mode}.npz"), a.keys, mode)
        _dump(new_src, f(f"new_{mode}.npz"), a.keys, mode)
        m[f"G0_{mode}_control"] = _cmp(f(f"old_{mode}.npz"), f(f"old2_{mode}.npz"))
        m[f"G0_{mode}_new_vs_old"] = _cmp(f(f"old_{mode}.npz"), f(f"new_{mode}.npz"))
    for mode in ("dwell0", "spdx1"):
        _dump(new_src, f(f"new_{mode}.npz"), a.keys, mode)
        m[f"G1_{mode}_vs_radio"] = _cmp(f("new_radio.npz"), f(f"new_{mode}.npz"))
    for nm in os.listdir(a.out):
        if nm.endswith(".npz"):
            os.remove(f(nm))
    m["G0_flags_off_bitwise"] = bool(all(m[f"G0_{x}_new_vs_old"]["n_mismatch"] == 0 and
                                         m[f"G0_{x}_control"]["n_mismatch"] == 0 and m[f"G0_{x}_new_vs_old"]["n_arrays"] > 0
                                         for x in ("default", "radio")))
    m["G1_dwell0_and_spdx1_bitwise"] = bool(all(m[f"G1_{x}_vs_radio"]["n_mismatch"] == 0 for x in ("dwell0", "spdx1")))
    m["pass"] = bool(m["U1_bytes_inverse_speed"] and m["U2_zero_speed_rate_limited"] and m["G0_flags_off_bitwise"]
                     and m["G1_dwell0_and_spdx1_bitwise"])
    json.dump(m, open(f("dwell_test.metrics.json"), "w"), indent=1, default=float)
    try:
        m["smoke"] = smoke(a.smoke_keys)
    except Exception as e:                                      # report only; never masks the gates
        import traceback
        traceback.print_exc()
        m["smoke_error"] = f"{type(e).__name__}: {e}"[:400]
    json.dump(m, open(f("dwell_test.metrics.json"), "w"), indent=1, default=float)
    progress("done")
    print("dwell_test:", json.dumps({k: m[k] for k in ("pass", "U1_bytes_inverse_speed", "U2_zero_speed_rate_limited",
                                                        "G0_flags_off_bitwise", "G1_dwell0_and_spdx1_bitwise")}),
          flush=True)
    if not m["pass"]:
        raise SystemExit(1)


def cmd_fieldcal(a):
    """OP-171 F1-cal tiny test: G0 flags-off bitwise (old vs new + old-vs-old control, no radio and 5-vector layer) and a
    report-only smoke: offset, field-geometry radii, footprints ITM vs field-cal (E2b, E5a; sik, lora9), and
    rtr:0:s1 N16 dwell on k in {1, 2} (sik-frame, lora9-frame) on both link tables at E2b."""
    import jax
    os.makedirs(a.out, exist_ok=True)
    new_src = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    _prog[1] = 3 + 2 + 1
    f = lambda nm: os.path.join(a.out, nm)
    m = {"xla_flags": os.environ.get("XLA_FLAGS", "")}
    for mode in ("default", "radio"):
        _dump(a.old_src, f(f"old_{mode}.npz"), a.keys, mode)
        _dump(a.old_src, f(f"old2_{mode}.npz"), a.keys, mode)
        _dump(new_src, f(f"new_{mode}.npz"), a.keys, mode)
        m[f"G0_{mode}_control"] = _cmp(f(f"old_{mode}.npz"), f(f"old2_{mode}.npz"))
        m[f"G0_{mode}_new_vs_old"] = _cmp(f(f"old_{mode}.npz"), f(f"new_{mode}.npz"))
    for nm in os.listdir(a.out):
        if nm.endswith(".npz"):
            os.remove(f(nm))
    m["G0_flags_off_bitwise"] = bool(all(m[f"G0_{x}_new_vs_old"]["n_mismatch"] == 0 and
                                         m[f"G0_{x}_control"]["n_mismatch"] == 0 and m[f"G0_{x}_new_vs_old"]["n_arrays"] > 0
                                         for x in ("default", "radio")))
    m["pass"] = m["G0_flags_off_bitwise"]
    json.dump(m, open(f("fieldcal_test.metrics.json"), "w"), indent=1, default=float)
    print("fieldcal_gate:", json.dumps({k: m[k] for k in m if k.startswith("G0")}, default=float), flush=True)
    try:
        from optsearch.campaign.run import repoint
        repoint()
        from optsearch.f1 import env as E, radio as RD
        from optsearch.f1.world import build_world
        from optsearch.f1.claims import configs
        from optsearch.f1.rollout import run_batch, stack
        RF = (True, True, True, False, False, False)
        keys = np.asarray(jax.random.split(jax.random.PRNGKey(7350), a.smoke_keys))
        n = a.smoke_keys
        sm = {"offset_db": {str(mf): round(RD.field_cal_offset_db(mf), 3) for mf in (125.0, 127.0, 130.0)},
              "field_geometry_km": {t: [round(RD.field_cal_radius_km(t, mf), 3) for mf in (125.0, 127.0, 130.0)]
                                    for t in ("sik", "lora9")}, "footprints_km": {}, "runs": {}}
        for site in ("E2b_olympic", "E5a_newriver"):
            for tier, pl in (("sik", "frame"), ("lora9", "frame")):
                for lab, kw in (("itm", RD.world_kwargs(tier)), ("fieldcal", RD.world_kwargs_fieldcal(tier))):
                    w = build_world(site, 75, "static", base="d200", rf=RF, **kw)
                    S = E.to_static(w)
                    sm["footprints_km"][f"{site}|{tier}|{lab}"] = [round(x, 3) for x in RD.footprints(S)]
                    if site != "E2b_olympic":
                        continue
                    S5 = S._replace(radio=RD.static_radio(tier, pl))
                    cf = {c[0]: c for c in configs(w, 16)}["rtr:0:s1"]
                    for k in (1.0, 2.0):
                        S2 = RD.with_dwell(S5, tier, pl, k=k)
                        o = run_batch(S2, 16, keys, stack([cf[2]] * n), stack([cf[1]] * n), 480, chunk=n)
                        tau = np.asarray(o["tau"])[:, 1]
                        sm["runs"][f"{tier}-{pl}|k{k}|{lab}"] = dict(
                            J=round(float(np.where(tau < 0, 480, np.minimum(tau, 480)).mean()), 2),
                            P_found=round(float(np.mean(tau >= 0)), 3),
                            img_wait=round(float(np.mean(np.asarray(o["img_wait"]))), 2), n=int(n))
            progress(f"smoke {site}")
        m["smoke"] = smoke(a.smoke_keys)
    except Exception as e:                                      # report only; never masks the gates
        import traceback
        traceback.print_exc()
        m["smoke_error"] = f"{type(e).__name__}: {e}"[:400]
    json.dump(m, open(f("dwell_test.metrics.json"), "w"), indent=1, default=float)
    progress("done")
    print("dwell_test:", json.dumps({k: m[k] for k in ("pass", "U1_bytes_inverse_speed", "U2_zero_speed_rate_limited",
                                                        "G0_flags_off_bitwise", "G1_dwell0_and_spdx1_bitwise")}),
          flush=True)
    if not m["pass"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test", "fieldcal"])
    ap.add_argument("out")
    ap.add_argument("--old-src", required=True)
    ap.add_argument("--keys", type=int, default=32)
    ap.add_argument("--smoke-keys", type=int, default=64)
    a = ap.parse_args()
    {"test": cmd_test, "fieldcal": cmd_fieldcal}[a.cmd](a)


if __name__ == "__main__":
    main()
