"""S3 planted controls (plan 5.4): PC6 dark base, PC7 mast radius, NC3b evidence resolution, NC1-style perfect links.
CPU, one at a time, < 2 GB. Needs 50 % products for E6b_joshuatree and E2b_olympic. Exploratory dev-site checks."""
import dataclasses
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from optsearch.f1 import env as E, rollout as RO, policies as PO
from optsearch.f1.world import build_world

N = 4
H = 480


def run(S, w, arm, B, seed, n=N, i=0):
    pp, fl = PO.make_config(arm, PO.arm_grid(arm, w.mobile)[i], w, n, w.mobile)
    fl = fl._replace(sbd=np.asarray(False))
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(seed), B))
    return RO.run_batch(S, n, keys, RO.stack([fl] * B), RO.stack([pp] * B), H)


def test_PC6_dark_base_latency_is_transit():
    """No radio anywhere (base and drone-drone links dead, no side channel), imagery gate on: a confirmed detection
    reaches the base only when its drone lands, so tau - t_conf >= flight time from the subject to the base."""
    w = build_world("E6b_joshuatree", 50, "static", base="clearing", rf=(False, True, False))
    S = E.to_static(w)._replace(pl_dd=jnp.full_like(E.to_static(w).pl_dd, 400.0), pl_db=jnp.full_like(E.to_static(w).pl_db, 400.0))
    o = run(S, w, "rtr", 48, 1)
    ok = (o["t_conf"] >= 0) & (o["tau"][:, 1] >= 0)
    assert ok.sum() >= 10
    d = np.linalg.norm(o["subj_xy"][ok] - np.asarray(w.base_xy), axis=1)
    lat = o["tau"][ok, 1] - o["t_conf"][ok]
    transit = np.floor(d / 0.9)
    assert np.all(lat >= transit - 1), (lat, transit)
    assert np.median(lat - transit) <= 8


def test_PC7_mast_restores_links_within_radius():
    """Planted: the base links only to its own block; drone-drone links are up only between blocks within R of the
    base. With the mast (drone 0 parked over the base), detections inside R are delivered within a few minutes;
    without the mast they need the flight home."""
    R = 1.2
    w = build_world("E6b_joshuatree", 50, "static", base="clearing", rf=(False, True, False, False, False, True))
    S0 = E.to_static(w)
    B = 16 * w.R
    bd = np.linalg.norm(np.asarray(w.blk_xy) - np.asarray(w.base_xy), axis=1)
    near = (bd <= R) & np.asarray(w.blk_valid)
    base_blk = int(np.argmin(np.where(np.asarray(w.blk_valid), bd, 1e9)))
    pdd = np.full(np.asarray(S0.pl_dd).shape, 400.0, np.float32)
    pdd[:, near[:, None] & near[None, :]] = 0.0
    pdb = np.full(np.asarray(S0.pl_db).shape, 400.0, np.float32)
    pdb[:, base_blk, :] = 0.0
    S = S0._replace(pl_dd=jnp.asarray(pdd, S0.pl_dd.dtype), pl_db=jnp.asarray(pdb))
    o = run(S, w, "rtr", 64, 2, n=5)
    ok = (o["t_conf"] >= 0) & (o["tau"][:, 1] >= 0)
    d = np.linalg.norm(o["subj_xy"] - np.asarray(w.base_xy), axis=1)
    inner = ok & (d < R - 0.3)
    assert inner.sum() >= 5
    lat = o["tau"][inner, 1] - o["t_conf"][inner]
    assert np.median(lat) <= 4, lat


def _homog(w):
    """Homogeneous variant: uniform prior over the area blocks, uniform q = 0.5, all links up."""
    Bn = int(np.asarray(w.blk_valid).sum())
    ppub = np.zeros_like(w.ppub)
    ppub[:, :Bn] = 1.0 / Bn
    q = np.where(np.asarray(w.blk_valid)[:, None, None], 0.5, 0.0) * np.ones_like(w.q)
    return dataclasses.replace(w, ppub=ppub, q=q.astype(np.float32), qw=np.full_like(w.qw, 1.0 / w.qw.shape[1]),
                               visb=np.ones_like(w.visb), pl_dd=np.zeros_like(w.pl_dd), pl_db=np.zeros_like(w.pl_db))


def test_NC3b_evidence_resolution_changes_no_reference_delta():
    """Homogeneous world, perfect links: the reference contrast proid - rtr (RMST_8h at r_a 50) is the same with 250 m
    evidence blocks and with 1 km regions (difference of the two Deltas inside its paired 99 % CI)."""
    res = {}
    for r in (True, False):
        w = _homog(build_world("E6b_joshuatree", 50, "static", base="clearing", factors=dict(resolution=r)))
        S = E.to_static(w)
        a = RO.tau_censored(run(S, w, "proid", 96, 5), H)[:, 1]
        b = RO.tau_censored(run(S, w, "rtr", 96, 5), H)[:, 1]
        res[r] = a - b
    dd = res[True] - res[False]
    se = dd.std() / np.sqrt(len(dd))
    assert abs(dd.mean()) <= 2.58 * se + 1.0, (dd.mean(), se)


def test_NC1_perfect_links_comm_arms_do_not_beat_oracle():
    w = build_world("E6b_joshuatree", 50, "static", base="clearing")
    S = E.to_static(w)
    S = S._replace(pl_dd=jnp.zeros_like(S.pl_dd), pl_db=jnp.zeros_like(S.pl_db))
    o = RO.tau_censored(run(S, w, "oracle", 64, 7), H)[:, 1]
    c = RO.tau_censored(run(S, w, "chain", 64, 7), H)[:, 1]
    d = c - o
    assert d.mean() >= -2.58 * d.std() / np.sqrt(len(d)) - 1.0
