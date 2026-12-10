"""Run-level checks (SIM-4-largeN, D0059).

I14 seed-block balance: the share of evaluation episodes whose subject starts inside the search area must match the
prior area mass within 3 binomial SE (otherwise post-stratify; scripts/x4_poststrat.py). Reset-only, CPU-cheap.
"""
import math
import numpy as np
import jax
import jax.numpy as jnp


def in_area_mask(S, keys):
    """Per key: does reset() place the subject in the search area (same draw as env.reset)."""
    def one(k):
        k1 = jax.random.split(k, 5)[0]
        cell = jax.random.categorical(k1, S.prior_logit)
        return (cell < 1600) & (S.g2a_exact[jnp.minimum(cell, 1599)] >= 0)
    return np.asarray(jax.vmap(one)(jnp.asarray(keys)))


def in_area_share(S, keys):
    """Fraction of episode keys whose reset() places the subject in the search area (same draw as env.reset)."""
    return float(in_area_mask(S, keys).mean())


def stratified_prefix(S, area_mass, keys, n):
    """G3 section 6: the first round(m n) in-area and the first n - round(m n) out-of-area keys of a balanced block, in
    block order. Equals balanced_keys(..., n, same pool) and is a subset of the block (nested)."""
    ia = in_area_mask(S, keys)
    n_in = int(round(area_mass * n))
    sel = np.r_[np.nonzero(ia)[0][:n_in], np.nonzero(~ia)[0][:n - n_in]]
    assert len(sel) == n, "block too small for the requested prefix"
    return np.asarray(keys)[np.sort(sel)]


def key_hash(keys):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(np.asarray(keys, np.uint32)).tobytes()).hexdigest()


def i14_ok(share, area_mass, n, k=3.0):
    se = math.sqrt(area_mass * (1 - area_mass) / n)
    return abs(share - area_mass) <= k * se, (share - area_mass) / se


def balanced_keys(S, area_mass, root, n, pool=None):
    """Stratified evaluation block (D0059): the first round(m*n) in-area keys and the first n - round(m*n) out-of-area
    keys, in order, from split(PRNGKey(root), pool). Deterministic; prefix-stable in each stratum. Episodes are then
    reported unweighted (the block already has the prior area share)."""
    pool = pool or max(8 * n, 4096)
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(root), pool))

    def one(k):
        k1 = jax.random.split(k, 5)[0]
        cell = jax.random.categorical(k1, S.prior_logit)
        return (cell < 1600) & (S.g2a_exact[jnp.minimum(cell, 1599)] >= 0)
    ia = np.asarray(jax.vmap(one)(jnp.asarray(keys)))
    n_in = int(round(area_mass * n))
    sel = np.r_[np.nonzero(ia)[0][:n_in], np.nonzero(~ia)[0][:n - n_in]]
    return keys[np.sort(sel)]
