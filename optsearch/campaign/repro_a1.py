"""REPRO-001 item 4: rerun MVE-A2 addendum A1 cell E5b_columbia fast N=4 canopy rf on, original keys
split(PRNGKey(11), 64) / split(PRNGKey(21), 2048), through the G3 runner (campaign.g3.hg31_site keys_override)."""
import os, sys, json
import numpy as np, jax
from optsearch.campaign import g3 as G3

out = sys.argv[1]
G3.setup(os.environ.get("OPTSEARCH_WP_DIR"), os.environ.get("OPTSEARCH_BASES_DIR"), log_bins=False)
kt = np.asarray(jax.random.split(jax.random.PRNGKey(11), 64))
ke = np.asarray(jax.random.split(jax.random.PRNGKey(21), 2048))
G3.hg31_site(out, "E5b_columbia", Ns=(4,), bases=("canopy",), motions=("fast",), gates=(1,), keys_override=(kt, ke))
print("repro done", flush=True)
