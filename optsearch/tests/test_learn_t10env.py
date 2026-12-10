"""JAX T10 port vs optsearch/exact/t10.py: MC value of fixed DP policies == exact policy evaluation (within 4 SE)."""
import pytest
from optsearch.learn.t10_tools import model_from_row, dp_tables, mc_table_policy

CASES = [  # (row kwargs, env mode)
    (dict(prior="near", ridge=2, shadow=0.0, pd=1.0, H=30, rd_scale=1.0), "true"),
    (dict(prior="far", ridge=2, shadow=0.0, pd=1.0, H=30, rd_scale=1.0), "dp"),
    (dict(prior="bimodal", ridge=2, shadow=0.0, pd=0.6, H=30, rd_scale=1.0), "dp"),
    (dict(prior="flat", ridge=3, shadow=0.1, pd=0.6, H=18, rd_scale=0.6), "dp"),
]


@pytest.mark.parametrize("row,mode", CASES)
@pytest.mark.parametrize("which", ["optimal", "comm_agnostic"])
def test_mc_matches_exact(row, mode, which):
    mdl = model_from_row(**row)
    A1, A2, v = dp_tables(mdl, which)
    mu, se = mc_table_policy(mdl, A1, A2, mode, n=200_000, seed=1)
    assert abs(mu - v) < 4 * se + 1e-6, (mu, se, v)
