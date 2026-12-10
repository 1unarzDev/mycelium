"""F1 run-level checks: F0's (I14 seed-block balance, stratified prefixes, key hashes). F1's reset draws the subject's
1 km cell with the same key and prior_logit as F0, so these functions apply unchanged."""
from optsearch.f0.checks import in_area_mask, in_area_share, stratified_prefix, key_hash, i14_ok, balanced_keys  # noqa: F401
