"""F1: fidelity tier on the real WorldPack tiles (design/f1_build_plan.md, revision 2).

Same API as F0 (world / env / rollout / checks / policies); every F1 number on dev sites is EXPLORATORY.
  params.py    -- F1Params (all F1 physics constants with sources; hashed into the parameter manifest at S6)
  products/    -- offline products per (site, area): DTM/CHM fetch, links (Bullington + foliage), CHM line-of-sight
                  detection with latent visibility, terrain motion kernel, energy, sky horizon
  world.py     -- products + WorldPack -> World (F0 superset); f0limit mode and per-factor switches
  env.py       -- F0's step with F1 physics (copy semantics, sweep counts, lanes, persistent occlusion)
"""
SIM_RELEASE = "F1-0.1-dev"
