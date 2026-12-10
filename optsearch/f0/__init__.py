"""F0: abstract, batched (JAX) delivered-information search simulator on WorldPack region graphs.

Release "F0-0.1". Modules:
  params.py   -- F0Params (all physical / sensing / comm constants, with stated sources/assumptions)
  motion.py   -- subject motion model (static / mobile) + MC-fitted region kernel and displacement table G
  world.py    -- WorldPack -> per-(site, area, motion) static arrays (numpy), padded to a region bucket
  env.py      -- functional env: reset(key, scn) / step(state, actions) -> (state, obs, reward, info); obs per drone,
                 privileged(state) for a critic
  policies.py -- baselines (one parameterised rule family; see docstring)
  rollout.py  -- jit/vmap rollouts + metrics
"""
SIM_RELEASE = "F0-0.2"   # F0-0.2: realism flags (rf) + base variants; all defaults reproduce F0-0.1 bitwise
