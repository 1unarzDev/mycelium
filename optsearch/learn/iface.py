"""Interface types shared by every env plugged into the learner (README.md).

Obs is split by *type*: the actor only ever receives `Obs.actor` (invariant I2: no privileged field reaches the actor).
All arrays have a leading agent axis N except CriticObs.glob.
"""
from typing import NamedTuple, Tuple
import jax.numpy as jnp


class ActorObs(NamedTuple):
    self: jnp.ndarray          # (N, ds)    what drone i knows about itself / the world (its belief, t, energy, ...)
    others: jnp.ndarray        # (N, M, do) what drone i knows about each teammate (M = N-1 typically; set, unordered)
    others_mask: jnp.ndarray   # (N, M)     bool: teammate slot valid (padding for variable N)
    action_mask: jnp.ndarray   # (N, sum(action_dims)) bool: legal sub-actions per head
    ents: jnp.ndarray = None   # (N, R, de) optional per-drone entity view (e.g. map regions as drone i sees them),
                               # scored by the pointer head: head `pointer_head` has one logit per entity (R)
    decide: jnp.ndarray = None # (N,) bool optional: drone i is at a macro-action decision point this step; at other
                               # steps the env ignores its action and the PPO loss masks that agent's term


class CriticObs(NamedTuple):
    glob: jnp.ndarray          # (dg,)      privileged global state (true subject, true links, base belief, ...)
    agents: jnp.ndarray        # (N, da)    privileged per-drone state (set, pooled permutation-invariantly)


class Obs(NamedTuple):
    actor: ActorObs
    critic: CriticObs


class EnvSpec(NamedTuple):
    n_agents: int
    self_dim: int
    other_dim: int
    n_others: int
    glob_dim: int
    agent_dim: int
    action_dims: Tuple[int, ...]   # multi-discrete macro-action heads, e.g. (n_types, n_regions)
    horizon: int
    ent_dim: int = 0
    pointer_head: int = -1         # index into action_dims of the per-entity scoring head (-1: none)
