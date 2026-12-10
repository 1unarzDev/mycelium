# optsearch.learn — JAX MAPPO-style learner (CTDE) for delivered-information search

Files: `iface.py` (interface), `nets.py` (actor/critic, plain JAX), `ppo.py` (jitted PPO, vmappable over seeds),
`t10_env.py` (T10 v1 port), `t10_tools.py` (exact-model helpers), `mve_c.py` (MVE-C runner),
`f0_adapter.py` (F0 env), `f0_bc.py` (behaviour-cloning warm start), `f0_smoke.py` (F0 smoke/pilot runner).
Tests: `optsearch/tests/test_learn_*.py` (env port vs exact DP, I2 privileged-field invariant, permutation
invariance, PPO smoke).

## Learner
- **Actor (decentralised, shared):** `nets.actor_apply(params, ActorObs) -> logits (N, sum(action_dims))`.
  Per drone: self encoder; each teammate slot is encoded together with the self embedding; masked mean+max pooling
  (DeepSets) => permutation-invariant over teammates and independent of N (same weights for any team size; pad
  `others` and set `others_mask` for variable N). Multi-discrete macro-action heads with per-head legality masks.
- **Critic (centralised):** `nets.critic_apply(params, CriticObs) -> V`, DeepSets over all drones' privileged
  per-agent features + a privileged global vector. May see anything (true subject, true links, base belief).
- **PPO:** per-agent clipped ratio with the shared team advantage (MAPPO), GAE, gamma = 1 by default (reward −1 per
  step until tau*: the return *is* −RMST; no shaping). Entropy coefficient annealed linearly. Whole run =
  one `lax.scan`; `jax.vmap(make_train(env, params, cfg))(keys)` trains several seeds at once.
- **Centralised-actor control (R15):** not a separate code path — an env exposes an `obs_mode="central"` actor view
  carrying the full non-privileged joint state; the same network/learner trains it.
- **I2:** the actor function only receives `Obs.actor` (type separation). Tests check that randomising every
  critic field leaves actions/log-probs unchanged, that the gradient of log-probs w.r.t. critic fields is 0, and
  that the env's actor view does not move when privileged state (true target, global counts, link draws) changes.

## Env contract (what an F0 adapter must provide)
```python
class MyEnv:
    spec: EnvSpec            # n_agents, self_dim, other_dim, n_others, glob_dim, agent_dim, action_dims, horizon,
                             # ent_dim, pointer_head (optional per-entity scoring head)
    def reset(self, key, params) -> (state, Obs)
    def step(self, state, actions, key, params) -> (state, Obs, reward, done, info)
```
- Pure functions of pytrees; single episode (the learner vmaps over envs and auto-resets on `done`).
- `params` is passed un-batched (`in_axes=None`): put large static arrays (F0 `Static`) here.
- `actions`: int array `(N, len(action_dims))` (one column per macro-action head).
- `reward`: scalar team reward for the step (−1 per step until tau*; for F0 one r_a column, e.g. `info.reward[i_ra]`).
- `done`: scalar bool (tau* reached or t = H). Time-to-go must be in the observation (finite horizon).
- **Include an agent-ID (or random per-episode role) feature in `self`.** Without one, a shared actor with
  identical observations cannot break symmetry: in MVE-C both drones moved together (+8.8% RMST) until the ID was
  added.
- `Obs = Obs(actor=ActorObs(self (N,ds), others (N,M,do), others_mask (N,M), action_mask (N,sum dims)
  [, ents (N,R,de) for the pointer head, decide (N,) for macro-actions]),
  critic=CriticObs(glob (dg,), agents (N,da)))`, all float32/bool, fixed shapes.

### F0 adapter (`f0_adapter.py`, built on F0-0.1)
- `env = F0Adapter(N, w.Rp, H=480, obs_mode="local"|"central", sbd=False, perfect=False, macro=True)`,
  `S = env.make_params(world)` (= `f0.env.to_static`). The state is `AdState(f0=F0 State, cmd, left, age, decide)`.
  The `key` passed to `step` is unused, because F0 carries its RNG in `state.f0.key`.
- **Actions `(N, 3)`:** type (IDLE/SEARCH/RELAY/RETURN/CONFIRM/TRACK), region (**pointer head**: one score per region
  entity, `EnvSpec.pointer_head = 1`), altitude (60/120 m).
  - Masks: CONFIRM/TRACK only with an active candidate; only valid (in-area) regions.
- **Macro mode (`macro=True`):** a command is held until its option ends, or until an interrupt:
  - SEARCH/RELAY end on arrival + dwell; RETURN ends when landed; the rest after a fixed dwell.
  - Interrupts: the drone's candidate appears or disappears, energy-forced return, or 40 steps.
  - `ActorObs.decide` marks decision points; PPO masks the other steps' policy terms.
  - `macro=False` passes every action straight to F0 (needed for BC and for the reward-identity test).
- **Actor view (I2):** built only from `f0.observe(S, public_view(st))`, the public map arrays in `S`, and the
  drone's own command. It contains:
  - **self (36):** t, position, alt, energy, landing/swap/forced, flags, candidate state, ack, base link, hear
    count, outside mass, belief at the own region, sinusoidal agent-ID, current command;
  - **teammates (N−1 × 6):** last-known relative position, hear, known target;
  - **regions (Rp × 14):** own belief, detection rates, predicted base links, predicted link from the own region,
    distance, teammates targeting, SBD sky, own-region flag.
  - `central` mode swaps in the team-merged belief and all current positions and targets. This is non-local, but
    contains no world truth.
- **Reward / done:** reward = `info['reward'][r_idx]` (r_a = 50 m by default); done = `tau[r_idx] >= 0` or t = H.
  The return equals −min(τ*, H): this is tested against F0's own runner.
- **Critic:** `f0.privileged` (true subject, links, true-object flags, base and team beliefs, τ) plus every drone's
  true state.
- **BC warm start (`f0_bc.py`):** imitates a tuned F0 rule config (`f0.policies.baseline_policy`) with
  `macro=False`, and fits the critic to the rule's returns. Then call `ppo.make_train(env, S, cfg,
  warm_start=params)`.
  - This exists because the F0 reward is sparse: a random policy resolves < 1 % of episodes, the tuned rule
    ≈ 33 % (N = 8, E1b 75 % static).
- **Smoke / pilot runner:** `python -m optsearch.learn.f0_smoke OUT --N 8 --bc_steps 1000000 --steps 5000000
  --macro 0 --lr 1e-4`. Measured: 16 k env steps/s at N = 8 and 7 k at N = 16 (128 envs), RSS ≈ 2.5 GB at memory
  fraction 0.3.

## Measured (MVE-C, T10)
- **Throughput:** 1.0–1.3M env steps/s for 5 vmapped seeds × 2048 envs, PPO updates included (RTX 4070 Ti SUPER,
  shared). This falls to ~0.4M when other jobs hold the GPU.
- **Budget:** 20M steps per seed reaches ≤ 2.4% of the exact optimum (centralised actor) on every config. The
  decentralised actor needs about 40M on relay-heavy configs.

## Running
```bash
cd Tools/ForestSearch; export PYTHONPATH=. XLA_PYTHON_CLIENT_MEM_FRACTION=0.35
~/.cache/optsearch-venv/bin/python -m pytest -q optsearch/tests/test_learn_*.py
~/.cache/optsearch-venv/bin/python -m optsearch.learn.mve_c OUT --steps 20000000 --num_envs 2048
```
