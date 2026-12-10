# optsearch/planners: non-myopic search layer for F0 (W8)

`rh_tour.py` is a receding-horizon tour planner. It replaces the F0 greedy search layer
(`f0/policies.py` `baseline_policy`, "greedy search targets") and leaves everything else unchanged. It works in every
arm built on `make_config` (rtr / sbd / proid / chain / decoupled / oracle) and in the perfect-comm oracle.

## Design (one team decision)
Drones that need a new search region plan one after another (sequential-greedy submodular assignment). Drone *i*:
1. Discounts its **own** belief by the effort teammates will spend: the fresh tours of teammates that planned earlier
   in this decision **and that it hears this step**, otherwise their last-known targets (`obs.s_tgt`).
2. Builds a candidate set from the top-M regions by single-visit gain (far field: mass, not distance) plus the top-M
   regions by the greedy rate.
3. Enumerates every ordered tour of K regions from those 2M candidates (M=6, K=3: 1320 tours). For each prefix it
   computes `V = Σ w(r)·b'(r)·(1−e^{−rate·d})` and `score = V / (γ·transit + dwell + 0.5)`. Each prefix must leave
   enough energy to fly home. The last visit's dwell is limited by energy; earlier visits get `T_dw`.
4. Flies to the first region of the best (tour, prefix) and replans when that dwell ends (receding horizon).

Parameters (`PlanParams`):

| name | meaning | values |
|---|---|---|
| `gamma` | transit weight. 1 = pure detection rate; < 1 favours far, high-mass regions (the explicit far-field term) | tuned in {1, 0.5} |
| `cw` | comm-aware weight. `w(r) = exp(−cw·D(r))`, where D(r) is the predicted minutes from r to a spot with a usable direct base link (120 m link table, a-priori map knowledge, not link states). 0 = off. Forced to 1 when `obs.perfect` | 0 (agnostic) or > 0 (aware) |
| `T_dw` | planned dwell per visit (min) | 12 (same as greedy) |
| `free_alt` | search each region at its best altitude (argmax of `S.rate[:, r]`) instead of the fixed `alt_s` | tuned |

`K` and `M` are structural and fixed at compile time (`make_policy(K, M)`, `make_runner(N, H, K, M)`). With K = 1 the
score is the greedy score restricted to 2M candidates.

**Variants.** There are three:
- comm-agnostic non-myopic: any comm arm with `cw = 0`;
- comm-aware non-myopic: a comm arm with `cw > 0`;
- oracle non-myopic: arm `oracle`, which sets `Flags.perfect`.

**Information.** The planner reads only `(PolicyParams, PlanParams)`, `Static` (map, prior table, link *tables*),
`Obs` and its own `PlanState`. The I2-style test is `tests/test_planners.py::test_I2_planner_no_privileged_leak`.

## Interface (for the MVE-A2 runner)
```python
from optsearch.f0.policies import make_config
from optsearch.planners import rh_tour as RT

pp, fl = make_config(arm, cfg, w, N, w.mobile)   # any f0 arm and its MVE-A cfg dict; candidate layer as before
prm = (pp, RT.plan_params(gamma=0.5, cw=0.0, T_dw=12.0))         # policy params = tuple (PolicyParams, PlanParams)

# batched rollouts: drop-in for f0.rollout.run_batch (same output dict)
out = RT.run_batch(S, N, keys, stack([fl]*B), stack([prm]*B), H, chunk=ch)        # K=3, M=6 defaults

# or step by step
pol = jax.jit(RT.make_policy(K=3, M=6))
ps = RT.init_plan_state(N)
(typ, reg, alt), ps = pol(prm, S, obs, ps)
```
`make_config` chooses the candidate layer (deliver / hold / relays / allowed / weight). For the `decoupled` arm,
`pp.weight` (q̄^β) multiplies the planner's value, so its search weighting is kept.

`validate.py` holds the W8 validation (`cell`, `explore`, `timing`, `ceiling`). Tuning uses 4 configs, which is the
MVE-A per-arm budget: γ = 1 with altitude ∈ {60 m, 120 m, free}, plus γ = 0.5 with free altitude (m = 3). The greedy
baseline is re-tuned on its MVE-A grid (m × alt_s) with the same keys. Tuning runs on PRNGKey(1) and evaluation on PRNGKey(2), with
96 / 384 episodes at N ≤ 16 and 48 / 192 at N = 64. Results go to `~/.cache/drones-runs/2026-12/optsearch/w8/`.

## Decision time
One team decision with every searcher replanning takes **15.6 ms** at N = 64 (E5b, Rp = 176). This was measured on a
single episode on the RTX 4070 Ti SUPER, shared with two other jobs, and includes the 7.2 ms greedy/candidate layer it
wraps.

## Limitations
- Transit legs are not credited with search, and the planner does not plan revisits.
- Tour value uses the current belief (no motion propagation over the ~40-min lookahead; Hashimoto motion is slow).
- Teammates' tours are known only from the current decision over links that are up. Older plans are summarised by
  `s_tgt`.
- The comm term is a direct-link delivery delay only. It ignores mesh relaying through teammates.

## Validation (2026-12-01; E5b and E2a at 75 %, Hashimoto motion; RMST_8h at r_a = 50 m; planner minus greedy; paired bootstrap 95 % CI)
| cell | oracle | rtr | sbd |
|---|---|---|---|
| E5b N=16 | +7.6 [−2.7, 17.7] | −5.8 [−17.6, 5.9] | +0.8 [−9.8, 11.4] |
| E2a N=16 | +1.8 [−8.3, 11.7] | −4.4 [−15.8, 6.8] | −2.4 [−13.9, 8.7] |
| E5b N=64 | +12.2 [−2.8, 27.8] | −6.3 [−20.4, 7.1] | −2.1 [−18.3, 13.6] |
| E2a N=64 | −10.4 [−22.2, 1.4] | −8.8 [−19.3, 1.6] | −5.1 [−16.2, 5.7] |

No cell is significant: the planner **matches** greedy and does not beat it.

**Ceiling check.** The ceiling is Stone's optimal allocation for a static target, with all flying time spent searching.
Greedy's time to first true hit is 308 / 247 / 193 / 157 min. The bound is 283 / 217 / 183 / 147 min. So there is at
most about 10–30 min of search-layer headroom, and the bound ignores transit and swaps. It is only approximate for a
moving subject.

Raw results: `~/.cache/drones-runs/2026-12/optsearch/w8/{cells,ceiling}.jsonl`.
