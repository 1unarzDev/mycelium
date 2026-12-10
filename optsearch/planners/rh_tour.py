"""Receding-horizon tour planner (non-myopic search layer for F0). See planners/README.md.

Per team decision, drones that need a new search target plan SEQUENTIALLY (sequential-greedy submodular assignment):
drone i enumerates every ordered tour of up to K regions drawn from a candidate set (top-M regions by single-visit
gain + top-M by the myopic greedy rate), computes for each tour prefix

    V = sum_j w(r_j) * b_i'(r_j) * (1 - exp(-rate(r_j) * d_j))            (expected detection mass, own belief)
    score = V / (gamma * travel + sum_j d_j + 0.5)                         (detection per minute of sortie)

subject to the energy budget (every prefix must leave energy to fly home), takes the best (tour, prefix) and flies to
its FIRST region (receding horizon: it replans when the dwell expires). b_i' is drone i's own belief discounted by the
search effort it knows teammates will spend: tours of teammates that planned earlier in this same decision AND that
it hears this step, otherwise their last-known targets (obs.s_tgt). Nothing privileged is read.

  * gamma (far-field term): weight of transit time in the denominator; gamma = 1 is a pure detection rate, gamma < 1
    discounts transit so drones go where the posterior mass is even if it is far from where they are.
  * K, M: lookahead depth (macro-steps = region visits) and candidate breadth. K = 1 reduces to the F0 greedy score.
  * comm weight w(r) = exp(-cw * D(r)), D(r) = min_j [travel(r, j) + 1 / max(p_rb120(j), 0.05)] = predicted minutes to
    reach a base-linked spot from r (link tables are a-priori map knowledge, not link states). cw = 0 switches the
    comm-aware term off. In the perfect-comm world (obs.perfect) w = 1.

The candidate layer (confirm / deliver / track / relay / move-to-transmit) is the F0 baseline's, unchanged: we call
f0.policies.baseline_policy and only override the region of drones it sends to SEARCH.
"""
from typing import NamedTuple
import functools
import itertools
import numpy as np
import jax
import jax.numpy as jnp

from optsearch.f0 import env as E
from optsearch.f0.env import SEARCH, P
from optsearch.f0.policies import baseline_policy, init_pstate, PState, PolicyParams


class PlanParams(NamedTuple):
    gamma: jnp.ndarray       # () transit weight (far-field term)
    cw: jnp.ndarray          # () comm-aware weight (1/min); 0 = comm-agnostic
    T_dw: jnp.ndarray        # () planned dwell per region visit (min)
    free_alt: jnp.ndarray    # () bool: search each region at its best altitude (60/120 m) instead of alt_s


class PlanState(NamedTuple):
    base: PState             # baseline (candidate layer) internal state
    tgt: jnp.ndarray         # (N,) current search region, -1 none
    dwell: jnp.ndarray       # (N,) steps left before replanning
    was_srch: jnp.ndarray    # (N,) bool: was a searcher last step


def init_plan_state(N):
    return PlanState(init_pstate(N), -jnp.ones(N, jnp.int32), jnp.zeros(N, jnp.int32), jnp.zeros(N, bool))


def plan_params(gamma=1.0, cw=0.0, T_dw=12.0, free_alt=False):
    return PlanParams(np.float32(gamma), np.float32(cw), np.float32(T_dw), np.bool_(free_alt))


@functools.lru_cache(None)
def _perms(C, K):
    return np.asarray(list(itertools.permutations(range(C), K)), np.int32)          # (Q, K)


def home_time(S):
    """(Rp,) minutes from each region centre back to the staging base (S.base_xy; F0-0.2 base variants)."""
    return jnp.linalg.norm(S.reg_xy - S.base_xy, axis=1) / P.v_cruise


def delivery_delay(S):
    """(Rp,) predicted minutes from region r to a spot with a usable direct base link (120 m)."""
    d = jnp.linalg.norm(S.reg_xy[:, None] - S.reg_xy[None], axis=2) / P.v_cruise
    c = jnp.where(S.valid[None], d + 1.0 / jnp.maximum(S.p_rb[1][None], 0.05), 1e9)
    return jnp.min(c, axis=1) - 1.0                                                   # 0 at the base / a 1.0 link


def make_policy(K=3, M=6):
    """Returns policy(prm, S, obs, ps) with prm = (PolicyParams, PlanParams), ps = PlanState."""
    C = 2 * M
    perms = jnp.asarray(_perms(C, K))                                                 # (Q, K)
    Q = perms.shape[0]

    def policy(prm, S, obs, ps: PlanState):
        bp, pp = prm
        (typ, reg, alt), base_ps = baseline_policy(bp, S, obs, ps.base)
        N = obs.xy.shape[0]
        Rp = S.reg_xy.shape[0]
        ar = jnp.arange(N)
        srch = typ == SEARCH
        alt_s = bp.alt_s
        best_alt = jnp.argmax(S.rate, axis=0).astype(jnp.int32)                       # (Rp,)
        rate = jnp.where(pp.free_alt, jnp.max(S.rate, axis=0), S.rate[alt_s])         # (Rp,)
        T = pp.T_dw
        b = obs.belief[:, :Rp]
        wq = jnp.where(obs.perfect | (pp.cw <= 0), 1.0, jnp.exp(-pp.cw * delivery_delay(S)))
        val = bp.weight * wq                                                          # (Rp,)
        ok_r = S.valid & bp.allowed
        dRR = jnp.linalg.norm(S.reg_xy[:, None] - S.reg_xy[None], axis=2) / P.v_cruise   # (Rp, Rp)
        home = home_time(S)                                                           # (Rp,) to the staging base
        trav = jnp.linalg.norm(obs.xy[:, None, :] - S.reg_xy[None], axis=2) / P.v_cruise  # (N, Rp)
        Eav = jnp.where(obs.landed, P.endurance, obs.energy)
        budget = Eav - P.rtb_margin - 1.0                                             # (N,)
        tgt_ok = (ps.tgt >= 0) & ok_r[jnp.maximum(ps.tgt, 0)]
        need = srch & ((ps.dwell <= 0) | obs.landed | ~tgt_ok | ~ps.was_srch)
        rhoT = rate * T                                                               # effort of one planned visit

        def body(carry, i):
            tours, done = carry                                                       # (N, K), (N,)
            heard_fresh = done & obs.hear[i] & (ar != i)
            # claims: fresh tours of heard teammates, else last-known targets
            st = jnp.where(ar == i, -1, obs.s_tgt[i])
            cl_old = jnp.zeros(Rp + 1).at[jnp.where((st >= 0) & ~heard_fresh, st, Rp)].add(1.0)[:Rp]
            ft = jnp.where(heard_fresh[:, None], tours, -1).reshape(-1)
            cl_new = jnp.zeros(Rp + 1).at[jnp.where(ft >= 0, ft, Rp)].add(1.0)[:Rp]
            bi = b[i] * jnp.exp(-(cl_old + cl_new) * rhoT) * val                      # (Rp,) residual value
            g1 = jnp.where(ok_r, bi * (1 - jnp.exp(-rhoT)), -1.0)
            # candidate set: top-M by single-visit gain (far field) + top-M by myopic rate
            dwe = jnp.clip(budget[i] - trav[i] - home, 0.0, T)
            rate1 = jnp.where(ok_r & (dwe > 0), bi * (1 - jnp.exp(-rate * dwe)) / (trav[i] + dwe + 0.5), -1.0)
            _, ca = jax.lax.top_k(g1, M)
            _, cb = jax.lax.top_k(rate1, M)
            cand = jnp.concatenate([ca, cb])                                          # (C,)
            seq = cand[perms]                                                         # (Q, K)
            # legs: from current position to seq[:,0], then between consecutive regions
            leg0 = trav[i][seq[:, 0]]
            legs = jnp.concatenate([leg0[:, None], dRR[seq[:, :-1], seq[:, 1:]]], axis=1)   # (Q, K)
            ctrav = jnp.cumsum(legs, axis=1)
            # prefix k: full dwell T at visits < k, energy-limited dwell at visit k
            kk = jnp.arange(K)
            prev_dw = kk * T
            dlast = jnp.clip(budget[i] - ctrav - prev_dw[None] - home[seq], 0.0, T)    # (Q, K)
            gfull = bi[seq] * (1 - jnp.exp(-rhoT[seq]))                               # (Q, K)
            glast = bi[seq] * (1 - jnp.exp(-rate[seq] * dlast))
            cum_full = jnp.cumsum(gfull, axis=1) - gfull                              # sum over j < k
            V = cum_full + glast
            dw_tot = prev_dw[None] + dlast
            # repeated regions within a prefix are invalid (duplicates in the candidate set)
            rep = jnp.zeros((Q, K), bool)
            for a in range(K):
                for c_ in range(a):
                    rep = rep.at[:, a].set(rep[:, a] | (seq[:, a] == seq[:, c_]))
            rep = jnp.cumsum(rep, axis=1) > 0
            feas = (jnp.cumsum(~ok_r[seq], axis=1) == 0) & (dlast > 0) & ~rep
            sc = jnp.where(feas, V / (pp.gamma * ctrav + dw_tot + 0.5), -1.0)
            flat = jnp.argmax(sc.reshape(-1))
            qi, ki = flat // K, flat % K
            best = jnp.where(kk <= ki, seq[qi], -1)
            anyf = sc.reshape(-1)[flat] > 0
            k0 = jnp.where(anyf, seq[qi, 0], jnp.argmax(g1))
            best = jnp.where(anyf, best, jnp.full(K, -1).at[0].set(k0))
            tours = tours.at[i].set(jnp.where(need[i], best, jnp.where(tgt_ok[i], jnp.full(K, -1).at[0].set(ps.tgt[i]), -1)))
            done = done.at[i].set(need[i])
            return (tours, done), None

        (tours, _), _ = jax.lax.scan(body, (-jnp.ones((N, K), jnp.int32), jnp.zeros(N, bool)), ar)
        ntgt = jnp.where(need, tours[:, 0], ps.tgt)
        ntgt_c = jnp.maximum(ntgt, 0)
        dwell = jnp.where(need, (trav[ar, ntgt_c] + T).astype(jnp.int32), ps.dwell - 1)
        reg = jnp.where(srch, ntgt_c, reg)
        alt = jnp.where(srch & pp.free_alt, best_alt[ntgt_c], alt)
        nps = PlanState(base_ps, jnp.where(srch, ntgt, ps.tgt), dwell, srch)
        return (typ, jnp.asarray(reg, jnp.int32), alt), nps

    return policy


# ------------------------------------------------------------------------------------------------------------------
# rollouts (same as f0.rollout.make_runner, with the planner's state)
def _summary(st):
    from optsearch.f0.rollout import _summary as s
    return s(st)


@functools.lru_cache(maxsize=None)
def make_runner(N, H, K=3, M=6):
    pol = make_policy(K, M)

    def episode(S, key, flags, prm):
        st = E.reset(key, S, N, flags)
        ps = init_plan_state(N)

        def body(carry, _):
            st, ps = carry
            obs = E.observe(S, E.public_view(st))
            (typ, reg, alt), ps = pol(prm, S, obs, ps)
            st, info = E.step(S, st, E.Act(typ, reg, alt))
            return (st, ps), info["reward"]

        (st, ps), rew = jax.lax.scan(body, (st, ps), None, length=H)
        out = _summary(st)
        out["ret"] = rew.sum(0)
        return out

    return jax.jit(jax.vmap(episode, in_axes=(None, 0, 0, 0)))


def run_batch(S, N, keys, flags, prms, H, chunk=None, K=3, M=6):
    """Like f0.rollout.run_batch; prms is a stacked (PolicyParams, PlanParams) tuple with leading B."""
    fn = make_runner(N, H, K, M)
    B = keys.shape[0]
    chunk = chunk or B
    outs = []
    for s in range(0, B, chunk):
        sl = slice(s, min(B, s + chunk))
        o = fn(S, keys[sl], jax.tree.map(lambda x: x[sl], flags), jax.tree.map(lambda x: x[sl], prms))
        outs.append(jax.tree.map(np.asarray, o))
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
