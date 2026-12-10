"""Thin adapter: W3's F0 simulator (optsearch/f0/env.py, release F0-0.1/0.2) -> learner env contract (README.md).

  env = F0Adapter(N=8, H=480, obs_mode="local"|"central", sbd=False, perfect=False)
  S   = env.make_params(world)                     # f0.env.Static (static map arrays; passed un-batched)
  state, obs = env.reset(key, S)                   # = f0.reset(key, S, N, flags)
  state, obs, r, done, info = env.step(state, actions, key, S)   # = f0.step(S, state, Act(...)); `key` unused:
                                                   #   F0 carries its own RNG in state.key (same law, keeps CRN)
Actions (N, 3) = (type in IDLE..TRACK, region slot [pointer head], altitude 0/1). With cand_k = K (default 48) the
pointer head scores K candidate regions per drone, chosen from public information only: K/2 by a greedy rate score
b_i(k)(1-e^{-rho_k}) e^{-c_k rho_k} / (travel + dwell) (the F0 rule's own search score, c_k = known teammates targeting
k) and K/2 by the drone's own belief mass among the rest (far field). The slot is mapped to a region id inside step.
This keeps the per-step cost O(N K) instead of O(N Rp) (Rp = 1280 at the 95 % areas). cand_k=None: all Rp regions,
slot = region id.
Macro-actions (macro=True, default): a drone's command is held until its option terminates -- SEARCH/RELAY: arrive in
the region, then dwell DWELL[typ] steps; RETURN: landed; IDLE/CONFIRM/TRACK: DWELL[typ] steps -- or is interrupted
when its candidate appears/disappears or after MAX_OPT steps. Between decision points the policy's action is ignored
and ActorObs.decide = False (the PPO loss masks those terms). macro=False passes every action straight to F0.
Reward = info['reward'][r_idx] (-dt per step until the first correct dispatch at r_a = P.r_a_m[r_idx]);
done = tau[r_idx] >= 0 or t >= H. So the episode return is exactly -min(tau*, H) (tested against F0's own outcome).

Actor view (I2): built ONLY from f0.env.observe(S, public_view(st)) plus the public map arrays in S (region
geometry, detection rates, predicted link tables, SBD sky probability). obs_mode "central" (R15 control) replaces
each drone's own belief/teammate knowledge with the team-merged belief and every teammate's current position and
search target: non-local, but still no world truth (no subject, no link draws, no true-object flags).
Critic view: f0.env.privileged(S, st) (true subject, link states, true-object flags, base and team beliefs, tau)
plus every drone's true state.
"""
import math
import jax
import jax.numpy as jnp
import numpy as np

from optsearch.f0 import env as F
from typing import NamedTuple
from .iface import ActorObs, CriticObs, Obs, EnvSpec

P = F.P
NTYP = 6
N_ID_FREQ = (1, 2, 4)
DWELL = (5, 10, 10, 1, 3, 5)      # IDLE, SEARCH, RELAY, RETURN, CONFIRM, TRACK (steps after arrival)
MAX_OPT = 40


class AdState(NamedTuple):
    f0: F.State
    cmd: jnp.ndarray       # (N, 3) current macro command
    left: jnp.ndarray      # (N,) dwell steps left after arrival
    age: jnp.ndarray       # (N,) steps since the command was issued
    decide: jnp.ndarray    # (N,) bool: decision point at the next step
    cand: jnp.ndarray      # (N, K) candidate region ids offered to the pointer head (computed from public info)


class F0Adapter:
    def __init__(self, N, Rp, H=None, obs_mode="local", sbd=False, perfect=False, r_idx=None, macro=True, cand_k=48):
        assert obs_mode in ("local", "central")
        self.N, self.Rp, self.obs_mode = N, Rp, obs_mode
        self.H = int(H or P.H)
        self.flags = F.Flags(perfect=jnp.asarray(perfect), sbd=jnp.asarray(sbd))
        self.r_idx = P.primary_r if r_idx is None else r_idx
        self.macro = macro
        self.fast_critic = False   # True: cheaper team-belief critic feature (~15 % faster obs at N=64/Rp=1280); off for
                                   # MVE-D (snapshot 96998f10 is frozen for every tranche)
        self.K = Rp if cand_k is None else min(int(cand_k), Rp)
        self.full = cand_k is None or self.K == Rp
        ds = 30 + 2 * len(N_ID_FREQ)
        self.spec = EnvSpec(n_agents=N, self_dim=ds, other_dim=6, n_others=N - 1,
                            glob_dim=1 + 2 + 1 + 3 + len(P.r_a_m) + 2 * (Rp + 1), agent_dim=12,
                            action_dims=(NTYP, self.K, 2), horizon=self.H, ent_dim=15, pointer_head=1)
        idx = np.array([[j for j in range(N) if j != i] for i in range(N)], np.int32).reshape(N, N - 1)
        self._oth = jnp.asarray(idx)

    @staticmethod
    def make_params(world):
        return F.to_static(world)

    # ---------------- contract ----------------
    # Fast path (used by ppo/f0_bc when present): reset_raw / step_raw advance the state without building
    # observations, and obs_and_state(st) computes the shared belief features ONCE per step, stores the candidate
    # list in the state and returns the observation. reset / step = raw + obs_and_state (the plain contract).
    def reset_raw(self, key, S):
        N = self.N
        f0 = F.reset(key, S, N, self.flags)
        return AdState(f0=f0, cmd=jnp.zeros((N, 3), jnp.int32), left=jnp.zeros(N, jnp.int32),
                       age=jnp.zeros(N, jnp.int32), decide=jnp.ones(N, bool),
                       cand=jnp.zeros((N, self.K), jnp.int32))

    def reset(self, key, S):
        return self.obs_and_state(self.reset_raw(key, S), S)

    def step(self, st, actions, key, S, ids=False):
        nst, r, done, info = self.step_raw(st, actions, key, S, ids)
        nst, obs = self.obs_and_state(nst, S)
        return nst, obs, r, done, info

    def step_raw(self, st, actions, key, S, ids=False):
        """ids=True: actions[:, 1] are region ids (rule imitation / reference rollouts), not candidate slots."""
        N = self.N
        a = actions.reshape(N, 3).astype(jnp.int32)
        if not ids:
            a = a.at[:, 1].set(jnp.take_along_axis(st.cand, jnp.clip(a[:, 1:2], 0, self.K - 1), 1)[:, 0])
        dec = st.decide if self.macro else jnp.ones(N, bool)
        cmd = jnp.where(dec[:, None], a, st.cmd)
        f0 = st.f0
        nf, info = F.step(S, f0, F.Act(typ=cmd[:, 0], reg=cmd[:, 1], alt=cmd[:, 2]))
        r = info["reward"][self.r_idx]
        done = (nf.tau[self.r_idx] >= 0) | (nf.t >= self.H)
        # ---- option bookkeeping (public: own position, own command, own candidate flag) ----
        typ = cmd[:, 0]
        reg_x = S.g2a_exact[F.grid_idx(nf.xy)]
        arrived = jnp.where((typ == F.SEARCH) | (typ == F.RELAY), reg_x == cmd[:, 1],
                            jnp.where(typ == F.RETURN, nf.landed, True))
        left = jnp.where(dec, jnp.asarray(DWELL)[typ], st.left)
        left = jnp.where(arrived, left - 1, left)
        age = jnp.where(dec, 1, st.age + 1)
        cand_change = nf.c.active != f0.c.active
        decide = (arrived & (left <= 0)) | (age >= MAX_OPT) | cand_change | nf.forced
        nst = AdState(f0=nf, cmd=cmd, left=left, age=age, decide=decide, cand=st.cand)   # cand set by obs_and_state
        return nst, r, done, dict(tau=nf.tau)

    def obs_and_state(self, st, S):
        pub = F.public_view(st.f0)
        sh = self._shared(pub, S)
        cand = self._cands(sh, S)
        st = st._replace(cand=cand)
        return st, Obs(actor=self.actor_view(pub, S, st.cmd, st.decide, cand, sh), critic=self.critic_view(st.f0, S, sh if self.fast_critic else None))

    def observe(self, st, S):
        return self.obs_and_state(st, S)[1]

    def region_to_slot(self, st, reg):
        """(N,) region ids -> (slot (N,), present (N,) bool) in the current candidate lists (for BC labels)."""
        hit = st.cand == reg[:, None]
        return jnp.argmax(hit, 1), hit.any(1)

    def _shared(self, pub, S):
        N, Rp = self.N, self.Rp
        o = F.observe(S, pub)
        if self.obs_mode == "central":
            Et = jnp.max(pub.E_drones, 0)                                          # team-merged evidence
            b = jnp.broadcast_to(F.beliefs(S, Et[None], o.t)[0], (N, Rp + 1))
            s_xy = jnp.broadcast_to(o.xy[None], (N, N, 2))
            s_tgt = jnp.broadcast_to(jnp.diagonal(o.s_tgt)[None], (N, N))
            hear = jnp.ones((N, N), bool)
        else:
            b, s_xy, s_tgt, hear = o.belief, o.s_xy, o.s_tgt, o.hear
        ntgt = jnp.zeros((N, Rp)).at[jnp.arange(N)[:, None], jnp.maximum(s_tgt, 0)].add(
            (s_tgt >= 0).astype(jnp.float32))                                      # (N, Rp) known teammates on k
        d = jnp.linalg.norm(S.reg_xy[None] - o.xy[:, None], axis=-1)              # (N, Rp)
        rho = jnp.max(S.rate, 0)[None] * 12.0
        score = b[:, :Rp] * (1 - jnp.exp(-rho)) * jnp.exp(-ntgt * rho) / (d / P.v_cruise + 12.5)
        return o, b, s_xy, s_tgt, hear, ntgt, d, score

    def candidates(self, pub, S):
        """(N, K) candidate region ids from public information only (see module docstring)."""
        return self._cands(self._shared(pub, S), S)

    def _cands(self, sh, S):
        N, Rp, K = self.N, self.Rp, self.K
        if self.full:
            return jnp.broadcast_to(jnp.arange(Rp, dtype=jnp.int32)[None], (N, Rp))
        o, b, *_, score = sh
        valid = S.valid[None]
        k1 = K // 2
        _, c1 = jax.lax.top_k(jnp.where(valid, score, -1.0), k1)
        taken = jax.nn.one_hot(c1, Rp).sum(1) > 0
        _, c2 = jax.lax.top_k(jnp.where(valid & ~taken, b[:, :Rp], -1.0), K - k1)
        return jnp.concatenate([c1, c2], 1).astype(jnp.int32)

    # ---------------- views ----------------
    def actor_view(self, pub: F.Public, S, cmd, decide, cand, sh=None) -> ActorObs:
        """Takes the F0 Public view (type separation), the drone's own macro command and its candidate list
        (itself a function of the public view): nothing privileged enters."""
        N, Rp, H, K = self.N, self.Rp, self.H, self.K
        ar = jnp.arange(N)
        o, b, s_xy, s_tgt, hear, ntgt, d, score = self._shared(pub, S) if sh is None else sh
        xy = o.xy
        tt = jnp.clip(o.t, 0, H)
        myreg = S.g2a[F.grid_idx(xy)]                                              # (N,) own region (own xy + map)
        # ---- self ----
        act = o.c_active
        age_c = jnp.where(act, jnp.clip(tt - o.c_fix_t, 0, 60) / 60.0, 0.0)
        dxy_c = jnp.where(act[:, None], (o.c_xy - xy), 0.0)
        acked = act & (o.ack_id == o.c_id)
        idf = [f(2 * math.pi * k * ar / N) for k in N_ID_FREQ for f in (jnp.sin, jnp.cos)]
        self_f = jnp.stack([
            jnp.full(N, tt / H), xy[:, 0] / 20, xy[:, 1] / 20, o.alt.astype(jnp.float32), o.energy / P.endurance,
            o.landed.astype(jnp.float32), (pub.swap > 0).astype(jnp.float32), pub.forced.astype(jnp.float32),
            jnp.full(N, o.sbd, jnp.float32), jnp.full(N, o.perfect, jnp.float32),
            act.astype(jnp.float32), jnp.clip(o.c_llr, -30, 16) / 10, o.c_nconf / 5.0, age_c, dxy_c[:, 0], dxy_c[:, 1],
            acked.astype(jnp.float32), o.ack_p, o.conn_base.astype(jnp.float32), hear.sum(1) / N,
            b[:, Rp], b[ar, myreg] * 10, *idf, *jax.nn.one_hot(cmd[:, 0], NTYP).T,
            (S.reg_xy[cmd[:, 1], 0] - xy[:, 0]) / 20, (S.reg_xy[cmd[:, 1], 1] - xy[:, 1]) / 20], -1)
        # ---- teammates (as drone i knows them) ----
        oth = self._oth
        rel = (s_xy[ar[:, None], oth] - xy[:, None]) / 20                          # (N, N-1, 2)
        tg = s_tgt[ar[:, None], oth]
        tgxy = jnp.where((tg >= 0)[..., None], (S.reg_xy[jnp.maximum(tg, 0)] - xy[:, None]) / 20, 0.0)
        others = jnp.concatenate([rel, hear[ar[:, None], oth][..., None].astype(jnp.float32),
                                  (tg >= 0)[..., None].astype(jnp.float32), tgxy], -1)
        # ---- regions as drone i sees them (pointer-head entities) ----
        g = lambda m: jnp.take_along_axis(m, cand, 1)                              # (N, Rp) -> (N, K)
        gs = lambda v: v[cand]                                                     # (Rp,) -> (N, K)
        valid = gs(S.valid)
        rxy = S.reg_xy[cand]                                                       # (N, K, 2)
        bk = g(b[:, :Rp])
        ents = jnp.stack([
            bk * Rp / 10, jnp.log(bk + 1e-6) / 10, gs(S.rate[0]) * 10, gs(S.rate[1]) * 10, gs(S.p_rb[0]),
            gs(S.p_rb[1]), g(S.p_rr[0][myreg]), g(S.p_rr[1][myreg]), jnp.where(valid, g(d), 0.0) / 20,
            jnp.where(valid, rxy[..., 0] - xy[:, 0:1], 0.0) / 20, jnp.where(valid, rxy[..., 1] - xy[:, 1:2], 0.0) / 20,
            g(ntgt) / N, gs(S.p_sky), (cand == myreg[:, None]).astype(jnp.float32),
            jnp.log(g(score) + 1e-9) / 10], -1)
        # ---- legality ----
        tmask = jnp.stack([jnp.ones(N, bool)] * 4 + [act, act], -1)                # CONFIRM/TRACK need a candidate
        amask = jnp.concatenate([tmask, valid, jnp.ones((N, 2), bool)], -1)
        return ActorObs(self=self_f.astype(jnp.float32), others=others.astype(jnp.float32),
                        others_mask=jnp.ones((N, N - 1), bool), action_mask=amask, ents=ents.astype(jnp.float32),
                        decide=decide if self.macro else jnp.ones(N, bool))

    def critic_view(self, st, S, sh=None) -> CriticObs:
        """Privileged critic input. With sh (the shared actor-side features of this step) the team belief is the
        per-region minimum of the drones' own beliefs (a cheap stand-in for f0.privileged's merged-evidence belief,
        which costs one more pass over the (N+1) x N x Rp evidence tensor); the base belief is computed directly."""
        N, H = self.N, self.H
        if sh is None:
            pv = F.privileged(S, st)
        else:
            pv = dict(tau=st.tau, subj_xy=st.subj_xy, subj_in=st.subj_in, subj_st=st.subj_st, up=st.up,
                      c_true=st.c.true, base_belief=F.beliefs(S, st.E[N][None], st.t)[0], team_belief=sh[1].min(0))
        found = (pv["tau"] >= 0).astype(jnp.float32)
        glob = jnp.concatenate([jnp.array([jnp.clip(st.t, 0, H) / H]), jnp.clip(pv["subj_xy"], -25, 25) / 20,
                                pv["subj_in"].astype(jnp.float32)[None], jax.nn.one_hot(pv["subj_st"], 3), found,
                                pv["base_belief"] * 10, pv["team_belief"] * 10])
        dsub = jnp.linalg.norm(st.xy - st.subj_xy[None], axis=1)
        agents = jnp.stack([st.xy[:, 0] / 20, st.xy[:, 1] / 20, st.alt.astype(jnp.float32), st.energy / P.endurance,
                            st.landed.astype(jnp.float32), pv["up"][:N, N].astype(jnp.float32),
                            st.reach[:N, N].astype(jnp.float32), pv["c_true"].astype(jnp.float32),
                            st.c.active.astype(jnp.float32), jnp.clip(st.c.llr, -30, 16) / 10,
                            jnp.where(st.subj_in, jnp.minimum(dsub, 20.0), 20.0) / 20,
                            st.c.human.astype(jnp.float32)], -1)
        return CriticObs(glob=glob.astype(jnp.float32), agents=agents.astype(jnp.float32))
