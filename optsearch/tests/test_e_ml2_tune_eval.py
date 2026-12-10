"""G5 (snap-121 review item 2): g0_confirm.tune_eval never shows the eval world or the eval keys to tuning. A mock
rollouts records which Static and which keys each call receives; numpy only (no env, no jax rollouts)."""
import numpy as np

from optsearch.learn import g0_confirm as G


class W:
    pass


def test_tuning_never_sees_eval_world_or_keys(monkeypatch):
    calls = []
    S_tune, S_eval = object(), object()
    kt = np.arange(1000, 1000 + 2 * 512).reshape(512, 2).astype(np.uint32)
    ke = np.arange(9000, 9000 + 2 * 1024).reshape(1024, 2).astype(np.uint32)
    rng = np.random.default_rng(0)

    def rollouts(S, w, N, cfgs, keys):
        calls.append((S, keys))
        tau = rng.uniform(10, 400, (len(cfgs), len(keys), 4))
        return tau, {"t_conf": np.zeros((len(cfgs), len(keys))), "nfd": np.zeros((len(cfgs), len(keys)))}

    base = [(dict(i=i), None, None) for i in range(60)]
    monkeypatch.setattr(G, "rollouts", rollouts)
    monkeypatch.setattr(G.HF, "pool", lambda w, N, seed, m1: base)
    wc = lambda arm, b, cm: (dict(b[0], **cm), None, None)
    info, tau, dg, (best, b) = G.tune_eval(S_tune, W(), 16, "ci3", kt, ke, 1234, ((60, 32), (15, 128), (4, 512)),
                                           lambda s: None, lambda: None, S_eval=S_eval, with_ci_fn=wc,
                                           return_best=True)
    tune, ev = calls[:-1], calls[-1]
    assert len(tune) == 5 and all(S is S_tune for S, _ in tune)
    assert all(np.shares_memory(k, kt) and not np.isin(k, ke).any() for _, k in tune)
    assert ev[0] is S_eval and ev[1] is ke
    assert tau.shape == (1024, 4) and best[0]["i"] == b[0]["i"]


def test_default_eval_world_is_tuning_world(monkeypatch):
    seen = []
    monkeypatch.setattr(G, "rollouts", lambda S, w, N, cfgs, keys: (seen.append(S) or
                                                                   np.ones((len(cfgs), len(keys), 4)), {}))
    monkeypatch.setattr(G.HF, "pool", lambda w, N, seed, m1: [(dict(i=i), None, None) for i in range(60)])
    S = object()
    G.tune_eval(S, W(), 16, "ci3", np.zeros((64, 2)), np.zeros((32, 2)), 1, ((60, 8), (15, 8), (4, 8)),
                lambda s: None, lambda: None, with_ci_fn=lambda a, b, cm: (b[0], None, None))
    assert all(x is S for x in seen)
