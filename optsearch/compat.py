"""paper-world-v1 compatibility switch (lead 12-07). Every behaviour-changing fix made after the paper-world-v1 tag
(a42b21d) sits behind a module-level flag; paper_world_v1() sets all of them to their paper-world-v1 value, so the
paper-world-v1 equivalence replays (tests/test_fleet_equivalence*.py) pass bit for bit and prove the fixes are isolated.
The v1.1 references are generated with every fix on (the module defaults).

    from optsearch import compat
    prev = compat.paper_world_v1()          # ... run ...
    compat.restore(prev)
    with compat.paper_world_v1_ctx(): ...

New flags: add a row to FLAGS (module, attribute, paper-world-v1 value, owner / finding); optional rows are skipped when
the attribute does not exist (yet)."""
import contextlib
import importlib

FLAGS = [
    # module                        attribute             v1 value  owner / finding           required
    ("optsearch.plan.baselines",   "MOW_AT_IPP",          False,   "W15 W23-F3",               True),
    ("optsearch.plan.baselines",   "MOW_RINGS",           False,   "lead plan audit item 9",   True),
    ("optsearch.plan.baselines",   "MOW_RELAY_MID",       False,   "lead plan audit item 9",   True),
    ("optsearch.plan.greedy",      "CLAIMS_PER_NODE",     False,   "W15 W23-F4b",              True),
    ("optsearch.plan.greedy",      "CLAIMS_T0_CONTACT",   False,   "W15 W23-N1",               True),
    ("optsearch.belief.team",      "TELEMETRY_PER_NODE",  False,   "W15 W23-F4c",              True),
    ("optsearch.plan.respond",     "XFER_PRICE",          False,   "W16 W23-F2",               True),
    ("optsearch.plan.respond",     "REPORT_RELEASE",      False,   "W16 W23-F2",               True),
    ("optsearch.plan.respond",     "RELAY_FILTER",        False,   "W16 W23-F4d",              True),
    ("optsearch.plan.rollout",     "ABORT_E_BACK",        False,   "W16 abort energy back",    False),
    ("optsearch.plan.rollout",     "ROLE_ON_CONTACT",     False,   "lead W25 item 10",         True),
    ("optsearch.plan.rollout",     "ROLE_AT_LAUNCH",      False,   "lead W26 core3 flips",     True),
    ("optsearch.plan.respond",     "REPORT_SCHED",        False,   "W30 report scheduling",    True),
    ("optsearch.sim.engine",       "AIRTIME_SHARED",      False,   "W20 W23-F6b",              True),
    ("optsearch.sim.engine",       "TRANSIT_ONCE",        False,   "W20",                      True),
    ("optsearch.sim.engine",       "WX_HOLD_GUARD",       False,   "W20 W23-F1",               True),
    ("optsearch.sim.engine",       "NEG_ENERGY_CLAMP",    False,   "W20 W23-F1",               True),
]
# not flags: persistent clutter is World(clutter_share=...) / engine.CLUTTER_SHARE (paper-world-v1: 0; the equivalence
# missions pass it explicitly); review.REV_RECALL_B, respond.LEAD_VALUE / REV_MEMORY_M and grid.RECHECK_REJECTED
# default to their paper-world-v1 values.


def paper_world_v1():
    """set every fix flag to its paper-world-v1 value; returns the previous values (for restore)."""
    prev = []
    for mod, attr, v1, _, required in FLAGS:
        M = importlib.import_module(mod)
        if not hasattr(M, attr):
            if required:
                raise AttributeError(f"compat: {mod}.{attr} missing (flag renamed? update optsearch/compat.py)")
            continue
        prev.append((M, attr, getattr(M, attr)))
        setattr(M, attr, v1)
    return prev


def restore(prev):
    for M, attr, v in prev:
        setattr(M, attr, v)


@contextlib.contextmanager
def paper_world_v1_ctx():
    prev = paper_world_v1()
    try:
        yield
    finally:
        restore(prev)


def state():
    """{module.attribute: current value} of every flag present (for run records)."""
    out = {}
    for mod, attr, _, _, _ in FLAGS:
        M = importlib.import_module(mod)
        if hasattr(M, attr):
            out[f"{mod}.{attr}"] = getattr(M, attr)
    return out
