"""W25 item 10: role commands only reach drones the base hears now (ROLE_ON_CONTACT); compat restores the v1 rule."""
from types import SimpleNamespace

from optsearch import compat
from optsearch.plan import rollout as RO
from optsearch.sim import engine as E


def test_role_reachable():
    kn = SimpleNamespace(last_contact=[-1.0, 100.0, 300.0 - E.DT_LINK, 300.0])
    assert [RO.role_reachable(kn, j, 300.0) for j in range(4)] == [False, False, True, True]
    with compat.paper_world_v1_ctx():
        assert [RO.role_reachable(kn, j, 300.0) for j in range(4)] == [False, True, True, True]
    assert RO.ROLE_ON_CONTACT is True
