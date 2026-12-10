"""summarise w16_diag jsonl: time shares and visit stats per (pol, team, remote)."""
import json, sys
from collections import defaultdict

import numpy as np

ACTS = ["search", "to_block", "band_switch", "rtb", "ground", "confirm", "report", "idle", "dead"]
rows = [(lambda d: d.get("r", d))(json.loads(l)) for f in sys.argv[1:] for l in open(f)]
g = defaultdict(list)
for r in rows:
    g[(r["pol"], r["team"], "all")].append(r)
    g[(r["pol"], r["team"], "remote" if r["remote"] else "ipp")].append(r)
for k, x in sorted(g.items()):
    tot = sum(sum(r["s_" + a] for a in ACTS) for r in x)
    sh = {a: sum(r["s_" + a] for r in x) / tot for a in ACTS}
    m = lambda f: np.mean([r[f] for r in x])
    print(f"{k[0]:8} {k[1]:5} {k[2]:6} n={len(x):3d} etd={m('etd_rb'):7.0f} posT={m('pos_T'):.4f} pos1h={m('pos_1h'):.4f} "
          f"pos2h={m('pos_2h'):.4f} packwait/searcher-h={m('pack_wait_s') / 3600:.2f} wall={m('wall'):.0f}s dec={m('dec_mean') * 1e3:.0f}ms")
    print("   shares " + " ".join(f"{a}={sh[a]:.3f}" for a in ACTS if sh[a] > 0))
    print(f"   visits={m('n_visits'):.0f} revisit={m('revisit_frac'):.2f} under={m('under_frac'):.2f} abort={m('abort_frac'):.2f} "
          f"done={m('done_mean'):.2f} dist={m('dist_mean'):.0f} dbase={m('dbase_mean'):.0f} m/mmax={m('m_over_mmax'):.2f} "
          f"pod={m('pod_mean'):.3f} gain_sum={m('gain_sum'):.4f}")
