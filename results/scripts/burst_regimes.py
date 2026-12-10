"""Regimes for the radio burst-chain sweep (W23 F6c, W20 12-07): nominal 3+1, 3 h, world v1.1 defaults, dev forests,
HaLow and LoRa. Burst state +10 dB as in radio.py; the chain is set per second as p_bg = 1 / mean burst (s) and
p_gb = P(bad) p_bg / (1 - P(bad)). Module values: p_gb 0.005, p_bg 0.3 (mean burst 3.33 s, P(bad) 0.0164).
  duration sweep at P(bad) 0.0164:   2 / 3.33 / 10 / 30 s
  P(bad) sweep at 3.33 s:            0.005 / 0.0164 / 0.05
DT_LINK is 2 s, so a 2 s mean burst is one link update (P(b->g) = 1 per update).

  python results/scripts/burst_regimes.py > burst_regimes.json
  python results/scripts/eval_final.py --tag burst --regimes-json burst_regimes.json --regimes $(python results/scripts/burst_regimes.py --names) \
      --pols rule,ro_roles --ref rule --frozen <dir with rule_best.json> --no-bound --seed0 660000 --seeds 24"""
import json
import sys

PB0 = 0.005 / 0.305
CASES = [("D2", 2.0, PB0), ("D3", 1 / 0.3, PB0), ("D10", 10.0, PB0), ("D30", 30.0, PB0),
         ("P005", 1 / 0.3, 0.005), ("P05", 1 / 0.3, 0.05)]


def regimes():
    out = {}
    for radio in ("halow", "lora"):
        for name, dur, pb in CASES:
            kw = None if name == "D3" else dict(p_bg=1.0 / dur, p_gb=pb / (1.0 - pb) / dur)
            cfg = dict(team="N3R1", tmax=10800, base="alt", radio=radio)
            if kw:
                cfg["radio_kw"] = kw
            out[f"burst_{radio}_{name}"] = cfg
    return out


if __name__ == "__main__":
    R = regimes()
    if "--names" in sys.argv:
        print(",".join(R))
    else:
        print(json.dumps(R, indent=1))
