"""Base operator review queue (SYSTEM.md §2 "Human review"). One operator; the queue
is FIFO unless the team sets `score` (a function of the packet, computed from base knowledge at submission), in which
case the operator takes the highest-scoring available chip next (a team decision, SYSTEM.md §4). Each delivered detection packet
(thumbnail chip) takes t_review s; a true detection is confirmed with probability recall_h, a false alarm is wrongly
confirmed with probability fa_h. Values PENDING published SAR review studies (docs/SOURCES.md)."""
import math
from dataclasses import dataclass, field

# Within-subject correlation of human recall (world v1.1 option; W20 12-07). No source measures it, so the default is
# independent recall per chip (REV_RECALL_B = 0, paper-world-v1 bit for bit). With b > 0 the operator's recall of a
# true chip follows the detector geometry behind it: logit r = a + b logit(p_look), p_look = the detector's per-look
# probability of the look that confirmed the chip (engine side table, never in the packet). a is centred so that the
# mean recall over true chips reaching review stays recall_h: computed from REV_P_LOOK_HARVEST (p_look of the true
# chips submitted on rule 3+1 3 h real missions, results/scripts/harvest_true_chips.py; results/validation/
# true_chips.json). Swept b in {0, 0.5, 1}. Use recall_of_p() wherever a model needs the same recall (W16 memory).
REV_RECALL_B = 0.0
# 59 true chips from 9 of 96 missions (seeds 610000-610095, v1.1 default world): mean p_look 0.669, median 0.733;
# centring a = 0.332 (b 0.5), 0.155 (b 1); recall at p_look 0.1 / 0.5 / 0.9: b 0.5 0.32 / 0.58 / 0.81, b 1 0.12 / 0.54 / 0.91.
REV_P_LOOK_HARVEST = (0.2457, 0.5328, 0.7166, 0.7623, 0.1985, 0.311, 0.3832, 0.115, 0.602, 0.6942, 0.7997, 0.8479,
                      0.9077, 0.9463, 0.9645, 0.9825, 0.9925, 0.9959, 0.9369, 0.3955, 0.9802, 0.7122, 0.5109, 0.1756,
                      0.733, 0.8346, 0.9928, 0.2969, 0.4771, 0.2528, 0.6296, 0.9987, 0.7985, 0.9999, 0.4333, 0.8457,
                      0.5667, 0.9443, 0.9639, 0.9819, 0.992, 0.9965, 0.9998, 0.1746, 0.8778, 0.4045, 0.9066, 0.4702,
                      0.9553, 0.1363, 0.2218, 0.0229, 0.4912, 0.5658, 0.672, 0.8042, 0.8986, 0.7862, 0.6358)
_A_CACHE = {}


def _logit(p):
    p = min(max(float(p), 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def recall_offset(b, recall_h=0.69, harvest=None):
    """a such that mean_k sigmoid(a + b logit p_k) = recall_h over the harvested true-chip p_look values."""
    hv = tuple(REV_P_LOOK_HARVEST if harvest is None else harvest)
    key = (float(b), float(recall_h), hash(hv))
    if key not in _A_CACHE:
        if b == 0:
            _A_CACHE[key] = _logit(recall_h)
        else:
            if not hv:
                raise ValueError("REV_RECALL_B > 0 needs REV_P_LOOK_HARVEST")
            lg = [_logit(p) for p in hv]
            f = lambda a: sum(1.0 / (1.0 + math.exp(-(a + b * x))) for x in lg) / len(lg) - recall_h
            lo, hi = -30.0, 30.0
            for _ in range(200):                                   # bisection: f increasing in a
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
            _A_CACHE[key] = 0.5 * (lo + hi)
    return _A_CACHE[key]


def recall_of_p(p_look, b=None, recall_h=0.69):
    """human recall of a true chip whose confirming look had detector probability p_look (b = REV_RECALL_B)."""
    b = REV_RECALL_B if b is None else b
    if b == 0 or p_look is None:
        return recall_h
    return 1.0 / (1.0 + math.exp(-(recall_offset(b, recall_h) + b * _logit(p_look))))


@dataclass
class Review:
    t_review_s: float = 25.0        # Gotovac et al. 2020: ~29 s/image unaided, ~22 s aided (RGB, open terrain)
    recall_h: float = 0.69          # same: 66 % unaided, 72 % aided (per person-image)
    fa_h: float = 0.05              # wrong confirmation of a false-alarm chip (ASSUMED, swept; precision 46-53 %)
    busy_until: float = 0.0
    queue: list = field(default_factory=list)
    score: object = None
    max_wait_s: float = 2 * 3600.0                     # chips older than this are dropped unreviewed
    recall_b: float = None                             # None: REV_RECALL_B (see module docstring block)
    chip_p: dict = None                                # engine side table: true packet id -> p_look (evaluation only)

    def submit(self, t, pkt):
        sc = float(self.score(pkt)) if self.score is not None else 0.0
        self.queue.append((t, pkt, sc))

    def step(self, t, rng):
        """returns list of (t_done, pkt, confirmed) finished by time t."""
        out = []
        while self.queue:
            s = max(self.busy_until, min(q[0] for q in self.queue))
            if s + self.t_review_s > t:
                break
            avail = [k for k, q in enumerate(self.queue) if q[0] <= s and s - q[0] <= self.max_wait_s]
            if not avail:
                self.queue = [q for q in self.queue if s - q[0] <= self.max_wait_s]
                if not self.queue:
                    break
                continue
            k = max(avail, key=lambda k: (self.queue[k][2], -self.queue[k][0]))
            t0, pkt, _ = self.queue.pop(k)
            done = s + self.t_review_s
            self.busy_until = done
            p = self.recall_h if pkt["true"] else self.fa_h
            b = REV_RECALL_B if self.recall_b is None else self.recall_b
            if b and pkt["true"] and self.chip_p is not None:
                p = recall_of_p(self.chip_p.get(pkt["id"]), b, self.recall_h)
            out.append((done, pkt, rng.random() < p))
        return out

    @property
    def backlog(self):
        return len(self.queue)
