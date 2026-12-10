"""Baseline policies (SYSTEM.md §5). Each is a fair, tuned field-practice-style method; tuning knobs are listed in
BENCHMARKS.md and get the same budget as the system."""
import math
import numpy as np

from optsearch.sim import engine as E
from optsearch.plan import common as C


MOW_AT_IPP = True   # W23 F3 fix (square on the IPP, equal-area tiles, above-canopy transfer); False: the old mow (square
                    # on the base, ceil(sqrt n)^2 grid cut to n, no transfer leg; equivalence with the tag refs)


MOW_RINGS = True    # plan audit 12-07 (item 9): after its tile, a searcher moves on to its share of the next ring of
                    # segments around the IPP (field practice expands the search area; the old mow re-flew its tile)
MOW_RELAY_MID = True   # plan audit 12-07: the relay holds above the midpoint between base and IPP (was: above the base)


def ring_parts(n, h0, h1, cx=0.0, cy=0.0):
    """The square annulus h0 < max(|x - cx|, |y - cy|) <= h1 split into n parts of equal area along its perimeter
    (top, right, bottom, left strips, each cut along its long axis). Returns, per part, a list of rectangles."""
    rects = [(cx - h1, cy + h0, cx + h1, cy + h1, "x"), (cx + h0, cy - h0, cx + h1, cy + h0, "y"),
             (cx - h1, cy - h1, cx + h1, cy - h0, "x"), (cx - h1, cy - h0, cx - h0, cy + h0, "y")]
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    tot = sum(area(r) for r in rects); per = tot / n
    parts = [[] for _ in range(n)]
    acc = 0.0
    for r in rects:
        x0, y0, x1, y1, ax = r
        L = (x1 - x0) if ax == "x" else (y1 - y0); W = (y1 - y0) if ax == "x" else (x1 - x0)
        u = 0.0
        while u < L - 1e-6:
            j = min(int(acc / per + 1e-9), n - 1)
            room = (j + 1) * per - acc if j < n - 1 else (L - u) * W
            du = min(L - u, room / W)
            parts[j].append((x0 + u, y0, x0 + u + du, y1) if ax == "x" else (x0, y0 + u, x1, y0 + u + du))
            u += du; acc += du * W
    return parts


def _old_sectors(n, half):
    gx = int(math.ceil(math.sqrt(n))); gy = int(math.ceil(n / gx))
    xs = np.linspace(-half, half, gx + 1); ys = np.linspace(-half, half, gy + 1)
    return [(xs[j], ys[i], xs[j + 1], ys[i + 1]) for i in range(gy) for j in range(gx)][:n]


class Lawnmower:
    """Sector lawnmower (field practice parallel-track search). Searchers split a square of half-width `half` centred
    on the IPP (search segments laid out around the IPP / last known point, as in field practice: Koester 2008, Lost
    Person Behavior, ch. 1-2; NASAR Fundamentals of SAR; W23 F3: the square used to be centred on the base, so on
    remote-base missions the IPP lay outside it); each flies boustrophedon at `band` with track `spacing`, returns to
    swap when energy runs low and resumes where it stopped. Under the canopy, a sector start (or resume point) farther
    than XFER_MIN is reached by an above-canopy transfer leg (as the GreedyRate executor), so the transit from the base
    is flown and charged. Relays (if any) hover above the base. No deliberate reporting: detections are delivered
    whenever a link exists."""

    XFER_MIN = 150.0            # m (GreedyRate.XFER_MIN)

    def __init__(self, band="under", half=600.0, spacing=None, speed=None, rtb_margin=1.3, review_score=False):
        """review_score: the ground station orders the review queue by the responder's P(true) (respond.Responder.p_true
        from base knowledge; score model and reviewer memory as set in respond.py), the same ground software as the
        GreedyRate families. Default off: FIFO queue (paper-world-v1)."""
        self.review_score = bool(review_score)
        self.band, self.half, self.rtb_margin = band, half, rtb_margin
        self.spacing = spacing or (40.0 if band == "under" else 50.0)
        self.speed = speed or (2.5 if band == "under" else 8.0)

    def reset(self, w):
        srch = [i for i, sp in enumerate(w.team) if sp.role == "searcher"]
        self.paths, self.prog = {}, {}
        cx, cy = (float(w.ipp[0]), float(w.ipp[1])) if getattr(w, "ipp", None) is not None else (0.0, 0.0)
        secs = C.sectors(len(srch), self.half, cx, cy) if MOW_AT_IPP else _old_sectors(len(srch), self.half)
        for k, (i, sec) in enumerate(zip(srch, secs)):
            self.paths[i] = C.boustrophedon(*sec, self.spacing, vertical=bool(k % 2))
            self.prog[i] = 0
        self.mode = {i: "go" for i in range(w.N)}
        self.ring = {}
        if self.review_score:
            from optsearch.plan.respond import Responder
            self.R = Responder(w, C.team_radio_name(w))
            w.review.score = lambda pkt, R=self.R, w=w: R.p_true(w.N, pkt)

    def decide(self, w):
        for i, d in enumerate(w.drones):
            if not d.alive or w.t < d.swap_until:
                continue
            if self.review_score and d.held and self.R.sched:
                self.R.order_queue(i)                    # report scheduling (a): value-ordered chip queue (W30)
            sp = w.team[i]
            if sp.role != "searcher":
                if d.band != "ground" and d.plan is not None and d.plan.on_arrival != "land" \
                        and d.energy < C.return_energy(w, i, margin=self.rtb_margin):
                    w.set_plan(i, E.Plan([(0.0, 0.0)], band="above", speed=8.0, sense=False, on_arrival="land",
                                         tag="rtb"))
                elif d.plan is None:
                    rx, ry = (0.0, 60.0)
                    if MOW_RELAY_MID and getattr(w, "ipp", None) is not None:
                        rx, ry = float(w.ipp[0]) / 2.0, float(w.ipp[1]) / 2.0
                    w.set_plan(i, E.Plan([(rx, ry)], band="above", speed=8.0, sense=False, tag="relay-base"))
                continue
            if self.mode[i] == "rtb":
                if d.plan is None:                       # landed and swapped
                    self.mode[i] = "go"
                else:
                    continue
            if d.band != "ground" and d.energy < C.return_energy(w, i, margin=self.rtb_margin):
                self._progress(w, i)
                self.mode[i] = "rtb"
                w.set_plan(i, E.Plan([(0.0, 0.0)], band="above", speed=8.0, sense=False, on_arrival="land", tag="rtb"))
                continue
            if d.plan is None or (d.wp_i >= len(d.plan.wps) and d.transit_s <= 0):
                if MOW_RINGS and d.plan is not None and d.plan.tag.startswith("mow") and d.wp_i >= len(d.plan.wps):
                    self.prog[i] = len(self.paths[i])    # tile finished (the old mow re-flew it from the resume point)
                path = self.paths[i][self.prog[i]:]
                if not path:
                    if MOW_RINGS and MOW_AT_IPP:
                        self._next_ring(w, i)
                    self.prog[i] = 0; path = self.paths[i]
                self._start = getattr(self, "_start", {}); self._start[i] = self.prog[i]
                bx, by = d.believed
                if MOW_AT_IPP and self.band == "under" and (d.plan is None or not d.plan.tag.startswith("xmow")) \
                        and math.hypot(path[0][0] - bx, path[0][1] - by) > self.XFER_MIN:
                    w.set_plan(i, E.Plan([path[0]], band="above", speed=8.0, sense=True, tag=f"xmow{self.prog[i]}"))
                    continue                            # above-canopy transfer to the sector (resume) point
                w.set_plan(i, E.Plan(path, band=self.band, speed=self.speed, tag=f"mow{self.prog[i]}"))

    def _next_ring(self, w, i):
        """Searcher i's share of the next square ring around the IPP (ring k spans half-widths k*half .. (k+1)*half)."""
        srch = [j for j, sp in enumerate(w.team) if sp.role == "searcher"]
        k = self.ring[i] = self.ring.get(i, 0) + 1
        cx, cy = (float(w.ipp[0]), float(w.ipp[1])) if getattr(w, "ipp", None) is not None else (0.0, 0.0)
        part = ring_parts(len(srch), k * self.half, (k + 1) * self.half, cx, cy)[srch.index(i)]
        path = []
        for (x0, y0, x1, y1) in part:
            path += C.boustrophedon(x0, y0, x1, y1, self.spacing, vertical=(y1 - y0) > (x1 - x0))
        self.paths[i] = path or self.paths[i]

    def _progress(self, w, i):
        d = w.drones[i]
        if d.plan is not None and d.plan.tag.startswith("mow"):
            self.prog[i] = self._start.get(i, 0) + max(d.wp_i - 1, 0)
