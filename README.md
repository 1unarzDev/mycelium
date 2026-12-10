# MYCELIUM

Communication-aware search planning for drone teams looking for a lost person under forest canopy.

Searchers fly GPS-denied among the trunks, relays hover above the canopy, and foliage absorbs the radio, so where to
search and when to report are one decision. MYCELIUM plans both: it assigns roles (search, relay, return to report)
and re-plans them in flight by rollout, minimising the time until the person is reliably located **and** responders
know. Until the first detection the team learns only from misses, which gives a team plan's expected cost in closed
form and makes rollout cheap enough to run onboard.

On 12 held-out forests built from public data, with the person possibly moving, it finds and reports the person more
often than the best lawnmower sweep on every forest, and reaches the sweep's three-hour total in about half an hour.

## Layout

| Path | Contents |
|---|---|
| `optsearch/` | simulator (forest, radio, detection, motion), planners, baselines, evaluation |
| `optsearch/tests/` | tests |
| `results/final/` | held-out final runs behind the paper |
| `results/scripts/` | experiment and analysis scripts |
| `papers/optsearch_v5/` | paper source and PDF |

## Setup

Python 3.11+ with `numpy scipy jax optax matplotlib pandas rasterio pyproj`.

```sh
python3 -m pytest optsearch/tests     # tests
make checks                           # world sanity checks
make dashboard                        # results dashboard
cd papers/optsearch_v5 && make        # figures + PDF (tectonic)
```

## Paper

*MYCELIUM: Communication-Aware Rollout for GPS-Denied Drone Search Under the Canopy* — Liam Kenji Bray.
PDF: [`papers/optsearch_v5/main.pdf`](papers/optsearch_v5/main.pdf).
