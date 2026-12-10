# optsearch/campaign: running optsearch on rented GPU boxes (owner: W11)

Sessions never rent machines. You queue `gpu_command` jobs for project `drones`, and crane-vast rents boxes within the
study envelope (`research study show -p drones`; study spend = `research eta -p drones` spend − $27.02).
The recipe these jobs follow is `Docs/Research/trust_fleet/revamp/CLUSTER_RECIPE.md`.

## What ships to the box
| repo name (jobs' `repos[]`) | what | where on the box |
|---|---|---|
| `optsearch_code` | a parentless snapshot commit of `Tools/ForestSearch/optsearch/` only (no `__pycache__`), under `refs/optsearch/snap-<n>` in the platform-drones worktree | `$PWD/src/optsearch_code/Tools/ForestSearch/optsearch` |
| `optsearch_wp` | the 8 dev WorldPacks + `manifest.json` + the `f0_bases` cache (137 MB bundle, pushed once) from `~/.cache/drones-runs/2026-12/optsearch/campaign/wpdata` | `$PWD/src/optsearch_wp/{worldpacks,f0_bases}` |

The snapshot never touches the owner's branch, index or working tree. It uses a temporary `GIT_INDEX_FILE`,
`commit-tree` and `update-ref` under `refs/optsearch/`, and nothing is pushed to a remote. The commit is parentless
because the owner's HEAD tree is about 485 MB, which would all go into the bundle. An identical tree reuses its
existing ref. Box Python is 3.12 with `jax[cuda12]` (latest), numpy, scipy, pyyaml, numba and pandas. Anything else
(for example `optax` for learn/) goes in `pip=("optax",)`.

`campaign/run.py` wraps every job. It repoints `f0.world.WP_DIR` and the staged-base cache at the shipped data, checks
the WorldPack manifest hash, runs your module as `__main__` and writes `$CRANE_RUN_DIR/metrics.json`. The guard needs
that file to count the outcome as valid. Your module writes its outputs to `$CRANE_RUN_DIR/artifacts/`; small
`*.metrics.json` files there are merged into metrics.json.

## Submit (Python, from Tools/ForestSearch with PYTHONPATH=.)
```python
from optsearch.campaign import jobs as J, snapshot as SN
code = J.snap_code("MVE-A2 remaining cells")        # prints nothing; returns the snapshot sha (bundle pushed)
data = SN.data_head()                               # 997da612... (WorldPack manifest 6928e114...)
mk = lambda i, args, canary=False: J.make_job(
    f"os.mvea2.r1.{i:03d}", "os-mve-a2-r1",               # job id, campaign (new name after any trip)
    f"optsearch.scripts.mve_a2 run $CRANE_RUN_DIR/artifacts {args}",
    code, data, est_s=2400, vram_gb=6, canary=canary, lineage="os-mve-a2",
    wp_hash="6928e114953d6aac94db5cdd29b61acd69efec5933ec488aaf688fb9d03a11f0")   # pip=("optax",) for learn/
J.submit([mk(0, "--Ns 64 --sites E5b_columbia ...", canary=True)], "/path/jobs_canary.json")
# research wait -p drones os.mvea2.r1.000   -> once it is done (valid), submit the rest: same campaign, same code sha
J.submit([mk(i, a) for i, a in enumerate(chunks, 1)], "/path/jobs_batch.json")
```
Rules:
- **Canary first**: priority 0 and `spec.canary` (that is `canary=True`).
  **The canary must cover one job from every block with distinct artifact naming** (D0125): the coordinator refuses
  artifact names outside `^[A-Za-z0-9._-][A-Za-z0-9._/-]{0,199}$`, and F1's '+' names (dose+10, obs+11) killed a batch
  whose single-block canary passed (os-f1-claims-2, 86 contained jobs). `campaign/run.py` now renames refused names
  (renamed.json; fetch.py restores them), but the canary still covers every naming pattern. Submit the rest only after it is valid, with
  the same campaign and code sha (the same batch).
- **One job = one (module, cell-chunk)**: keep `est_s` honest and at most ~90 min. Boxes are interruptible, and
  the worker refuses jobs estimated over 240 min.
- Group cells that share a JIT shape (N, area bucket) in one job.
- `vram_gb`: up to 3 jobs share a GPU of at least 16 GB. Measured peaks are in X4-regime-001's canary
  `probe.json` (see `x4_regime.py probe`).
- **If a batch trips**: run `python -m optsearch.campaign.jobs cancel CAMPAIGN`, fix the problem, take a new snapshot
  and resubmit under a NEW campaign name. Never resume an incident.
- Each job checks itself: `exit 3` with a directory listing if a repo is missing on the box.
- Commands are not templated: never use `{repos[...]}` (incident 170). The `$PWD/src/<name>` paths above are fixed.

## Faster F0 runs (vmap chunk size)
`mve_a2.chunk_for` sizes chunks as if each N²·Rp element cost 32 B. The largest single XLA buffer actually costs
~8–9 B per element. Measured from OOMs at N=256 in X4: 5.7 GiB at chunk 9 with Rp=1280, and 7 GiB at chunk 265 with
Rp=48. The whole job needs roughly twice that buffer.

Safe setting: `env={"OPTSEARCH_EP_BYTES": 4.2, "OPTSEARCH_CHUNK_GB": 1.0}` with `vram_gb=6`. That gives chunks about
2× the default, a largest buffer of ~2 GB, and 3 jobs per 16 GB card. Use a larger `OPTSEARCH_CHUNK_GB` only with a
matching `vram_gb` (≥ 12 for 3.5). `OPTSEARCH_CHUNK_SCALE=k` multiplies the default chunk instead. Results are bitwise
identical, because every episode carries its own key (checked in X4-regime-001/plan.yaml, amendments).

**Rule (D0044):** any memory or chunk change gets its own canary on the LARGEST shape the batch contains (e.g.
N=256 × 95 %), on the same 16 GB box class, before the batch is submitted.

This only works for modules that *import* `optsearch.scripts.mve_a2` (for example `campaign.x4_regime`, or your own
driver), not for `mve_a2` run directly as `__main__`. Each new batch shape costs ~2 min of XLA compile. Pack cells with
the same (N, area) into one job so the tuning shape compiles once.

**Progress heartbeat:** `run.py` prints `RC-PROGRESS` after every `f0.rollout.run_batch` chunk. Without it, the
guard flags a job that has been quiet for 20 min as `no_progress`; X4's 1-cell N=256 jobs were flagged at 80 min.
Drivers that call their own rollout loop should print `RC-PROGRESS {"done": i, "total": n}` themselves.

## Status, fetch, analyse
```
~/research-cluster/bin/research eta -p drones                     # queue + spend
python -m optsearch.campaign.jobs status CAMPAIGN
python -m optsearch.campaign.fetch CAMPAIGN                       # -> ~/.cache/drones-runs/2026-12/optsearch/CAMPAIGN/<job>/...
```
`fetch` reads the coordinator admin token from `~/.config/crane-cluster/secrets.env` at run time and never prints it.
Artifacts expire 14 days after upload.

## Worked example: X4-regime-001
`x4_submit.py` holds the canary (a timing and peak-memory probe plus two real small cells) and the sized batch.
`x4_regime.py` covers run, probe and analyze. Fetch with
`python -m optsearch.campaign.fetch os-x4-regime-001`, then run
`python -m optsearch.campaign.x4_regime analyze ~/.cache/drones-runs/2026-12/optsearch/os-x4-regime-001 Docs/Research/optsearch/experiments/X4-regime-001`.
