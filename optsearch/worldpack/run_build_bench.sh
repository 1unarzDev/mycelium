#!/bin/bash
# Rebuild all 8 WorldPacks from raw downloads and run the SIM-3 benchmarks.
cd /tmp; export OMP_NUM_THREADS=2; P=~/.cache/optsearch-venv/bin/python; W=~/worktrees/platform-drones/Tools/ForestSearch/optsearch/worldpack
S="E1a_smokies E1b_shenandoah E2a_ncascades E2b_olympic E5a_newriver E5b_columbia E6a_superstition E6b_joshuatree"
for s in $S; do nice -n 15 $P -I $W/build.py $s 2>&1 | tail -1; done
nice -n 15 $P -I $W/bench.py 2026-12-01T07:50:00-06:00 $S 2>&1 | tail -2; echo REBUILD_DONE
