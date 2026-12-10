#!/bin/bash
# Fallback pipeline used on 2026-12-01 when Overpass was saturated: Geofabrik PBF -> osm_extract -> fetch (DEM/WC) -> build
W=$HOME/worktrees/platform-drones/Tools/ForestSearch/optsearch/worldpack
P=$HOME/.cache/optsearch-venv/bin/python
G=$HOME/.cache/drones-runs/2026-12/optsearch/raw/geofabrik
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd /tmp
dl() { curl -sSL -C - -A "optsearch-worldpack/0.1" -o $G/$(basename $1).osm.pbf https://download.geofabrik.de/north-america/us/$1-latest.osm.pbf; }
waitpid() { while kill -0 $1 2>/dev/null; do sleep 5; done; }
site() { sid=$1; shift; echo "== $sid $(date +%T)"; nice -n 15 $P -I $W/osm_extract.py $sid "$@" && nice -n 15 $P -I $W/fetch.py $sid && nice -n 15 $P -I $W/build.py $sid; echo "== $sid done rc=$? $(date +%T)"; }
waitpid $PID_WV; site E5a_newriver $G/west-virginia.osm.pbf
waitpid $PID_AZ; dl oregon & OR=$!; site E6a_superstition $G/arizona.osm.pbf
waitpid $PID_WA; dl california/socal & SC=$!; site E2a_ncascades $G/washington.osm.pbf; site E2b_olympic $G/washington.osm.pbf
waitpid $PID_VA; site E1b_shenandoah $G/virginia.osm.pbf
waitpid $OR; site E5b_columbia $G/oregon.osm.pbf $G/washington.osm.pbf
waitpid $SC; site E6b_joshuatree $G/socal.osm.pbf
echo ALLDONE $(date +%T)
