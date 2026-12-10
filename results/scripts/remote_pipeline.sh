#!/bin/bash
# Box-A launcher for the second-stage detection-pipeline tune (results/scripts/tune_pipeline.py; lead 12-07).
# Copy it with the code (scratch/remote/sync_to.sh HOST PORT), then start it detached on the lead's go:
#   ssh -n -p PORT root@HOST 'cd /root/optsearch && setsid nohup bash results/scripts/remote_pipeline.sh v2 \
#       > /root/pipe.log 2>&1 < /dev/null &'
# usage: remote_pipeline.sh SCORE [PROCS_CAP=300] [RSS_GB_PER_PROC=0.5] [RESERVE_GB=12]
#   SCORE      v1 | v2 (respond.P_TRUE_MODEL; one model, W16's stratified threshold result picks it)
#   env PC     optional P(C) (number or json with p, lo, hi); default: cond_pool.json's screen n_hit/n_screened
#              with its Wilson CI (pooled per generation only if the pool has no screen counts)
#   env NS NC  ordinary (N) / conditioned (C) seeds per candidate per generation (default 16 / 16; NS=8 NC=24 puts the
#              seeds where the variance is: the realized cost is nearly constant on N)
#   env AFTER  stage-1 _best.json files must be newer than this (date string; default 2026-12-07 00:00 UTC), so stale
#              files from an earlier run cannot start the tune
# Waits (up to 6 h) until stage 1 is frozen (results/tune/frozen/<fam>_best.json for every family, newer than AFTER)
# and W16's results/tune/cond_pool.json exists; then runs the six tuned families in parallel (ro_xcraq is not tuned: it
# inherits rule's pipeline knobs), 8 generations x (12 + mean) x (NS N + NC C) seeds each, logs in /root/pipe/.
# RSS per worker (dry run 12-07, OPTSEARCH_KEEP_SITES=1 drops the other sites' caches): ~0.33 GB peak after a short
# mission, ~0.43 GB after a 3 h one; 0.5 GB per process leaves margin (all six sites cached: ~0.65 GB).
# Processes: min(PROCS_CAP, cgroup CPU quota, (MemAvailable - RESERVE_GB) / RSS_GB_PER_PROC), split across families
# by their per-generation CPU (dry run 12-07: rule 9.1, connected 11.2, rendezvous 5.0, returnrule 5.0, mow_under 1.9,
# mow_above 5.1 core-h at 416 missions). A RAM log (/root/pipe/mem.log, every 60 s) warns below 4 GB available; it
# never kills anything. Each family checkpoints, so rerunning this script resumes.
SCORE=${1:?usage: remote_pipeline.sh v1|v2 [PROCS_CAP] [RSS_GB_PER_PROC] [RESERVE_GB]}
CAP=${2:-300}; RSS=${3:-0.5}; RESERVE=${4:-12}
AFTER=${AFTER:-"2026-12-07 00:00 UTC"}
NS=${NS:-16}; NC=${NC:-16}
cd /root/optsearch || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. OPTSEARCH_KEEP_SITES=1
PY=/root/venv/bin/python
FAMS="rule connected rendezvous returnrule mow_under mow_above"
declare -A W=([rule]=9.1 [connected]=11.2 [rendezvous]=5.0 [returnrule]=5.0 [mow_under]=1.9 [mow_above]=5.1)
L=/root/pipe; mkdir -p $L
T_AFTER=$(date -d "$AFTER" +%s)

ready() {
  for f in $FAMS; do
    b=results/tune/frozen/${f}_best.json
    [ -s $b ] && [ $(stat -c %Y $b) -gt $T_AFTER ] || return 1
  done
  [ -s results/tune/cond_pool.json ]
}
echo "pipeline launcher $(date -u) score=$SCORE seeds N $NS C $NC cap=$CAP rss=${RSS}GB reserve=${RESERVE}GB"
for k in $(seq 1 360); do
  ready && break
  [ $k = 1 ] && echo "waiting for stage-1 frozen files (newer than $AFTER) and results/tune/cond_pool.json"
  sleep 60
done
ready || { echo "prerequisites still missing after 6 h $(date -u)"; exit 1; }
echo "prerequisites ok $(date -u)"

# process budget: cap, CPU quota (cgroup v2 / v1; nproc lies on quota'd boxes), RAM
Q=$(nproc)
if [ -r /sys/fs/cgroup/cpu.max ]; then
  read qa qb < /sys/fs/cgroup/cpu.max; [ "$qa" != "max" ] && Q=$(( qa / qb ))
elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
  qa=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); qb=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
  [ "$qa" -gt 0 ] && Q=$(( qa / qb ))
fi
MA=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
PM=$(awk -v m=$MA -v r=$RESERVE -v s=$RSS 'BEGIN {p = int((m - r) / s); print (p > 0 ? p : 1)}')
P=$CAP; [ $Q -lt $P ] && P=$Q; [ $PM -lt $P ] && P=$PM
echo "procs: cap $CAP, cpu quota $Q, RAM ${MA} GB avail -> $PM; using $P"
[ $P -lt 24 ] && { echo "too few processes ($P): free RAM or lower RSS_GB_PER_PROC after checking /root/pipe/mem.log"; exit 1; }

# RAM log (warn only)
( while true; do
    a=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
    echo "$(date -u +%H:%M:%S) avail ${a}GB" >> $L/mem.log
    [ $a -lt 4 ] && echo "$(date -u +%H:%M:%S) WARNING: MemAvailable ${a} GB" >> $L/mem.log
    sleep 60
  done ) &
MON=$!

# per-site link-table caches built serially first, so parallel workers never race on them (as remote_tune.sh)
$PY -c "
import sys; sys.path.insert(0, 'results/scripts'); import tune_rule as T
for k, s in enumerate(T.SITES): T.mission(('connected', T.defaults(T.space('connected')), k, 120, 'N3R1', 'etd'))
print('caches ok')" || { kill $MON; exit 1; }

SUMW=$(for f in $FAMS; do echo ${W[$f]}; done | awk '{s += $1} END {print s}')
PCARG=""; [ -n "$PC" ] && PCARG="--p-c $PC"
for f in $FAMS; do
  pf=$(awk -v p=$P -v w=${W[$f]} -v s=$SUMW 'BEGIN {x = int(p * w / s); print (x < 4 ? 4 : x)}')
  echo "start $f procs=$pf $(date -u)"
  $PY results/scripts/tune_pipeline.py --pol $f --score $SCORE --gens 8 --pop 12 --seeds $NS --seeds-c $NC \
      --procs $pf --tag pipeline $PCARG > $L/$f.log 2>&1 &
done
wait $(jobs -p | grep -v "^$MON$")
kill $MON 2>/dev/null
echo "pipeline tune done $(date -u)"
grep -h "gen 7" $L/*.log
