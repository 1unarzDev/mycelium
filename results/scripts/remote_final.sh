#!/bin/bash
# Box launcher for the finals (results/scripts/eval_final.py --preset final; lead 12-07). Copy the code to the box
# (scratch/remote/sync_to.sh HOST PORT, or a separate dir: CODE=/root/w15eval), then start detached:
#   ssh -n -p PORT root@HOST 'cd /root/optsearch && SHARD=0/1 setsid nohup bash results/scripts/remote_final.sh final \
#       > /root/final.log 2>&1 < /dev/null &'
# usage: remote_final.sh TAG [PROCS_CAP=300] [RSS_GB_PER_PROC=0.9] [RESERVE_GB=12] [-- extra eval_final args]
#   env SHARD   i/n (default 0/1): run the same command with i = 0..n-1 on n boxes, then --merge-only after copying the
#               results/final/TAG/ckpt_*.jsonl files together
#   env CODE    code dir (default /root/optsearch)
#   env OPTSEARCH_DISTILL_MODELS  W22's model dir on the box (default: distill.FINAL_MODELS)
# Needs results/tune/frozen/<fam>_best.json for rule connected rendezvous returnrule mow_under mow_above (eval_final
# exits otherwise). RSS: one worker holds <= 2 sites (--keep-sites 2) plus a 3 h mission (~0.5-0.6 GB measured, 12-07
# dry runs); 0.9 GB per process (final_dry 12-07: worker peak RSS p50 0.65, p90 0.82, max 0.99 GB). Processes: min(cap, cgroup CPU quota, (MemAvailable - reserve) / RSS).
# A RAM log (/root/final_mem.log, every 60 s) warns below 4 GB; it never kills. Checkpoints: rerunning resumes.
TAG=${1:?usage: remote_final.sh TAG [PROCS_CAP] [RSS_GB_PER_PROC] [RESERVE_GB] [-- args]}
shift; NUM=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do NUM+=("$1"); shift; done; [ "$1" = "--" ] && shift
CAP=${NUM[0]:-300}; RSS=${NUM[1]:-0.9}; RESERVE=${NUM[2]:-12}
SHARD=${SHARD:-0/1}
cd ${CODE:-/root/optsearch} || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
PY=/root/venv/bin/python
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
echo "finals $TAG shard $SHARD $(date -u): cap $CAP, cpu quota $Q, RAM ${MA} GB avail -> $PM; using $P procs; args: $*"
[ $P -lt 8 ] && { echo "too few processes ($P)"; exit 1; }
( while true; do
    a=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
    echo "$(date -u +%H:%M:%S) avail ${a}GB" >> /root/final_mem.log
    [ $a -lt 4 ] && echo "$(date -u +%H:%M:%S) WARNING: MemAvailable ${a} GB" >> /root/final_mem.log
    sleep 60
  done ) &
MON=$!
$PY results/scripts/eval_final.py --preset final --tag $TAG --shard $SHARD --procs $P "$@"
rc=$?
kill $MON 2>/dev/null
echo "finals $TAG shard $SHARD done rc=$rc $(date -u)"
