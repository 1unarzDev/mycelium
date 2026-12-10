#!/bin/bash
# Box launcher for the W23 stress suite (results/scripts/stress_suite.py; lead 12-07). Copy the FIXED code to the box
# (scratch/remote/sync_to.sh HOST PORT), make sure results/tune/frozen/<fam>_best.json exists for rule and mow_under
# (stage-1 best_mean_prm; ro_* / rule_x take the rule family's), then start detached:
#   ssh -n -p PORT root@HOST 'cd /root/snap_v11 && REPO=/root/snap_v11 POLS=rule_x,ro_roles,ro_xcraqe,mow_under \
#       SHARD=0/1 setsid nohup bash results/scripts/remote_stress.sh full > /root/stress.log 2>&1 < /dev/null &'
# usage: remote_stress.sh TAG [PROCS_CAP=300] [RSS_GB_PER_PROC=0.8] [RESERVE_GB=12] [-- extra stress_suite args]
#   default suite: --seeds 24 --scen all --pols rule_x,ro_xcraq,mow_under (+ ro_xcraqe = ro_xcraq + abort_e_back when
#   POLS is set: POLS=rule_x,ro_xcraq,ro_xcraqe,mow_under); 43 scenarios (claims_* only for rule_x / ro_*).
#   env SHARD  i/n (default 0/1): same command with i = 0..n-1 on n boxes; then copy every <out>/TAG/ckpt_*.jsonl into
#              one dir and run: python results/scripts/stress_suite.py --tag TAG --seeds 24 --pols ... --sites heldout --merge-only
#   env REPO   code dir (static snapshot, e.g. REPO=/root/snap_v11; CODE is an alias; default /root/optsearch);  env STRESS_OUT  output root (default /root/stress)
#   env FROZEN frozen-knob dir (default results/tune/frozen); ALLOW_DEFAULTS=1 for a dry run without it
#   env SITESET heldout (default: eval_final's 12 finals sites, paper numbers) | dev (the 6 dev forests the suite was
#              built on); the detection pipeline is eval_final.PIPE_FINAL (implied by --frozen), as the finals
# RSS: one worker keeps 1 site (stress.load_site) + a 3 h mission; on-path / glimpse missions also run a blank twin
# (~0.5-0.7 GB measured locally); 0.8 GB per process leaves margin. Processes: min(cap, cgroup CPU quota,
# (MemAvailable - reserve) / RSS). RAM log /root/stress_mem.log every 60 s (warns below 4 GB, never kills).
# Checkpoints: a rerun resumes. Job order: most expensive first (rollout, on-path), so the tail is short.
TAG=${1:?usage: remote_stress.sh TAG [PROCS_CAP] [RSS_GB_PER_PROC] [RESERVE_GB] [-- args]}
shift; NUM=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do NUM+=("$1"); shift; done; [ "$1" = "--" ] && shift
CAP=${NUM[0]:-300}; RSS=${NUM[1]:-0.8}; RESERVE=${NUM[2]:-12}
SHARD=${SHARD:-0/1}
POLS=${POLS:-rule_x,ro_xcraq,mow_under}
FROZEN=${FROZEN:-results/tune/frozen}
SITESET=${SITESET:-heldout}
REPO=${REPO:-${CODE:-/root/optsearch}}
cd "$REPO" || { echo "no code dir $REPO"; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. OPTSEARCH_KEEP_SITES=1
export STRESS_OUT=${STRESS_OUT:-/root/stress}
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
AD=""; [ "${ALLOW_DEFAULTS:-0}" = "1" ] && AD="--allow-defaults"
echo "stress $TAG shard $SHARD $(date -u): cap $CAP, cpu quota $Q, RAM ${MA} GB avail -> $PM; using $P procs;" \
     "repo $REPO; pols $POLS; sites $SITESET; frozen $FROZEN $AD; git $(git rev-parse --short HEAD 2>/dev/null) dirty=$(git status --porcelain 2>/dev/null | wc -l); args: $*"
[ $P -lt 8 ] && { echo "too few processes ($P)"; exit 1; }
$PY results/scripts/stress_suite.py --tag $TAG --seeds 24 --pols $POLS --sites $SITESET --frozen $FROZEN $AD --shard $SHARD --count "$@" || exit 1
( while true; do
    a=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
    echo "$(date -u +%H:%M:%S) avail ${a}GB" >> /root/stress_mem.log
    [ $a -lt 4 ] && echo "$(date -u +%H:%M:%S) WARNING: MemAvailable ${a} GB" >> /root/stress_mem.log
    sleep 60
  done ) &
MON=$!
$PY results/scripts/stress_suite.py --tag $TAG --seeds 24 --pols $POLS --sites $SITESET --frozen $FROZEN $AD --shard $SHARD --procs $P "$@"
rc=$?
kill $MON 2>/dev/null
echo "stress $TAG shard $SHARD done rc=$rc $(date -u)"
