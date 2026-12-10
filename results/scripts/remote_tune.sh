#!/bin/bash
# equal-budget tuning of the given families in parallel on one box
# usage: remote_tune.sh "rule connected" GENS SEEDS PROCS_PER_FAMILY
POLS=$1; G=${2:-15}; S=${3:-72}; P=${4:-90}
cd /root/optsearch
export OMP_NUM_THREADS=1 PYTHONPATH=.
echo "tune start $(date) pols=$POLS G=$G S=$S P=$P"
# per-site caches built serially first (comms link tables), so parallel workers never race on them
/root/venv/bin/python -c "
import sys; sys.path.insert(0, 'results/scripts'); import tune_rule as T
for k, s in enumerate(T.SITES): T.mission(('connected', T.defaults(T.space('connected')), k, 120))
print('caches ok')"
for pol in $POLS; do
  /root/venv/bin/python results/scripts/tune_rule.py --pol $pol --gens $G --seeds $S --procs $P > /root/tune_$pol.log 2>&1 &
done
wait
echo "tune done $(date)"
