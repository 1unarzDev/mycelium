#!/bin/bash
# Batch queue for the rented box. Logs to /root/q.log; each stage checkpoints, so rerunning resumes.
cd /root/optsearch
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
PY=/root/venv/bin/python
P=${PROCS:-90}
echo "start $(date)" >> /root/q.log
$PY results/scripts/b2_team.py --seeds 24 --thr 0.25,0.5 --ipp_km 0,1.5 --procs $P --tag v1 >> /root/q.log 2>&1 && echo "B2 done $(date)" >> /root/q.log
$PY results/scripts/b4_failure.py 24 E1a_smokies $P >> /root/q.log 2>&1 && echo "B4 done $(date)" >> /root/q.log
$PY results/scripts/gen_expert_data.py 90 E1a_smokies $P >> /root/q.log 2>&1 && echo "EXPERT done $(date)" >> /root/q.log
echo "all done $(date)" >> /root/q.log
