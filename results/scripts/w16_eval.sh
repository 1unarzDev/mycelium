#!/bin/bash
# W16 (12-06) paired evaluation of rollout vs the rule, for a rented box (repo at /root/optsearch, venv /root/venv).
# Same seeds and both base placements (seed parity) on the 6 dev forests (site (k // 2) % 6), 3 h, dev seeds 600200+.
# Blank missions (etd_rb, pos_T) and a real-subject check (found) on the same seeds. Checkpointed: rerun resumes.
#   PROCS=90 bash results/scripts/w16_eval.sh      -> /root/w16_eval_{blank,real}.jsonl
#   summary: python results/scripts/w16_paired.py rule /root/w16_eval_blank.jsonl   (etd_rb, pos_T, lost, fd, obj = etd_rb + 600 lost + 300 fd)
cd /root/optsearch
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
PY=/root/venv/bin/python
P=${PROCS:-90}
POLS=${POLS:-rule,rule_x,ro_xca,ro_xcra}
SEEDS=${SEEDS:-48}
$PY results/scripts/w16_diag.py --pol $POLS --team 3:1,4:0,8:1 --seeds $SEEDS --seed0 600200 --procs $P \
    --out /root/w16_eval_blank.jsonl >> /root/w16.log 2>&1 && echo "blank done $(date)" >> /root/w16.log
$PY results/scripts/w16_diag.py --pol $POLS --team 3:1,4:0,8:1 --seeds $SEEDS --seed0 600200 --procs $P --real \
    --out /root/w16_eval_real.jsonl >> /root/w16.log 2>&1 && echo "real done $(date)" >> /root/w16.log
