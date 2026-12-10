#!/bin/bash
# W16: paired rollout-over-tuned-rule vs tuned rule (box). Runs on a copy of the TUNE's code (so the reference rule is
# exactly the code that was tuned) with this repo's rollout.py + W16 harness overlaid; both policies take the tuned
# rule knobs (rollout as its base policy, the rule as reference); same detector threshold for both. Reference
# 'rule_x' = GreedyRate(responder=True, above_transit=True, **rule_best) (tune_rule.make with AT=True); rollout
# 'ro_xcra' = RolloutPlanner(above_transit=True, ...) whose in-model base and executor are that same GreedyRate.
#   bash results/scripts/w16_tuned_eval.sh [TUNE_DIR] [PROCS_PER_BATCH] [SEEDS] [SEED0] [POLS]
# TUNE_DIR default /root/optsearch_tune (reads results/tune/frozen/rule_best.json there); 3+1 and 8+0 at 3 h,
# blank (obj_rb) and real-subject batches in parallel. Outputs /root/optsearch/results/diag/w16_tuned_{blank,real}.jsonl.
# Summary: python results/scripts/w16_paired.py (or scratch boxsum.py) on the pulled files.
set -e
TUNE=${1:-/root/optsearch_tune}; P=${2:-70}; S=${3:-96}; S0=${4:-600400}; POLS=${5:-ro_xcra,rule_x}
BEST=$TUNE/results/tune/frozen/rule_best.json
EV=/root/optsearch_w16eval; OUT=/root/optsearch/results/diag
test -f "$BEST" || { echo "no $BEST yet"; exit 1; }
rm -rf $EV; mkdir -p $EV $OUT /root/tmp
# tune's code + world data (no tune outputs), then this repo's rollout + harness on top
(cd $TUNE && tar cf - --exclude=results/tune --exclude=results/diag --exclude='*.pyc' .) | (cd $EV && tar xf -)
cp /root/optsearch/optsearch/plan/rollout.py $EV/optsearch/plan/rollout.py
cp /root/optsearch/optsearch/plan/respond.py $EV/optsearch/plan/respond.py    # adds P_TRUE_MODEL (default v1 = tag)
cp /root/optsearch/results/scripts/w16_diag.py /root/optsearch/results/scripts/_pool.py $EV/results/scripts/
grep -q "above_transit" $EV/optsearch/plan/greedy.py || { echo "tune code has no GreedyRate above_transit"; exit 1; }
grep -q "^AT = True" $EV/results/scripts/tune_rule.py || { echo "tune ran without above_transit=True"; exit 1; }
cp $BEST $OUT/w16_tuned_rule_best.json
cd $EV
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$EV TMPDIR=/root/tmp
PY=/root/venv/bin/python
# relay/link tables built serially once (parallel workers never race on the cache)
$PY -c "
import sys; sys.path.insert(0, 'results/scripts'); import w16_diag as H
for s in H.SITES: H.mission(('ro_xcra', '3:1', s, 600000, 60, True, {}))
print('tables ok')" > $OUT/w16_tuned_prebuild.log 2>&1
for MODE in blank real; do
  FLAG=$([ $MODE = real ] && echo --real || true)
  $PY results/scripts/w16_diag.py --pol $POLS --team 3:1,8:0 --seeds $S --seed0 $S0 --procs $P $FLAG \
      --prm $BEST --out $OUT/w16_tuned_$MODE.jsonl > $OUT/w16_tuned_$MODE.log 2>&1 &
done
wait
echo done > $OUT/w16_tuned_done
