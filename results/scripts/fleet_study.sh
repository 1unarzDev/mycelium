#!/bin/bash
# Fleet study on one box (SYSTEM §13; cells, stages and order in results/scripts/fleet_study.py). Launch detached:
#   RULE_BEST=results/tune/frozen/rule_best.json RO=ro_xcraq setsid nohup bash results/scripts/fleet_study.sh all \
#       > results/fleet/study/logs/launch.log 2>&1 < /dev/null &
# Steps: prebuild (one process: per-site link / relay tables) -> smoke (every cell, 2 seeds, 1 h; stops on error rows
# unless FORCE=1) -> stage A (s1 H3+H1, s2 H2+H5, s3 H4; 96 seeds from 760000) -> stage B (the same tags extended to
# 192 seeds; checkpoints resume). Each group is analysed as soon as it ends (fleet_analyse.py -> results/fleet/study/).
# Env: RULE_BEST (required: frozen rule knobs, key best_mean_prm), RO (rollout variant, default ro_xcraq), PROCS (auto
# = cgroup cores - 2 capped by MemAvailable / FLEET_GB_PER_PROC), SHARD (i/n, several boxes: same code + RULE_BEST on
# every box, then copy runs/<tag>/ckpt_*.jsonl together and run step merge), RO_HYPS (rollout only in these
# hypotheses, e.g. H3,H1), STAGE_B_RULE_ONLY=1 (stage B extends the rule only), PY (python).
# Steps: all | prebuild | smoke | A | B | merge (SEEDS=96|192) | analyse
set -e
cd "$(dirname "$0")/../.."
PY=${PY:-python}; RO=${RO:-ro_xcraq}; PROCS=${PROCS:-auto}; SHARD=${SHARD:-0/1}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PWD
LOG=results/fleet/study/logs; mkdir -p $LOG
test -f "$RULE_BEST" || { echo "RULE_BEST=$RULE_BEST: frozen rule knobs not found"; exit 1; }
$PY -c "import json,sys; json.load(open('$RULE_BEST'))['best_mean_prm']" || { echo "no best_mean_prm in $RULE_BEST"; exit 1; }
COMMON="--rule-best $RULE_BEST --ro $RO --procs $PROCS --shard $SHARD"
FS="$PY results/scripts/fleet_study.py"
what=${1:-all}
step() { echo "[fleet_study] $(date -u +%H:%M:%SZ) $*" | tee -a $LOG/steps.log; }

if [[ $what == all || $what == prebuild ]]; then
  step prebuild; $FS prebuild $COMMON > $LOG/prebuild.log 2>&1
  grep -q ERROR $LOG/prebuild.log && { step "prebuild errors (see $LOG/prebuild.log)"; exit 1; }
fi
if [[ $what == all || $what == smoke ]]; then
  step smoke; $FS run --stage smoke $COMMON > $LOG/smoke.log 2>&1 || true
  nerr=$(grep -o "merged [0-9]* / [0-9]* jobs, [0-9]* errors" $LOG/smoke.log | tail -1 | awk '{print $6}')
  nbad=$(grep "POS above" $LOG/smoke.log | grep -oE "[0-9]+\.[0-9]{3}/" | grep -vc "^0\.000/" || true)
  step "smoke: ${nerr:-?} error rows; ${nbad} policy-cells with POS above the coverage bound (must be 0)"
  $PY results/scripts/fleet_analyse.py --tags ${PREFIX:-fleet}_smoke > $LOG/analyse_smoke.log 2>&1 || true
  grep -A20 "Clamped plans" $LOG/analyse_smoke.log | tee -a $LOG/steps.log || true
  if [[ ( "${nerr:-1}" != "0" || "$nbad" != "0" ) && -z "$FORCE" ]]; then step "smoke failed: fix or FORCE=1"; exit 1; fi
fi
for ST in A B; do
  [[ $what == all || $what == $ST ]] || continue
  N=$([[ $ST == A ]] && echo 96 || echo 192)
  EXTRA=${RO_HYPS:+--ro-hyps $RO_HYPS}
  [[ $ST == B && -n "$STAGE_B_RULE_ONLY" ]] && EXTRA="--no-rollout"
  for G in s1 s2 s3; do
    step "stage $ST $G ($N seeds)"; $FS run --stage $G --seeds $N $COMMON $EXTRA > $LOG/${ST}_$G.log 2>&1 || step "stage $ST $G exit $?"
    $PY results/scripts/fleet_analyse.py > $LOG/analyse_${ST}_$G.log 2>&1 || step "analyse failed (see log)"
  done
done
if [[ $what == merge ]]; then          # after copying every box's runs/<tag>/ckpt_*.jsonl into this tree
  for G in s1 s2 s3; do $FS run --stage $G --seeds ${SEEDS:-192} --merge $COMMON ${RO_HYPS:+--ro-hyps $RO_HYPS}; done
fi
if [[ $what == analyse || $what == merge ]]; then $PY results/scripts/fleet_analyse.py; fi
step done
