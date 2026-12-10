#!/bin/bash
# W22: distillation round on a rented box. Runs in the synced repo (/root/optsearch: current code, world v1.1 default
# clutter); every policy takes the same rule knobs (BEST = rule_best.json, best_mean_prm).
#   S1 expert data: N missions of the teacher ro_xcraq (seeds 50000..), J also under 3 teammate-timing jitters
#   S2 leave-one-forest-out scorers: raw teacher target (models_raw) and the jitter-denoised target (models_jit)
#   S3 DAgger round 1: ND missions (seeds 51000..) where models_raw/all.npz acts (teacher's choice w.p. 0.3) and the
#      teacher labels; scorers retrained on S1 + S3 (models_dag1)       [runs in parallel with S4a]
#   S4 paired evaluation, ES dev seeds (620000..): rule_x, ro_xcraq and the learned policies of each model set (3+1),
#      and a 4:0 team (S4d: no relay, so no relay -> searcher flip)
# Fixed-code rerun (paper models): SKIP_DAG=1 JIT=0 OUT=/root/learn/r1 ... (S1 + S2 + S4 only).
# Role scorer over a base family: BASE=rule|connected|returnrule|rendezvous (knobs <dir of BEST>/<fam>_best.json): role
#   decisions of RoleOver(<tuned fam>) only, scorer role_*_<fam>.npz; eval rule_x, ro_roles, <fam>, ro_roles@<fam>,
#   rl@<fam> (3+1). ND > 0 adds a role-DAgger pass (ND missions, learned roles act w.p. 0.7) and rl@<fam>:dag1.
# From a snapshot: REPO=<copy of /root/snap_v11> (PYTHONPATH follows REPO).
# Launch detached (the lead launches on box A):
#   ssh -p PORT root@HOST 'setsid nohup bash /root/optsearch/results/scripts/w22_distill_box.sh BEST [N] [ND] [ES] > /root/w22.log 2>&1 < /dev/null &'
# Outputs /root/learn/r0/: m_*.npz, expert_r0.npz, dag1/, models_{raw,jit,dag1}/, eval_r0.jsonl(.ckpt.jsonl, _report.json),
# *.log, DONE. Pull: rsync -az -e 'ssh -p PORT' root@HOST:/root/learn/r0/ /data/optsearch/learn/r0_box/
set -e
BEST=${1:?rule_best.json path}; N=${2:-200}; ND=${3:-96}; ES=${4:-48}
OUT=${OUT:-/root/learn/r0}; REPO=${REPO:-/root/optsearch}; PY=${PY:-/root/venv/bin/python}; ES0=620000
TMAX=${TMAX:-10800}; TMPD=${TMPD:-/root/tmp}
TKW=${TEACHER_KW:-}            # e.g. TEACHER_KW='{"abort_e_back": true}' (teacher data and the policies' role rollout)
TEACHER=${TEACHER:-ro_xcraq}   # evaluated teacher (a rollout.VARIANTS name)
export W22_TEACHER_KW=${TKW:-"{}"}
TK=(); [ -n "$TKW" ] && TK=(--teacher-kw "$TKW")
JIT=${JIT:-3}                  # teammate-timing jitter rollouts logged per decision (0: none, teacher at plain cost)
SKIP_DAG=${SKIP_DAG:-0}        # 1: S1 + S2 + S4 only (no DAgger round; S4d on models_raw)
test -f "$BEST" || { echo "no $BEST"; exit 1; }
mkdir -p $OUT/dag1 $TMPD
cp "$BEST" $OUT/rule_best.json
cd $REPO
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$REPO TMPDIR=$TMPD OPTSEARCH_KEEP_SITES=1
Q=$(awk '{if ($1 != "max") print int($1/$2)}' /sys/fs/cgroup/cpu.max 2>/dev/null || true)  # cgroup quota, not nproc
P=$(( ${Q:-$(nproc)} - 2 )); P=${PROCS:-$P}; H=$(( P / 2 > 1 ? P / 2 : 1 ))
M=$(awk '/MemAvailable/ {print int($2 / 1048576 / 0.6)}' /proc/meminfo)                  # ~0.6 GB per worker
[ $P -gt $M ] && P=$M && H=$(( P / 2 > 1 ? P / 2 : 1 ))
log() { echo "$(date -u +%H:%MZ) $*" | tee -a $OUT/progress.log; }
log "base ${BASE:-rule} teacher $TEACHER kw ${TKW:-none}; jit $JIT skip_dag $SKIP_DAG; procs $P (half $H), N $N, ND $ND, eval seeds $ES, knobs $BEST"
$PY -c "
import sys; sys.path.insert(0, 'results/scripts'); import w16_diag as H
for s in H.SITES: H.mission(('ro_xcraq', '3:1', s, 600000, 60, True, {}))
print('tables ok')"                                       # link / relay tables once per forest (no cache races)
if [ -n "${BASE:-}" ]; then                     # role scorer over RoleOver(<tuned BASE family>): roles only (no block log)
  PRMB=$OUT/${BASE}_best.json; cp "$(dirname $BEST)/${BASE}_best.json" $PRMB
  log "BASE $BASE: knobs $PRMB"
  $PY results/scripts/gen_expert_data.py --tmax $TMAX --n $N --procs $P --base $BASE "${TK[@]}" --out $OUT --round r0 \
      --prm $PRMB > $OUT/gen_r0.log 2>&1
  log "S1 done: $(tail -1 $OUT/gen_r0.log)"
  $PY results/scripts/train_distill.py --data $OUT/expert_r0.npz --out $OUT/models_raw --roles --suffix _$BASE \
      > $OUT/train_roles_$BASE.log 2>&1
  log "S2 done: roles $(grep -h "role decisions\|pooled" $OUT/train_roles_$BASE.log | tr '\n' ' ')"
  ARMS="rule_x,ro_roles,ro_roles@$BASE,rl@$BASE"; [ "$BASE" != rule ] && ARMS="$ARMS,$BASE"
  if [ "${ND:-0}" -gt 0 ]; then                 # role DAgger: learned role scorer acts w.p. 0.7, teacher labels
    ( $PY results/scripts/gen_expert_data.py --tmax $TMAX --n $ND --seed0 51000 --procs $H --base $BASE "${TK[@]}" \
          --role-dagger $OUT/models_raw/role_all_$BASE.npz --beta 0.3 --out $OUT/dag1 --round dag1 --prm $PRMB \
          > $OUT/gen_dag1.log 2>&1
      $PY results/scripts/train_distill.py --data $OUT/expert_r0.npz $OUT/dag1/expert_dag1.npz --out $OUT/models_dag1 \
          --roles --suffix _$BASE > $OUT/train_roles_dag1_$BASE.log 2>&1 ) &
    DAG=$!
    EP=$H
  else
    EP=$P
  fi
  $PY results/scripts/eval_distill.py --tmax $TMAX --models $OUT/models_raw --seeds $ES --seed0 $ES0 --procs $EP \
      --pols $ARMS --prm $OUT/rule_best.json --prm-map $BASE=$PRMB \
      --out $OUT/eval_r0.jsonl > $OUT/eval_a.log 2>&1 || log "eval_a FAILED (see eval_a.log)"
  log "S4a done"
  if [ "${ND:-0}" -gt 0 ]; then
    wait $DAG || log "role DAgger FAILED (see gen_dag1.log / train_roles_dag1_$BASE.log)"
    log "S3 done: $(tail -1 $OUT/gen_dag1.log) | $(grep -h pooled $OUT/train_roles_dag1_$BASE.log)"
    $PY results/scripts/eval_distill.py --tmax $TMAX --models $OUT/models_dag1 --seeds $ES --seed0 $ES0 --procs $P \
        --pols rl@$BASE:dag1 --prm $OUT/rule_best.json --prm-map $BASE=$PRMB \
        --out $OUT/eval_r0.jsonl > $OUT/eval_c.log 2>&1 || log "eval_c FAILED (see eval_c.log)"
  fi
  $PY results/scripts/eval_distill.py --report $OUT/eval_r0.jsonl --ref ro_roles@$BASE > $OUT/eval_report.txt 2>&1
  log "done"; touch $OUT/DONE; exit 0
fi
# S1
$PY results/scripts/gen_expert_data.py --tmax $TMAX --n $N --procs $P --jit $JIT "${TK[@]}" --out $OUT --round r0 --prm $OUT/rule_best.json > $OUT/gen_r0.log 2>&1
log "S1 done: $(tail -2 $OUT/gen_r0.log | head -1)"
# S2
$PY results/scripts/train_distill.py --data $OUT/expert_r0.npz --out $OUT/models_raw > $OUT/train_raw.log 2>&1 &
[ $JIT -gt 0 ] && { $PY results/scripts/train_distill.py --data $OUT/expert_r0.npz --out $OUT/models_jit --target jit > $OUT/train_jit.log 2>&1 & }
$PY results/scripts/train_distill.py --data $OUT/expert_r0.npz --out $OUT/models_raw --roles > $OUT/train_roles.log 2>&1 &
wait
log "S2 done: raw $(grep pooled $OUT/train_raw.log) | jit $(grep -s pooled $OUT/train_jit.log) | roles $(grep -h "role decisions\|pooled" $OUT/train_roles.log | tr '\n' ' ')"
if [ "$SKIP_DAG" = 1 ]; then
  $PY results/scripts/eval_distill.py --tmax $TMAX --models $OUT/models_raw --seeds $ES --seed0 $ES0 --procs $P \
      --pols rule_x,$TEACHER,rule_r,rule_rl,distilled,distilled_r,distilled_rl --prm $OUT/rule_best.json --out $OUT/eval_r0.jsonl > $OUT/eval_a.log 2>&1 || log "eval_a FAILED (see eval_a.log)"
  log "S4a done"
  $PY results/scripts/eval_distill.py --tmax $TMAX --team 4:0 --models $OUT/models_raw --seeds $ES --seed0 $ES0 --procs $P \
      --pols rule_x,$TEACHER,distilled,distilled_r --prm $OUT/rule_best.json --out $OUT/eval_r0_40.jsonl > $OUT/eval_d.log 2>&1 || log "eval_d FAILED (see eval_d.log)"
  $PY results/scripts/eval_distill.py --report $OUT/eval_r0.jsonl --ref $TEACHER > $OUT/eval_report.txt 2>&1
  $PY results/scripts/eval_distill.py --report $OUT/eval_r0_40.jsonl --ref $TEACHER > $OUT/eval_report_40.txt 2>&1 || true
  log "done"; touch $OUT/DONE; exit 0
fi
# S3 (background) || S4a
( $PY results/scripts/gen_expert_data.py --tmax $TMAX --n $ND --seed0 51000 --procs $H --jit $JIT "${TK[@]}" --dagger $OUT/models_raw/all.npz \
      --beta 0.3 --out $OUT/dag1 --round dag1 --prm $OUT/rule_best.json > $OUT/gen_dag1.log 2>&1
  $PY results/scripts/train_distill.py --data $OUT/expert_r0.npz $OUT/dag1/expert_dag1.npz --out $OUT/models_dag1 \
      > $OUT/train_dag1.log 2>&1
  $PY results/scripts/train_distill.py --data $OUT/expert_r0.npz $OUT/dag1/expert_dag1.npz --out $OUT/models_dag1 --roles \
      > $OUT/train_roles_dag1.log 2>&1 || true ) &
DAG=$!
$PY results/scripts/eval_distill.py --tmax $TMAX --models $OUT/models_raw --seeds $ES --seed0 $ES0 --procs $H \
    --pols rule_x,$TEACHER,rule_r,rule_rl,distilled,distilled_r,distilled_rg,distilled_rl --prm $OUT/rule_best.json --out $OUT/eval_r0.jsonl > $OUT/eval_a.log 2>&1 || log "eval_a FAILED (see eval_a.log)"
[ $JIT -gt 0 ] && $PY results/scripts/eval_distill.py --tmax $TMAX --models $OUT/models_jit --seeds $ES --seed0 $ES0 --procs $H \
    --pols distilled_r:jit,distilled_rg:jit --prm $OUT/rule_best.json --out $OUT/eval_r0.jsonl > $OUT/eval_b.log 2>&1 || log "eval_b FAILED (see eval_b.log)"
log "S4a done"
wait $DAG
log "S3 done: $(tail -2 $OUT/dag1/../gen_dag1.log | head -1) | $(grep pooled $OUT/train_dag1.log)"
$PY results/scripts/eval_distill.py --tmax $TMAX --models $OUT/models_dag1 --seeds $ES --seed0 $ES0 --procs $P \
    --pols distilled:dag1,distilled_r:dag1,distilled_rg:dag1,distilled_rl:dag1,ro_lb:dag1 --prm $OUT/rule_best.json --out $OUT/eval_r0.jsonl > $OUT/eval_c.log 2>&1 || log "eval_c FAILED (see eval_c.log)"
# S4d: 4 searchers, no relay (no relay -> searcher flip to confound block-level planning with role choice)
$PY results/scripts/eval_distill.py --tmax $TMAX --team 4:0 --models $OUT/models_dag1 --seeds $ES --seed0 $ES0 --procs $P \
    --pols rule_x,$TEACHER,distilled:dag1,distilled_r:dag1 --prm $OUT/rule_best.json --out $OUT/eval_r0_40.jsonl > $OUT/eval_d.log 2>&1 || log "eval_d FAILED (see eval_d.log)"
$PY results/scripts/eval_distill.py --report $OUT/eval_r0.jsonl --ref $TEACHER > $OUT/eval_report.txt 2>&1
$PY results/scripts/eval_distill.py --report $OUT/eval_r0_40.jsonl --ref $TEACHER > $OUT/eval_report_40.txt 2>&1 || true
log "done"; touch $OUT/DONE
