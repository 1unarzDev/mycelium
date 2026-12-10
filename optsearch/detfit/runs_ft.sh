#!/usr/bin/env bash
# Round 2: evaluate the VisDrone-fine-tuned YOLO11s (top-down RGB), then track analysis and refit. Run from the repo root
# after train_visdrone.sh has finished (waits for it if it is still running).
set -u
export TMPDIR=$HOME/.cache/drones-runs/2026-12/optsearch/scratch/w3
D=$HOME/.cache/drones-runs/2026-12/optsearch/detdata
while pgrep -f "^bash optsearch/detfit/train_visdrone.sh" > /dev/null; do sleep 120; done
[ -f $D/_ft/runs/visdrone_yolo11s/weights/best.pt ] || { echo "no best.pt"; exit 1; }
cp -n $D/_ft/runs/visdrone_yolo11s/weights/best.pt $D/_weights/visdroneft.pt
VP="$HOME/.cache/optsearch-det-venv/bin/python -I"
PY="$VP optsearch/detfit/evaluate.py"
avail() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
retry() { for t in 1 2 3 4 5 6; do until [ "$(avail)" -ge 4 ]; do sleep 60; done; "$@" && return 0; echo "retry $t: $*"; sleep 20; done; }
W=visdroneft.pt
retry $PY --dataset visdrone --weights $W
retry $PY --dataset wisard --modality rgb --weights $W
retry $PY --dataset wisard --modality rgb --weights $W --input_w 1280
retry $PY --dataset visdrone --weights $W --input_w 1280
retry $PY --dataset visdrone --weights $W --input_w 960
retry $PY --dataset visdrone --weights $W --input_w 320
retry $PY --dataset visdrone --weights $W --max_items 700 --blur 2 4 8 16
retry $PY --dataset visdrone --weights $W --max_items 700 --occ 0.25 0.5 0.75
retry $VP optsearch/detfit/track.py dets --dataset wisard --modality rgb --weights $W
retry $VP optsearch/detfit/track.py analyze
retry $VP optsearch/detfit/fit_model.py --n_boot 200
$VP optsearch/detfit/compare_rgb.py --ft visdroneft
echo "runs_ft done"
